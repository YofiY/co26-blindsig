//! Arithmetic in R = Z[X]/(X^256 + 1) and its quotients R_q, for the CO26 schemes.
//!
//! A [`Poly`] holds integer coefficients, not residues: the samplers and the norm checks work
//! over the integers, and the moduli of the schemes (q = q_L q_H with q_L = b_L^{k_L} and
//! q_H = b_H^{k_H}, and the encryption modulus p) are not NTT-friendly. Products are therefore
//! computed exactly over the integers, with one negacyclic NTT modulo a 61-bit prime whenever the
//! product is small enough to be read back from its residue (which every product of the schemes
//! is), and reduced afterwards with [`Poly::centred`].

mod inverse;
mod matrix;
mod ntt;

pub use matrix::{Matrix, vector};

/// The ring degree n.
pub const N: usize = 256;

/// An element of Z[X]/(X^256 + 1) by its coefficient vector (the embedding τ of the paper).
#[derive(Clone, PartialEq, Eq)]
pub struct Poly(pub [i64; N]);

impl std::fmt::Debug for Poly {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.0.iter()).finish()
    }
}

impl Default for Poly {
    fn default() -> Self {
        Self::zero()
    }
}

/// The representative of x modulo q in the centred interval [-⌊q/2⌋, ⌈q/2⌉ - 1].
///
/// For odd q that is [-(q-1)/2, (q-1)/2].
#[inline]
pub fn centred(x: i64, q: i64) -> i64 {
    let r = x.rem_euclid(q);
    if r >= (q + 1) / 2 { r - q } else { r }
}

impl Poly {
    /// The zero polynomial.
    pub const fn zero() -> Self {
        Poly([0; N])
    }
    /// The constant polynomial c.
    pub fn constant(c: i64) -> Self {
        let mut p = Self::zero();
        p.0[0] = c;
        p
    }
    /// The polynomial whose coefficient i is f(i).
    pub fn from_fn(f: impl FnMut(usize) -> i64) -> Self {
        Poly(std::array::from_fn(f))
    }
    pub fn is_zero(&self) -> bool {
        self.0.iter().all(|&c| c == 0)
    }
    pub fn add(&self, rhs: &Self) -> Self {
        Self::from_fn(|i| self.0[i] + rhs.0[i])
    }
    pub fn sub(&self, rhs: &Self) -> Self {
        Self::from_fn(|i| self.0[i] - rhs.0[i])
    }
    pub fn neg(&self) -> Self {
        Self::from_fn(|i| -self.0[i])
    }
    /// The product by the integer c.
    pub fn scale(&self, c: i64) -> Self {
        Self::from_fn(|i| self.0[i] * c)
    }
    /// The quotient by c of a polynomial whose coefficients are all multiples of c.
    ///
    /// # Panics
    /// If a coefficient is not a multiple of c.
    pub fn div_exact(&self, c: i64) -> Self {
        Self::from_fn(|i| {
            assert!(self.0[i] % c == 0, "coefficient divisible by {c}");
            self.0[i] / c
        })
    }
    /// The conjugate a* = a(X^{-1}): coefficient 0 stays, and coefficient i becomes -a_{n-i}.
    pub fn conjugate(&self) -> Self {
        Self::from_fn(|i| if i == 0 { self.0[0] } else { -self.0[N - i] })
    }
    /// The coefficients modulo q in [0, q).
    pub fn reduced(&self, q: i64) -> Self {
        Self::from_fn(|i| self.0[i].rem_euclid(q))
    }
    /// The coefficients modulo q in the centred interval of [`centred`].
    pub fn centred(&self, q: i64) -> Self {
        Self::from_fn(|i| centred(self.0[i], q))
    }
    /// The squared Euclidean norm of the coefficient vector.
    pub fn norm_squared(&self) -> u128 {
        self.0
            .iter()
            .map(|&c| (c.unsigned_abs() as u128).pow(2))
            .sum()
    }
    /// The largest absolute value of a coefficient.
    pub fn norm_infinity(&self) -> u64 {
        self.0.iter().map(|c| c.unsigned_abs()).max().unwrap_or(0)
    }
    /// The Hamming weight of a binary polynomial, and `None` if a coefficient is not 0 or 1
    /// (membership in T_1 of the paper, with ‖t‖_1).
    pub fn binary_weight(&self) -> Option<usize> {
        self.0
            .iter()
            .try_fold(0, |w, &c| matches!(c, 0 | 1).then(|| w + c as usize))
    }
    /// The exact product in Z[X]/(X^256 + 1).
    ///
    /// # Panics
    /// If a coefficient of the product does not fit an `i64`.
    pub fn mul(&self, rhs: &Self) -> Self {
        let bound = N as u128 * self.norm_infinity() as u128 * rhs.norm_infinity() as u128;
        if bound <= ntt::MAX_EXACT as u128 {
            Poly(ntt::negacyclic_mul(&self.0, &rhs.0))
        } else {
            self.mul_schoolbook(rhs)
        }
    }
    /// The exact product by the definition, with 128-bit accumulators: the path for operands
    /// too large for [`Poly::mul`]'s NTT, and its test oracle.
    pub fn mul_schoolbook(&self, rhs: &Self) -> Self {
        let mut acc = [0i128; N];
        for (i, &a) in self.0.iter().enumerate() {
            if a == 0 {
                continue;
            }
            for (j, &b) in rhs.0.iter().enumerate() {
                let t = a as i128 * b as i128;
                if i + j < N {
                    acc[i + j] += t;
                } else {
                    acc[i + j - N] -= t;
                }
            }
        }
        Self::from_fn(|i| i64::try_from(acc[i]).expect("product coefficient fits i64"))
    }
    /// The product modulo q, centred. The operands may be any representatives.
    pub fn mul_mod(&self, rhs: &Self, q: i64) -> Self {
        self.centred(q).mul(&rhs.centred(q)).centred(q)
    }
    /// The inverse modulo a prime p, with coefficients in [0, p), or `None` if `self` is not a
    /// unit of R_p.
    ///
    /// Solves the linear system of multiplication by `self` over F_p. It is meant for the tags,
    /// which are inverted modulo the small gadget base b_H, where X^256 + 1 does not split
    /// into linear factors.
    pub fn inverse_mod_prime(&self, p: i64) -> Option<Self> {
        inverse::inverse_mod_prime(self, p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SplitMix64, a small deterministic generator for tests.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        /// Uniform in [-bound, bound].
        fn poly(&mut self, bound: i64) -> Poly {
            Poly::from_fn(|_| (self.next() % (2 * bound as u64 + 1)) as i64 - bound)
        }
    }

    #[test]
    fn centred_interval() {
        for q in [2i64, 13, 50, 148, 4993, 670761] {
            for x in -3 * q..3 * q {
                let r = centred(x, q);
                assert!((r - x) % q == 0 && -(q / 2) <= r && r < (q + 1) / 2);
            }
        }
        assert_eq!((centred(6, 13), centred(7, 13)), (6, -6));
    }

    #[test]
    fn ntt_product_is_the_schoolbook_product() {
        let mut rng = Rng(1);
        // Up to the largest operands the NTT path takes: 256·B² ≤ (P-1)/2 for B = 2^26 − 1.
        for bound in [1, 2, 13, 4993 / 2, 670761 / 2, (1 << 26) - 1] {
            for _ in 0..20 {
                let (a, b) = (rng.poly(bound), rng.poly(bound));
                assert_eq!(a.mul(&b), a.mul_schoolbook(&b));
            }
        }
        // The extreme case of the NTT path: the top coefficient of the square of b·(1 + X + …)
        // is a sum of 256 terms b², with no wrap-around.
        let b = (1i64 << 26) - 1;
        assert!(N as u128 * (b as u128).pow(2) <= ntt::MAX_EXACT as u128);
        let a = Poly([b; N]);
        assert_eq!(a.mul(&a), a.mul_schoolbook(&a));
        assert_eq!(a.mul(&a).0[N - 1], N as i64 * b * b);
        assert_eq!(a.mul(&a.neg()).0[N - 1], -(N as i64) * b * b);
    }

    #[test]
    fn large_operands_take_the_schoolbook_path() {
        let mut rng = Rng(2);
        let (a, b) = (rng.poly(1 << 27), rng.poly(1 << 27));
        assert_eq!(a.mul(&b), a.mul_schoolbook(&b));
    }

    #[test]
    fn ring_laws() {
        let mut rng = Rng(3);
        let (a, b, c) = (rng.poly(1000), rng.poly(1000), rng.poly(1000));
        assert_eq!(a.mul(&b), b.mul(&a));
        assert_eq!(a.mul(&b).mul(&c), a.mul(&b.mul(&c)));
        assert_eq!(a.mul(&b.add(&c)), a.mul(&b).add(&a.mul(&c)));
        assert_eq!(a.mul(&Poly::constant(1)), a);
        // X^256 = -1.
        let x = Poly::from_fn(|i| (i == 1) as i64);
        let mut p = Poly::constant(1);
        for _ in 0..N {
            p = p.mul(&x);
        }
        assert_eq!(p, Poly::constant(-1));
    }

    #[test]
    fn conjugate_is_an_involutive_automorphism_and_gives_the_norm() {
        let mut rng = Rng(4);
        let (a, b) = (rng.poly(500), rng.poly(500));
        assert_eq!(a.conjugate().conjugate(), a);
        assert_eq!(a.mul(&b).conjugate(), a.conjugate().mul(&b.conjugate()));
        // ct(a·a*) = ‖a‖², the identity behind the norm claims of π_1 and π_2.
        assert_eq!(a.mul(&a.conjugate()).0[0] as u128, a.norm_squared());
    }

    #[test]
    fn binary_weight() {
        let mut t = Poly::zero();
        for i in [0, 7, 100, 200, 255] {
            t.0[i] = 1;
        }
        assert_eq!(t.binary_weight(), Some(5));
        // ct(t·t* − 1*·t) = Σ t_i(t_i − 1) vanishes exactly for binary t.
        let ones = Poly([1; N]);
        let claim = |t: &Poly| t.mul(&t.conjugate()).sub(&ones.conjugate().mul(t)).0[0];
        assert_eq!(claim(&t), 0);
        t.0[3] = 2;
        assert_eq!(t.binary_weight(), None);
        assert_eq!(claim(&t), 2);
        t.0[3] = -1;
        assert_eq!(t.binary_weight(), None);
    }

    #[test]
    fn tags_are_units_modulo_the_gadget_base() {
        // b_H = 13 = 2κ + 1 mod 4κ with κ = 2: every binary tag of small weight is a unit
        // (Lemma 2.2 of the paper).
        let mut rng = Rng(5);
        for _ in 0..5 {
            let mut t = Poly::zero();
            while t.binary_weight() != Some(5) {
                t.0[(rng.next() % N as u64) as usize] = 1;
            }
            let inv = t.inverse_mod_prime(13).expect("a tag is a unit");
            assert!(inv.0.iter().all(|c| (0..13).contains(c)));
            assert_eq!(t.mul_mod(&inv, 13), Poly::constant(1));
        }
        let a = rng.poly(6);
        let inv = a.inverse_mod_prime(13).expect("a random element is a unit");
        assert_eq!(a.mul_mod(&inv, 13), Poly::constant(1));
    }

    #[test]
    fn non_units_have_no_inverse() {
        assert_eq!(Poly::zero().inverse_mod_prime(13), None);
        // Modulo 13, X^256 + 1 = (X^128 + 5)(X^128 - 5), as 5² = -1.
        let mut f = Poly::constant(5);
        f.0[128] = 1;
        assert_eq!(f.inverse_mod_prime(13), None);
        // Modulo 2, X^256 + 1 = (X + 1)^256.
        let mut g = Poly::constant(1);
        g.0[1] = 1;
        assert_eq!(g.inverse_mod_prime(2), None);
    }
}

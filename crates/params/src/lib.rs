//! Parameter sets of the CO26 schemes (Jeudy and Sanders, "Tag-Friendly Lattice Sampler and
//! Applications", Asiacrypt 2026, ePrint 2026/083).
//!
//! The inputs of each set are the integers chosen in Algorithms 4.1 and B.1 (ring degree, rank,
//! gadget bases and lengths, tag weight, decomposition bases). Every real-valued width and bound
//! is derived from them with the formulas of those algorithms, so the tests can compare the
//! derivation with the values printed in Tables C.1, C.4 and C.5.

/// The integer choices of the standard-model signature (Algorithm 4.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SigParams {
    /// Ring degree n of R = Z[X]/(X^n + 1).
    pub n: usize,
    /// Module rank d.
    pub d: usize,
    /// Low gadget base b_L.
    pub b_l: u64,
    /// Low gadget length k_L; q_L = b_L^{k_L}.
    pub k_l: usize,
    /// High gadget base b_H, a prime that is 2κ+1 modulo 4κ.
    pub b_h: u64,
    /// High gadget length k_H; q_H = b_H^{k_H}.
    pub k_h: usize,
    /// Hamming weight w of the tags.
    pub w: usize,
    /// log2 of the smoothing loss ε of the samplers.
    pub log2_eps: f64,
    /// log2 of the tailcut probability p used for the verification bounds (Lemma 2.9).
    pub log2_tail: f64,
}

/// Table C.1: the standard-model signature.
pub const TABLE_C1: SigParams = SigParams {
    n: 256,
    d: 4,
    b_l: 49,
    k_l: 2,
    b_h: 13,
    k_h: 2,
    w: 5,
    log2_eps: -40.0,
    log2_tail: -20.0,
};

/// Table C.4: the signature inside the blind signature.
///
/// The paper does not state the tailcut probability of this set. Its bounds B_{1,1}, B_{1,2},
/// B_2 and B_3 are all reproduced, to the printed digits, by p = 2^{-131} (Table C.1 uses
/// p = 2^{-20}), with B_2 over dimension n d k_H as in Algorithm 4.4.
pub const TABLE_C4: SigParams = SigParams {
    b_l: 63,
    log2_tail: -131.0,
    ..TABLE_C1
};

/// The smoothing estimate η_ε(Z^dim) ≈ sqrt(ln(2 dim / ε) / π) of Lemma 2.4.
fn smoothing(dim: usize, log2_eps: f64) -> f64 {
    let ln_eps = log2_eps * std::f64::consts::LN_2;
    ((((2 * dim) as f64).ln() - ln_eps) / std::f64::consts::PI).sqrt()
}

/// The Gaussian tailcut c_N of Lemma 2.9: the smallest c > 1/sqrt(2π) with
/// (c sqrt(2πe) e^{-πc²})^N ≤ 2^{log2_tail}.
pub fn tailcut(dim: usize, log2_tail: f64) -> f64 {
    use std::f64::consts::{E, PI};
    let target = log2_tail * std::f64::consts::LN_2 / dim as f64;
    let f = |c: f64| c.ln() + 0.5 * (2.0 * PI * E).ln() - PI * c * c;
    // f is decreasing on (1/sqrt(2π), ∞) and vanishes at its left end.
    let (mut lo, mut hi) = (1.0 / (2.0 * PI).sqrt(), 10.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) <= target {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

impl SigParams {
    /// The low modulus q_L = b_L^{k_L}.
    pub fn q_l(&self) -> u64 {
        self.b_l.pow(self.k_l as u32)
    }
    /// The high modulus q_H = b_H^{k_H}.
    pub fn q_h(&self) -> u64 {
        self.b_h.pow(self.k_h as u32)
    }
    /// The modulus q = q_L q_H.
    pub fn q(&self) -> u64 {
        self.q_l() * self.q_h()
    }
    /// The dimension n·d of a vector of R^d.
    fn nd(&self) -> usize {
        self.n * self.d
    }
    /// s_L = b_L sqrt(ln(2 n d k_L / ε) / π).
    pub fn s_l(&self) -> f64 {
        self.b_l as f64 * smoothing(self.nd() * self.k_l, self.log2_eps)
    }
    /// s_H = b_H sqrt(ln(2 n d k_H / ε) / π).
    pub fn s_h(&self) -> f64 {
        self.b_h as f64 * smoothing(self.nd() * self.k_h, self.log2_eps)
    }
    /// η = sqrt(ln(2 n d (k_L + k_H) / ε) / π).
    pub fn eta(&self) -> f64 {
        smoothing(self.nd() * (self.k_l + self.k_h), self.log2_eps)
    }
    /// The bound B_R = 3/4 (sqrt(nd) + sqrt(nd k_H) + 6) on the spectral norm of R.
    pub fn b_r(&self) -> f64 {
        0.75 * ((self.nd() as f64).sqrt() + ((self.nd() * self.k_h) as f64).sqrt() + 6.0)
    }
    /// s_L⁴ / (s_L² − η²), the low gadget's share of the variances.
    fn low_term(&self) -> f64 {
        let (sl, e) = (self.s_l(), self.eta());
        sl.powi(4) / (sl * sl - e * e)
    }
    /// s_H⁴ / (s_H² − η²), the high gadget's share of the variances.
    fn high_term(&self) -> f64 {
        let (sh, e) = (self.s_h(), self.eta());
        sh.powi(4) / (sh * sh - e * e)
    }
    /// s_1 = sqrt(s_L⁴/(s_L² − η²) + 3 s_H⁴ B_R²/(s_H² − η²)).
    pub fn s1(&self) -> f64 {
        (self.low_term() + 3.0 * self.high_term() * self.b_r().powi(2)).sqrt()
    }
    /// s_2 = s_L² / sqrt(s_L² − η²).
    pub fn s2(&self) -> f64 {
        self.low_term().sqrt()
    }
    /// s_{1,1}: the width of v_{1,1} = G_L v_L + R_1 z_H.
    pub fn s11(&self) -> f64 {
        let b2 = (self.b_l * self.b_l) as f64;
        let geo = (b2.powi(self.k_l as i32) - 1.0) / (b2 - 1.0);
        (self.low_term() * geo + 3.0 * self.high_term() * self.b_r().powi(2)).sqrt()
    }
    /// s_3 = sqrt(3) s_H² B_R / sqrt(s_H² − η²), the width of v_{1,2}.
    pub fn s3(&self) -> f64 {
        (3.0 * self.high_term()).sqrt() * self.b_r()
    }
    /// s_4 = sqrt(3) s_H² / sqrt(s_H² − η²), the width of v_2 and v_3.
    pub fn s4(&self) -> f64 {
        (3.0 * self.high_term()).sqrt()
    }
    /// The bound c_dim · width · sqrt(dim) on the norm of a Gaussian of that width and dimension.
    fn bound(&self, width: f64, dim: usize) -> f64 {
        tailcut(dim, self.log2_tail) * width * (dim as f64).sqrt()
    }
    /// B_{1,1} = c_{nd} s_{1,1} sqrt(nd).
    pub fn b11(&self) -> f64 {
        self.bound(self.s11(), self.nd())
    }
    /// B_{1,2} = c_{nd} s_3 sqrt(nd).
    pub fn b12(&self) -> f64 {
        self.bound(self.s3(), self.nd())
    }
    /// B_2 = c_{nd k_H} s_4 sqrt(nd k_H).
    pub fn b2(&self) -> f64 {
        self.bound(self.s4(), self.nd() * self.k_h)
    }
    /// B_3 = c_n s_4 sqrt(n).
    pub fn b3(&self) -> f64 {
        self.bound(self.s4(), self.n)
    }
    /// The squared verification bounds (B_{1,1}², B_{1,2}², B_2², B_3²), rounded down, as the
    /// verifier compares them with exact squared norms.
    pub fn squared_bounds(&self) -> [u64; 4] {
        [self.b11(), self.b12(), self.b2(), self.b3()].map(|b| (b * b).floor() as u64)
    }
}

/// The integer choices of the blind signature on top of the signature (Algorithm B.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlindParams {
    /// The signature that the signer issues.
    pub sig: SigParams,
    /// Decomposition base b_{1,1} of the entropy recycling, for v_{1,1}.
    pub b11: u64,
    /// Decomposition base b_{1,2}, for v_{1,2}.
    pub b12: u64,
}

/// Table C.4.
pub const TABLE_C4_BLIND: BlindParams = BlindParams {
    sig: TABLE_C4,
    b11: 148,
    b12: 50,
};

impl BlindParams {
    /// sqrt(n d), the norm of a vector of R^d with coefficients ±1.
    fn sqrt_nd(&self) -> f64 {
        ((self.sig.n * self.sig.d) as f64).sqrt()
    }
    /// α_{1,i} = s / (n sqrt(d/2) + 2 b_{1,i} sqrt(nd)) for s = s_{1,1}, s_3 (step 24).
    pub fn alphas(&self) -> (f64, f64) {
        let base = self.sig.n as f64 * (self.sig.d as f64 / 2.0).sqrt();
        (
            self.sig.s11() / (base + 2.0 * self.b11 as f64 * self.sqrt_nd()),
            self.sig.s3() / (base + 2.0 * self.b12 as f64 * self.sqrt_nd()),
        )
    }
    /// M_{1,i} = exp(π / α_{1,i}²), the repetition rates of the security proof.
    pub fn repetition_rates(&self) -> (f64, f64) {
        let (a, b) = self.alphas();
        let pi = std::f64::consts::PI;
        ((pi / (a * a)).exp(), (pi / (b * b)).exp())
    }
    /// B'_{1,i} = B_{1,i} / b_{1,i} + 3 sqrt(nd), the bounds on w_{1,i,H} in π_2.
    pub fn proof_bounds(&self) -> (f64, f64) {
        (
            self.sig.b11() / self.b11 as f64 + 3.0 * self.sqrt_nd(),
            self.sig.b12() / self.b12 as f64 + 3.0 * self.sqrt_nd(),
        )
    }
}

/// The encryption to the sky of the blind signature (Table C.5): M-LWE encryption modulo p.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PkeParams {
    /// Ring degree n.
    pub n: usize,
    /// Module rank d_e.
    pub d_e: usize,
    /// Modulus p, a prime.
    pub p: u64,
    /// Binomial parameter η_e of r_e.
    pub eta_e: u32,
}

/// Table C.5.
pub const TABLE_C5: PkeParams = PkeParams {
    n: 256,
    d_e: 3,
    p: 4993,
    eta_e: 1,
};

impl PkeParams {
    /// The number m_e = 2 d_e + 1 of entries of the encryption randomness r_e.
    pub fn m_e(&self) -> usize {
        2 * self.d_e + 1
    }
    /// B_{r,e} = 1.15 sqrt(n m_e η_e / 2).
    pub fn b_re(&self) -> f64 {
        1.15 * ((self.n * self.m_e()) as f64 * self.eta_e as f64 / 2.0).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Relative agreement with a value printed in the paper to its last digit.
    fn close(got: f64, printed: f64, decimals: i32) {
        let tol = 0.5 * 10f64.powi(-decimals) + 1e-9 * printed.abs();
        assert!(
            (got - printed).abs() <= tol,
            "got {got}, the paper prints {printed}"
        );
    }

    #[test]
    fn table_c1() {
        let p = TABLE_C1;
        assert_eq!((p.q(), p.q_l(), p.q_h()), (405769, 2401, 169));
        close(p.s_l(), 165.972, 3);
        close(p.s_h(), 44.033, 3);
        close(p.s1(), 4779.581, 3);
        close(p.s2(), 166.008, 3);
        close(p.s3(), 4776.697, 3);
        close(p.s4(), 76.499, 3);
        close(p.s11(), 9434.635, 3);
        close(p.b11(), 134719.51, 2);
        close(p.b12(), 68207.66, 2);
        close(p.b2(), 1496.27, 2);
        close(p.b3(), 606.01, 2);
    }

    /// The authors' C code (`params.h`) derives its constants from Table C.1.
    #[test]
    fn table_c1_matches_reference_constants() {
        let p = TABLE_C1;
        assert_eq!(
            p.squared_bounds(),
            [18149347086, 4652284329, 2238819, 367252]
        );
        assert!((p.b_r() * p.b_r() - 3_898.894_153_326_39).abs() < 1e-6);
        assert!((p.s4() - 76.499_221_425_705_75).abs() < 1e-9);
    }

    #[test]
    fn table_c4() {
        let b = TABLE_C4_BLIND;
        let p = b.sig;
        assert_eq!((p.q(), p.q_l(), p.q_h()), (670761, 3969, 169));
        close(p.s_l(), 213.393, 3);
        close(p.s_h(), 44.033, 3);
        close(p.s1(), 4781.463, 3);
        close(p.s2(), 213.420, 3);
        close(p.s3(), 4776.697, 3);
        close(p.s4(), 76.499, 3);
        close(p.s11(), 14270.366, 3);
        close(p.b11(), 238869.41, 2);
        close(p.b12(), 79956.39, 2);
        close(p.b2(), 1681.46, 2);
        close(p.b3(), 802.98, 2);
        let (a1, a2) = b.alphas();
        close(a1, 1.45, 2);
        close(a2, 1.34, 2);
        let (m1, m2) = b.repetition_rates();
        close(m1, 4.45, 2);
        close(m2, 5.74, 2);
        let (b1, b2) = b.proof_bounds();
        close(b1, 1709.98, 2);
        close(b2, 1695.13, 2);
    }

    #[test]
    fn table_c5() {
        let e = TABLE_C5;
        assert_eq!(e.m_e(), 7);
        close(e.b_re(), 34.42, 2);
        close(e.p as f64 / (e.b_re() * e.b_re()), 4.21, 2);
    }
}

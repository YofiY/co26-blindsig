//! The fields K_m = ℝ[X]/(X^m + 1), m a power of two up to 256, in the Fourier domain.
//!
//! An element is stored as its values at the m complex roots of X^m + 1,
//!
//!   ω_k = exp(iπ(2k + 1)/m),  k = 0, …, m − 1.
//!
//! There, sums, products and inverses are taken value by value, and the adjoint a* = a(X^{-1})
//! is the complex conjugate. The fields form a tower: a(X) = a_0(X²) + X·a_1(X²) with a_0, a_1
//! in K_{m/2}, and since ω_k² is the root k of X^{m/2} + 1 and ω_{k+m/2} = −ω_k,
//!
//!   a(ω_k) = a_0(ω_k²) + ω_k·a_1(ω_k²),   a(ω_{k+m/2}) = a_0(ω_k²) − ω_k·a_1(ω_k²).
//!
//! [`Fft::split`] and [`Fft::merge`] are these two identities, and the transforms between
//! coefficients and values are their recursion down to K_1 = ℝ.

use co26_ring::{N, Poly};
use num_complex::Complex64;
use std::sync::LazyLock;

/// exp(iπ j/256) for j < 512: every root of every X^m + 1 with m ≤ 256.
static ROOTS: LazyLock<Vec<Complex64>> = LazyLock::new(|| {
    (0..2 * N)
        .map(|j| Complex64::from_polar(1.0, std::f64::consts::PI * j as f64 / N as f64))
        .collect()
});

/// The root ω_k = exp(iπ(2k + 1)/m) of X^m + 1.
fn root(k: usize, m: usize) -> Complex64 {
    ROOTS[(2 * k + 1) * (N / m)]
}

/// An element of K_m by its values at the roots ω_0, …, ω_{m−1} of X^m + 1.
#[derive(Clone, Debug, PartialEq)]
pub struct Fft(pub Vec<Complex64>);

impl Fft {
    /// The degree m of the field.
    pub fn degree(&self) -> usize {
        self.0.len()
    }
    /// The element with the real coefficients `coeffs`, whose number is a power of two.
    pub fn from_coeffs(coeffs: &[f64]) -> Self {
        let m = coeffs.len();
        assert!(m.is_power_of_two() && m <= N);
        if m == 1 {
            return Fft(vec![Complex64::new(coeffs[0], 0.0)]);
        }
        let even: Vec<f64> = coeffs.iter().copied().step_by(2).collect();
        let odd: Vec<f64> = coeffs.iter().copied().skip(1).step_by(2).collect();
        Self::merge(&Self::from_coeffs(&even), &Self::from_coeffs(&odd))
    }
    /// The real coefficients of the element. (The imaginary parts, which are rounding errors
    /// for an element that came from real coefficients, are dropped.)
    pub fn to_coeffs(&self) -> Vec<f64> {
        if self.degree() == 1 {
            return vec![self.0[0].re];
        }
        let (even, odd) = self.split();
        let (even, odd) = (even.to_coeffs(), odd.to_coeffs());
        even.into_iter()
            .zip(odd)
            .flat_map(|(e, o)| [e, o])
            .collect()
    }
    /// The element of K_256 with the coefficients of `p`.
    pub fn from_poly(p: &Poly) -> Self {
        Self::from_coeffs(&p.0.map(|c| c as f64))
    }
    /// The polynomial with the coefficients of the element, rounded to the nearest integers.
    pub fn to_poly(&self) -> Poly {
        let coeffs = self.to_coeffs();
        assert_eq!(coeffs.len(), N);
        Poly::from_fn(|i| coeffs[i].round() as i64)
    }
    /// The real constant c of K_m.
    pub fn constant(c: f64, m: usize) -> Self {
        Fft(vec![Complex64::new(c, 0.0); m])
    }
    /// (a_0, a_1) in K_{m/2} with a(X) = a_0(X²) + X·a_1(X²).
    pub fn split(&self) -> (Self, Self) {
        let m = self.degree();
        let half = m / 2;
        let even = (0..half).map(|k| (self.0[k] + self.0[k + half]) / 2.0);
        let odd = (0..half).map(|k| (self.0[k] - self.0[k + half]) / (2.0 * root(k, m)));
        (Fft(even.collect()), Fft(odd.collect()))
    }
    /// a_0(X²) + X·a_1(X²) in K_m for a_0, a_1 in K_{m/2}: the inverse of [`Fft::split`].
    pub fn merge(even: &Self, odd: &Self) -> Self {
        let half = even.degree();
        let m = 2 * half;
        let twisted: Vec<Complex64> = (0..half).map(|k| root(k, m) * odd.0[k]).collect();
        let low = (0..half).map(|k| even.0[k] + twisted[k]);
        let high = (0..half).map(|k| even.0[k] - twisted[k]);
        Fft(low.chain(high).collect())
    }
    fn zip_with(&self, rhs: &Self, f: impl Fn(Complex64, Complex64) -> Complex64) -> Self {
        assert_eq!(self.degree(), rhs.degree());
        Fft(self.0.iter().zip(&rhs.0).map(|(&a, &b)| f(a, b)).collect())
    }
    pub fn add(&self, rhs: &Self) -> Self {
        self.zip_with(rhs, |a, b| a + b)
    }
    pub fn sub(&self, rhs: &Self) -> Self {
        self.zip_with(rhs, |a, b| a - b)
    }
    pub fn mul(&self, rhs: &Self) -> Self {
        self.zip_with(rhs, |a, b| a * b)
    }
    /// The product by the real number c.
    pub fn scale(&self, c: f64) -> Self {
        Fft(self.0.iter().map(|a| a * c).collect())
    }
    /// The adjoint a* = a(X^{-1}).
    pub fn adjoint(&self) -> Self {
        Fft(self.0.iter().map(|a| a.conj()).collect())
    }
    /// The inverse of an element that vanishes at no root.
    pub fn inverse(&self) -> Self {
        Fft(self.0.iter().map(|a| a.inv()).collect())
    }
    /// Whether a = a* and a is positive at every root: a positive definite "variance" of K_m.
    pub fn is_positive_definite(&self) -> bool {
        self.0
            .iter()
            .all(|a| a.re > 0.0 && a.im.abs() <= 1e-9 * a.re)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Rng, Xof};

    fn random_poly(rng: &mut Xof, bound: i64) -> Poly {
        Poly::from_fn(|_| rng.below(2 * bound as u64 + 1) as i64 - bound)
    }

    fn assert_close(a: &Fft, b: &Fft, tolerance: f64) {
        assert_eq!(a.degree(), b.degree());
        for (x, y) in a.0.iter().zip(&b.0) {
            assert!((x - y).norm() <= tolerance, "{x} and {y}");
        }
    }

    #[test]
    fn values_are_evaluations_at_the_roots() {
        for m in [1, 2, 8, 256] {
            let coeffs: Vec<f64> = (0..m)
                .map(|i| (i * i) as f64 - 3.0 * i as f64 + 1.0)
                .collect();
            let values = Fft::from_coeffs(&coeffs);
            for (k, value) in values.0.iter().enumerate() {
                let w = root(k, m);
                assert!((w.powu(m as u32) + 1.0).norm() < 1e-12);
                let horner = coeffs
                    .iter()
                    .rev()
                    .fold(Complex64::ZERO, |acc, &c| acc * w + c);
                assert!((value - horner).norm() < 1e-6 * (1.0 + horner.norm()));
            }
        }
    }

    #[test]
    fn transforms_are_inverse() {
        let mut rng = Xof::new(b"fft", b"roundtrip");
        for _ in 0..10 {
            let p = random_poly(&mut rng, 1 << 20);
            assert_eq!(Fft::from_poly(&p).to_poly(), p);
        }
        let a = Fft::from_poly(&random_poly(&mut rng, 100));
        let (even, odd) = a.split();
        assert_close(&Fft::merge(&even, &odd), &a, 1e-9);
    }

    #[test]
    fn split_separates_even_and_odd_coefficients() {
        let coeffs: Vec<f64> = (0..16).map(|i| i as f64).collect();
        let (even, odd) = Fft::from_coeffs(&coeffs).split();
        let rounded = |a: &Fft| a.to_coeffs().iter().map(|c| c.round()).collect::<Vec<_>>();
        assert_eq!(rounded(&even), [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]);
        assert_eq!(rounded(&odd), [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0]);
    }

    #[test]
    fn arithmetic_is_that_of_the_ring() {
        let mut rng = Xof::new(b"fft", b"arithmetic");
        for _ in 0..10 {
            let (p, q) = (random_poly(&mut rng, 1000), random_poly(&mut rng, 1000));
            let (a, b) = (Fft::from_poly(&p), Fft::from_poly(&q));
            assert_eq!(a.mul(&b).to_poly(), p.mul(&q));
            assert_eq!(a.add(&b).to_poly(), p.add(&q));
            assert_eq!(a.sub(&b).to_poly(), p.sub(&q));
            assert_eq!(a.adjoint().to_poly(), p.conjugate());
            assert_eq!(a.scale(3.0).to_poly(), p.scale(3));
            assert_close(&a.mul(&a.inverse()), &Fft::constant(1.0, N), 1e-9);
        }
    }

    #[test]
    fn positive_definite_elements() {
        let mut rng = Xof::new(b"fft", b"positive");
        let r = Fft::from_poly(&random_poly(&mut rng, 1));
        // r·r* is positive semi-definite, of largest value at most ‖r‖_1² ≤ 256².
        let gram = r.mul(&r.adjoint());
        assert!(gram.add(&Fft::constant(1.0, N)).is_positive_definite());
        assert!(!gram.sub(&Fft::constant(1e6, N)).is_positive_definite());
        assert!(!r.is_positive_definite());
    }
}

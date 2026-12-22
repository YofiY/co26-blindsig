//! Gaussians over the ring with a covariance in the field: SampleFz of Genise and Micciancio
//! ("Faster Gaussian Sampling for Trapdoor Lattices with Arbitrary Modulus", Eurocrypt 2018,
//! Algorithm 4), which the perturbation sampler of TSampler calls (Algorithm 3.3, step 6).

use crate::{Fft, Rng, sample_z};
use num_complex::Complex64;

/// A sample q of D_{R_m, sqrt(f), c}, in the Fourier domain: an integer polynomial of degree
/// below m whose coefficient vector has centre c and covariance the multiplication matrix of
/// f, in the convention of the paper (density proportional to exp(−π (q − c)ᵀ M_f^{-1} (q − c))).
///
/// `f` must be positive definite ([`Fft::is_positive_definite`]) and `c` any element of K_m.
///
/// The recursion follows the tower of fields. Write q = q_0(X²) + X·q_1(X²), and f and c
/// likewise. As f = f*, its odd part satisfies X²·f_1(X²) = f_1*(X²), so the pair (q_0, q_1)
/// has the covariance and centre
///
///   [ f_0   f_1* ]        ( c_0 )
///   [ f_1   f_0  ]  and   ( c_1 )   over K_{m/2}.
///
/// q_1 is sampled first, with covariance f_0 and centre c_1. Given q_1, q_0 has the centre
/// c_0 + f_1* f_0^{-1} (q_1 − c_1) and the covariance f_0 − f_1* f_0^{-1} f_1, the Schur
/// complement. In K_1 = ℝ the sample is an integer from [`sample_z`].
pub fn sample_fz(rng: &mut impl Rng, f: &Fft, c: &Fft) -> Fft {
    assert_eq!(f.degree(), c.degree());
    if f.degree() == 1 {
        let (variance, centre) = (f.0[0].re, c.0[0].re);
        let q = sample_z(rng, centre, variance.sqrt());
        return Fft(vec![Complex64::new(q as f64, 0.0)]);
    }
    let (f0, f1) = f.split();
    let (c0, c1) = c.split();
    let q1 = sample_fz(rng, &f0, &c1);
    let ratio = f1.adjoint().mul(&f0.inverse());
    let centre = c0.add(&ratio.mul(&q1.sub(&c1)));
    let variance = f0.sub(&ratio.mul(&f1));
    let q0 = sample_fz(rng, &variance, &centre);
    Fft::merge(&q0, &q1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Xof;

    /// Entry (i, j) of the multiplication matrix of f in K_m: the coefficient i of f·X^j.
    fn multiplication_matrix_entry(f: &[f64], i: usize, j: usize) -> f64 {
        let m = f.len();
        if i >= j { f[i - j] } else { -f[m + i - j] }
    }

    /// The variance s²·1 − a·r·r* for a ternary r, the shape of the variances of TSampler.
    fn variance(rng: &mut Xof, m: usize, s: f64, a: f64) -> Fft {
        let r: Vec<f64> = (0..m).map(|_| rng.below(3) as f64 - 1.0).collect();
        let r = Fft::from_coeffs(&r);
        Fft::constant(s * s, m).sub(&r.mul(&r.adjoint()).scale(a))
    }

    #[test]
    fn samples_are_integer_polynomials() {
        let mut rng = Xof::new(b"sample_fz", b"integers");
        let f = variance(&mut rng, 256, 4000.0, 2900.0);
        assert!(f.is_positive_definite());
        let c = Fft::from_coeffs(&(0..256).map(|i| i as f64 / 7.0).collect::<Vec<_>>());
        let q = sample_fz(&mut rng, &f, &c).to_coeffs();
        assert!(q.iter().all(|x| (x - x.round()).abs() < 1e-6));
    }

    /// The empirical mean and covariance of the coefficient vector against c and M_f/(2π).
    #[test]
    fn samples_have_the_centre_and_the_covariance() {
        let mut rng = Xof::new(b"sample_fz", b"covariance");
        for (m, s, a) in [
            (1, 9.0, 0.0),
            (2, 12.0, 20.0),
            (8, 20.0, 8.0),
            (16, 30.0, 6.0),
        ] {
            let f = variance(&mut rng, m, s, a);
            assert!(f.is_positive_definite());
            let f_coeffs = f.to_coeffs();
            let centre: Vec<f64> = (0..m).map(|i| 0.37 * i as f64 - 1.2).collect();
            let c = Fft::from_coeffs(&centre);

            let count = 60_000;
            let mut mean = vec![0.0; m];
            let mut second = vec![vec![0.0; m]; m];
            for _ in 0..count {
                let q = sample_fz(&mut rng, &f, &c).to_coeffs();
                for i in 0..m {
                    mean[i] += q[i] / count as f64;
                    for j in 0..m {
                        second[i][j] += (q[i] - centre[i]) * (q[j] - centre[j]) / count as f64;
                    }
                }
            }
            // A coefficient has standard deviation about s/sqrt(2π); means of `count` samples
            // deviate by that over sqrt(count), and covariance entries by about its square
            // times sqrt(2/count). Five such deviations are allowed.
            let two_pi = 2.0 * std::f64::consts::PI;
            let sd = s / two_pi.sqrt();
            let mean_tolerance = 5.0 * sd / (count as f64).sqrt();
            let covariance_tolerance = 5.0 * sd * sd * (2.0 / count as f64).sqrt();
            for i in 0..m {
                assert!(
                    (mean[i] - centre[i]).abs() < mean_tolerance,
                    "mean {i} at m = {m}"
                );
            }
            for (i, j) in (0..m).flat_map(|i| (0..m).map(move |j| (i, j))) {
                let expected = multiplication_matrix_entry(&f_coeffs, i, j) / two_pi;
                let measured = second[i][j];
                assert!(
                    (measured - expected).abs() < covariance_tolerance,
                    "covariance ({i}, {j}) at m = {m}: {measured} for {expected}"
                );
            }
        }
    }
}

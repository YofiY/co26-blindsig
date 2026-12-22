//! The simple distributions over R: uniform modulo q, centred binomial, spherical Gaussian.

use crate::{Rng, sample_z};
use co26_ring::Poly;

/// A uniform element of R_q, with coefficients in [0, q).
pub fn uniform_poly(rng: &mut impl Rng, q: i64) -> Poly {
    Poly::from_fn(|_| rng.below(q as u64) as i64)
}

/// A sample of the centred binomial distribution B_1 of the paper: each coefficient is −1 or
/// 1 with probability 1/4 each, and 0 with probability 1/2.
pub fn binomial_poly(rng: &mut impl Rng) -> Poly {
    Poly::from_fn(|_| rng.bit() as i64 - rng.bit() as i64)
}

/// A sample of the spherical Gaussian D_{R,s}: each coefficient from D_{Z,s}.
pub fn gaussian_poly(rng: &mut impl Rng, s: f64) -> Poly {
    Poly::from_fn(|_| sample_z(rng, 0.0, s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Xof;
    use co26_ring::N;

    #[test]
    fn uniform_coefficients_are_reduced_and_spread() {
        let mut rng = Xof::new(b"distributions", b"uniform");
        let q = 670_761;
        let p = uniform_poly(&mut rng, q);
        assert!(p.0.iter().all(|c| (0..q).contains(c)));
        let mean = p.0.iter().sum::<i64>() as f64 / N as f64;
        // The mean of 256 uniform values deviates from q/2 by about q/sqrt(12·256).
        assert!((mean - q as f64 / 2.0).abs() < 5.0 * q as f64 / (12.0 * N as f64).sqrt());
    }

    #[test]
    fn binomial_coefficients_have_the_weights_of_psi_1() {
        let mut rng = Xof::new(b"distributions", b"binomial");
        let mut counts = [0usize; 3];
        for _ in 0..40 {
            for c in binomial_poly(&mut rng).0 {
                counts[(c + 1) as usize] += 1;
            }
        }
        // 10240 coefficients: 2560, 5120 and 2560 expected, with deviations 44, 51 and 44.
        assert!(counts[0].abs_diff(2560) < 220 && counts[2].abs_diff(2560) < 220);
        assert!(counts[1].abs_diff(5120) < 255);
    }

    #[test]
    fn gaussian_coefficients_have_the_width() {
        let mut rng = Xof::new(b"distributions", b"gaussian");
        let s = 76.499;
        let total: u128 = (0..40)
            .map(|_| gaussian_poly(&mut rng, s).norm_squared())
            .sum();
        let ratio = total as f64 / (40 * N) as f64 / (s * s / (2.0 * std::f64::consts::PI));
        assert!((0.93..1.07).contains(&ratio), "ratio {ratio}");
    }
}

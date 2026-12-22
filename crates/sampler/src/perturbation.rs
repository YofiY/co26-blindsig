//! The perturbation sampler of TSampler (Algorithm 3.3).
//!
//! TSampler outputs v′ = p + L z, where z is the gadget sample, of widths s_L and s_H, and
//!
//! ```text
//!       [ I_d   0   R_1 ]
//!   L = [  0    I    0  ]    (Equation 3)
//!       [  0    0   R_2 ]
//!       [  0    0    I  ]
//! ```
//!
//! carries the trapdoor. The perturbation p = (p_1, p_2, p_3, p_4) has the covariance that
//! makes v′ spherical by blocks, of widths s_1, s_2, s_3, s_4, and so independent of R:
//!
//! ```text
//!         [ (s_1² − s_L²) I − s_H² R_1R_1*        0          −s_H² R_1R_2*        −s_H² R_1   ]
//!   S_p = [            0                  (s_2² − s_L²) I          0                  0       ]
//!         [      −s_H² R_2R_1*                    0        s_3² I − s_H² R_2R_2*  −s_H² R_2   ]
//!         [       −s_H² R_1*                      0           −s_H² R_2*       (s_4² − s_H²) I ]
//! ```
//!
//! p_2 and p_4 are spherical. Given p_4, the pair (p_1, p_3) has the centre and covariance
//!
//! ```text
//!   c  = −s_H²/(s_4² − s_H²) · R p_4,
//!   S″ = diag((s_1² − s_L²) I_d, s_3² I_d) − s_4² s_H²/(s_4² − s_H²) · R R*,    R = [R_1; R_2],
//! ```
//!
//! and its 2d coordinates are sampled one at a time, from the last to the first, each with
//! [`sample_fz`]: coordinate i has the covariance f_i left on the diagonal by the Schur
//! complements of the coordinates after it, and once it is drawn, the centres of the
//! coordinates before it move. The Schur complements do not depend on the sample, so
//! [`PerturbationSampler::new`] computes them once per key.

use crate::distributions::gaussian_poly;
use crate::{Fft, Rng, TSamplerParams, sample_fz};
use co26_ring::{Matrix, N, Poly};

/// A perturbation p = (p_1, p_2, p_3, p_4).
#[derive(Clone, Debug)]
pub struct Perturbation {
    /// p_1 in R^d.
    pub p1: Vec<Poly>,
    /// p_2 in R^{d(k_L − 1)}.
    pub p2: Vec<Poly>,
    /// p_3 in R^d.
    pub p3: Vec<Poly>,
    /// p_4 in R^{d k_H}.
    pub p4: Vec<Poly>,
}

/// The perturbation sampler of one trapdoor.
pub struct PerturbationSampler {
    /// The module rank d.
    d: usize,
    /// The number d(k_L − 1) of entries of p_2.
    len_p2: usize,
    /// The widths sqrt(s_2² − s_L²) of p_2 and sqrt(s_4² − s_H²) of p_4.
    width_p2: f64,
    width_p4: f64,
    /// −s_H²/(s_4² − s_H²), the factor of R p_4 in the centre of (p_1, p_3).
    centre_factor: f64,
    /// R = [R_1; R_2] in the Fourier domain: 2d rows of d·k_H entries.
    r: Vec<Vec<Fft>>,
    /// f_i: the covariance of coordinate i of (p_1, p_3) given the coordinates after it.
    variances: Vec<Fft>,
    /// `shifts[i][j]`, for j < i: the centre of coordinate j moves by this times
    /// (p_i − c_i) once coordinate i is drawn.
    shifts: Vec<Vec<Fft>>,
}

impl PerturbationSampler {
    /// Precompute the sampler of the trapdoor (R_1, R_2), two d × d·k_H matrices.
    ///
    /// Returns `None` if the covariance S″ is not positive definite, which happens when the
    /// spectral norm of R exceeds what the widths were chosen for (B_R in the paper).
    pub fn new(params: &TSamplerParams, r1: &Matrix, r2: &Matrix) -> Option<Self> {
        let d = r1.rows();
        assert_eq!(
            (r2.rows(), r1.cols(), r2.cols()),
            (d, d * params.gadget.k_h, r1.cols())
        );
        let (s_l2, s_h2) = (params.gadget.s_l.powi(2), params.gadget.s_h.powi(2));
        let (s_1, s_3, s_42) = (params.s1.powi(2), params.s3.powi(2), params.s4.powi(2));

        let rows = (0..d).map(|i| r1.row(i)).chain((0..d).map(|i| r2.row(i)));
        let r: Vec<Vec<Fft>> = rows
            .map(|row| row.iter().map(Fft::from_poly).collect())
            .collect();

        // S″ = diag((s_1² − s_L²) I_d, s_3² I_d) − s_4² s_H²/(s_4² − s_H²) · R R*.
        let gram_factor = s_42 * s_h2 / (s_42 - s_h2);
        let mut cov: Vec<Vec<Fft>> = (0..2 * d)
            .map(|i| {
                (0..2 * d)
                    .map(|j| {
                        let gram = inner_product(&r[i], &r[j]).scale(-gram_factor);
                        match (i == j, i < d) {
                            (false, _) => gram,
                            (true, true) => gram.add(&Fft::constant(s_1 - s_l2, N)),
                            (true, false) => gram.add(&Fft::constant(s_3, N)),
                        }
                    })
                    .collect()
            })
            .collect();

        // Schur complements, from the last coordinate to the first. With the covariance of the
        // coordinates 0..=i written [[S′, s], [s*, f]], coordinate i has the variance f, the
        // centres before it move by s f^{-1} (p_i − c_i), and S′ − s f^{-1} s* remains.
        let mut variances = vec![Fft::constant(0.0, N); 2 * d];
        let mut shifts = vec![Vec::new(); 2 * d];
        for i in (0..2 * d).rev() {
            let f = cov[i][i].clone();
            if !f.is_positive_definite() {
                return None;
            }
            let f_inverse = f.inverse();
            let shift: Vec<Fft> = (0..i).map(|j| cov[j][i].mul(&f_inverse)).collect();
            for j in 0..i {
                for k in 0..i {
                    cov[j][k] = cov[j][k].sub(&shift[j].mul(&cov[i][k]));
                }
            }
            variances[i] = f;
            shifts[i] = shift;
        }

        Some(PerturbationSampler {
            d,
            len_p2: d * (params.gadget.k_l - 1),
            width_p2: (params.s2.powi(2) - s_l2).sqrt(),
            width_p4: (s_42 - s_h2).sqrt(),
            centre_factor: -s_h2 / (s_42 - s_h2),
            r,
            variances,
            shifts,
        })
    }

    /// Sample a perturbation.
    pub fn sample(&self, rng: &mut impl Rng) -> Perturbation {
        let d = self.d;
        let p2 = (0..self.len_p2)
            .map(|_| gaussian_poly(rng, self.width_p2))
            .collect();
        let p4: Vec<Poly> = (0..self.r[0].len())
            .map(|_| gaussian_poly(rng, self.width_p4))
            .collect();

        // The centres c = −s_H²/(s_4² − s_H²) · R p_4 of (p_1, p_3).
        let p4_fft: Vec<Fft> = p4.iter().map(Fft::from_poly).collect();
        let mut centres: Vec<Fft> = self
            .r
            .iter()
            .map(|row| product(row, &p4_fft).scale(self.centre_factor))
            .collect();

        let mut p13 = vec![Poly::zero(); 2 * d];
        for i in (0..2 * d).rev() {
            let sample = sample_fz(rng, &self.variances[i], &centres[i]);
            let deviation = sample.sub(&centres[i]);
            for j in 0..i {
                centres[j] = centres[j].add(&self.shifts[i][j].mul(&deviation));
            }
            p13[i] = sample.to_poly();
        }
        let p3 = p13.split_off(d);
        Perturbation {
            p1: p13,
            p2,
            p3,
            p4,
        }
    }
}

/// Σ_k a_k·b_k, the product of a row and a column vector.
fn product(a: &[Fft], b: &[Fft]) -> Fft {
    assert_eq!(a.len(), b.len());
    let terms = a.iter().zip(b).map(|(x, y)| x.mul(y));
    terms.fold(Fft::constant(0.0, N), |sum, term| sum.add(&term))
}

/// Σ_k a_k·b_k*, the entry of R R* for two rows a and b of R.
fn inner_product(a: &[Fft], b: &[Fft]) -> Fft {
    let adjoints: Vec<Fft> = b.iter().map(Fft::adjoint).collect();
    product(a, &adjoints)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Xof;
    use crate::test_utils::{random_trapdoor, tsampler_params};
    use co26_params::TABLE_C4;
    use co26_ring::vector;

    /// The mean of the squared coefficients of `v` over the variance s²/(2π) of D_s.
    fn width_ratio(sum_of_squares: f64, coefficients: usize, s: f64) -> f64 {
        sum_of_squares / coefficients as f64 / (s * s / (2.0 * std::f64::consts::PI))
    }

    /// p + L z is spherical by blocks, of widths s_1, s_2, s_3, s_4, for independent Gaussian
    /// z of widths s_L and s_H: the property that defines the covariance of p.
    #[test]
    fn perturbation_makes_the_output_spherical() {
        let sig = TABLE_C4;
        let p = tsampler_params(&sig);
        let mut rng = Xof::new(b"perturbation", b"spherical");
        let (r1, r2) = random_trapdoor(&mut rng, &sig);
        let sampler = PerturbationSampler::new(&p, &r1, &r2).expect("a typical trapdoor");

        let (d, k_l, k_h) = (sig.d, sig.k_l, sig.k_h);
        let count = 12;
        let mut squares = [0.0; 4];
        // ⟨v′_1, R_1 v′_4⟩ and ⟨v′_3, R_2 v′_4⟩ with the norms of their sides, and ‖R_1* v′_1‖².
        let (mut cross_1, mut cross_3) = ([0.0; 3], [0.0; 3]);
        let mut projected = 0.0;
        for _ in 0..count {
            let pert = sampler.sample(&mut rng);
            let z_l: Vec<Poly> = (0..d * k_l)
                .map(|_| gaussian_poly(&mut rng, p.gadget.s_l))
                .collect();
            let z_h: Vec<Poly> = (0..d * k_h)
                .map(|_| gaussian_poly(&mut rng, p.gadget.s_h))
                .collect();
            let v1 = vector::add(&vector::add(&pert.p1, &z_l[..d]), &r1.mul_vec(&z_h));
            let v2 = vector::add(&pert.p2, &z_l[d..]);
            let v3 = vector::add(&pert.p3, &r2.mul_vec(&z_h));
            let v4 = vector::add(&pert.p4, &z_h);

            for (total, block) in squares.iter_mut().zip([&v1, &v2, &v3, &v4]) {
                *total += vector::norm_squared(block) as f64;
            }
            for (cross, block, r) in [(&mut cross_1, &v1, &r1), (&mut cross_3, &v3, &r2)] {
                let image = r.mul_vec(&v4);
                cross[0] += vector::inner_product(block, &image).0[0] as f64;
                cross[1] += vector::norm_squared(block) as f64;
                cross[2] += vector::norm_squared(&image) as f64;
            }
            projected += vector::norm_squared(&r1.adjoint().mul_vec(&v1)) as f64;
        }

        let widths = [p.s1, p.s2, p.s3, p.s4];
        let lengths = [d, d * (k_l - 1), d, d * k_h];
        for block in 0..4 {
            let ratio = width_ratio(squares[block], count * lengths[block] * N, widths[block]);
            assert!(
                (0.96..1.04).contains(&ratio),
                "block {block}: ratio {ratio}"
            );
        }
        // The blocks are uncorrelated: a wrong sign of the centre c gives about 0.3 here.
        for cross in [cross_1, cross_3] {
            let correlation = cross[0] / (cross[1] * cross[2]).sqrt();
            assert!(correlation.abs() < 0.05, "correlation {correlation}");
        }
        // v′_1 is spherical, not only of the right total norm: E‖R_1* v‖² = σ² n ‖R_1‖_F².
        // Without the term in R_1R_1* of the covariance, the ratio is about 1.2.
        let frobenius: u128 = (0..d).map(|i| vector::norm_squared(r1.row(i))).sum();
        let ratio = width_ratio(projected, count * N * frobenius as usize, p.s1);
        assert!((0.92..1.08).contains(&ratio), "projected ratio {ratio}");
    }

    #[test]
    fn a_trapdoor_that_is_too_large_is_refused() {
        let sig = TABLE_C4;
        let mut rng = Xof::new(b"perturbation", b"large");
        let (r1, r2) = random_trapdoor(&mut rng, &sig);
        let large = Matrix::from_fn(r1.rows(), r1.cols(), |i, j| r1.entry(i, j).scale(4));
        assert!(PerturbationSampler::new(&tsampler_params(&sig), &large, &r2).is_none());
    }
}

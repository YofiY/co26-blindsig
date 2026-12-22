//! TSampler (Algorithm 3.2): Gaussian preimages for the tagged matrix
//!
//!   A_t = [ I_d | A | q_L·t·G_H − B ],   B = R_1 + A R_2 mod q,
//!
//! with the trapdoor (R_1, R_2). A preimage of u is v = (v_{1,1}, v_{1,2}, v_2) with
//! A_t v = u mod q, of widths s_{1,1}, s_3 and s_4 that do not depend on the tag t.

use crate::gadget::gadget_product;
use crate::perturbation::PerturbationSampler;
use crate::{GadgetParams, Rng, gadget_sample};
use co26_ring::{Matrix, Poly, vector};

/// The modulus and the widths of TSampler.
#[derive(Clone, Copy, Debug)]
pub struct TSamplerParams {
    /// The modulus q = b_L^{k_L} b_H^{k_H}.
    pub q: i64,
    /// The gadget bases, lengths and widths.
    pub gadget: GadgetParams,
    /// The widths s_1, s_2, s_3, s_4 of the four blocks of v′ (Algorithm 4.1, steps 16 to 20).
    pub s1: f64,
    pub s2: f64,
    pub s3: f64,
    pub s4: f64,
}

/// A preimage v = (v_{1,1}, v_{1,2}, v_2).
#[derive(Clone, Debug)]
pub struct Preimage {
    /// v_{1,1} in R^d, of width s_{1,1}.
    pub v11: Vec<Poly>,
    /// v_{1,2} in R^d, of width s_3.
    pub v12: Vec<Poly>,
    /// v_2 in R^{d k_H}, of width s_4.
    pub v2: Vec<Poly>,
}

/// A_t v mod q, centred, for v = (v_{1,1}, v_{1,2}, v_2):
/// v_{1,1} + A v_{1,2} + q_L·t·G_H v_2 − B v_2.
pub fn image(
    params: &TSamplerParams,
    a: &Matrix,
    b: &Matrix,
    tag: &Poly,
    v: &Preimage,
) -> Vec<Poly> {
    let d = a.rows();
    let q_l = params.gadget.b_l.pow(params.gadget.k_l as u32);
    let tagged = vector::mul(&gadget_product(params.gadget.b_h, &v.v2, d), tag);
    let sum = vector::add(&v.v11, &a.mul_vec(&v.v12));
    let sum = vector::add(&sum, &vector::scale(&tagged, q_l));
    vector::centred(&vector::sub(&sum, &b.mul_vec(&v.v2)), params.q)
}

/// TSampler for one key: the public A and B, the trapdoor, and its perturbation sampler.
pub struct TSampler {
    params: TSamplerParams,
    a: Matrix,
    b: Matrix,
    r1: Matrix,
    r2: Matrix,
    perturbation: PerturbationSampler,
}

impl TSampler {
    /// The sampler of the trapdoor (R_1, R_2), two d × d·k_H matrices, for the d × d matrix A.
    ///
    /// Returns `None` if the trapdoor is too large for the widths
    /// ([`PerturbationSampler::new`]).
    pub fn new(params: TSamplerParams, a: Matrix, r1: Matrix, r2: Matrix) -> Option<Self> {
        let perturbation = PerturbationSampler::new(&params, &r1, &r2)?;
        let b = r1.add(&a.mul(&r2)).centred(params.q);
        Some(TSampler {
            params,
            a,
            b,
            r1,
            r2,
            perturbation,
        })
    }

    /// The public matrix B = R_1 + A R_2 mod q.
    pub fn b(&self) -> &Matrix {
        &self.b
    }

    /// Sample a preimage of `u` for the tag `tag`.
    ///
    /// # Panics
    /// If the tag is not a unit modulo b_H.
    pub fn sample(&self, rng: &mut impl Rng, u: &[Poly], tag: &Poly) -> Preimage {
        let gadget = &self.params.gadget;
        let d = self.a.rows();
        let tag_inverse = tag
            .inverse_mod_prime(gadget.b_h)
            .expect("a tag is a unit modulo b_H");

        // Step 1: the perturbation p, and its part K p = (G_L (p_1, p_2), p_3, p_4).
        let p = self.perturbation.sample(rng);
        let p12 = [p.p1, p.p2].concat();
        let perturbation = Preimage {
            v11: gadget_product(gadget.b_l, &p12, d),
            v12: p.p3,
            v2: p.p4,
        };

        // Step 2: the syndrome w = u − A_t K p that the gadget sample must reach.
        let w = vector::sub(
            u,
            &image(&self.params, &self.a, &self.b, tag, &perturbation),
        );
        let w = vector::centred(&w, self.params.q);

        // Steps 3 to 14: z = (z_L, z_H) with G_L z_L + q_L·t·G_H z_H = w.
        let (z_l, z_h) = gadget_sample(rng, gadget, &w, tag, &tag_inverse);

        // Steps 15 and 16: v = K (p + L z).
        let low = vector::add(&perturbation.v11, &gadget_product(gadget.b_l, &z_l, d));
        Preimage {
            v11: vector::add(&low, &self.r1.mul_vec(&z_h)),
            v12: vector::add(&perturbation.v12, &self.r2.mul_vec(&z_h)),
            v2: vector::add(&perturbation.v2, &z_h),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Xof;
    use crate::distributions::uniform_poly;
    use crate::test_utils::{random_tag, random_trapdoor, tsampler_params};
    use co26_params::{SigParams, TABLE_C1, TABLE_C4};
    use co26_ring::N;

    fn sampler(rng: &mut Xof, sig: &SigParams) -> TSampler {
        let q = sig.q() as i64;
        let a = Matrix::from_fn(sig.d, sig.d, |_, _| uniform_poly(rng, q));
        let (r1, r2) = random_trapdoor(rng, sig);
        TSampler::new(tsampler_params(sig), a, r1, r2).expect("a typical trapdoor")
    }

    #[test]
    fn preimages_map_to_the_syndrome_and_pass_the_verification_bounds() {
        for (set, sig) in [TABLE_C4, TABLE_C1].iter().enumerate() {
            let mut rng = Xof::new(b"tsampler/preimage", &[set as u8]);
            let q = sig.q() as i64;
            let sampler = sampler(&mut rng, sig);
            let [b11, b12, b2, _] = sig.squared_bounds();
            for _ in 0..3 {
                let t = random_tag(&mut rng, sig.w);
                let u: Vec<Poly> = (0..sig.d).map(|_| uniform_poly(&mut rng, q)).collect();
                let v = sampler.sample(&mut rng, &u, &t);
                assert_eq!(
                    (v.v11.len(), v.v12.len(), v.v2.len()),
                    (sig.d, sig.d, sig.d * sig.k_h)
                );
                assert_eq!(
                    image(&tsampler_params(sig), &sampler.a, sampler.b(), &t, &v),
                    vector::centred(&u, q)
                );
                assert!(vector::norm_squared(&v.v11) <= b11 as u128);
                assert!(vector::norm_squared(&v.v12) <= b12 as u128);
                assert!(vector::norm_squared(&v.v2) <= b2 as u128);
            }
        }
    }

    /// The blocks of a preimage have the widths s_{1,1}, s_3 and s_4 of the paper, whatever
    /// the tag.
    #[test]
    fn preimages_have_the_widths_of_the_paper() {
        let sig = TABLE_C4;
        let mut rng = Xof::new(b"tsampler/widths", b"");
        let q = sig.q() as i64;
        let sampler = sampler(&mut rng, &sig);
        let count = 12;
        let mut squares = [0.0; 3];
        for _ in 0..count {
            let t = random_tag(&mut rng, sig.w);
            let u: Vec<Poly> = (0..sig.d).map(|_| uniform_poly(&mut rng, q)).collect();
            let v = sampler.sample(&mut rng, &u, &t);
            for (total, block) in squares.iter_mut().zip([&v.v11, &v.v12, &v.v2]) {
                *total += vector::norm_squared(block) as f64;
            }
        }
        let two_pi = 2.0 * std::f64::consts::PI;
        let blocks = [
            (sig.s11(), sig.d),
            (sig.s3(), sig.d),
            (sig.s4(), sig.d * sig.k_h),
        ];
        for (total, (width, length)) in squares.iter().zip(blocks) {
            let ratio = total / (count * length * N) as f64 / (width * width / two_pi);
            assert!(
                (0.96..1.04).contains(&ratio),
                "width {width}: ratio {ratio}"
            );
        }
    }

    #[test]
    fn b_is_the_public_image_of_the_trapdoor() {
        let sig = TABLE_C4;
        let mut rng = Xof::new(b"tsampler/b", b"");
        let s = sampler(&mut rng, &sig);
        let q = sig.q() as i64;
        assert_eq!(s.b(), &s.r1.add(&s.a.mul(&s.r2)).centred(q));
        assert!((0..sig.d).all(|i| {
            s.b()
                .row(i)
                .iter()
                .all(|p| p.norm_infinity() <= q as u64 / 2)
        }));
    }
}

//! The gadget sampler of TSampler (Algorithm 3.2, steps 3 to 13).
//!
//! For a syndrome w in R^d it returns z = (z_L, z_H) with
//!
//!   G_L z_L + q_L · t · G_H z_H = w  (mod q),   q = q_L q_H = b_L^{k_L} b_H^{k_H},
//!
//! where G_x = [1 | b_x | … | b_x^{k_x − 1}] ⊗ I_d and t is the tag, a unit modulo b_H. The
//! entries of z_L follow D_{b_L R + c, s_L} and those of z_H follow D_{b_H R + c, s_H}, each
//! over the coset fixed by the digits found so far: a base-b_L expansion of w with Gaussian
//! digits, carried into a base-b_H expansion in which every digit is divided by the tag.

use crate::{Rng, sample_z};
use co26_ring::Poly;

/// The gadget bases, lengths and widths.
#[derive(Clone, Copy, Debug)]
pub struct GadgetParams {
    pub b_l: i64,
    pub k_l: usize,
    pub s_l: f64,
    pub b_h: i64,
    pub k_h: usize,
    pub s_h: f64,
}

/// A sample of D_{bR + c, s}: each coefficient x ≡ c (mod b) with probability proportional to
/// exp(−π x² / s²).
///
/// With r = c mod b, the coset b·Z + r is b·(Z + r/b), so x = b·y + r for y from
/// D_{Z, s/b, −r/b}.
fn sample_coset(rng: &mut impl Rng, c: &Poly, b: i64, s: f64) -> Poly {
    Poly::from_fn(|i| {
        let r = c.0[i].rem_euclid(b);
        b * sample_z(rng, -(r as f64) / b as f64, s / b as f64) + r
    })
}

/// Sample (z_L, z_H) for the syndrome `w` and the tag `tag`, whose inverse modulo b_H is
/// `tag_inv` ([`Poly::inverse_mod_prime`]).
///
/// `w` may be any representative modulo q. The outputs are indexed as in the paper: entry
/// i + j·d is the digit j of coordinate i.
pub fn gadget_sample(
    rng: &mut impl Rng,
    p: &GadgetParams,
    w: &[Poly],
    tag: &Poly,
    tag_inv: &Poly,
) -> (Vec<Poly>, Vec<Poly>) {
    let d = w.len();
    let mut z_l = vec![Poly::zero(); d * p.k_l];
    let mut z_h = vec![Poly::zero(); d * p.k_h];
    for i in 0..d {
        // ℓ_{i,0} = w_i, then z ← D_{b_L R + ℓ, s_L} and ℓ ← (ℓ − z)/b_L.
        let mut l = w[i].clone();
        for j in 0..p.k_l {
            let z = sample_coset(rng, &l, p.b_l, p.s_l);
            l = l.sub(&z).div_exact(p.b_l);
            z_l[i + j * d] = z;
        }
        // h_{i,0} = ℓ_{i,k_L}, then z ← D_{b_H R + t^{-1} h, s_H} and h ← (h − t z)/b_H.
        let mut h = l;
        for j in 0..p.k_h {
            let c = tag_inv.mul_mod(&h, p.b_h);
            let z = sample_coset(rng, &c, p.b_h, p.s_h);
            h = h.sub(&tag.mul(&z)).div_exact(p.b_h);
            z_h[i + j * d] = z;
        }
    }
    (z_l, z_h)
}

/// G_L z_L + q_L · t · G_H z_H over the integers, the left side of the gadget equation.
pub fn gadget_image(
    p: &GadgetParams,
    z_l: &[Poly],
    z_h: &[Poly],
    tag: &Poly,
    d: usize,
) -> Vec<Poly> {
    let q_l = p.b_l.pow(p.k_l as u32);
    (0..d)
        .map(|i| {
            let mut low = Poly::zero();
            let mut high = Poly::zero();
            for j in (0..p.k_l).rev() {
                low = low.scale(p.b_l).add(&z_l[i + j * d]);
            }
            for j in (0..p.k_h).rev() {
                high = high.scale(p.b_h).add(&z_h[i + j * d]);
            }
            low.add(&tag.mul(&high).scale(q_l))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Xof;
    use co26_params::{SigParams, TABLE_C1, TABLE_C4};
    use co26_ring::N;

    fn params(p: &SigParams) -> GadgetParams {
        GadgetParams {
            b_l: p.b_l as i64,
            k_l: p.k_l,
            s_l: p.s_l(),
            b_h: p.b_h as i64,
            k_h: p.k_h,
            s_h: p.s_h(),
        }
    }

    fn tag(rng: &mut Xof, weight: usize) -> Poly {
        let mut t = Poly::zero();
        while t.binary_weight() != Some(weight) {
            t.0[rng.below(N as u64) as usize] = 1;
        }
        t
    }

    fn uniform(rng: &mut Xof, q: i64) -> Poly {
        Poly::from_fn(|_| rng.below(q as u64) as i64)
    }

    #[test]
    fn coset_samples_lie_in_their_coset() {
        let mut rng = Xof::new(b"coset", b"");
        for (b, s) in [(63i64, 213.393), (13, 44.033), (49, 165.972)] {
            let c = Poly::from_fn(|_| rng.below(1000) as i64 - 500);
            let x = sample_coset(&mut rng, &c, b, s);
            assert!(x.sub(&c).0.iter().all(|v| v % b == 0));
            // ‖x‖² is about n s²/(2π).
            let expected = N as f64 * s * s / (2.0 * std::f64::consts::PI);
            let ratio = x.norm_squared() as f64 / expected;
            assert!((0.7..1.3).contains(&ratio), "ratio {ratio}");
        }
    }

    #[test]
    fn the_gadget_equation_holds() {
        for (set, sig) in [TABLE_C4, TABLE_C1].iter().enumerate() {
            let p = params(sig);
            let q = sig.q() as i64;
            let mut rng = Xof::new(b"gadget", &[set as u8]);
            for _ in 0..4 {
                let t = tag(&mut rng, sig.w);
                let t_inv = t.inverse_mod_prime(p.b_h).unwrap();
                let w: Vec<Poly> = (0..sig.d).map(|_| uniform(&mut rng, q)).collect();
                let (z_l, z_h) = gadget_sample(&mut rng, &p, &w, &t, &t_inv);
                assert_eq!((z_l.len(), z_h.len()), (sig.d * sig.k_l, sig.d * sig.k_h));
                let image = gadget_image(&p, &z_l, &z_h, &t, sig.d);
                for i in 0..sig.d {
                    assert!(image[i].sub(&w[i]).reduced(q).is_zero());
                }
                // The same holds for another representative of w.
                let shifted: Vec<Poly> = w.iter().map(|x| x.centred(q)).collect();
                let (z_l, z_h) = gadget_sample(&mut rng, &p, &shifted, &t, &t_inv);
                let image = gadget_image(&p, &z_l, &z_h, &t, sig.d);
                for i in 0..sig.d {
                    assert!(image[i].sub(&w[i]).reduced(q).is_zero());
                }
            }
        }
    }

    /// The digits have the widths s_L and s_H: their coefficients have second moment
    /// s²/(2π), whatever the syndrome.
    #[test]
    fn the_digits_have_the_gadget_widths() {
        let sig = TABLE_C4;
        let p = params(&sig);
        let q = sig.q() as i64;
        let mut rng = Xof::new(b"gadget-widths", b"");
        let t = tag(&mut rng, sig.w);
        let t_inv = t.inverse_mod_prime(p.b_h).unwrap();
        let (mut low, mut high, mut count) = (0.0, 0.0, 0usize);
        for _ in 0..8 {
            let w: Vec<Poly> = (0..sig.d).map(|_| uniform(&mut rng, q)).collect();
            let (z_l, z_h) = gadget_sample(&mut rng, &p, &w, &t, &t_inv);
            low += z_l.iter().map(|z| z.norm_squared() as f64).sum::<f64>();
            high += z_h.iter().map(|z| z.norm_squared() as f64).sum::<f64>();
            count += sig.d * N;
        }
        let two_pi = 2.0 * std::f64::consts::PI;
        let low = low / (count * sig.k_l) as f64 / (p.s_l * p.s_l / two_pi);
        let high = high / (count * sig.k_h) as f64 / (p.s_h * p.s_h / two_pi);
        // 16384 coefficients per width: the ratio has standard deviation about 0.011.
        assert!((0.95..1.05).contains(&low), "low ratio {low}");
        assert!((0.95..1.05).contains(&high), "high ratio {high}");
    }

    /// A zero syndrome gives a sample of the kernel lattice, which is not zero.
    #[test]
    fn a_zero_syndrome_gives_a_short_kernel_vector() {
        let sig = TABLE_C4;
        let p = params(&sig);
        let mut rng = Xof::new(b"kernel", b"");
        let t = tag(&mut rng, sig.w);
        let t_inv = t.inverse_mod_prime(p.b_h).unwrap();
        let w = vec![Poly::zero(); sig.d];
        let (z_l, z_h) = gadget_sample(&mut rng, &p, &w, &t, &t_inv);
        assert!(z_l.iter().chain(&z_h).any(|z| !z.is_zero()));
        let image = gadget_image(&p, &z_l, &z_h, &t, sig.d);
        assert!(image.iter().all(|x| x.reduced(sig.q() as i64).is_zero()));
    }
}

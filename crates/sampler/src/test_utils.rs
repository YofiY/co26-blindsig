//! Helpers shared by the tests of this crate.

use crate::distributions::binomial_poly;
use crate::{GadgetParams, Rng, TSamplerParams, Xof};
use co26_params::SigParams;
use co26_ring::{Matrix, N, Poly};

/// The sampler parameters of a parameter set of the paper.
pub(crate) fn tsampler_params(sig: &SigParams) -> TSamplerParams {
    TSamplerParams {
        q: sig.q() as i64,
        gadget: GadgetParams {
            b_l: sig.b_l as i64,
            k_l: sig.k_l,
            s_l: sig.s_l(),
            b_h: sig.b_h as i64,
            k_h: sig.k_h,
            s_h: sig.s_h(),
        },
        s1: sig.s1(),
        s2: sig.s2(),
        s3: sig.s3(),
        s4: sig.s4(),
    }
}

/// A uniformly random binary tag of the given Hamming weight.
pub(crate) fn random_tag(rng: &mut Xof, weight: usize) -> Poly {
    let mut tag = Poly::zero();
    while tag.binary_weight() != Some(weight) {
        tag.0[rng.below(N as u64) as usize] = 1;
    }
    tag
}

/// A trapdoor (R_1, R_2) with binomial entries, as KeyGen samples it.
pub(crate) fn random_trapdoor(rng: &mut Xof, sig: &SigParams) -> (Matrix, Matrix) {
    let mut sample = || Matrix::from_fn(sig.d, sig.d * sig.k_h, |_, _| binomial_poly(rng));
    (sample(), sample())
}

//! Gaussian samplers of the CO26 schemes.
//!
//! Widths follow the paper's convention: D_{Z,s,c}(x) is proportional to
//! exp(−π (x − c)² / s²), so the standard deviation is s / sqrt(2π).
//!
//! The samplers compute in `f64`. They are neither exact nor constant time; see the notes of
//! each function for what they approximate.

pub mod distributions;
pub mod fft;
pub mod gadget;
pub mod perturbation;
pub mod rng;
pub mod sample_fz;
pub mod sample_z;
pub mod tsampler;

#[cfg(test)]
mod test_utils;

pub use fft::Fft;
pub use gadget::{GadgetParams, gadget_sample};
pub use rng::{Rng, Xof};
pub use sample_fz::sample_fz;
pub use sample_z::sample_z;
pub use tsampler::{Preimage, TSampler, TSamplerParams};

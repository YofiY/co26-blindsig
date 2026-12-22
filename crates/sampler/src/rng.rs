//! The source of randomness of the samplers: a SHAKE256 output stream.

use sha3::{
    Shake256, Shake256Reader,
    digest::{ExtendableOutput, Update, XofReader},
};

/// A stream of uniformly random bytes.
pub trait Rng {
    fn fill(&mut self, out: &mut [u8]);

    fn next_u64(&mut self) -> u64 {
        let mut b = [0; 8];
        self.fill(&mut b);
        u64::from_le_bytes(b)
    }
    /// Uniform in [0, 1), with 53 random bits.
    fn uniform_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    /// Uniform in [0, m), by rejection, without modulo bias.
    fn below(&mut self, m: u64) -> u64 {
        assert!(m > 0);
        let mask = u64::MAX >> (m - 1).leading_zeros().min(63);
        loop {
            let x = self.next_u64() & mask;
            if x < m {
                return x;
            }
        }
    }
    fn bit(&mut self) -> bool {
        let mut b = [0];
        self.fill(&mut b);
        b[0] & 1 == 1
    }
}

/// SHAKE256 of a seed and a domain separator, read as a stream.
///
/// The same seed and domain give the same stream on every platform, which the expansion of the
/// public matrices relies on.
pub struct Xof(Shake256Reader);

impl Xof {
    pub fn new(seed: &[u8], domain: &[u8]) -> Self {
        let mut h = Shake256::default();
        // The length prefix keeps (seed, domain) pairs apart.
        h.update(&(seed.len() as u64).to_le_bytes());
        h.update(seed);
        h.update(domain);
        Xof(h.finalize_xof())
    }
    /// A stream keyed with 32 bytes from the operating system.
    pub fn from_os() -> Self {
        let mut seed = [0u8; 32];
        getrandom::fill(&mut seed).expect("operating-system randomness");
        Self::new(&seed, b"co26/os")
    }
}

impl Rng for Xof {
    fn fill(&mut self, out: &mut [u8]) {
        self.0.read(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_are_deterministic_and_domain_separated() {
        let mut a = Xof::new(b"seed", b"A");
        let mut b = Xof::new(b"seed", b"A");
        let mut c = Xof::new(b"seed", b"B");
        let mut d = Xof::new(b"see", b"dA");
        let x = a.next_u64();
        assert_eq!(x, b.next_u64());
        assert_ne!(x, c.next_u64());
        assert_ne!(x, d.next_u64());
        assert_ne!(Xof::from_os().next_u64(), Xof::from_os().next_u64());
    }

    #[test]
    fn below_is_in_range_and_roughly_uniform() {
        let mut rng = Xof::new(b"below", b"");
        for m in [1u64, 2, 3, 13, 63, 64, 65, 670_761, u64::MAX] {
            for _ in 0..200 {
                assert!(rng.below(m) < m);
            }
        }
        let mut counts = [0u32; 13];
        for _ in 0..130_000 {
            counts[rng.below(13) as usize] += 1;
        }
        // Each count is binomial with mean 10000 and standard deviation 96.
        assert!(counts.iter().all(|&c| (9_500..10_500).contains(&c)));
        let u: f64 = (0..10_000).map(|_| rng.uniform_f64()).sum::<f64>() / 10_000.0;
        assert!((u - 0.5).abs() < 0.02);
    }
}

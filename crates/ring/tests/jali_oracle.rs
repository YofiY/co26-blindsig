//! The ring arithmetic against Jali's `math::Poly`, an independent implementation (RNS products
//! over 62-bit primes with an exact CRT), over the three moduli of the blind signature.

use co26_ring::{N, Poly};
use jali::math::{Poly as JPoly, Ring};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self, q: i64) -> Poly {
        Poly::from_fn(|_| (self.next() % q as u64) as i64)
    }
}

/// Jali's centred coefficients, in (−q/2, q/2], moved to this crate's interval.
fn from_jali(p: &JPoly, q: i64) -> Poly {
    let c = p.coefficients_i128().unwrap();
    Poly::from_fn(|i| c[i] as i64).centred(q)
}

fn to_jali(ring: &std::sync::Arc<Ring>, p: &Poly) -> JPoly {
    JPoly::new(ring.clone(), p.0.iter().map(|&c| c as i128).collect()).unwrap()
}

#[test]
fn products_conjugates_and_norms_agree_with_jali() {
    // q of Table C.4, q of Table C.1, p of Table C.5, and the gadget base b_H.
    for q in [670_761i64, 405_769, 4993, 13] {
        let ring = Ring::new(q as i128, N).unwrap();
        let mut rng = Rng(q as u64);
        for _ in 0..25 {
            let (a, b) = (rng.uniform(q), rng.uniform(q));
            let (ja, jb) = (to_jali(&ring, &a), to_jali(&ring, &b));
            assert_eq!(a.mul_mod(&b, q), from_jali(&ja.mul(&jb).unwrap(), q));
            assert_eq!(a.add(&b).centred(q), from_jali(&ja.add(&jb).unwrap(), q));
            assert_eq!(a.sub(&b).centred(q), from_jali(&ja.sub(&jb).unwrap(), q));
            assert_eq!(a.conjugate().centred(q), from_jali(&ja.auto(), q));
            // Jali's norm is that of the representative in (−q/2, q/2]; q is odd here, so the
            // two centred intervals coincide.
            let norm = a.centred(q).norm_squared();
            assert_eq!(jali::math::U256::from_u128(norm), ja.norm_squared());
        }
    }
}

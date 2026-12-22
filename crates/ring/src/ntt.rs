//! The negacyclic number-theoretic transform of length 256 modulo one 61-bit prime, used to
//! multiply integer polynomials exactly.
//!
//! P = 2^61 − 13·512 + 1 ≡ 1 (mod 512), so X^256 + 1 splits into linear factors modulo P. A
//! product whose coefficients are below P/2 in absolute value is read back from its residues.
//! Residues are multiplied with Montgomery reduction (R = 2^64).

use crate::N;
use std::sync::LazyLock;

/// The prime, the largest below 2^61 that is 1 modulo 512.
pub(crate) const P: u64 = 2_305_843_009_213_687_297;
/// A primitive 512-th root of unity modulo P (ψ^256 = −1).
const PSI: u64 = 502_364_153_934_162_438;
/// The largest absolute value of a product coefficient that the transform returns exactly.
pub(crate) const MAX_EXACT: u64 = (P - 1) / 2;

/// −P^{-1} mod 2^64, by Newton iteration (each step doubles the number of correct bits).
const P_NEG_INV: u64 = {
    let mut x: u64 = 1;
    let mut i = 0;
    while i < 6 {
        x = x.wrapping_mul(2u64.wrapping_sub(P.wrapping_mul(x)));
        i += 1;
    }
    x.wrapping_neg()
};

/// a·b·2^{-64} mod P for a·b < 2^64·P, in [0, P).
#[inline(always)]
fn mont_mul(a: u64, b: u64) -> u64 {
    let t = a as u128 * b as u128;
    let m = (t as u64).wrapping_mul(P_NEG_INV);
    let r = ((t + m as u128 * P as u128) >> 64) as u64;
    if r >= P { r - P } else { r }
}

fn mul_mod(a: u64, b: u64) -> u64 {
    (a as u128 * b as u128 % P as u128) as u64
}

fn pow_mod(mut b: u64, mut e: u64) -> u64 {
    let mut r = 1;
    while e > 0 {
        if e & 1 == 1 {
            r = mul_mod(r, b);
        }
        b = mul_mod(b, b);
        e >>= 1;
    }
    r
}

struct Tables {
    /// ψ^{brv(k)}·2^64 mod P for k < 256, brv the reversal of 8 bits.
    zetas: [u64; N],
    /// 2^128 / 256 mod P: the Montgomery product with it turns a·b·2^{-64} into a·b/256.
    scale: u64,
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let r = ((1u128 << 64) % P as u128) as u64;
    let zetas = std::array::from_fn(|k| {
        let brv = (k as u8).reverse_bits() as u64;
        mul_mod(pow_mod(PSI, brv), r)
    });
    let n_inv = pow_mod(N as u64, P - 2);
    Tables {
        zetas,
        scale: mul_mod(mul_mod(r, r), n_inv),
    }
});

/// In place, from coefficients to the values at the odd powers of ψ, in bit-reversed order.
fn forward(a: &mut [u64; N], zetas: &[u64; N]) {
    let (mut k, mut len) = (0, N / 2);
    while len >= 1 {
        for start in (0..N).step_by(2 * len) {
            k += 1;
            let z = zetas[k];
            for j in start..start + len {
                let t = mont_mul(z, a[j + len]);
                let u = a[j];
                a[j + len] = if u >= t { u - t } else { u + P - t };
                let s = u + t;
                a[j] = if s >= P { s - P } else { s };
            }
        }
        len /= 2;
    }
}

/// The inverse of [`forward`], up to the factor 256.
fn inverse(a: &mut [u64; N], zetas: &[u64; N]) {
    let (mut k, mut len) = (N, 1);
    while len < N {
        for start in (0..N).step_by(2 * len) {
            k -= 1;
            // −ζ_k is the inverse of the root that `forward` used at this butterfly.
            let z = P - zetas[k];
            for j in start..start + len {
                let (u, v) = (a[j], a[j + len]);
                let s = u + v;
                a[j] = if s >= P { s - P } else { s };
                let d = if u >= v { u - v } else { u + P - v };
                a[j + len] = mont_mul(z, d);
            }
        }
        len *= 2;
    }
}

fn to_residues(a: &[i64; N]) -> [u64; N] {
    std::array::from_fn(|i| a[i].rem_euclid(P as i64) as u64)
}

/// The product of a and b in Z[X]/(X^256 + 1), exact if its coefficients are at most
/// [`MAX_EXACT`] in absolute value, which the caller checks.
pub(crate) fn negacyclic_mul(a: &[i64; N], b: &[i64; N]) -> [i64; N] {
    let t = &*TABLES;
    let (mut x, mut y) = (to_residues(a), to_residues(b));
    forward(&mut x, &t.zetas);
    forward(&mut y, &t.zetas);
    for (x, y) in x.iter_mut().zip(&y) {
        *x = mont_mul(*x, *y);
    }
    inverse(&mut x, &t.zetas);
    std::array::from_fn(|i| {
        let r = mont_mul(x[i], t.scale);
        if r > MAX_EXACT {
            r as i64 - P as i64
        } else {
            r as i64
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants() {
        assert_eq!(P % 512, 1);
        assert_eq!(P, (1 << 61) - 13 * 512 + 1);
        assert_eq!(P.wrapping_mul(P_NEG_INV), u64::MAX);
        assert_eq!(pow_mod(PSI, 256), P - 1);
        // A Fermat test to several bases, which catches a mistyped constant.
        for base in [2, 3, 5, 7, 11] {
            assert_eq!(pow_mod(base, P - 1), 1);
        }
    }

    #[test]
    fn montgomery_product() {
        let r = ((1u128 << 64) % P as u128) as u64;
        for (a, b) in [(0, 5), (1, 1), (P - 1, P - 1), (123_456_789, P - 2)] {
            assert_eq!(mont_mul(mul_mod(a, r), b), mul_mod(a, b));
        }
    }

    #[test]
    fn inverse_undoes_forward() {
        let t = &*TABLES;
        let a: [u64; N] =
            std::array::from_fn(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) % P);
        let mut b = a;
        forward(&mut b, &t.zetas);
        inverse(&mut b, &t.zetas);
        let n_inv = pow_mod(N as u64, P - 2);
        for i in 0..N {
            assert_eq!(mul_mod(b[i], n_inv), a[i]);
        }
    }
}

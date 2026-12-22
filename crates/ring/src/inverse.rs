//! Inversion in R_p = F_p[X]/(X^256 + 1) for a small prime p, by linear algebra over F_p.

use crate::{N, Poly};

/// One row of the augmented system [M | e_0]: 256 coefficients and the right-hand side.
type Row = [i64; N + 1];

/// The inverse of `a` modulo the prime p, with coefficients in [0, p), or `None` if `a` is not
/// a unit of R_p.
///
/// Multiplication by `a` is a linear map of F_p^256 with matrix M, whose column j holds the
/// coefficients of a·X^j. The inverse of `a` is the solution x of M x = 1, found by
/// Gauss–Jordan elimination; `a` is a unit exactly when M is invertible.
pub(crate) fn inverse_mod_prime(a: &Poly, p: i64) -> Option<Poly> {
    assert!((2..1 << 31).contains(&p), "a prime below 2^31");
    let mut rows = multiplication_system(&a.reduced(p), p);
    for col in 0..N {
        let pivot = (col..N).find(|&r| rows[r][col] != 0)?;
        rows.swap(pivot, col);
        let scale = inverse_in_field(rows[col][col], p);
        for x in &mut rows[col][col..] {
            *x = *x * scale % p;
        }
        let pivot_row = rows[col];
        for (r, row) in rows.iter_mut().enumerate() {
            let factor = row[col];
            if r != col && factor != 0 {
                for k in col..=N {
                    row[k] = (row[k] - factor * pivot_row[k]).rem_euclid(p);
                }
            }
        }
    }
    Some(Poly::from_fn(|i| rows[i][N]))
}

/// The system [M | e_0] for a polynomial `a` with coefficients in [0, p).
fn multiplication_system(a: &Poly, p: i64) -> Vec<Row> {
    let mut rows = vec![[0; N + 1]; N];
    for j in 0..N {
        for (k, &c) in a.0.iter().enumerate() {
            // a_k X^k · X^j = a_k X^{j+k}, and X^256 = −1.
            if j + k < N {
                rows[j + k][j] = c;
            } else {
                rows[j + k - N][j] = (p - c) % p;
            }
        }
    }
    rows[0][N] = 1;
    rows
}

/// x^{-1} in F_p for x ≠ 0, as x^{p−2}.
fn inverse_in_field(x: i64, p: i64) -> i64 {
    let (mut base, mut exponent, mut result) = (x, p - 2, 1);
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = result * base % p;
        }
        base = base * base % p;
        exponent >>= 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_inverses() {
        for p in [2, 3, 13, 4993] {
            for x in 1..p {
                assert_eq!(x * inverse_in_field(x, p) % p, 1);
            }
        }
    }
}

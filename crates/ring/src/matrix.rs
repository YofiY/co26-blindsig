//! Vectors and matrices over R = Z[X]/(X^256 + 1).
//!
//! A vector is a slice of [`Poly`]; [`vector`] holds the operations on it. Like [`Poly`], both
//! hold integers, and products are exact: reduce with [`vector::centred`] or
//! [`Matrix::centred`].

use crate::Poly;

/// Operations on vectors of R^k, coordinate by coordinate.
pub mod vector {
    use crate::Poly;

    fn zip_with(a: &[Poly], b: &[Poly], f: impl Fn(&Poly, &Poly) -> Poly) -> Vec<Poly> {
        assert_eq!(a.len(), b.len(), "vectors of the same length");
        a.iter().zip(b).map(|(x, y)| f(x, y)).collect()
    }
    pub fn add(a: &[Poly], b: &[Poly]) -> Vec<Poly> {
        zip_with(a, b, Poly::add)
    }
    pub fn sub(a: &[Poly], b: &[Poly]) -> Vec<Poly> {
        zip_with(a, b, Poly::sub)
    }
    /// The product of every coordinate by the polynomial c.
    pub fn mul(a: &[Poly], c: &Poly) -> Vec<Poly> {
        a.iter().map(|x| x.mul(c)).collect()
    }
    /// The product of every coordinate by the integer c.
    pub fn scale(a: &[Poly], c: i64) -> Vec<Poly> {
        a.iter().map(|x| x.scale(c)).collect()
    }
    /// Every coordinate modulo q, centred ([`crate::centred`]).
    pub fn centred(a: &[Poly], q: i64) -> Vec<Poly> {
        a.iter().map(|x| x.centred(q)).collect()
    }
    /// The squared Euclidean norm of all the coefficients.
    pub fn norm_squared(a: &[Poly]) -> u128 {
        a.iter().map(Poly::norm_squared).sum()
    }
    /// The inner product Σ a_i·b_i* in R. Its constant coefficient is the inner product of the
    /// coefficient vectors.
    pub fn inner_product(a: &[Poly], b: &[Poly]) -> Poly {
        assert_eq!(a.len(), b.len(), "vectors of the same length");
        a.iter()
            .zip(b)
            .fold(Poly::zero(), |sum, (x, y)| sum.add(&x.mul(&y.conjugate())))
    }
}

/// A matrix over R, stored by rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    entries: Vec<Poly>,
}

impl Matrix {
    /// The matrix whose entry (i, j) is f(i, j).
    pub fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> Poly) -> Self {
        let entries = (0..rows * cols).map(|k| f(k / cols, k % cols)).collect();
        Matrix {
            rows,
            cols,
            entries,
        }
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    /// The entry in row i and column j.
    pub fn entry(&self, i: usize, j: usize) -> &Poly {
        assert!(i < self.rows && j < self.cols);
        &self.entries[i * self.cols + j]
    }
    /// The entries of row i.
    pub fn row(&self, i: usize) -> &[Poly] {
        &self.entries[i * self.cols..(i + 1) * self.cols]
    }
    /// The exact product M·v.
    pub fn mul_vec(&self, v: &[Poly]) -> Vec<Poly> {
        assert_eq!(v.len(), self.cols, "a vector with one entry per column");
        (0..self.rows)
            .map(|i| {
                self.row(i)
                    .iter()
                    .zip(v)
                    .fold(Poly::zero(), |sum, (m, x)| sum.add(&m.mul(x)))
            })
            .collect()
    }
    /// The exact product M·N.
    pub fn mul(&self, rhs: &Self) -> Self {
        assert_eq!(self.cols, rhs.rows, "matching inner dimensions");
        Self::from_fn(self.rows, rhs.cols, |i, j| {
            (0..self.cols).fold(Poly::zero(), |sum, k| {
                sum.add(&self.entry(i, k).mul(rhs.entry(k, j)))
            })
        })
    }
    pub fn add(&self, rhs: &Self) -> Self {
        assert_eq!((self.rows, self.cols), (rhs.rows, rhs.cols));
        Self::from_fn(self.rows, self.cols, |i, j| {
            self.entry(i, j).add(rhs.entry(i, j))
        })
    }
    /// Every entry modulo q, centred ([`crate::centred`]).
    pub fn centred(&self, q: i64) -> Self {
        Self::from_fn(self.rows, self.cols, |i, j| self.entry(i, j).centred(q))
    }
    /// The adjoint M*: the transpose of the conjugates, with ⟨M v, w⟩ = ⟨v, M* w⟩.
    pub fn adjoint(&self) -> Self {
        Self::from_fn(self.cols, self.rows, |i, j| self.entry(j, i).conjugate())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic matrix with entries in [-bound, bound].
    fn matrix(rows: usize, cols: usize, bound: i64, seed: i64) -> Matrix {
        let entry = |i: usize, j: usize| {
            let salt = seed + (31 * i + 7 * j) as i64;
            Poly::from_fn(|k| (salt * (k as i64 + 3) * 2_654_435_761) % (2 * bound + 1) - bound)
        };
        Matrix::from_fn(rows, cols, entry)
    }

    fn column(m: &Matrix, j: usize) -> Vec<Poly> {
        (0..m.rows()).map(|i| m.entry(i, j).clone()).collect()
    }

    #[test]
    fn layout() {
        let m = Matrix::from_fn(2, 3, |i, j| Poly::constant((10 * i + j) as i64));
        assert_eq!((m.rows(), m.cols()), (2, 3));
        assert_eq!(m.entry(1, 2), &Poly::constant(12));
        assert_eq!(m.row(1), [10, 11, 12].map(Poly::constant));
    }

    #[test]
    fn matrix_vector_product() {
        let m = matrix(2, 3, 50, 1);
        let v = column(&matrix(3, 1, 50, 2), 0);
        let row_times_v =
            |i: usize| (0..3).fold(Poly::zero(), |sum, j| sum.add(&m.entry(i, j).mul(&v[j])));
        assert_eq!(m.mul_vec(&v), [row_times_v(0), row_times_v(1)]);
    }

    #[test]
    fn matrix_product_is_composition() {
        let (a, b) = (matrix(2, 3, 20, 3), matrix(3, 4, 20, 4));
        let v = column(&matrix(4, 1, 20, 5), 0);
        assert_eq!(a.mul(&b).mul_vec(&v), a.mul_vec(&b.mul_vec(&v)));
        assert_eq!(
            a.add(&a).mul_vec(&b.mul_vec(&v)),
            vector::scale(&a.mul(&b).mul_vec(&v), 2)
        );
    }

    #[test]
    fn adjoint_moves_across_the_inner_product() {
        let m = matrix(2, 3, 20, 6);
        let v = column(&matrix(3, 1, 20, 7), 0);
        let w = column(&matrix(2, 1, 20, 8), 0);
        assert_eq!(m.adjoint().adjoint(), m);
        assert_eq!(
            vector::inner_product(&m.mul_vec(&v), &w),
            vector::inner_product(&v, &m.adjoint().mul_vec(&w))
        );
    }

    #[test]
    fn vector_operations() {
        let a = column(&matrix(3, 1, 1000, 9), 0);
        let b = column(&matrix(3, 1, 1000, 10), 0);
        assert_eq!(vector::sub(&vector::add(&a, &b), &b), a);
        assert_eq!(vector::mul(&a, &Poly::constant(3)), vector::scale(&a, 3));
        assert_eq!(
            vector::inner_product(&a, &a).0[0] as u128,
            vector::norm_squared(&a)
        );
        let q = 13;
        let reduced = vector::centred(&a, q);
        assert!(reduced.iter().all(|p| p.norm_infinity() <= 6));
        assert!(
            vector::sub(&a, &reduced)
                .iter()
                .all(|p| p.reduced(q).is_zero())
        );
        let m = matrix(2, 2, 1000, 11);
        assert_eq!(m.centred(q).row(1), vector::centred(m.row(1), q));
    }
}

//! Dense symmetric positive semi-definite solves for the constraint equations.
//!
//! The matrix `J M⁻¹ Jᵀ` is singular when joints repeat each other's constraints (every
//! revolute of a planar linkage built in 3D also holds the linkage in its plane), but its
//! right-hand side is then consistent. A Cholesky factorisation with diagonal pivoting stops at
//! the numerical rank and sets the multipliers of the dependent rows to zero, which solves such
//! a system exactly.
//!
//! Each row and column is first scaled by one over the square root of its diagonal, so that the
//! rank test measures every equation against its own size. The sizes of the rows differ by the
//! masses and inertias of the bodies they hold: without the scaling, the equations of a heavy
//! body beside a light one fall under the tolerance and are dropped as repeats, and the heavy
//! body leaves its joint.
//!
//! A mechanism that runs live does not form that matrix: its bodies are solved one after the other, as they hang on
//! each other (`system/hung.rs`).

/// A square row-major matrix.
#[derive(Clone, Debug)]
pub(crate) struct Sym {
    n: usize,
    data: Vec<f64>,
}

impl Sym {
    pub(crate) fn zeros(n: usize) -> Sym {
        Sym { n, data: vec![0.0; n.saturating_mul(n)] }
    }
    pub(crate) fn get(&self, r: usize, c: usize) -> f64 {
        self.data.get(r * self.n + c).copied().unwrap_or(0.0)
    }
    pub(crate) fn set(&mut self, r: usize, c: usize, v: f64) {
        if let Some(x) = self.data.get_mut(r * self.n + c) {
            *x = v;
        }
    }
    pub(crate) fn row(&self, r: usize) -> &[f64] {
        self.data.get(r * self.n..(r + 1) * self.n).unwrap_or_default()
    }
    fn swap(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        let n = self.n;
        for c in 0..n {
            self.data.swap(a * n + c, b * n + c);
        }
        for r in 0..n {
            self.data.swap(r * n + a, r * n + b);
        }
    }
}

/// A pivoted Cholesky factorisation of a symmetric positive semi-definite matrix, stopped at its
/// numerical rank: `P A Pᵀ = L Lᵀ` on the first `rank` rows and columns. One factorisation solves
/// any number of right-hand sides ([`PsdFactor::solve`]).
pub(crate) struct PsdFactor {
    /// `L` below the diagonal and on it (both triangles hold it).
    l: Sym,
    /// Row `k` of the factorisation is row `perm[k]` of `A`.
    perm: Vec<usize>,
    rank: usize,
    /// Row `i` of `A` was scaled by `scale[i]` (one over the square root of its diagonal).
    scale: Vec<f64>,
}

impl PsdFactor {
    /// Factorise `a`, dropping the directions whose pivot falls below `rel_tol` times the
    /// diagonal of its own row (see the module's docs). `None` when `a` is not finite or not
    /// square.
    pub(crate) fn new(mut a: Sym, rel_tol: f64) -> Option<PsdFactor> {
        let n = a.n;
        if a.data.len() != n.checked_mul(n)? || !a.data.iter().all(|x| x.is_finite()) {
            return None;
        }
        // A row with no diagonal is all zeros (the matrix is semi-definite): it stays as it is.
        let scale: Vec<f64> = (0..n)
            .map(|i| {
                let d = a.get(i, i);
                let s = 1.0 / d.sqrt();
                if d > 0.0 && s.is_finite() { s } else { 1.0 }
            })
            .collect();
        for (r, sr) in scale.iter().enumerate() {
            for (c, sc) in scale.iter().enumerate() {
                a.set(r, c, a.get(r, c) * sr * sc);
            }
        }
        let mut perm: Vec<usize> = (0..n).collect();
        let max_diag = (0..n).map(|i| a.get(i, i)).fold(0.0_f64, f64::max);
        let tol = (max_diag * rel_tol).max(f64::MIN_POSITIVE);
        let mut rank = 0;
        for k in 0..n {
            // The largest remaining diagonal becomes the pivot.
            let (best, best_val) = (k..n).map(|i| (i, a.get(i, i))).fold((k, f64::NEG_INFINITY), |acc, x| if x.1 > acc.1 { x } else { acc });
            if !(best_val > tol) {
                break;
            }
            a.swap(k, best);
            perm.swap(k, best);
            let l = best_val.sqrt();
            a.set(k, k, l);
            // Both triangles are kept, so a later pivot swap moves whole rows and columns.
            for i in k + 1..n {
                let v = a.get(i, k) / l;
                a.set(i, k, v);
                a.set(k, i, v);
            }
            // Row `k` is that column too. Both triangles go along, whole rows at a time.
            let (above, below) = a.data.split_at_mut((k + 1) * n);
            let column = above.get(k * n + k + 1..).unwrap_or_default();
            for row in below.chunks_exact_mut(n) {
                let (left, right) = row.split_at_mut(k + 1);
                let ljk = left.last().copied().unwrap_or(0.0);
                if ljk != 0.0 {
                    right.iter_mut().zip(column).for_each(|(v, l)| *v -= l * ljk);
                }
            }
            rank = k + 1;
        }
        Some(PsdFactor { l: a, perm, rank, scale })
    }

    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    /// `A x = b`, the dependent unknowns left at 0 (exact when `b` is in the range of `A`).
    /// `None` when `b` is not finite or its size disagrees.
    pub(crate) fn solve(&self, b: &[f64]) -> Option<Vec<f64>> {
        let n = self.l.n;
        if b.len() != n || !b.iter().all(|x| x.is_finite()) {
            return None;
        }
        let (a, rank) = (&self.l, self.rank);
        // The right-hand side, scaled as the rows were, in the pivots' order.
        let scaled = |i: usize| self.scale.get(i).copied().unwrap_or(1.0);
        let rhs: Vec<f64> = self.perm.iter().map(|&p| b.get(p).copied().unwrap_or(0.0) * scaled(p)).collect();
        // L y = rhs (first `rank` rows), then Lᵀ x = y; the dependent unknowns stay 0.
        let mut y = vec![0.0; n];
        for i in 0..rank {
            let s = (0..i).fold(rhs.get(i).copied().unwrap_or(0.0), |s, j| s - a.get(i, j) * y.get(j).copied().unwrap_or(0.0));
            if let Some(v) = y.get_mut(i) {
                *v = s / a.get(i, i);
            }
        }
        let mut x = vec![0.0; n];
        for i in (0..rank).rev() {
            let s = (i + 1..rank).fold(y.get(i).copied().unwrap_or(0.0), |s, j| s - a.get(j, i) * x.get(j).copied().unwrap_or(0.0));
            if let Some(v) = x.get_mut(i) {
                *v = s / a.get(i, i);
            }
        }
        let mut out = vec![0.0; n];
        for (k, p) in self.perm.iter().enumerate() {
            if let (Some(o), Some(v)) = (out.get_mut(*p), x.get(k)) {
                *o = *v * scaled(*p);
            }
        }
        out.iter().all(|v| v.is_finite()).then_some(out)
    }
}

/// The sum of the products of two rows, eight at a time; what the longer one has more is left out.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (a.get(..n).unwrap_or_default(), b.get(..n).unwrap_or_default());
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut sums = [0.0; 8];
    for (a, b) in a.iter().zip(b) {
        sums.iter_mut().zip(a).zip(b).for_each(|((s, a), b)| *s += a * b);
    }
    sums.iter().sum::<f64>() + a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum::<f64>()
}

/// Solve `A x = b` for a symmetric positive semi-definite `A`, dropping the directions whose
/// pivot falls below `rel_tol` times the largest diagonal. Returns the solution and the rank;
/// `None` when the input is not finite or the sizes disagree.
pub(crate) fn solve_psd(a: Sym, b: &[f64], rel_tol: f64) -> Option<(Vec<f64>, usize)> {
    if b.len() != a.n || !b.iter().all(|x| x.is_finite()) {
        return None;
    }
    let factor = PsdFactor::new(a, rel_tol)?;
    let x = factor.solve(b)?;
    Some((x, factor.rank()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Of two rows of any lengths each number is multiplied with the one at its own place in the other.
    #[test]
    fn a_longer_row_has_its_numbers_at_the_same_places() {
        let row = |n: usize| (1..=n).map(|i| i as f64).collect::<Vec<_>>();
        for (a, b) in (0..30).flat_map(|a| (0..30).map(move |b| (a, b))) {
            let squares: usize = (1..=a.min(b)).map(|i| i * i).sum();
            assert_eq!(dot(&row(a), &row(b)), squares as f64, "{a} and {b} long");
        }
    }
}

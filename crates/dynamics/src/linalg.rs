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
    fn row(&self, r: usize) -> &[f64] {
        self.data.get(r * self.n..(r + 1) * self.n).unwrap_or_default()
    }
    pub(crate) fn set(&mut self, r: usize, c: usize, v: f64) {
        if let Some(x) = self.data.get_mut(r * self.n + c) {
            *x = v;
        }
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
        self.solve_all(b, 1)
    }

    /// [`PsdFactor::solve`] for `columns` right-hand sides at once: `b` has a row of them for each
    /// unknown, and so has what comes back. Each comes out as it does alone, to the last bit.
    pub(crate) fn solve_all(&self, b: &[f64], columns: usize) -> Option<Vec<f64>> {
        let n = self.l.n;
        if columns == 0 || b.len() != n.checked_mul(columns)? || !b.iter().all(|x| x.is_finite()) {
            return None;
        }
        let (a, rank) = (&self.l, self.rank);
        let less = |x: &mut [f64], y: &[f64], k: f64| x.iter_mut().zip(y).for_each(|(x, y)| *x -= k * y);
        // The right-hand sides, scaled as the rows were, in the pivots' order.
        let mut x = vec![0.0; b.len()];
        for (x, p) in x.chunks_exact_mut(columns).zip(&self.perm).take(rank) {
            let (b, scale) = (b.get(p * columns..(p + 1) * columns)?, self.scale.get(*p)?);
            x.iter_mut().zip(b).for_each(|(x, b)| *x = b * scale);
        }
        // L y = b (first `rank` rows), then Lᵀ x = y; the dependent unknowns stay 0.
        for i in 0..rank {
            let (done, rest) = x.split_at_mut(i * columns);
            let (own, l) = (rest.get_mut(..columns)?, a.get(i, i));
            done.chunks_exact(columns).zip(a.row(i)).for_each(|(y, l)| less(own, y, *l));
            own.iter_mut().for_each(|v| *v /= l);
        }
        for i in (0..rank).rev() {
            let (rest, done) = x.split_at_mut((i + 1) * columns);
            let (own, l) = (rest.get_mut(i * columns..)?, a.get(i, i));
            done.chunks_exact(columns).zip(a.row(i).get(i + 1..rank)?).for_each(|(y, l)| less(own, y, *l));
            own.iter_mut().for_each(|v| *v /= l);
        }
        let mut out = vec![0.0; b.len()];
        for (x, p) in x.chunks_exact(columns).zip(&self.perm) {
            let (o, scale) = (out.get_mut(p * columns..(p + 1) * columns)?, self.scale.get(*p)?);
            o.iter_mut().zip(x).for_each(|(o, x)| *o = x * scale);
        }
        out.iter().all(|v| v.is_finite()).then_some(out)
    }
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

    /// Right-hand sides solved together come out as each does alone, and solve the equations, also those that
    /// say the same twice.
    #[test]
    fn many_right_hand_sides_come_out_as_one_by_one() {
        let n = 9;
        // six independent rows, of nine numbers each: the matrix has rank six
        let from = |r: usize, c: usize| ((r * 7 + c * 5) % 11) as f64 - 4.0 + if r == c { 9.0 } else { 0.0 };
        let mut a = Sym::zeros(n);
        for (r, c) in (0..n).flat_map(|r| (0..n).map(move |c| (r, c))) {
            a.set(r, c, (0..6).map(|k| from(k, r) * from(k, c)).sum());
        }
        // each right-hand side is what the matrix makes of something
        let made: Vec<Vec<f64>> = (0..4).map(|k| (0..n).map(|r| (0..n).map(|c| a.get(r, c) * from(c, k + 2)).sum()).collect()).collect();
        let factor = PsdFactor::new(a.clone(), 1e-10).expect("a factor");
        assert_eq!(factor.rank(), 6);
        let rows: Vec<f64> = (0..n).flat_map(|r| made.iter().map(move |b| b[r])).collect();
        let all = factor.solve_all(&rows, made.len()).expect("solved");
        for (k, b) in made.iter().enumerate() {
            let x: Vec<f64> = all.iter().skip(k).step_by(made.len()).copied().collect();
            assert_eq!(factor.solve(b).as_ref(), Some(&x));
            for (r, b) in b.iter().enumerate() {
                let is: f64 = x.iter().enumerate().map(|(c, x)| a.get(r, c) * x).sum();
                assert!((is - b).abs() < 1e-8 * b.abs().max(1.0), "row {r}: {is} for {b}");
            }
        }
    }
}

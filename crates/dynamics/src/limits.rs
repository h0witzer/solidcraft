//! Equations that push only so hard: a stop or a floor only one way, a joint that holds up to what it
//! carries, friction up to a share of what presses.
//!
//! With `g` what the multipliers `p` do to every equation and `off` by how much each is off with none
//! of them, each is past by `s = off − g p` in the end. It gives a little for what it pushes: `p = s / gives`, as far as
//! its limit lets it. An equation whose multiplier is at the limit stays off on the side it would have to push further
//! for.
//!
//! With what rubs held to a length that stays as it is, that is the lowest point of a valley: half of `p g p`, and
//! what is stored in everything that gives. Newton's steps go down it, each as far as it falls. The lengths are then
//! set to what presses now, until they stay the same.

use crate::linalg::{Sym, dot};

/// Between what an equation's multiplier stays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Limit {
    /// From the one to the other.
    Between(f64, f64),
    /// With the next equation's, as the two sides of a right angle, no longer than this share of the
    /// multiplier of equation `.0`.
    Rubs(usize, f64),
    /// The next one.
    RubsToo,
}

/// An equation is met when it is off by no more than this (mm, or radians).
const MET: f64 = 1e-9;
/// Steps down the valley at most, over all lengths of what rubs: three times what the hard ones take.
const STEPS: usize = 150;

fn at(x: &[f64], i: usize) -> f64 {
    x.get(i).copied().unwrap_or(0.0)
}

/// `a x = b` for any square `a`, one row after the other with the right side last, the largest number of a column first.
fn solved(mut a: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    let wide = n + 1;
    for k in 0..n {
        let first = |r: &[f64]| at(r, k).abs();
        let best = a.chunks_exact(wide).enumerate().skip(k).max_by(|(_, x), (_, y)| first(x).total_cmp(&first(y)))?.0;
        let (done, rest) = a.split_at_mut((k + 1) * wide);
        let own = done.get_mut(k * wide..)?;
        if best > k {
            own.swap_with_slice(rest.get_mut((best - k - 1) * wide..(best - k) * wide)?);
        }
        let first = at(own, k);
        if !(first.abs() > 1e-300) {
            return None;
        }
        let own = own.get(k..)?;
        for row in rest.chunks_exact_mut(wide) {
            let row = row.get_mut(k..)?;
            let share = at(row, 0) / first;
            if share != 0.0 {
                row.iter_mut().zip(own).for_each(|(v, o)| *v -= share * o);
            }
        }
    }
    let mut x = vec![0.0; n];
    for (k, row) in a.chunks_exact(wide).enumerate().rev() {
        let known = dot(row.get(k + 1..n)?, x.get(k + 1..)?);
        *x.get_mut(k)? = (at(row, n) - known) / at(row, k);
    }
    x.iter().all(|x| x.is_finite()).then_some(x)
}

/// The equations, and how far each gives for what it pushes.
struct All<'a> {
    g: &'a Sym,
    gives: &'a [f64],
    limits: &'a [Limit],
}

/// Multipliers, and how far each equation is past with them.
struct Now {
    x: Vec<f64>,
    past: Vec<f64>,
}

impl All<'_> {
    /// What equation `i` pushes with when it is that far past, were there no limit.
    fn free(&self, i: usize, past: &[f64]) -> f64 {
        let gives = at(self.gives, i);
        if gives > 0.0 { at(past, i) / gives } else { 0.0 }
    }

    /// What each pushes with that far past; what rubs with no more than `may`.
    fn push(&self, past: &[f64], may: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.limits.len()];
        for (i, limit) in self.limits.iter().enumerate() {
            match *limit {
                Limit::Between(least, most) => out.iter_mut().skip(i).take(1).for_each(|p| *p = self.free(i, past).max(least).min(most)),
                Limit::Rubs(..) => {
                    let [a, b] = [self.free(i, past), self.free(i + 1, past)];
                    let (long, most) = ((a * a + b * b).sqrt(), at(may, i));
                    let k = if long > most { most / long } else { 1.0 };
                    out.iter_mut().skip(i).zip([a * k, b * k]).for_each(|(p, to)| *p = to);
                }
                Limit::RubsToo => {}
            }
        }
        out
    }

    /// How hard each that rubs may push for what presses it that far past.
    fn may(&self, past: &[f64]) -> Vec<f64> {
        let one = |limit: &Limit| if let Limit::Rubs(on, share) = *limit { (share * self.free(on, past)).max(0.0) } else { 0.0 };
        self.limits.iter().map(one).collect()
    }

    /// By how much the equation furthest off is so: what it does when each pushes as it is past.
    fn off(&self, now: &Now, push: &[f64]) -> f64 {
        let more: Vec<f64> = push.iter().zip(&now.x).map(|(p, x)| p - x).collect();
        (0..more.len()).map(|i| dot(self.g.row(i), &more).abs()).fold(0.0, f64::max)
    }

    /// How far each would be past to push with `now.x`, which they did a step ago: those within their limits. By how far
    /// they are off where nothing pushes yet one could not tell which will.
    fn pushed(&self, now: &Now) -> Vec<f64> {
        let mut out = now.past.clone();
        let as_now = |i: usize| at(self.gives, i) * at(&now.x, i);
        for (i, limit) in self.limits.iter().enumerate() {
            match *limit {
                Limit::Between(least, most) if at(&now.x, i) > least && at(&now.x, i) < most => {
                    out.iter_mut().skip(i).take(1).for_each(|to| *to = as_now(i));
                }
                Limit::Rubs(on, share) if at(&now.x, on) > 0.0 => {
                    let (push, slip) = ([as_now(i), as_now(i + 1)], [at(&now.past, i), at(&now.past, i + 1)]);
                    let (long, most) = (dot(&push, &push).sqrt(), share * at(&now.x, on) * at(self.gives, i));
                    let holds = long < most * (1.0 - 1e-9);
                    // what slid goes on that way, as far as it now is off
                    if holds || !(dot(&push, &slip) > 0.0 && dot(&slip, &slip).sqrt() > most) {
                        let more = if holds { 1.0 } else { 1.0 + 1e-6 };
                        out.iter_mut().skip(i).zip(push).for_each(|(to, push)| *to = push * more);
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// The step that meets all equations at once, were those that are at their limits this far `past` the ones that
    /// stay there; what rubs pushes with `push`, no harder than `may`, or as what presses it goes `along`.
    fn step(&self, now: &Now, past: &[f64], push: &[f64], may: &[f64], along: bool) -> Option<Vec<f64>> {
        let n = self.limits.len();
        // of each that gives more push for more way: the equations whose way it is, and how much for each, times its give
        let mut by = vec![[(0, 0.0); 3]; n];
        for (i, limit) in self.limits.iter().enumerate() {
            match *limit {
                Limit::Between(least, most) => {
                    let free = self.free(i, past);
                    if free > least && free < most {
                        *by.get_mut(i)? = [(i, 1.0), (0, 0.0), (0, 0.0)];
                    }
                }
                Limit::Rubs(on, share) => {
                    let most = at(may, i);
                    let way = [at(past, i), at(past, i + 1)];
                    let long = (way[0] * way[0] + way[1] * way[1]).sqrt();
                    for (mine, w) in way.iter().enumerate().filter(|_| most > 0.0) {
                        let by = by.get_mut(i + mine)?;
                        if long <= most * at(self.gives, i) {
                            *by = [(i + mine, 1.0), (0, 0.0), (0, 0.0)];
                            continue;
                        }
                        // it goes on across the way it slides, and harder with what presses it
                        let (w, k) = (w / long, most * at(self.gives, i) / long);
                        let across = |other: usize| (i + other, k * (if other == mine { 1.0 } else { 0.0 } - w * at(&way, other) / long));
                        let harder = if along { share * w * at(self.gives, i) / at(self.gives, on).max(f64::MIN_POSITIVE) } else { 0.0 };
                        *by = [across(0), across(1), (on, harder)];
                    }
                }
                Limit::RubsToo => {}
            }
        }
        let mut goes: Vec<f64> = push.iter().zip(&now.x).map(|(p, x)| p - x).collect();
        let moves = |by: &[(usize, f64); 3]| by.iter().any(|(_, k)| *k != 0.0);
        let free: Vec<usize> = by.iter().enumerate().filter(|(_, by)| moves(by)).map(|(i, _)| i).collect();
        // those at their limits go there, and the others with them
        let fixed: Vec<f64> = goes.iter().zip(&by).map(|(d, by)| if moves(by) { 0.0 } else { *d }).collect();
        let wide = free.len() + 1;
        let mut rows = vec![0.0; free.len() * wide];
        for (r, (i, row)) in free.iter().zip(rows.chunks_exact_mut(wide)).enumerate() {
            let gives = at(self.gives, *i);
            let (known, row) = row.split_last_mut()?;
            *known = gives * at(&goes, *i);
            for (j, k) in by.get(*i)?.iter().filter(|(_, k)| *k != 0.0) {
                let g = self.g.row(*j);
                row.iter_mut().zip(&free).for_each(|(r, c)| *r += k * at(g, *c));
                *known += k * (at(&now.past, *j) - at(past, *j) - dot(g, &fixed));
            }
            *row.get_mut(r)? += gives;
        }
        for (i, d) in free.iter().zip(solved(rows, free.len())?) {
            *goes.get_mut(*i)? = d;
        }
        Some(goes)
    }

    /// `k` of `goes` on from `now`; `does` is what all of it does.
    fn there(now: &Now, goes: &[f64], does: &[f64], k: f64) -> Now {
        let and = |x: &[f64], d: &[f64], k: f64| x.iter().zip(d).map(|(x, d)| x + k * d).collect();
        Now { x: and(&now.x, goes, k), past: and(&now.past, does, -k) }
    }

    fn does(&self, x: &[f64]) -> Vec<f64> {
        (0..x.len()).map(|i| dot(self.g.row(i), x)).collect()
    }

    /// Down the valley with what rubs held to `may`, until no equation is off by more than `want`, or `steps` are taken.
    fn down(&self, now: &mut Now, may: &[f64], want: f64, steps: &mut usize) -> Option<()> {
        while *steps > 0 {
            let push = self.push(&now.past, may);
            if self.off(now, &push) <= want {
                break;
            }
            *steps -= 1;
            let goes = self.step(now, &now.past, &push, may, false)?;
            let does = self.does(&goes);
            // it falls while this is under 0
            let rises = |k: f64| {
                let there = Self::there(now, &goes, &does, k);
                let push = self.push(&there.past, may);
                does.iter().zip(there.x.iter().zip(&push)).map(|(d, (x, p))| d * (x - p)).sum::<f64>() > 0.0
            };
            let (mut low, mut high) = (0.0, 1.0);
            if rises(1.0) {
                while high - low > 0.01 * high && high > 1e-9 {
                    let k = 0.5 * (low + high);
                    *(if rises(k) { &mut high } else { &mut low }) = k;
                }
            } else {
                low = 1.0;
            }
            *now = Self::there(now, &goes, &does, 0.5 * (low + high));
        }
        Some(())
    }
}

/// The multipliers, each within its limit, that meet every equation as far as that lets them; looked for
/// from `x`. `g` is symmetric, and each equation `gives` a little of its own for what it pushes. Returns by how much the
/// one furthest off is so; when that is more than next to nothing, they are within their limits all the same.
pub(crate) fn within(g: &Sym, gives: &[f64], off: &[f64], limits: &[Limit], x: &mut Vec<f64>) -> f64 {
    x.resize(limits.len(), 0.0);
    let all = All { g, gives, limits };
    let past = off.iter().zip(all.does(x)).map(|(off, does)| off - does).collect();
    let mut now = Now { x: std::mem::take(x), past };
    // from one step to the next it mostly stays the same ones that press, and the same that slide
    let seen = all.pushed(&now);
    let as_seen = all.may(&seen);
    if let Some(goes) = all.step(&now, &seen, &all.push(&seen, &as_seen), &as_seen, true) {
        now = All::there(&now, &goes, &all.does(&goes), 1.0);
    }
    let mut may = all.may(&now.past);
    let mut push = all.push(&now.past, &may);
    let mut left = all.off(&now, &push);
    let (mut best, mut share) = (left, 1.0f64);
    let mut steps = STEPS;
    while steps > 0 {
        steps -= 1;
        // quick once it is known which stay at their limits, and taken only while it is
        while left > MET
            && let Some(goes) = all.step(&now, &now.past, &push, &may, true)
        {
            let there = All::there(&now, &goes, &all.does(&goes), 1.0);
            let then = all.may(&there.past);
            let pushes = all.push(&there.past, &then);
            let after = all.off(&there, &pushes);
            if !(after < 0.3 * left) {
                break;
            }
            (now, may, push, left) = (there, then, pushes, after);
        }
        if left <= MET || all.down(&mut now, &may, (0.5 * left).max(0.3 * MET), &mut steps).is_none() {
            break;
        }
        let to = all.may(&now.past);
        push = all.push(&now.past, &to);
        left = all.off(&now, &push);
        // where that comes no closer the lengths go round in a circle: then only part of the way
        share = if left > best { (0.5 * share).max(0.1) } else { 1.0 };
        best = best.min(left);
        if left <= MET {
            break;
        }
        may.iter_mut().zip(to).for_each(|(m, to)| *m += share * (to - *m));
        push = all.push(&now.past, &may);
    }
    // within its limits, also where it was not met
    *x = if left > MET { all.push(&now.past, &all.may(&now.past)) } else { push };
    left
}

#[cfg(test)]
mod tests {
    use cad_geom::det::DetMath;

    use super::*;

    fn numbers(seed: u64) -> impl FnMut() -> f64 {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        }
    }

    /// `n` equations through `through` bodies' moves: fewer moves than
    /// equations makes some repeat others, as four feet on a floor do.
    fn made(n: usize, through: usize, any: &mut impl FnMut() -> f64) -> Sym {
        let j: Vec<Vec<f64>> = (0..n).map(|_| (0..through).map(|_| any()).collect()).collect();
        let mut g = Sym::zeros(n);
        for (r, a) in j.iter().enumerate() {
            for (c, b) in j.iter().enumerate() {
                g.set(r, c, dot(a, b));
            }
        }
        g
    }

    /// Boxes that lie on the floor and on nothing else, tied to each other loosely, each on many of its corners, thrown
    /// about so that most of them slide: as a heap that is pushed along. About one in a thousand is not met, for the
    /// lengths of what rubs go round in a circle; it is within its limits all the same.
    #[test]
    fn a_heap_that_slides_is_met() {
        let (mut worst, mut slides, mut seconds, mut unmet) = (0.0f64, 0, 0.0, 0);
        for seed in 1..=300 {
            let mut any = numbers(seed);
            let boxes = 2 + (seed % 4) as usize;
            // how each corner's three go with the boxes' moves and turns, each move as heavy as it is
            let mut rows: Vec<Vec<f64>> = Vec::new();
            let mut limits = Vec::new();
            for b in 0..boxes {
                let (long, wide, heavy) = (30.0 + 25.0 * any(), 15.0 + 10.0 * any(), 1.0 + 0.9 * any());
                for (x, y) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0), (0.3, 1.0)] {
                    let (x, y, z) = (x * long, y * wide, -5.0 + 0.01 * any());
                    limits.extend([Limit::Between(0.0, f64::INFINITY), Limit::Rubs(rows.len(), 0.7), Limit::RubsToo]);
                    for way in [[0.0, 0.0, -1.0, -y, x, 0.0], [1.0, 0.0, 0.0, 0.0, z, -y], [0.0, 1.0, 0.0, -z, 0.0, x]] {
                        let mut row = vec![0.0; 6 * boxes];
                        for (k, (to, w)) in row.iter_mut().skip(6 * b).zip(way).enumerate() {
                            *to = w / if k < 3 { heavy } else { heavy * 0.5 * (long + wide) };
                        }
                        rows.push(row);
                    }
                }
            }
            // a tie takes some of two boxes' moves from both
            for _ in 1..boxes {
                let tie: Vec<f64> = (0..6 * boxes).map(|_| any()).collect();
                let long = dot(&tie, &tie);
                for row in &mut rows {
                    let share = 0.9 * dot(row, &tie) / long;
                    row.iter_mut().zip(&tie).for_each(|(r, t)| *r -= share * t);
                }
            }
            let goes: Vec<f64> = (0..6 * boxes).map(|k| if k % 6 == 2 { -0.02 } else { 0.01 * any() }).collect();
            let off: Vec<f64> = rows.iter().map(|r| dot(r, &goes)).collect();
            let mut g = Sym::zeros(rows.len());
            for (r, a) in rows.iter().enumerate() {
                for (c, b) in rows.iter().enumerate() {
                    g.set(r, c, dot(a, b));
                }
            }
            let mut x = Vec::new();
            let start = std::time::Instant::now();
            let left = within(&g, &vec![1e-4; rows.len()], &off, &limits, &mut x);
            seconds += start.elapsed().as_secs_f64();
            worst = worst.max(left);
            slides += (0..rows.len()).step_by(3).filter(|i| x[*i] > 0.0 && x[i + 1].det_hypot(x[i + 2]) > 0.699 * x[*i]).count();
            unmet += usize::from(left > MET);
            for i in (0..rows.len()).step_by(3) {
                assert!(x[i] >= 0.0 && x[i + 1].det_hypot(x[i + 2]) <= 0.7 * x[i] * (1.0 + 1e-6) + 1e-9, "{seed}: corner {i}");
            }
        }
        println!("{unmet} not met, {worst:.1e} off at worst, {slides} corners slide, {:.1} µs each", seconds * 1e6 / 300.0);
        assert!(slides > 1000 && unmet <= 1, "{slides} {unmet}");
    }

    /// Whatever the equations, also far more of them than ways to move: every one is met, or pushes as hard
    /// as it may on the right side.
    #[test]
    fn every_equation_is_met_or_at_its_limit() {
        let (mut worst, mut seconds) = (0.0f64, 0.0);
        for seed in 1..=400 {
            let mut any = numbers(seed);
            let touches = (seed % 9) as usize;
            let holds = (seed % 23) as usize;
            let mut limits = vec![Limit::Between(-0.5, 0.5); holds];
            for k in 0..touches {
                limits.extend([Limit::Between(0.0, f64::INFINITY), Limit::Rubs(holds + 3 * k, 0.6), Limit::RubsToo]);
            }
            let n = limits.len();
            let g = made(n, if seed % 2 == 0 { 2 * n + 1 } else { n / 2 + 1 }, &mut any);
            let gives = vec![1e-3; n];
            let off: Vec<f64> = (0..n).map(|_| any()).collect();
            let mut x = Vec::new();
            let start = std::time::Instant::now();
            let said = within(&g, &gives, &off, &limits, &mut x);
            seconds += start.elapsed().as_secs_f64();
            let left: Vec<f64> = (0..n).map(|i| off[i] - dot(g.row(i), &x) - gives[i] * x[i]).collect();
            for (i, limit) in limits.iter().enumerate() {
                let wrong = match *limit {
                    Limit::Between(least, most) => {
                        assert!(x[i] >= least && x[i] <= most, "{seed}: {} of {limit:?}", x[i]);
                        if x[i] == least {
                            left[i].max(0.0)
                        } else if x[i] == most {
                            (-left[i]).max(0.0)
                        } else {
                            left[i].abs()
                        }
                    }
                    Limit::Rubs(on, share) => {
                        let (push, slip) = ([x[i], x[i + 1]], [left[i], left[i + 1]]);
                        let (long, goes) = (dot(&push, &push).sqrt(), dot(&slip, &slip).sqrt());
                        let most = share * x[on];
                        assert!(long <= most * (1.0 + 1e-6) + 1e-9, "{seed}: {long} of {most}");
                        // it holds, or rubs against the way it slides
                        if x[on] == 0.0 {
                            0.0
                        } else if long < most * (1.0 - 1e-6) {
                            goes
                        } else {
                            goes - dot(&push, &slip) / long.max(1e-300)
                        }
                    }
                    Limit::RubsToo => 0.0,
                };
                worst = worst.max(wrong);
                assert!(wrong < 1e-6, "{seed}: equation {i} of {n}, {limit:?}, is {wrong:.1e} off, said {said:.1e}");
            }
        }
        println!("{worst:.1e} off at worst, {:.1} µs each", seconds * 1e6 / 400.0);
    }
}

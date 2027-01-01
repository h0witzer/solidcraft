//! Equations that push only so hard: a stop or a floor only one way, a joint that holds up to what it
//! carries, friction up to a share of what presses.
//!
//! With `g` what the multipliers `p` do to every equation and `off` by how much each is off with none
//! of them, each ends at `off − g p`. An equation whose multiplier is within its limit ends at 0; one
//! whose multiplier is at the limit stays off on the side it would have to push further for.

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
/// Times the equations are gone through in turn at most between two tries at all of them at once.
const TURNS: usize = 800;

fn at(x: &[f64], i: usize) -> f64 {
    x.get(i).copied().unwrap_or(0.0)
}

/// How far a pair that rubs may push.
fn most(x: &[f64], on: usize, share: f64) -> f64 {
    (share * at(x, on)).max(0.0)
}

/// Each equation in turn meets itself as far as its limit lets it.
fn in_turn(g: &Sym, off: &[f64], limits: &[Limit], x: &mut [f64]) {
    for (i, limit) in limits.iter().enumerate() {
        let left = |x: &[f64], i: usize| at(off, i) - dot(g.row(i), x);
        match *limit {
            Limit::Between(least, most) => {
                let own = g.get(i, i);
                if own > 0.0 {
                    let to = (at(x, i) + left(x, i) / own).max(least).min(most);
                    x.iter_mut().skip(i).take(1).for_each(|x| *x = to);
                }
            }
            Limit::Rubs(on, share) => {
                let own = g.get(i, i).max(g.get(i + 1, i + 1));
                if own > 0.0 {
                    let [a, b] = [at(x, i) + left(x, i) / own, at(x, i + 1) + left(x, i + 1) / own];
                    let (long, most) = ((a * a + b * b).sqrt(), most(x, on, share));
                    let k = if long > most { most / long } else { 1.0 };
                    x.iter_mut().skip(i).zip([a * k, b * k]).for_each(|(x, to)| *x = to);
                }
            }
            Limit::RubsToo => {}
        }
    }
}

/// `a x = b` for any square `a` (rows, the right side last), the largest number of a column first.
fn solved(mut a: Vec<Vec<f64>>) -> Option<Vec<f64>> {
    let n = a.len();
    for k in 0..n {
        let best = (k..n).max_by(|i, j| at(a.get(*i).map_or(&[], |r| r), k).abs().total_cmp(&at(a.get(*j).map_or(&[], |r| r), k).abs()))?;
        a.swap(k, best);
        let (done, rest) = a.split_at_mut(k + 1);
        let own = done.last()?;
        let first = at(own, k);
        if !(first.abs() > 1e-300) {
            return None;
        }
        for row in rest {
            let share = at(row, k) / first;
            if share != 0.0 {
                row.iter_mut().zip(own).skip(k).for_each(|(v, o)| *v -= share * o);
            }
        }
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        let row = a.get(k)?;
        let known = dot(row.get(k + 1..n)?, x.get(k + 1..)?);
        *x.get_mut(k)? = (at(row, n) - known) / at(row, k);
    }
    x.iter().all(|x| x.is_finite()).then_some(x)
}

/// Where each multiplier would go on its own from `x`, what its equation is off by turned into a push, were there
/// no limits; and what the equation's own multiplier does to it.
fn alone(g: &Sym, off: &[f64], limits: &[Limit], x: &[f64]) -> Vec<(f64, f64)> {
    let pair = |i: usize| g.get(i, i).max(g.get(i + 1, i + 1));
    let mut out = Vec::with_capacity(limits.len());
    for (i, limit) in limits.iter().enumerate() {
        let own = match limit {
            Limit::Between(..) => g.get(i, i),
            Limit::Rubs(..) => pair(i),
            Limit::RubsToo => pair(i.saturating_sub(1)),
        };
        out.push((at(x, i) + if own > 0.0 { (at(off, i) - dot(g.row(i), x)) / own } else { 0.0 }, own));
    }
    out
}

/// By how much the equation furthest off is so at `x`: how far its multiplier would still go.
fn furthest(limits: &[Limit], x: &[f64], alone: &[(f64, f64)]) -> f64 {
    let to = |i: usize| alone.get(i).copied().unwrap_or_default();
    let left = |(i, limit): (usize, &Limit)| match *limit {
        Limit::Between(least, most) => (to(i).0.max(least).min(most) - at(x, i)).abs() * to(i).1,
        Limit::Rubs(on, share) => {
            let ((a, own), (b, _)) = (to(i), to(i + 1));
            let k = (most(x, on, share) / (a * a + b * b).sqrt().max(1e-300)).min(1.0);
            (a * k - at(x, i)).abs().max((b * k - at(x, i + 1)).abs()) * own
        }
        Limit::RubsToo => 0.0,
    };
    limits.iter().enumerate().map(left).fold(0.0, f64::max)
}

/// How each multiplier changes from `x` to meet all equations at once, were the ones now at their limits those that
/// stay there: what slides is pulled by as much as presses it, against the way it then goes.
fn at_once(g: &Sym, limits: &[Limit], x: &[f64], alone: &[(f64, f64)]) -> Option<Vec<f64>> {
    let n = limits.len();
    let to = |i: usize| alone.get(i).copied().unwrap_or_default();
    // what is known to change by so much; the others are looked for
    let mut known: Vec<Option<f64>> = Vec::with_capacity(n);
    for (i, limit) in limits.iter().enumerate() {
        let on = match *limit {
            Limit::Between(least, most) => {
                let z = to(i).0;
                known.push(if z <= least {
                    Some(least - at(x, i))
                } else if z >= most {
                    Some(most - at(x, i))
                } else {
                    None
                });
                continue;
            }
            Limit::Rubs(on, _) => on,
            Limit::RubsToo => {
                let first = known.last().copied().flatten().map(|_| -at(x, i));
                known.push(first);
                continue;
            }
        };
        // nothing rubs where nothing presses
        known.push(known.get(on).copied().flatten().filter(|d| at(x, on) + d <= 0.0).map(|_| -at(x, i)));
    }
    let free: Vec<usize> = (0..n).filter(|i| known.get(*i) == Some(&None)).collect();
    let fixed: Vec<f64> = known.iter().map(|k| k.unwrap_or(0.0)).collect();
    // the row of `g` of equation `i` times `k`, and the right side with what is known
    let row = |i: usize, k: f64| -> Vec<f64> {
        let own = g.row(i);
        let mut out: Vec<f64> = free.iter().map(|c| k * at(own, *c)).collect();
        out.push(k * ((to(i).0 - at(x, i)) * to(i).1 - dot(own, &fixed)));
        out
    };
    let mut rows = Vec::with_capacity(free.len());
    for i in &free {
        let first = match limits.get(*i)? {
            Limit::Between(..) => {
                rows.push(row(*i, 1.0));
                continue;
            }
            Limit::Rubs(..) => *i,
            Limit::RubsToo => i - 1,
        };
        let Limit::Rubs(on, share) = *limits.get(first)? else { return None };
        let ((a, own), (b, _), most) = (to(first), to(first + 1), most(x, on, share));
        let long = (a * a + b * b).sqrt();
        if long <= most {
            rows.push(row(*i, 1.0));
            continue;
        }
        // across the way it is pulled it goes on as if free, along it no further than it may
        let (way, k) = ([a / long, b / long], most / long);
        let mine = i - first;
        let w = *way.get(mine)?;
        let mut out = vec![0.0; free.len() + 1];
        for (other, v) in way.iter().enumerate() {
            let across = k * (if other == mine { 1.0 } else { 0.0 } - w * v);
            out.iter_mut().zip(row(first + other, across / own)).for_each(|(o, r)| *o += r);
            let c = free.iter().position(|c| *c == first + other)?;
            *out.get_mut(c)? += if other == mine { 1.0 } else { 0.0 } - across;
        }
        // the row above has the right side of a free one: what is left of it here is how far off the limit it is
        *out.last_mut()? += most * w
            - at(x, *i)
            - k * ((to(*i).0 - at(x, *i)) - w * way.iter().zip([first, first + 1]).map(|(v, j)| v * (to(j).0 - at(x, j))).sum::<f64>());
        match free.iter().position(|c| *c == on) {
            Some(c) => *out.get_mut(c)? -= share * w,
            None => *out.last_mut()? += share * w * at(&fixed, on),
        }
        rows.push(out);
    }
    let found = solved(rows)?;
    let mut out = fixed;
    for (i, v) in free.iter().zip(found) {
        *out.get_mut(*i)? = v;
    }
    Some(out)
}

/// The multipliers, each within its limit, that meet every equation as far as that lets them; looked for
/// from `x`. `g` is symmetric with every diagonal number over 0. Returns by how much the one furthest off is so; when
/// that is more than next to nothing, they are within their limits all the same.
pub(crate) fn within(g: &Sym, off: &[f64], limits: &[Limit], x: &mut Vec<f64>) -> f64 {
    x.resize(limits.len(), 0.0);
    in_turn(g, off, limits, x);
    let mut turns = 4;
    let mut to = alone(g, off, limits, x);
    let mut left = furthest(limits, x, &to);
    while left > MET && turns <= TURNS {
        if let Some(goes) = at_once(g, limits, x, &to) {
            x.iter_mut().zip(goes).for_each(|(x, d)| *x += d);
            kept(limits, x);
            let then = alone(g, off, limits, x);
            let off_by = furthest(limits, x, &then);
            if off_by < 0.5 * left {
                (to, left) = (then, off_by);
                continue;
            }
        }
        // It was not known yet which stay at their limits. Going on from there, even further off, in turn they
        // find that out; the longer it takes, the more turns they get.
        (0..turns).for_each(|_| in_turn(g, off, limits, x));
        turns += turns / 2;
        to = alone(g, off, limits, x);
        left = furthest(limits, x, &to);
    }
    left
}

/// Brings every multiplier within its limit.
fn kept(limits: &[Limit], x: &mut [f64]) {
    for (i, limit) in limits.iter().enumerate() {
        match *limit {
            Limit::Between(least, most) => x.iter_mut().skip(i).take(1).for_each(|x| *x = x.max(least).min(most)),
            Limit::Rubs(on, share) => {
                let long = (at(x, i) * at(x, i) + at(x, i + 1) * at(x, i + 1)).sqrt();
                let most = most(x, on, share);
                if long > most {
                    x.iter_mut().skip(i).take(2).for_each(|x| *x *= most / long);
                }
            }
            Limit::RubsToo => {}
        }
    }
}

#[cfg(test)]
mod tests {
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

    /// `n` equations through `through` bodies' moves, with a little give of their own: fewer moves than
    /// equations makes some repeat others, as four feet on a floor do.
    fn made(n: usize, through: usize, give: f64, any: &mut impl FnMut() -> f64) -> Sym {
        let j: Vec<Vec<f64>> = (0..n).map(|_| (0..through).map(|_| any()).collect()).collect();
        let mut g = Sym::zeros(n);
        for (r, a) in j.iter().enumerate() {
            for (c, b) in j.iter().enumerate() {
                g.set(r, c, dot(a, b) + if r == c { give } else { 0.0 });
            }
        }
        g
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
            let g = made(n, if seed % 2 == 0 { 2 * n + 1 } else { n / 2 + 1 }, 1e-3, &mut any);
            let off: Vec<f64> = (0..n).map(|_| any()).collect();
            let mut x = Vec::new();
            let start = std::time::Instant::now();
            let said = within(&g, &off, &limits, &mut x);
            seconds += start.elapsed().as_secs_f64();
            let left: Vec<f64> = (0..n).map(|i| off[i] - dot(g.row(i), &x)).collect();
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

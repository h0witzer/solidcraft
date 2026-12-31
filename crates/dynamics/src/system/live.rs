//! One step at a time, with parts that give way between the bodies: a mechanism that runs in the
//! window, and springs, boots or cords worked out elsewhere that push back on it.
//!
//! [`crate::simulate`] steps a whole run explicitly, which a stiff part between two light bodies
//! blows up at any step a window can afford. Here each step is implicit (the second-order backward
//! difference rule, the first-order one after a knock): the bodies' moves `d` over the step solve
//!
//! ```text
//! (9/4h² M + K) δ + Jᵀ μ = f,      Φ(x + d) = 0,      d = d* + δ
//! ```
//!
//! where `d*` is where they would go on their own, and `f` and `K` are what the giving parts do to
//! them there and how much less for each move ([`Give`]): the parts' own mass and stiffness are
//! solved with the joints, not handed over a step late. The joints hold at the end of every step,
//! and a stop holds its value for as long as it is pushed against.

use std::collections::BTreeSet;

use super::*;
use crate::linalg::PsdFactor;

/// The joint error a step ends with (mm, or radians times mm).
const HELD: f64 = 1e-7;
/// The most a step may be off to be taken at all.
const NEAR: f64 = 1e-4;
/// Rounds a step takes at most to bring the joints together.
const ROUNDS: usize = 12;
/// Times a step takes up or lets go of stops at most.
const CHANGES: usize = 8;

type Six = [f64; 6];

/// What a part that gives way does in one step to the two bodies that hold it (`None`: the
/// ground), were they after it where [`Live::guess`] has them: the force and torque on each (mN,
/// mN·mm, about its centre of mass, world), and by how much less for each move and turn (mm, rad)
/// of either from there: `stiff[a][b]` is what a move of hold `b` takes from hold `a`. Its own mass
/// is in both.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Give {
    pub bodies: [Option<usize>; 2],
    pub force: [Six; 2],
    pub stiff: [[[Six; 6]; 2]; 2],
}

/// How every body went in the step before, and its speeds at its start.
struct Before {
    moved: Vec<Six>,
    speeds: Vec<Six>,
}

/// A model run step by step.
pub struct Live {
    system: System,
    /// The flat state now.
    y: Vec<f64>,
    /// The bodies where they would be after the next step on their own.
    guess: Vec<f64>,
    time: f64,
    step: f64,
    before: Option<Before>,
    /// The stops held against now: (stop, bound).
    against: BTreeSet<(usize, bool)>,
}

fn six(l: Vec3, a: Vec3) -> Six {
    [l.x, l.y, l.z, a.x, a.y, a.z]
}
fn halves([a, b, c, d, e, f]: Six) -> (Vec3, Vec3) {
    (Vec3::new(a, b, c), Vec3::new(d, e, f))
}
/// Each number of `sum` with `k` times that of `x` added.
fn more(sum: &mut Six, x: &Six, k: f64) {
    sum.iter_mut().zip(x).for_each(|(s, x)| *s += k * x);
}

/// Bodies whose moves are solved as one, for the parts between them.
struct Together {
    bodies: Vec<usize>,
    factor: PsdFactor,
}

/// The bodies' mass and what gives way between them.
struct Heavy {
    together: Vec<Together>,
}

impl Heavy {
    /// The moves the forces `f` make.
    fn moves(&self, f: &[Six]) -> Option<Vec<Six>> {
        let all = self.moves_all(&f.concat(), 1)?;
        Some(all.as_chunks().0.to_vec())
    }

    /// [`Heavy::moves`] for `columns` loads at once: six rows a body, each a number for every load.
    fn moves_all(&self, f: &[f64], columns: usize) -> Option<Vec<f64>> {
        let mut out = vec![0.0; f.len()];
        for t in &self.together {
            let rows: Vec<usize> = t.bodies.iter().flat_map(|i| 6 * i..6 * (i + 1)).collect();
            let own: Vec<&[f64]> = rows.iter().map(|r| f.get(r * columns..(r + 1) * columns)).collect::<Option<_>>()?;
            // the loads that are on any of them
            let on: Vec<usize> = (0..columns).filter(|c| own.iter().any(|r| r.get(*c).is_some_and(|v| *v != 0.0))).collect();
            if on.is_empty() {
                continue;
            }
            let loads: Vec<f64> = own.iter().flat_map(|r| on.iter().filter_map(|c| r.get(*c).copied())).collect();
            for (r, moves) in rows.iter().zip(t.factor.solve_all(&loads, on.len())?.chunks_exact(on.len())) {
                for (c, d) in on.iter().zip(moves) {
                    *out.get_mut(r * columns + c)? = *d;
                }
            }
        }
        Some(out)
    }
}

impl Live {
    /// The model at its start, to be run in steps of `step` seconds.
    pub fn new(model: &Model, step: f64) -> Result<Live> {
        if !(step > 1e-6 && step < 0.1) {
            return Err(DynamicsError::InvalidSettings("a live step is between a microsecond and a tenth of a second".into()));
        }
        if model.forces.iter().any(|f| matches!(f, Force::EndStop { .. })) {
            return Err(DynamicsError::InvalidModel("compliant end-stops do not run live".into()));
        }
        let system = System::new(model, None)?;
        let mut y = system.initial_state(model)?;
        system.project_positions(0.0, &mut y, HELD)?;
        system.resync(&mut y);
        let mut live = Live { guess: y.clone(), system, y, time: 0.0, step, before: None, against: BTreeSet::new() };
        live.aim()?;
        Ok(live)
    }

    /// Seconds run so far.
    pub fn time(&self) -> f64 {
        self.time
    }

    fn places(y: &[f64], bodies: usize) -> Vec<(Vec3, Quat)> {
        (0..bodies).map(|i| (v3(y, i * STRIDE), quat(y, i * STRIDE + 3))).collect()
    }
    /// Where each body's centre of mass is, and its axes.
    pub fn poses(&self) -> Vec<(Vec3, Quat)> {
        Live::places(&self.y, self.system.bodies.len())
    }
    /// Where each body would be after the next step if nothing held it: where [`Give`] is asked for.
    pub fn guess(&self) -> Vec<(Vec3, Quat)> {
        Live::places(&self.guess, self.system.bodies.len())
    }
    /// How fast each body goes and turns (mm/s, rad/s).
    pub fn speeds(&self) -> Vec<(Vec3, Vec3)> {
        (0..self.system.bodies.len()).map(|i| (v3(&self.y, i * STRIDE + 7), v3(&self.y, i * STRIDE + 10))).collect()
    }

    /// Every joint's values ([`JointKind::values`]: mm and radians, whole turns counted).
    pub fn values(&self) -> Vec<Vec<f64>> {
        let (s, y) = (&self.system, &self.y);
        let kin = s.kinematics(y);
        let of = |j: &JointConst| joint_values(j.kind, &System::marker_world(&kin, &j.a), &System::marker_world(&kin, &j.b)).0;
        let mut out: Vec<Vec<f64>> = s.joints.iter().map(of).collect();
        for (joint, dof, turned) in s.turned(&kin, y) {
            if let Some(v) = out.get_mut(joint).and_then(|q| q.get_mut(dof)) {
                *v = turned;
            }
        }
        out
    }

    /// How much of a body's acceleration over the step becomes a move, and how much of a move a speed.
    fn rule(&self) -> (f64, f64) {
        let h = self.step;
        if self.before.is_some() { (4.0 / 9.0 * h * h, 1.5 / h) } else { (h * h, 1.0 / h) }
    }

    /// Works out where each body goes on its own in the next step.
    fn aim(&mut self) -> Result<()> {
        let (h, s) = (self.step, &self.system);
        let kin = s.kinematics(&self.y);
        let mut forces = s.point_forces(&kin, &mut 0.0, &mut 0.0);
        for (i, effort) in &s.motors {
            let q = effort.eval(self.time + h).0;
            for (b, l, a) in s.coord_row(&kin, &self.y, *i).blocks() {
                if let Some(f) = forces.get_mut(*b) {
                    f.0 += *l * q;
                    f.1 += *a * q;
                }
            }
        }
        let falls = self.rule().0;
        self.guess.clone_from(&self.y);
        for (i, (k, (f, t))) in kin.iter().zip(forces).enumerate() {
            let (l, a) = s.minv(&kin, i, f, t);
            let mut d = six(l * falls, a * falls);
            let now = six(k.v, k.w);
            match self.before.as_ref().and_then(|b| Some((b.moved.get(i)?, b.speeds.get(i)?))) {
                Some((moved, speeds)) => {
                    more(&mut d, moved, 1.0 / 3.0);
                    more(&mut d, &now, 8.0 / 9.0 * h);
                    more(&mut d, speeds, -2.0 / 9.0 * h);
                }
                None => more(&mut d, &now, h),
            }
            Live::put(&mut self.guess, &self.y, i, d)?;
        }
        Ok(())
    }

    /// Puts body `i` in `to` where it is in `from`, moved by `d`.
    fn put(to: &mut [f64], from: &[f64], i: usize, d: Six) -> Result<()> {
        let (at, (dx, turn)) = (i * STRIDE, halves(d));
        let q = Quat::from_rotation_vector(turn).compose(quat(from, at + 3)).normalized();
        put3(to, at, v3(from, at) + dx);
        put_quat(to, at + 3, q.ok_or(DynamicsError::Diverged { time: f64::NAN })?);
        Ok(())
    }

    /// The mass of the bodies over the step with what gives way between them, and what pushes
    /// them off their own way.
    fn heavy(&self, gives: &[Give]) -> Option<(Heavy, Vec<Six>)> {
        let s = &self.system;
        let n = s.bodies.len();
        let kin = s.kinematics(&self.guess);
        let (falls, quick) = self.rule();
        let mut push = vec![[0.0; 6]; n];
        // every 6 × 6 block off or on the diagonal: (row, column, block)
        let mut blocks: Vec<(usize, usize, [Six; 6])> = Vec::new();
        for (i, (b, k)) in s.bodies.iter().zip(&kin).enumerate() {
            let turned = k.rot.mul(&b.inertia).mul(&k.rot.transpose());
            let mut m = [[0.0; 6]; 6];
            for (r, row) in m.iter_mut().enumerate() {
                for (c, v) in row.iter_mut().enumerate() {
                    *v = match (r.checked_sub(3), c.checked_sub(3)) {
                        (None, None) if r == c => b.mass / falls,
                        (Some(r), Some(c)) => turned.0.get(r).and_then(|t| t.get(c)).copied().unwrap_or(0.0) / falls,
                        _ => 0.0,
                    };
                }
            }
            blocks.push((i, i, m));
        }
        for g in gives {
            for ((a, force), stiff) in g.bodies.iter().zip(&g.force).zip(&g.stiff) {
                let Some(a) = a.filter(|a| *a < n) else { continue };
                more(push.get_mut(a)?, force, 1.0);
                blocks.extend(g.bodies.iter().zip(stiff).filter_map(|(b, k)| Some((a, b.filter(|b| *b < n)?, *k))));
            }
        }
        // A joint's own spring and damper, as its value and rate will be after the step.
        for (i, k, c, rest) in &s.springs {
            let row = s.coord_row(&kin, &self.guess, *i);
            let sides: Vec<(usize, Six)> = row.blocks().map(|(b, l, a)| (*b, six(*l, *a))).collect();
            let rate: f64 = sides.iter().map(|(b, w)| self.on_course(*b).map_or(0.0, |v| w.iter().zip(&v).map(|(w, v)| w * v).sum())).sum();
            for (a, w) in &sides {
                more(push.get_mut(*a)?, w, -k * (row.phi - rest) - c * rate);
                for (b, u) in &sides {
                    blocks.push((*a, *b, w.map(|w| u.map(|u| w * u * (k + c * quick)))));
                }
            }
        }
        // the bodies that something giving way ties to each other are solved as one
        let mut of: Vec<usize> = (0..n).collect();
        for (a, b, _) in &blocks {
            let (x, y) = (*of.get(*a)?, *of.get(*b)?);
            of.iter_mut().filter(|o| **o == x.max(y)).for_each(|o| *o = x.min(y));
        }
        let mut together = Vec::new();
        for first in (0..n).filter(|i| of.get(*i) == Some(i)) {
            let bodies: Vec<usize> = (0..n).filter(|i| of.get(*i) == Some(&first)).collect();
            let place = |b: usize| bodies.iter().position(|i| *i == b);
            let mut m = Sym::zeros(6 * bodies.len());
            for (a, b, block) in &blocks {
                let (Some(a), Some(b)) = (place(*a), place(*b)) else { continue };
                for (r, row) in block.iter().enumerate() {
                    for (c, v) in row.iter().enumerate() {
                        // both halves the same: what is not is rounding
                        let (r, c) = (6 * a + r, 6 * b + c);
                        m.set(r, c, m.get(r, c) + 0.5 * v);
                        m.set(c, r, m.get(c, r) + 0.5 * v);
                    }
                }
            }
            together.push(Together { factor: PsdFactor::new(m, 1e-14)?, bodies });
        }
        Some((Heavy { together }, push))
    }

    /// What pushes the bodies off their own way when that way is to stay where they are.
    fn stopped(&self, push: &[Six]) -> Vec<Six> {
        let (s, falls) = (&self.system, self.rule().0);
        let kin = s.kinematics(&self.guess);
        let mut push = push.to_vec();
        for (i, ((b, k), p)) in s.bodies.iter().zip(&kin).zip(&mut push).enumerate() {
            let (x, t) = halves(self.moved(&self.guess, i));
            let turned = k.rot.mul(&b.inertia).mul(&k.rot.transpose()).mul_vec(t);
            more(p, &six(x * b.mass, turned), -1.0 / falls);
        }
        push
    }

    /// How fast body `i` would go after the step on its own.
    fn on_course(&self, i: usize) -> Option<Six> {
        self.speed_after(i, &self.moved(&self.guess, i))
    }
    /// How body `i` went from where it is now to where it is in `to`.
    fn moved(&self, to: &[f64], i: usize) -> Six {
        let at = i * STRIDE;
        six(v3(to, at) - v3(&self.y, at), quat(to, at + 3).compose(quat(&self.y, at + 3).conjugate()).rotation_vector())
    }
    /// How fast body `i` goes after a step in which it went by `d`.
    fn speed_after(&self, i: usize, d: &Six) -> Option<Six> {
        let mut v = d.map(|d| d * self.rule().1);
        if let Some(b) = &self.before {
            more(&mut v, b.moved.get(i)?, -0.5 / self.step);
        }
        Some(v)
    }

    /// The equations that hold at the end of the step, the bodies being as in `y`: every joint's,
    /// drive's and link's, then those of the stops in `against`, and by how much each is off.
    fn holding(&self, y: &[f64], against: &BTreeSet<(usize, bool)>) -> Vec<Row> {
        let s = &self.system;
        let kin = s.kinematics(y);
        let mut rows = s.lasting_rows(&kin, self.time + self.step, y);
        for (k, upper) in against {
            if let Some(&(i, lo, hi)) = s.stops.get(*k) {
                let mut r = s.coord_row(&kin, y, i);
                r.phi -= if *upper { hi } else { lo };
                rows.push(r);
            }
        }
        rows
    }

    /// Where every body is after the step and the stops held against then: `free` is where they would
    /// go but for the joints, from [`Live::guess`]. It is looked for from `start`, and is nothing when the
    /// joints cannot be brought together from there.
    fn joined(&self, heavy: &Heavy, free: &[Six], start: &[Six]) -> Option<(Vec<f64>, BTreeSet<(usize, bool)>)> {
        let mut against = self.against.clone();
        // where they are now the joints hold, which says nothing of where they go
        let stands = start != free;
        for change in 1.. {
            let mut d = start.to_vec();
            let mut y = self.guess.clone();
            // the equations as they were when last taken, what each one's multiplier does to every body,
            // and the multipliers
            let mut taken: Option<(Vec<Row>, Vec<f64>, PsdFactor)> = None;
            let mut pushed: Vec<f64> = Vec::new();
            let mut last = f64::INFINITY;
            for round in 0..=ROUNDS {
                for (i, d) in d.iter().enumerate() {
                    Live::put(&mut y, &self.guess, i, *d).ok()?;
                }
                let rows = self.holding(&y, &against);
                let off = rows.iter().map(|r| r.phi.abs()).fold(0.0, f64::max);
                if (off < HELD && (round > 0 || !stands)) || round == ROUNDS {
                    last = off;
                    break;
                }
                let phi: Vec<f64> = rows.iter().map(|r| r.phi).collect();
                // the first ones do for a small move; after a large one the joints point elsewhere
                if taken.as_ref().is_none_or(|t| t.0.len() != rows.len()) || !(off < 0.1 * last) {
                    taken = Some(self.pushes(heavy, rows)?);
                }
                last = off;
                let (rows, ways, factor) = taken.as_ref()?;
                // how far off they are where the bodies go on their own, as the equations are taken
                let away = |r: &Row| -> f64 {
                    r.blocks()
                        .filter_map(|(i, l, a)| Some((free.get(*i)?, d.get(*i)?, l, a)))
                        .map(|(f, d, l, a)| {
                            let (x, t) = halves(std::array::from_fn(|k| f.get(k).zip(d.get(k)).map_or(0.0, |(f, d)| f - d)));
                            l.dot(x) + a.dot(t)
                        })
                        .sum()
                };
                let off: Vec<f64> = rows.iter().zip(&phi).map(|(r, phi)| phi + away(r)).collect();
                pushed = factor.solve(&off)?;
                d = free.to_vec();
                for (d, ways) in d.iter_mut().flatten().zip(ways.chunks_exact(rows.len().max(1))) {
                    *d -= ways.iter().zip(&pushed).map(|(w, p)| w * p).sum::<f64>();
                }
            }
            if !(last < NEAR) {
                return None;
            }
            // A stop only pushes: one that would hold its value back lets go, and one a value went
            // past takes hold.
            let kin = self.system.kinematics(&y);
            let first = pushed.len().saturating_sub(against.len());
            let pulls = against.iter().zip(pushed.iter().skip(first)).filter(|((_, upper), p)| if *upper { **p < 0.0 } else { **p > 0.0 });
            let mut next: BTreeSet<(usize, bool)> = against.clone();
            for (stop, _) in pulls {
                next.remove(stop);
            }
            let some_let_go = next.len() < against.len();
            for (k, &(i, lo, hi)) in self.system.stops.iter().enumerate() {
                let phi = self.system.coord_row(&kin, &y, i).phi;
                let (eps_lo, eps_hi) = stop_band(lo, hi);
                let slack = 2.0 * HELD;
                if phi > hi + eps_hi + slack {
                    next.insert((k, true));
                } else if phi < lo - eps_lo - slack {
                    next.insert((k, false));
                }
            }
            if change >= CHANGES || (!some_let_go && next == against) {
                return Some((y, against));
            }
            against = next;
        }
        None
    }

    /// What a multiplier of each equation does to every body (six rows a body, a number for each
    /// equation), and what all of them do to each other.
    fn pushes(&self, heavy: &Heavy, rows: Vec<Row>) -> Option<(Vec<Row>, Vec<f64>, PsdFactor)> {
        let n = rows.len();
        if n == 0 {
            return Some((rows, Vec::new(), PsdFactor::new(Sym::zeros(0), RANK_TOL)?));
        }
        // where equation `r` takes hold of body `i`: the row of each of its six numbers
        let holds = |r: &Row| -> Vec<(usize, f64)> { r.blocks().flat_map(|(i, l, a)| (6 * i..).zip(six(*l, *a))).collect() };
        let mut f = vec![0.0; 6 * self.system.bodies.len() * n];
        for (r, row) in rows.iter().enumerate() {
            for (at, v) in holds(row) {
                *f.get_mut(at * n + r)? += v;
            }
        }
        let ways = heavy.moves_all(&f, n)?;
        let mut s = Sym::zeros(n);
        for (r, row) in rows.iter().enumerate() {
            // both halves are the same
            let mut sum = vec![0.0; r + 1];
            for (at, v) in holds(row) {
                sum.iter_mut().zip(ways.get(at * n..(at + 1) * n)?).for_each(|(s, w)| *s += v * w);
            }
            for (c, sum) in sum.into_iter().enumerate() {
                s.set(r, c, sum);
                s.set(c, r, sum);
            }
        }
        let factor = PsdFactor::new(s, RANK_TOL)?;
        Some((rows, ways, factor))
    }

    /// Runs one step with what gives way between the bodies, asked for at [`Live::guess`]. When they go
    /// too fast for their joints to be held they lose their way: they stand still for the step but for what pushes
    /// them now. On an error it stays where it was.
    pub fn step(&mut self, gives: &[Give]) -> Result<()> {
        let singular = DynamicsError::Singular { time: self.time };
        let n = self.system.bodies.len();
        let (heavy, push) = self.heavy(gives).ok_or(singular.clone())?;
        let free = heavy.moves(&push).ok_or(singular.clone())?;
        let mut done = self.joined(&heavy, &free, &free);
        let lost = done.is_none();
        if lost {
            let back: Vec<Six> = (0..n).map(|i| self.moved(&self.guess, i).map(|d| -d)).collect();
            done = heavy.moves(&self.stopped(&push)).and_then(|free| self.joined(&heavy, &free, &back));
        }
        // where it was, its joints held
        let (end, against) = done.unwrap_or_else(|| (self.y.clone(), self.against.clone()));
        if !end.iter().all(|x| x.is_finite() && x.abs() < MAX_MAGNITUDE) {
            return Err(DynamicsError::Diverged { time: self.time });
        }
        // Stopped short, it goes on from its speed alone.
        let knocked = lost || against.iter().any(|a| !self.against.contains(a));
        let moved: Vec<Six> = (0..n).map(|i| self.moved(&end, i)).collect();
        let speeds: Vec<Six> = (0..n).map(|i| six(v3(&self.y, i * STRIDE + 7), v3(&self.y, i * STRIDE + 10))).collect();
        let mut y = end;
        for (i, d) in moved.iter().enumerate() {
            let v = if knocked { Some(d.map(|d| d / self.step)) } else { self.speed_after(i, d) };
            let (v, w) = halves(v.unwrap_or_default());
            put3(&mut y, i * STRIDE + 7, v);
            put3(&mut y, i * STRIDE + 10, w);
        }
        self.system.resync(&mut y);
        self.y = y;
        self.time += self.step;
        self.against = against;
        self.before = (!knocked).then_some(Before { moved, speeds });
        self.aim()
    }
}

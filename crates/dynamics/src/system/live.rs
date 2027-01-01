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
use crate::linalg::{Below, NearDiagonal, PsdFactor, dot_below};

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
/// mN·mm, about its center of mass, world), and by how much less for each move and turn (mm, rad)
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

/// The bodies an equation holds, and how it goes with the moves and turns of each.
fn holds(r: &Row) -> Vec<(usize, Six)> {
    r.blocks().map(|(b, l, a)| (*b, six(*l, *a))).collect()
}

/// The bodies' mass and what gives way between them.
struct Heavy {
    /// Where each body comes in it: those far out first, the one with the most ties last, so that
    /// what is tied comes close together.
    place: Vec<usize>,
    factor: NearDiagonal,
}

impl Heavy {
    /// The sum of `blocks`, each of the forces on one body (row) for the moves of another (column).
    fn new(bodies: usize, blocks: &[(usize, usize, [Six; 6])]) -> Option<Heavy> {
        let mut ties = vec![BTreeSet::new(); bodies];
        for (a, b, _) in blocks {
            ties.get_mut(*a)?.insert(*b);
            ties.get_mut(*b)?.insert(*a);
        }
        let mut most: Vec<usize> = (0..bodies).collect();
        most.sort_by_key(|b| std::cmp::Reverse(ties.get(*b).map_or(0, BTreeSet::len)));
        let (mut found, mut done, mut place) = (Vec::new(), 0, vec![usize::MAX; bodies]);
        for first in most {
            let mut next = vec![first];
            loop {
                for b in next {
                    let place = place.get_mut(b)?;
                    if *place == usize::MAX {
                        found.push(b);
                        *place = bodies - found.len();
                    }
                }
                let Some(b) = found.get(done) else { break };
                next = ties.get(*b)?.iter().copied().collect();
                done += 1;
            }
        }
        let mut rows: Vec<Below> = vec![Below::default(); 6 * bodies];
        for (ties, p) in ties.iter().zip(&place) {
            let first = ties.iter().filter_map(|b| place.get(*b)).fold(*p, |a, b| a.min(*b));
            for r in 6 * p..6 * (p + 1) {
                *rows.get_mut(r)? = (6 * first, vec![0.0; r + 1 - 6 * first]);
            }
        }
        for (a, b, block) in blocks {
            let (a, b) = (*place.get(*a)?, *place.get(*b)?);
            for (r, row) in (6 * a..).zip(block) {
                for (c, v) in (6 * b..).zip(row) {
                    // both halves are the same: what is not is rounding
                    let (first, to) = rows.get_mut(r.max(c))?;
                    *to.get_mut(r.min(c) - *first)? += if r == c { *v } else { 0.5 * v };
                }
            }
        }
        Some(Heavy { place, factor: NearDiagonal::new(rows)? })
    }

    /// The moves the forces `f` make.
    fn moves(&self, f: &[Six]) -> Option<Vec<Six>> {
        let mut b = vec![[0.0; 6]; f.len()];
        for (p, f) in self.place.iter().zip(f) {
            *b.get_mut(*p)? = *f;
        }
        let d = self.factor.solve(b.into_flattened())?;
        let d: &[Six] = d.as_chunks().0;
        self.place.iter().map(|p| d.get(*p).copied()).collect()
    }

    /// Half of what a force on each of these bodies does: two such halves multiplied are the work the one's
    /// force does along the other's moves.
    fn half(&self, on: &[(usize, Six)]) -> Option<Below> {
        let at = |b: &usize| self.place.get(*b).copied();
        let first = on.iter().filter_map(|(b, _)| at(b)).min().unwrap_or(self.place.len());
        let mut f = vec![[0.0; 6]; self.place.len() - first];
        for (b, six) in on {
            more(f.get_mut(at(b)? - first)?, six, 1.0);
        }
        self.factor.down((6 * first, f.into_flattened()))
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

    /// Seconds in a step.
    pub fn step_size(&self) -> f64 {
        self.step
    }
    /// The mass of all its bodies (kg), and what they weigh (mN).
    pub fn weight(&self) -> (f64, f64) {
        let mass = self.system.bodies.iter().map(|b| b.mass).sum::<f64>();
        (mass, mass * self.system.gravity.len())
    }
    /// It goes on from its speed alone, as after a knock: what is about to hold a body does so all at once.
    pub fn knock(&mut self) -> Result<()> {
        self.before = None;
        self.aim()
    }
    /// Joint spring `k` of the model, in its order, is at rest at `value` from now on.
    pub fn rest(&mut self, k: usize, value: f64) {
        if let Some(s) = self.system.springs.get_mut(k) {
            s.3 = value;
        }
    }

    fn places(y: &[f64], bodies: usize) -> Vec<(Vec3, Quat)> {
        (0..bodies).map(|i| (v3(y, i * STRIDE), quat(y, i * STRIDE + 3))).collect()
    }
    /// Where each body's center of mass is, and its axes.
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
        let (kin, mut out) = (s.kinematics(y), self.read(y));
        for (joint, dof, turned) in s.turned(&kin, y) {
            if let Some(v) = out.get_mut(joint).and_then(|q| q.get_mut(dof)) {
                *v = turned;
            }
        }
        out
    }

    fn read(&self, y: &[f64]) -> Vec<Vec<f64>> {
        let kin = self.system.kinematics(y);
        let of = |j: &JointConst| joint_values(j.kind, &System::marker_world(&kin, &j.a), &System::marker_world(&kin, &j.b)).0;
        self.system.joints.iter().map(of).collect()
    }
    /// The same with the bodies at `poses`, each angle within half a turn.
    pub fn values_at(&self, poses: &[(Vec3, Quat)]) -> Vec<Vec<f64>> {
        let mut y = self.y.clone();
        for ((x, q), at) in poses.iter().zip(y.chunks_mut(STRIDE)) {
            put3(at, 0, *x);
            put_quat(at, 3, *q);
        }
        self.read(&y)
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
            let sides = holds(&row);
            let rate: f64 = sides.iter().map(|(b, w)| self.on_course(*b).map_or(0.0, |v| w.iter().zip(&v).map(|(w, v)| w * v).sum())).sum();
            for (a, w) in &sides {
                more(push.get_mut(*a)?, w, -k * (row.phi - rest) - c * rate);
                for (b, u) in &sides {
                    blocks.push((*a, *b, w.map(|w| u.map(|u| w * u * (k + c * quick)))));
                }
            }
        }
        Some((Heavy::new(n, &blocks)?, push))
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
            // the equations as they were when last taken, what their multipliers do to each other, and the
            // multipliers
            let mut taken: Option<(Vec<Row>, PsdFactor)> = None;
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
                    let does = Live::pushes(heavy, &rows)?;
                    taken = Some((rows, does));
                }
                last = off;
                let (rows, factor) = taken.as_ref()?;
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
                let mut f = vec![[0.0; 6]; free.len()];
                for (r, p) in rows.iter().zip(&pushed) {
                    for (b, six) in holds(r) {
                        more(f.get_mut(b)?, &six, -p);
                    }
                }
                d = heavy.moves(&f)?;
                d.iter_mut().zip(free).for_each(|(d, free)| more(d, free, 1.0));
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

    /// What a multiplier of each equation does to all of them, through the bodies.
    fn pushes(heavy: &Heavy, rows: &[Row]) -> Option<PsdFactor> {
        let halves: Vec<Below> = rows.iter().map(|r| heavy.half(&holds(r))).collect::<Option<_>>()?;
        let mut s = Sym::zeros(rows.len());
        for (r, a) in halves.iter().enumerate() {
            for (c, b) in halves.iter().enumerate().take(r + 1) {
                let v = dot_below(a, b);
                s.set(r, c, v);
                s.set(c, r, v);
            }
        }
        PsdFactor::new(s, RANK_TOL)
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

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
//! solved with the joints, not handed over a step late. The joints hold at the end of every step.
//!
//! What pushes only so hard is solved with them too, each with its limit ([`crate::limits`]): a stop and
//! the floor only push, a joint that holds ([`Live::hold`]) does so up to what it carries, and a corner on
//! the floor stays where it stands for as long as friction carries the pull there ([`Live::step_on`]).

use std::collections::BTreeMap;
use std::sync::Arc;

use super::hung::{Hung, Order, Six, Sixes, holds, more};
use super::*;
use crate::Floor;
use crate::limits::{Limit, within};
use crate::linalg::{Sym, dot};

/// The joint error a step ends with (mm, or radians times mm).
const HELD: f64 = 1e-7;
/// The most a step may be off to be taken at all.
const NEAR: f64 = 1e-4;
/// Rounds a step takes at most to bring the joints together.
const ROUNDS: usize = 12;
/// What is past its limit at the start of a step comes back a third of the way in this many seconds: at
/// once, it would be thrown.
const EASES: f64 = 0.1;
/// How far a joint that holds gives when it carries all it can (rad, and a hundredth of that in mm where it
/// slides), and how far the whole weight on one corner presses it into the floor (mm): next to nothing, but
/// four feet then share a weight in only one way. Much more, and it would ring.
const GIVES: f64 = 1e-5;
pub(crate) const SINKS: f64 = 1e-4;
/// The same for what has none of its own, as a share of how far the push would move the bodies if nothing held them.
const LEAST: f64 = 1e-9;
/// An equation that goes less than this far of that with all the others held says the same as they do.
const SAME: f64 = 1e-10;
/// A corner this much deeper in the floor than those that hold its body up is held up too (mm): of a round
/// foot's many it takes only a few. It is one of them until it is this far over the floor.
const BITES: f64 = 1e-3;
const LEAVES: f64 = 0.05;

/// What a part that gives way does in one step to the two bodies that hold it (`None`: the
/// ground), were they after it where [`Live::guess`] has them: the force and torque on each (mN,
/// mN·mm, about its center of mass, world), and by how much less for each move and turn (mm, rad)
/// of either from there: `stiff[a][b]` is what a move of hold `b` takes from hold `a`. Its own mass
/// is in both.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Give {
    pub bodies: [Option<usize>; 2],
    pub force: [Six; 2],
    pub stiff: [[Sixes; 2]; 2],
}

/// How every body went in the step before, and its speeds at its start.
struct Before {
    moved: Vec<Six>,
    speeds: Vec<Six>,
}

/// A joint that holds.
struct Hold {
    on: Held,
    /// Where it was held in the last step.
    was: Held,
    /// What it holds against without giving way (mN·mm, or mN where it slides), for each of its axes: what pushes its
    /// value back, and what pushes it forward.
    most: [[f64; 2]; 3],
    /// Pushed this far aside (rad, or mm) it pushes back by as much again.
    bends: f64,
    /// Pushed aside it comes back a third of the way in this many seconds.
    eases: f64,
}
impl Hold {
    fn strongest(&self) -> f64 {
        self.most.iter().flatten().copied().fold(0.0, f64::max)
    }
}
/// The joint value that is held, and where; or the ball joint, and how its second side is turned from its
/// first.
#[derive(Clone, Copy)]
enum Held {
    Value(usize, f64),
    Ball(usize, Quat),
}

/// What pushes only so hard.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Which {
    /// This stop at its upper bound, or its lower.
    Stop(usize, bool),
    /// This hold; a ball joint's about each of three axes.
    Hold(usize, usize),
    /// This corner of this body of the floor's.
    Corner(usize, usize),
}
/// How hard each pushes: a corner up, and along x and y.
type Pushes = BTreeMap<Which, [f64; 3]>;

/// The equations of what pushes only so hard.
#[derive(Default)]
struct Limited {
    rows: Vec<Row>,
    limits: Vec<Limit>,
    /// How far each gives for what it pushes.
    gives: Vec<f64>,
}

/// What stays the same while one step is worked out.
struct Plan<'a> {
    order: &'a Arc<Order>,
    /// The bodies' mass and what gives way between them, as `order` has it.
    weighs: Vec<Sixes>,
    floor: Option<&'a Floor>,
    /// The bodies now.
    now: Vec<Kin>,
    /// Where each hold has its joint at the end of the step.
    aims: Vec<Held>,
}

/// The equations as they were when last taken.
struct Taken {
    /// The bodies on their joints, and how many ways they have to go.
    hung: Hung,
    ways: usize,
    rows: Vec<Row>,
    others: Vec<Other>,
    limited: Vec<Row>,
    limits: Vec<Limit>,
    /// How far each of those with limits is let give for what it pushes.
    gives: Vec<f64>,
    /// How each of those with limits goes with the ways the others leave, a row each, and what they then do to each other.
    halves: Vec<f64>,
    does: Sym,
}

/// An equation by which nothing hangs.
struct Other {
    row: usize,
    /// The way it goes that those before it do not.
    way: Vec<f64>,
    /// How far it goes with the way of each of those before it, and with its own.
    goes: Vec<f64>,
}

/// A model run step by step.
pub struct Live {
    system: System,
    /// The bodies as they hang on each other, and those that were tied then.
    order: Option<(Vec<(usize, usize)>, Arc<Order>)>,
    /// The flat state now.
    y: Vec<f64>,
    /// The bodies where they would be after the next step on their own.
    guess: Vec<f64>,
    time: f64,
    step: f64,
    before: Option<Before>,
    /// Something was stopped short in the last step.
    knocked: bool,
    holds: Vec<Hold>,
    /// What pushed in the last step.
    pushes: Pushes,
}

fn six(l: Vec3, a: Vec3) -> Six {
    [l.x, l.y, l.z, a.x, a.y, a.z]
}
fn halves([a, b, c, d, e, f]: Six) -> (Vec3, Vec3) {
    (Vec3::new(a, b, c), Vec3::new(d, e, f))
}
/// What an equation's turned and moved bodies make of these moves.
fn along(r: &Row, d: &[Six]) -> f64 {
    holds(r).map(|(b, six)| d.get(b).map_or(0.0, |d| six.iter().zip(d).map(|(s, d)| s * d).sum())).sum()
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
        let mut live = Live {
            guess: y.clone(),
            system,
            order: None,
            y,
            time: 0.0,
            step,
            before: None,
            knocked: false,
            holds: Vec::new(),
            pushes: Pushes::new(),
        };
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

    /// From now on joint value `at` holds where it is, against as much as `most` (mN·mm, or mN where it slides).
    /// What pushes harder moves it, and has as much again to push against for every `bends` (rad, or mm) it is
    /// aside: of several joints in a row all bend, not the weakest alone. Let go, it comes back a third of the way in
    /// `eases` seconds. A ball joint holds about all three axes, whichever value is said. Returns its place among the
    /// holds, for [`Live::hold_to`].
    pub fn hold(&mut self, at: Coord, most: f64, bends: f64, eases: f64) -> Result<usize> {
        if ![most, bends, eases].iter().all(|v| *v > 0.0 && v.is_finite()) {
            return Err(DynamicsError::InvalidModel("a joint holds against something, and comes back in some time".into()));
        }
        let wrong = || DynamicsError::InvalidModel(format!("joint {} has no value {} to hold", at.joint, at.dof));
        let kind = self.system.joints.get(at.joint).ok_or_else(wrong)?.kind;
        let on = if kind == JointKind::Ball {
            Held::Ball(at.joint, self.system.ball(&self.system.kinematics(&self.y), at.joint).ok_or_else(wrong)?)
        } else {
            let found = self.system.coords.iter().position(|c| c.joint == at.joint && value_dof(kind, c.kind) == Some(at.dof));
            let i = match found {
                Some(i) => i,
                None => {
                    // only slides can be missing: every angle is counted from the start
                    let ways = [CoordKind::Along(0), CoordKind::Along(1), CoordKind::Along(2)];
                    let way = ways
                        .into_iter()
                        .filter(|w| kind == JointKind::Planar || *w == CoordKind::Along(2))
                        .find(|w| value_dof(kind, *w) == Some(at.dof));
                    let end = self.system.work_base();
                    self.system.coords.push(CoordConst { joint: at.joint, kind: way.ok_or_else(wrong)? });
                    self.y.insert(end, 0.0);
                    self.guess.insert(end, 0.0);
                    self.system.resync(&mut self.y);
                    self.system.coords.len() - 1
                }
            };
            Held::Value(i, self.value(i))
        };
        self.holds.push(Hold { on, was: on, most: [[most; 2]; 3], bends, eases });
        let k = self.holds.len() - 1;
        let axes = if matches!(on, Held::Ball(..)) { 3 } else { 1 };
        self.pushes.extend((0..axes).map(|axis| (Which::Hold(k, axis), [0.0; 3])));
        Ok(k)
    }
    /// Hold `k` holds against no more than this from now on, as [`Model::foot`] has it: for its joint's value, or for each
    /// axis of a ball joint, what pushes it back and what pushes it forward.
    pub fn hold_less(&mut self, k: usize, most: &[[f64; 2]]) {
        let Some(h) = self.holds.get_mut(k) else { return };
        for (had, most) in h.most.iter_mut().flatten().zip(most.iter().flatten()).filter(|(_, most)| **most > 0.0) {
            *had = had.min(*most);
        }
    }
    /// Hold `k` holds at `to` from now on: its joint's value, or a ball joint's three. The joint goes there in one
    /// step if it is strong enough; on a longer way it is to be told every step.
    pub fn hold_to(&mut self, k: usize, to: &[f64]) {
        match (self.holds.get_mut(k).map(|h| &mut h.on), to) {
            (Some(Held::Value(_, rest)), [to]) => *rest = *to,
            (Some(Held::Ball(_, rest)), [x, y, z]) => *rest = Quat::from_rotation_vector(Vec3::new(*x, *y, *z)),
            _ => {}
        }
    }
    /// Tracked value `i` now.
    fn value(&self, i: usize) -> f64 {
        self.y.get(self.system.coord_base() + i).copied().unwrap_or(0.0)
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

    /// The bodies as they hang on each other, tied by these: the same from step to step while the same ones are.
    fn order(&mut self, gives: &[Give]) -> Option<Arc<Order>> {
        let s = &self.system;
        let sides = |j: &JointConst| [j.a.body, j.b.body];
        // a joint's own spring ties its bodies, and so does what holds it
        let held = self.holds.iter().filter_map(|h| match h.on {
            Held::Value(i, _) => Some(s.coords.get(i)?.joint),
            Held::Ball(joint, _) => Some(joint),
        });
        let sprung = s.springs.iter().filter_map(|(i, ..)| Some(s.coords.get(*i)?.joint)).chain(held);
        let pairs = gives.iter().map(|g| g.bodies).chain(sprung.filter_map(|j| s.joints.get(j).map(sides)));
        let ties: Vec<(usize, usize)> = pairs.filter_map(|[a, b]| Some((a?, b?))).filter(|(a, b)| *a.max(b) < s.bodies.len()).collect();
        if let Some((_, order)) = self.order.as_ref().filter(|(had, _)| *had == ties) {
            return Some(order.clone());
        }
        let joints: Vec<_> = s.joints.iter().map(|j| (sides(j), j.kind.equations())).collect();
        let order = Arc::new(Order::new(s.bodies.len(), &joints, &ties)?);
        self.order = Some((ties, order.clone()));
        Some(order)
    }

    /// The mass of the bodies over the step with what gives way between them, and what pushes
    /// them off their own way.
    fn weighs(&self, order: &Order, gives: &[Give]) -> Option<(Vec<Sixes>, Vec<Six>)> {
        let s = &self.system;
        let n = s.bodies.len();
        let kin = s.kinematics(&self.guess);
        let (falls, quick) = self.rule();
        let (mut push, mut all) = (vec![[0.0; 6]; n], order.nothing());
        for (i, (b, k)) in s.bodies.iter().zip(&kin).enumerate() {
            let turned = k.rot.mul(&b.inertia).mul(&k.rot.transpose());
            for (r, row) in all.get_mut(order.at(i, i)?)?.iter_mut().enumerate() {
                for (c, v) in row.iter_mut().enumerate() {
                    *v = match (r.checked_sub(3), c.checked_sub(3)) {
                        (None, None) if r == c => b.mass / falls,
                        (Some(r), Some(c)) => turned.0.get(r).and_then(|t| t.get(c)).copied().unwrap_or(0.0) / falls,
                        _ => 0.0,
                    };
                }
            }
        }
        for g in gives {
            for ((a, force), stiff) in g.bodies.iter().zip(&g.force).zip(&g.stiff) {
                let Some(a) = a.filter(|a| *a < n) else { continue };
                more(push.get_mut(a)?, force, 1.0);
                for (b, k) in g.bodies.iter().zip(stiff) {
                    if let Some(to) = b.and_then(|b| order.at(a, b)).and_then(|at| all.get_mut(at)) {
                        to.iter_mut().zip(k).for_each(|(to, k)| more(to, k, 1.0));
                    }
                }
            }
        }
        let rate =
            |row: &Row| -> f64 { holds(row).map(|(b, w)| self.on_course(b).map_or(0.0, |v| w.iter().zip(&v).map(|(w, v)| w * v).sum())).sum() };
        // A joint's own spring and damper, as its value and rate will be after the step: the row of its value
        // from where the spring is at rest, and how strong both are.
        let own = s.springs.iter().map(|(i, k, c, rest)| {
            let mut r = s.coord_row(&kin, &self.guess, *i);
            r.phi -= rest;
            (r, 0.0, *k, *c)
        });
        // what holds is a spring too, and as slow as it comes back; where it is held may go along
        let held = self.holds.iter().flat_map(|h| {
            let value = if let Held::Value(i, _) = h.on { Some(s.coord_row(&kin, &self.guess, i)) } else { None };
            let [phi, was] = [h.on, h.was].map(|on| self.aside(&kin, on, |_| value.as_ref().map_or(0.0, |r| r.phi)));
            let rows = phi.into_iter().zip(was).enumerate().filter_map(|(axis, (phi, was))| {
                let row = match h.on {
                    Held::Value(..) => value.clone().filter(|_| axis == 0)?,
                    Held::Ball(joint, _) => s.ball_row(&kin, joint, axis, 0.0)?,
                };
                let goes = (was - phi) / self.step;
                let [back, forward] = *h.most.get(axis)?;
                let k = if phi + h.eases * (rate(&row) - goes) > 0.0 { forward } else { back } / h.bends;
                Some((Row { phi, ..row }, goes, k, k * h.eases))
            });
            rows.collect::<Vec<_>>()
        });
        for (row, goes, k, c) in own.chain(held) {
            let rate = rate(&row);
            for (a, w) in holds(&row) {
                more(push.get_mut(a)?, &w, -k * row.phi - c * (rate - goes));
                for (b, u) in holds(&row) {
                    if let Some(to) = order.at(a, b).and_then(|at| all.get_mut(at)) {
                        to.iter_mut().zip(w).for_each(|(to, w)| more(to, &u, w * (k + c * quick)));
                    }
                }
            }
        }
        Some((all, push))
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

    /// How far a joint is from where it is held: its value, of those `value` gives, or a ball joint's turn about each axis.
    fn aside(&self, kin: &[Kin], on: Held, value: impl Fn(usize) -> f64) -> [f64; 3] {
        match on {
            Held::Value(i, rest) => [value(i) - rest, 0.0, 0.0],
            Held::Ball(joint, rest) => {
                let off = self.system.ball(kin, joint).map_or(Vec3::ZERO, |q| q.compose(rest.conjugate()).rotation_vector());
                [off.x, off.y, off.z]
            }
        }
    }
    /// Where each hold has its joint at the end of the step: where it is held then, and as far aside as it is now but
    /// for some of the way back, and for how far it gives.
    fn aims(&self, now: &[Kin]) -> Vec<Held> {
        let aim = |(k, h): (usize, &Hold)| {
            let left = h.eases / (h.eases + self.step);
            let mut aside = self.aside(now, h.was, |i| self.value(i));
            for (axis, aside) in aside.iter_mut().enumerate() {
                *aside = (*aside - self.pushed(Which::Hold(k, axis)) * self.gives(h) / h.strongest()) * left;
            }
            let [x, y, z] = aside;
            match h.on {
                Held::Value(i, rest) => Held::Value(i, rest + x),
                Held::Ball(joint, rest) => Held::Ball(joint, Quat::from_rotation_vector(Vec3::new(x, y, z)).compose(rest)),
            }
        };
        self.holds.iter().enumerate().map(aim).collect()
    }
    /// How far a hold gives when it carries all it can.
    fn gives(&self, h: &Hold) -> f64 {
        if self.slides(h) { 100.0 * GIVES } else { GIVES }
    }
    fn slides(&self, h: &Hold) -> bool {
        matches!(h.on, Held::Value(i, _) if self.system.coords.get(i).is_some_and(|c| c.kind != CoordKind::Angle))
    }
    /// How hard `which` pushed in the last step; a corner up.
    fn pushed(&self, which: Which) -> f64 {
        self.pushes.get(&which).map_or(0.0, |[p, _, _]| *p)
    }

    /// What is past its limit with the bodies there and the joints at these values, and not in `with`, comes into it.
    /// Says whether anything did.
    fn past(&self, kin: &[Kin], values: &[Row], plan: &Plan, with: &mut Pushes) -> bool {
        let mut more = false;
        for (k, &(i, lo, hi)) in self.system.stops.iter().enumerate() {
            let Some(phi) = values.get(i).map(|r| r.phi) else { continue };
            let (eps_lo, eps_hi) = stop_band(lo, hi);
            let slack = 2.0 * HELD;
            let upper = if phi > hi + eps_hi + slack {
                true
            } else if phi < lo - eps_lo - slack {
                false
            } else {
                continue;
            };
            // never both ends of one
            if !with.contains_key(&Which::Stop(k, upper)) {
                with.remove(&Which::Stop(k, !upper));
                with.insert(Which::Stop(k, upper), [0.0; 3]);
                more = true;
            }
        }
        let Some(floor) = plan.floor else { return more };
        for (b, (body, corners, far)) in floor.bodies.iter().enumerate() {
            let Some(k) = kin.get(*body).filter(|k| k.x.z - far < floor.height - BITES) else { continue };
            let held = with.range(Which::Corner(b, 0)..Which::Corner(b + 1, 0));
            let sunk = BITES + held.map(|(_, p)| p.first().copied().unwrap_or(0.0)).fold(0.0, f64::max) * floor.gives();
            let under = |(c, at): (usize, &Vec3)| {
                let at = k.x + k.rot.mul_vec(*at);
                (floor.height - at.z > sunk).then_some((c, at))
            };
            let under: Vec<(usize, Vec3)> = corners.iter().enumerate().filter_map(under).collect();
            // the deepest, and the one furthest from it: what still lies too deep then is for the next round
            let Some(deepest) = under.iter().min_by(|a, b| a.1.z.total_cmp(&b.1.z)) else { continue };
            let other = under.iter().max_by(|a, b| a.1.dist(deepest.1).total_cmp(&b.1.dist(deepest.1)));
            for (c, _) in other.into_iter().chain([deepest]) {
                with.entry(Which::Corner(b, *c)).or_insert_with(|| {
                    more = true;
                    [0.0; 3]
                });
            }
        }
        more
    }

    /// The equations of what is in `with`, the bodies being there and the joints at these values.
    fn limited(&self, kin: &[Kin], values: &[Row], plan: &Plan, with: &Pushes) -> Limited {
        let n = with.keys().map(|w| w.equations()).sum();
        let mut out = Limited { rows: Vec::with_capacity(n), limits: Vec::with_capacity(n), gives: Vec::with_capacity(n) };
        for which in with.keys() {
            let first = out.rows.len();
            if self.limit(kin, values, plan, *which, &mut out).is_none() {
                // nothing of this name pushes nothing
                out.rows.truncate(first);
                (0..which.equations()).for_each(|_| out.rows.push(Row::new(None, None, 0.0, 0.0)));
                out.limits.resize(out.rows.len(), Limit::Between(0.0, 0.0));
                out.gives.resize(out.rows.len(), 0.0);
            }
        }
        out
    }

    fn limit(&self, kin: &[Kin], values: &[Row], plan: &Plan, which: Which, out: &mut Limited) -> Option<()> {
        let s = &self.system;
        // what is past its limit now is let come back
        let back = |past: f64| past.max(0.0) * EASES / (EASES + self.step);
        let only = Limit::Between(0.0, f64::INFINITY);
        match which {
            Which::Stop(k, upper) => {
                let &(i, lo, hi) = s.stops.get(k)?;
                let (way, bound) = if upper { (1.0, hi) } else { (-1.0, lo) };
                let r = values.get(i)?;
                let phi = way * (r.phi - bound) - back(way * (self.value(i) - bound));
                out.add(Row::new(scaled(r.a, way), scaled(r.b, way), phi, 0.0), only, 0.0);
            }
            Which::Hold(k, axis) => {
                let hold = self.holds.get(k)?;
                let [back, forward] = *hold.most.get(axis)?;
                let to = *plan.aims.get(k)?;
                let row = match to {
                    Held::Value(i, _) => values.get(i)?.clone(),
                    Held::Ball(joint, _) => s.ball_row(kin, joint, axis, 0.0)?,
                };
                let phi = *self.aside(kin, to, |i| values.get(i).map_or(0.0, |r| r.phi)).get(axis)?;
                out.add(Row { phi, ..row }, Limit::Between(-back, forward), self.gives(hold) / hold.strongest());
            }
            Which::Corner(b, c) => {
                let floor = plan.floor?;
                let (body, corners, _) = floor.bodies.get(b)?;
                let corner = *corners.get(c)?;
                let (now, k) = (plan.now.get(*body)?, kin.get(*body)?);
                let (was, arm) = (now.x + now.rot.mul_vec(corner), k.rot.mul_vec(corner));
                let at = k.x + arm;
                let grip = floor.grips.get(&(b, c)).copied().unwrap_or(was);
                let along = |e: Vec3, phi: f64| Row::new(Some((*body, e, arm.cross(e))), None, phi, 0.0);
                let (first, gives) = (out.rows.len(), floor.gives());
                out.add(along(-Vec3::Z, floor.height - at.z - back(floor.height - was.z - gives * self.pushed(which))), only, gives);
                out.add(along(Vec3::X, at.x - grip.x), Limit::Rubs(first, floor.friction), gives);
                out.add(along(Vec3::Y, at.y - grip.y), Limit::RubsToo, gives);
            }
        }
        Some(())
    }

    /// Where every body is after the step, and what pushed it there, were `push` what pushes it off its own way.
    /// It is looked for from `start`, or from where it goes on its own, and is nothing when the joints cannot be
    /// brought together from there.
    fn joined(&self, plan: &Plan, push: &[Six], start: Option<Vec<Six>>) -> Option<(Vec<f64>, Pushes)> {
        let s = &self.system;
        let mut with = self.pushes.clone();
        // where they are now the joints hold, which says nothing of where they go
        let stands = start.is_some();
        let mut d = start.unwrap_or_else(|| vec![[0.0; 6]; push.len()]);
        let mut y = self.guess.clone();
        let mut taken: Option<Taken> = None;
        let (mut last, mut unmet) = (f64::INFINITY, 0.0);
        for round in 0..=ROUNDS {
            for (i, d) in d.iter().enumerate() {
                Live::put(&mut y, &self.guess, i, *d).ok()?;
            }
            let kin = s.kinematics(&y);
            let values: Vec<Row> = (0..s.coords.len()).map(|i| s.coord_row(&kin, &y, i)).collect();
            let more_push = (round > 0 || !stands) && self.past(&kin, &values, plan, &mut with);
            let none = || Row::new(None, None, 0.0, 0.0);
            let rows = s.lasting_rows(&kin, self.time + self.step, |i| values.get(i).cloned().unwrap_or_else(none));
            let limited = self.limited(&kin, &values, plan, &with);
            let pushes: Vec<f64> = with.iter().flat_map(|(w, p)| p.iter().copied().take(w.equations())).collect();
            let apart = rows.iter().map(|r| r.phi.abs()).fold(0.0, f64::max);
            let pushed = limited.left(&pushes, taken.as_ref());
            let off = apart.max(pushed);
            // the first round does not ask yet what pushes; what pushes and could not be brought closer is not tried again
            let done = apart < HELD && pushed < HELD.max(2.0 * unmet);
            if (done && round > 0 && !more_push) || round == ROUNDS {
                last = apart;
                break;
            }
            // the first ones do for a small move; after a large one the joints point elsewhere
            let same = |t: &Taken| !more_push && t.rows.len() == rows.len();
            let phi = (phis(&rows), phis(&limited.rows));
            if !taken.as_ref().is_some_and(same) || !(off < 0.1 * last) {
                taken = Some(Taken::new(plan, rows, limited)?);
            }
            (d, unmet) = taken.as_ref()?.moves(push, &d, &phi, &mut with)?;
            last = if round == 0 { f64::INFINITY } else { off };
        }
        // what may only push and does not is not there, but for a corner that is as good as on the floor
        let near = |b: usize, c: usize| {
            let (floor, kin) = (plan.floor?, s.kinematics(&y));
            let (body, corners, _) = floor.bodies.get(b)?;
            let k = kin.get(*body)?;
            Some(k.x.z + k.rot.mul_vec(*corners.get(c)?).z < floor.height + LEAVES)
        };
        with.retain(|w, p| match *w {
            Which::Hold(..) => true,
            Which::Corner(b, c) if p[0] <= 0.0 => near(b, c) == Some(true),
            _ => p[0] > 0.0,
        });
        (last < NEAR).then_some((y, with))
    }

    /// Runs one step with what gives way between the bodies, asked for at [`Live::guess`]. When they go
    /// too fast for their joints to be held they lose their way: they stand still for the step but for what pushes
    /// them now. On an error it stays where it was.
    pub fn step(&mut self, gives: &[Give]) -> Result<()> {
        self.run(gives, None)
    }
    /// [`Live::step`] over a floor.
    pub fn step_on(&mut self, floor: &mut Floor, gives: &[Give]) -> Result<()> {
        self.run(gives, Some(floor))
    }

    fn run(&mut self, gives: &[Give], floor: Option<&mut Floor>) -> Result<()> {
        let singular = DynamicsError::Singular { time: self.time };
        let n = self.system.bodies.len();
        let order = self.order(gives).ok_or(singular.clone())?;
        let (weighs, push) = self.weighs(&order, gives).ok_or(singular)?;
        let now = self.system.kinematics(&self.y);
        let plan = Plan { order: &order, weighs, floor: floor.as_deref(), aims: self.aims(&now), now };
        let mut done = self.joined(&plan, &push, None);
        let lost = done.is_none();
        if lost {
            let back: Vec<Six> = (0..n).map(|i| self.moved(&self.guess, i).map(|d| -d)).collect();
            done = self.joined(&plan, &self.stopped(&push), Some(back));
        }
        // where it was, its joints held
        let (end, pushes) = done.unwrap_or_else(|| (self.y.clone(), self.pushes.clone()));
        if !end.iter().all(|x| x.is_finite() && x.abs() < MAX_MAGNITUDE) {
            return Err(DynamicsError::Diverged { time: self.time });
        }
        let now = plan.now;
        // Stopped short, it goes on from its speed alone; also after the next step, which takes out what is
        // left of the speed it came with.
        let knocked = lost || pushes.keys().any(|w| !self.pushes.contains_key(w));
        let moved: Vec<Six> = (0..n).map(|i| self.moved(&end, i)).collect();
        let speeds: Vec<Six> = now.iter().map(|k| six(k.v, k.w)).collect();
        let mut y = end;
        for (i, d) in moved.iter().enumerate() {
            let v = if knocked { Some(d.map(|d| d / self.step)) } else { self.speed_after(i, d) };
            let (v, w) = halves(v.unwrap_or_default());
            put3(&mut y, i * STRIDE + 7, v);
            put3(&mut y, i * STRIDE + 10, w);
        }
        self.system.resync(&mut y);
        if let Some(floor) = floor {
            let corners = pushes.iter().filter_map(|(w, p)| if let Which::Corner(b, c) = w { Some(((*b, *c), *p)) } else { None });
            floor.grip(&now, &self.system.kinematics(&y), corners);
        }
        self.y = y;
        self.time += self.step;
        self.pushes = pushes;
        self.holds.iter_mut().for_each(|h| h.was = h.on);
        self.before = (!knocked && !self.knocked).then_some(Before { moved, speeds });
        self.knocked = knocked;
        self.aim()
    }
}

fn phis(rows: &[Row]) -> Vec<f64> {
    rows.iter().map(|r| r.phi).collect()
}

impl Which {
    fn equations(self) -> usize {
        if matches!(self, Which::Corner(..)) { 3 } else { 1 }
    }
}

impl Limited {
    fn add(&mut self, row: Row, limit: Limit, gives: f64) {
        self.rows.push(row);
        self.limits.push(limit);
        self.gives.push(gives);
    }

    /// By how much the equation furthest off is so with the multipliers `x`, each within its limit: the limits and
    /// gives these were found with.
    fn left(&self, x: &[f64], taken: Option<&Taken>) -> f64 {
        let taken = taken.filter(|t| t.limits.len() == self.limits.len());
        let (limits, gives) = taken.map_or((&self.limits, &self.gives), |t| (&t.limits, &t.gives));
        let own = |i: usize| x.get(i).copied().unwrap_or(0.0);
        let off = |i: usize| self.rows.get(i).map_or(0.0, |r| r.phi) - gives.get(i).copied().unwrap_or(0.0) * own(i);
        let left = |(i, limit): (usize, &Limit)| match *limit {
            Limit::Between(least, most) if least == most => 0.0,
            Limit::Between(_, most) if own(i) >= most => -off(i),
            Limit::Between(least, _) if own(i) <= least => off(i),
            Limit::Between(..) => off(i).abs(),
            // what slides is off as far as it slid
            Limit::Rubs(on, share) => {
                let holds = (own(i) * own(i) + own(i + 1) * own(i + 1)).sqrt() < share * own(on) * (1.0 - 1e-9);
                if holds { off(i).abs().max(off(i + 1).abs()) } else { 0.0 }
            }
            Limit::RubsToo => 0.0,
        };
        limits.iter().enumerate().map(left).fold(0.0, f64::max)
    }
}

/// Takes out of `half` what goes along `way`, and says how much that is.
fn taken_out(half: &mut [f64], way: &[f64]) -> f64 {
    let k = dot(way, half);
    half.iter_mut().zip(way).for_each(|(h, w)| *h -= k * w);
    k
}

impl Taken {
    /// The equations as the bodies have them now, and what each one's multiplier does to all of them.
    fn new(plan: &Plan, rows: Vec<Row>, limited: Limited) -> Option<Taken> {
        let hung = Hung::new(plan.order, &rows, plan.weighs.clone())?;
        let ways = plan.order.ways;
        let rest: Vec<usize> = plan.order.others(rows.len()).collect();
        let n = limited.rows.len();
        let all = rest.iter().filter_map(|i| rows.get(*i)).chain(&limited.rows);
        let mut closing = hung.halves(all, rest.len() + n)?;
        let mut halves = closing.split_off(rest.len() * ways);
        // of each what goes the ways of those before it is taken out
        let mut others: Vec<Other> = Vec::with_capacity(rest.len());
        for (row, way) in rest.into_iter().zip(closing.chunks_exact_mut(ways)) {
            let mut goes: Vec<f64> = others.iter().map(|o| taken_out(way, &o.way)).collect();
            let left = dot(way, way);
            let own = if left > SAME * hung.alone(rows.get(row)?) { left.sqrt() } else { f64::INFINITY };
            goes.push(own);
            others.push(Other { row, way: way.iter().map(|v| v / own).collect(), goes });
        }
        for half in halves.chunks_exact_mut(ways) {
            others.iter().for_each(|o| _ = taken_out(half, &o.way));
        }
        let (mut limits, mut gives) = (limited.limits, limited.gives);
        let mut does = Sym::zeros(n);
        for (r, (a, row)) in halves.chunks_exact(ways).zip(&limited.rows).enumerate() {
            for (c, b) in halves.chunks_exact(ways).enumerate().take(r + 1) {
                let v = dot(a, b);
                does.set(r, c, v);
                does.set(c, r, v);
            }
            let least = LEAST * hung.alone(row);
            let give = gives.get_mut(r)?;
            *give = give.max(least);
            // what the joints leave no way to go pushes nothing
            if let Some(limit @ Limit::Between(..)) = limits.get_mut(r)
                && !(does.get(r, r) > least)
            {
                *limit = Limit::Between(0.0, 0.0);
            }
        }
        Some(Taken { hung, ways, rows, others, limited: limited.rows, limits, gives, halves, does })
    }

    /// Where the bodies go for what pushes them, which `with` is told: `push`, and the equations, off by `phi`
    /// where the bodies are now, at `d`. And by how much these are still off there.
    fn moves(&self, push: &[Six], d: &[Six], phi: &(Vec<f64>, Vec<f64>), with: &mut Pushes) -> Option<(Vec<Six>, f64)> {
        let goes: Vec<f64> = self.rows.iter().zip(&phi.0).map(|(r, phi)| along(r, d) - phi).collect();
        let joints = self.hung.off(&goes)?;
        let mut ways = self.hung.half(push, &joints)?;
        // where they go on their joints, and on from there to where the other equations are met
        let mut free = self.hung.up(&ways, Some(&joints))?;
        if !self.others.is_empty() {
            let mut back: Vec<f64> = Vec::with_capacity(self.others.len());
            for o in &self.others {
                let (own, before) = o.goes.split_last()?;
                let k = (along(self.rows.get(o.row)?, &free) - goes.get(o.row)? - dot(before, &back)) / own;
                ways.iter_mut().zip(&o.way).for_each(|(to, way)| *to -= k * way);
                back.push(k);
            }
            free = self.hung.up(&ways, Some(&joints))?;
        }
        // how far off they end with none of those with limits pushing
        let off: Vec<f64> = self.limited.iter().zip(&phi.1).map(|(r, phi)| phi - along(r, d) + along(r, &free)).collect();
        let mut x: Vec<f64> = with.iter().flat_map(|(w, p)| p.iter().copied().take(w.equations())).collect();
        let left = within(&self.does, &self.gives, &off, &self.limits, &mut x);
        for (x, half) in x.iter().zip(self.halves.chunks_exact(self.ways)) {
            ways.iter_mut().zip(half).for_each(|(to, half)| *to -= x * half);
        }
        let mut x = x.into_iter();
        for (w, p) in with.iter_mut() {
            p.iter_mut().zip(x.by_ref().take(w.equations())).for_each(|(p, x)| *p = x);
        }
        Some((self.hung.up(&ways, Some(&joints))?, left))
    }
}

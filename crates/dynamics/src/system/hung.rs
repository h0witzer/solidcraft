//! Bodies that hang on each other by joints, and where they go for what pushes them.
//!
//! On a joint a body has only the ways the joint leaves it: the rest of its moves follow from those of the body it
//! hangs on. So each body in turn, those far out first, hands on what it weighs and what pushes it to the one it
//! hangs on, but for what it gives way by itself (Featherstone's articulated bodies). What gives way between two bodies
//! that no joint joins ties them, and is handed on with it. Six moves at a time are solved, never those of all bodies at
//! once, and the joints hold whatever pushes.
//!
//! What comes out is written in the ways all bodies have of their own, each measured so that it weighs 1. How far an
//! equation goes with each of them is its half ([`Hung::halves`]): the product of two halves is what a push of the one
//! does to the other. Where the bodies go for so much of each way is [`Hung::up`].
//!
//! Joints that close a loop, drives and links hang nothing. They are equations between these ways
//! ([`Order::others`]).

use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;

use super::*;

pub(crate) type Six = [f64; 6];
/// What six moves do to each of six others.
pub(crate) type Sixes = [Six; 6];

const NONE: Sixes = [[0.0; 6]; 6];
/// Of a push in its own ways nothing is left when it is under this fraction of what was there.
const NOTHING: f64 = 1e-14;

/// Each number of `sum` with `k` times that of `x` added.
pub(crate) fn more(sum: &mut Six, x: &Six, k: f64) {
    sum.iter_mut().zip(x).for_each(|(s, x)| *s += k * x);
}
fn by(a: &Six, b: &Six) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
/// `a b`, and `aᵀ b`, added to `to`.
fn times(to: &mut Sixes, a: &[Six], b: &Sixes) {
    for (to, a) in to.iter_mut().zip(a) {
        a.iter().zip(b).for_each(|(a, b)| more(to, b, *a));
    }
}
fn turned_times(to: &mut Sixes, a: &Sixes, b: &Sixes) {
    for (a, b) in a.iter().zip(b) {
        to.iter_mut().zip(a).for_each(|(to, a)| more(to, b, *a));
    }
}
/// The bodies an equation holds, and how it goes with the moves and turns of each.
pub(crate) fn holds(r: &Row) -> impl Iterator<Item = (usize, Six)> {
    r.blocks().map(|(b, l, a)| (*b, [l.x, l.y, l.z, a.x, a.y, a.z]))
}

/// When a body's turn comes, and what it hangs on.
struct Place {
    body: usize,
    /// The equations of the joint it hangs by.
    by: Range<usize>,
    /// Which of `ties` it hangs on; `None`: on the ground, or on nothing.
    on: Option<usize>,
    /// The places of all the bodies after it that it is tied to by then.
    ties: Vec<usize>,
    /// Where what it weighs is in [`Hung::weighs`], and after that what it does to each of its `ties`.
    at: usize,
    /// Its own ways among those of all.
    ways: Range<usize>,
}

/// The bodies of a mechanism, each before the one it hangs on. It stays the same while the same bodies are tied.
pub(crate) struct Order {
    places: Vec<Place>,
    /// The place of each body.
    of: Vec<usize>,
    /// The ways all of them have together; no fewer than one.
    pub(crate) ways: usize,
    blocks: usize,
    /// The equations of the joints that hang nothing, and how many those of all joints are.
    loops: Vec<usize>,
    joints: usize,
}

impl Order {
    /// For so many `bodies`, the two each joint joins with its number of equations, in the order of these, and the
    /// bodies that are tied.
    pub(crate) fn new(bodies: usize, joints: &[([Option<usize>; 2], usize)], ties: &[(usize, usize)]) -> Option<Order> {
        // found from joint to joint, from the ground on, or else from the one with the most joints
        let mut near = vec![Vec::new(); bodies];
        for (a, b) in joints.iter().filter_map(|([a, b], _)| Some(((*a)?, (*b)?))) {
            near.get_mut(a)?.push(b);
            near.get_mut(b)?.push(a);
        }
        let mut next: Vec<usize> = (0..bodies).collect();
        next.sort_by_key(|b| near.get(*b).map_or(0, Vec::len));
        next.extend(joints.iter().filter_map(|(on, _)| if let [Some(b), None] | [None, Some(b)] = on { Some(*b) } else { None }));
        let (mut found, mut of) = (Vec::with_capacity(bodies), vec![usize::MAX; bodies]);
        while let Some(b) = next.pop() {
            let of = of.get_mut(b)?;
            if *of == usize::MAX {
                *of = bodies - 1 - found.len();
                found.push(b);
                next.extend(near.get(b)?);
            }
        }
        // each hangs by the joint that leaves it the fewest ways, and of those by the one nearest to the ground
        let mut hangs: Vec<Option<(usize, usize, Range<usize>)>> = vec![None; bodies];
        let mut all = 0;
        for (on, equations) in joints {
            let rows = all..all + equations;
            all = rows.end;
            let places = on.map(|b| b.map_or(Some(bodies), |b| of.get(b).copied()));
            let [Some(a), Some(b)] = places else { return None };
            if let Some(had) = hangs.get_mut(a.min(b)).filter(|_| a != b)
                && had.as_ref().is_none_or(|(n, to, _)| (*n, *to) < (*equations, a.max(b)))
            {
                *had = Some((*equations, a.max(b), rows));
            }
        }
        let mut tied = vec![BTreeSet::new(); bodies];
        for (a, b) in ties {
            let (a, b) = (*of.get(*a)?, *of.get(*b)?);
            tied.get_mut(a.min(b))?.insert(a.max(b));
        }
        let (mut places, mut ways, mut blocks) = (Vec::with_capacity(bodies), 0, 0);
        for (place, body) in found.into_iter().rev().enumerate() {
            let mut ties = std::mem::take(tied.get_mut(place)?);
            ties.remove(&place);
            let on = hangs.get(place)?.as_ref().map(|h| h.1).filter(|on| *on < bodies);
            ties.extend(on);
            // what it is tied to is tied by it when its turn is over
            if let Some(first) = ties.first() {
                tied.get_mut(*first)?.extend(ties.iter().skip(1));
            }
            let by = hangs.get(place)?.as_ref().map_or(0..0, |h| h.2.clone());
            let own = ways..ways + 6_usize.checked_sub(by.len())?;
            ways = own.end;
            let ties: Vec<usize> = ties.into_iter().collect();
            let after = blocks + 1 + ties.len();
            places.push(Place { body, by, on: on.and_then(|on| ties.iter().position(|t| *t == on)), ties, at: blocks, ways: own });
            blocks = after;
        }
        let mut loops = vec![true; all];
        for place in &places {
            loops.get_mut(place.by.clone())?.fill(false);
        }
        let loops = (0..all).filter(|e| loops.get(*e) == Some(&true)).collect();
        Some(Order { places, of, ways: ways.max(1), blocks, loops, joints: all })
    }

    /// Of `all` equations those nothing hangs by.
    pub(crate) fn others(&self, all: usize) -> impl Iterator<Item = usize> {
        self.loops.iter().copied().chain(self.joints..all)
    }

    /// Nothing weighs anything yet.
    pub(crate) fn nothing(&self) -> Vec<Sixes> {
        vec![NONE; self.blocks]
    }
    /// Where in that is how much force on body `a` a move of body `b` takes. It is there once: `None` where `b` comes
    /// first.
    pub(crate) fn at(&self, a: usize, b: usize) -> Option<usize> {
        let (a, b) = (*self.of.get(a)?, *self.of.get(b)?);
        let place = self.places.get(a)?;
        Some(place.at + if a == b { 0 } else { 1 + place.ties.iter().position(|t| *t == b)? })
    }
}

/// How a body goes with the one it hangs on.
struct Hangs {
    /// Each of its moves for the other's.
    follows: Sixes,
    /// Its moves for as far as each of the joint's equations is to go, and for each of its own ways.
    off: Sixes,
    ways: Sixes,
}

impl Hangs {
    /// `body` by the equations of its joint.
    fn new(rows: &[Row], body: usize) -> Option<Hangs> {
        // how far each equation goes with this body's moves, with the other's, and which of them it is
        let mut all = [[[0.0; 6]; 3]; 6];
        for (i, (r, [own, other, which])) in rows.iter().zip(&mut all).enumerate() {
            holds(r).for_each(|(b, six)| more(if b == body { &mut *own } else { &mut *other }, &six, 1.0));
            *which.get_mut(i)? = 1.0;
        }
        // each says one of the body's moves by the others: a shift where it can, or else a turn
        let mut said: [Option<usize>; 6] = [None; 6];
        for i in 0..rows.len() {
            let mut row = *all.get(i)?;
            let most = |from: usize| {
                let left = row[0].iter().zip(&said).enumerate().skip(from).take(3).filter(|(_, (_, said))| said.is_none());
                left.map(|(k, (v, _))| (k, *v)).max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            };
            let (k, v) = most(0).filter(|(_, v)| v.abs() > 0.1).or_else(|| most(3)).filter(|(_, v)| v.abs() > 1e-6)?;
            row.iter_mut().flatten().for_each(|n| *n /= v);
            for to in all.iter_mut().take(rows.len()) {
                let share = *to[0].get(k)?;
                to.iter_mut().zip(&row).for_each(|(to, row)| more(to, row, -share));
            }
            *all.get_mut(i)? = row;
            *said.get_mut(k)? = Some(i);
        }
        let mut out = Hangs { follows: NONE, off: NONE, ways: NONE };
        let free = || (0..6).filter(|k| said.get(*k) == Some(&None));
        for (way, k) in out.ways.iter_mut().zip(free()) {
            *way.get_mut(k)? = 1.0;
        }
        for (k, i) in said.iter().enumerate().filter_map(|(k, said)| Some((k, (*said)?))) {
            let [own, other, which] = all.get(i)?;
            *out.follows.get_mut(k)? = other.map(|v| -v);
            for (to, v) in out.off.iter_mut().zip(which) {
                *to.get_mut(k)? = *v;
            }
            for (to, free) in out.ways.iter_mut().zip(free()) {
                *to.get_mut(k)? = -*own.get(free)?;
            }
        }
        Some(out)
    }
}

/// See the module's notes.
pub(crate) struct Hung {
    order: Arc<Order>,
    hangs: Vec<Hangs>,
    /// What each body weighs with all that hangs on it, and what it does to each it is tied to ([`Order::at`]).
    weighs: Vec<Sixes>,
    /// For its own ways: the root of what they weigh, and how they go with each it is tied to.
    own: Vec<Sixes>,
    /// How far each body's moves go for a push each, were it alone.
    alone: Vec<Six>,
}

impl Hung {
    /// For bodies that weigh this much ([`Order::at`]), the equations of their joints first among `rows`. `None` when a
    /// number is not finite, or a joint's equations say the same twice.
    pub(crate) fn new(order: &Arc<Order>, rows: &[Row], mut weighs: Vec<Sixes>) -> Option<Hung> {
        let places = &order.places;
        let one = |place: &Place| {
            let of = weighs.get(place.at)?;
            Some(std::array::from_fn(|k| 1.0 / of.get(k).and_then(|row| row.get(k)).copied().unwrap_or(0.0)))
        };
        let alone = places.iter().map(one).collect::<Option<Vec<Six>>>()?;
        let (mut own, mut hangs) = (order.nothing(), Vec::with_capacity(places.len()));
        for place in places {
            let hang = Hangs::new(rows.get(place.by.clone())?, place.body)?;
            let (ways, n) = (&hang.ways, place.ways.len());
            let (mine, later) = weighs.split_at_mut(place.at + 1 + place.ties.len());
            let (weight, tied) = mine.get(place.at..)?.split_first()?;
            let (root, goes) = own.get_mut(place.at..)?.split_first_mut()?;
            // what a move in each own way takes, and the root of it
            let mut takes = NONE;
            times(&mut takes, ways.get(..n)?, weight);
            for r in 0..n {
                let (done, rest) = root.split_at_mut(r);
                let (row, takes) = (rest.first_mut()?, takes.get(r)?);
                for (c, (done, way)) in done.iter().zip(ways).enumerate() {
                    let known: f64 = row.iter().zip(done).take(c).map(|(a, b)| a * b).sum();
                    *row.get_mut(c)? = (by(takes, way) - known) / done.get(c)?;
                }
                let whole = by(takes, ways.get(r)?);
                let left = whole - row.iter().take(r).map(|v| v * v).sum::<f64>();
                if !whole.is_finite() {
                    return None;
                }
                *row.get_mut(r)? = if left > NOTHING * whole { left.sqrt() } else { f64::INFINITY };
            }
            for (t, (to, tied)) in goes.iter_mut().zip(tied).enumerate() {
                times(to, ways.get(..n)?, tied);
                if place.on == Some(t) {
                    times(to, takes.get(..n)?, &hang.follows);
                }
                for (r, root) in root.iter().enumerate().take(n) {
                    let (done, rest) = to.split_at_mut(r);
                    let row = rest.first_mut()?;
                    done.iter().zip(root).for_each(|(done, v)| more(row, done, -v));
                    let own = *root.get(r)?;
                    row.iter_mut().for_each(|v| *v /= own);
                }
            }
            // the rest of it is for those it is tied to
            for (s, a) in place.ties.iter().enumerate() {
                let first = places.get(*a)?;
                for (t, b) in place.ties.iter().enumerate().skip(s) {
                    let at = first.at + if s == t { 0 } else { 1 + first.ties.iter().position(|t| t == b)? };
                    let to = later.get_mut(at - (place.at + 1 + place.ties.len()))?;
                    for (x, y) in goes.get(s)?.iter().zip(goes.get(t)?).take(n) {
                        to.iter_mut().zip(x).for_each(|(to, x)| more(to, y, -x));
                    }
                    if place.on == Some(s) {
                        let mut all = *tied.get(t)?;
                        if s == t {
                            times(&mut all, weight, &hang.follows);
                        }
                        turned_times(to, &hang.follows, &all);
                    }
                    if place.on == Some(t) {
                        turned_times(to, tied.get(s)?, &hang.follows);
                    }
                }
            }
            hangs.push(hang);
        }
        Some(Hung { order: order.clone(), hangs, weighs, own, alone })
    }

    /// How far an equation that goes like this with the bodies' moves would go for a push of its own, were they not
    /// joined.
    pub(crate) fn alone(&self, row: &Row) -> f64 {
        holds(row)
            .filter_map(|(b, six)| Some(six.iter().zip(self.alone.get(*self.order.of.get(b)?)?).map(|(v, goes)| v * v * goes).sum::<f64>()))
            .sum()
    }

    /// How far each body is off the way it hangs for the joints to go as far as `goes` says of each equation: for
    /// [`Hung::half`] and [`Hung::up`].
    pub(crate) fn off(&self, goes: &[f64]) -> Option<Vec<Six>> {
        let one = |(place, hang): (&Place, &Hangs)| {
            let mut out = [0.0; 6];
            hang.off.iter().zip(goes.get(place.by.clone())?).for_each(|(off, goes)| more(&mut out, off, *goes));
            Some(out)
        };
        self.order.places.iter().zip(&self.hangs).map(one).collect()
    }

    /// What each of these `n` equations comes to in all own ways, one after the other.
    pub(crate) fn halves<'a>(&self, rows: impl Iterator<Item = &'a Row>, n: usize) -> Option<Vec<f64>> {
        let mut on = vec![[0.0; 6]; self.hangs.len() * n];
        for (i, row) in rows.enumerate() {
            for (b, six) in holds(row) {
                more(on.get_mut(self.order.of.get(b)? * n + i)?, &six, 1.0);
            }
        }
        self.down(on, n)
    }

    /// The same for a push on each body, the joints being `off`.
    pub(crate) fn half(&self, push: &[Six], off: &[Six]) -> Option<Vec<f64>> {
        let mut on = vec![[0.0; 6]; self.hangs.len()];
        for (push, place) in push.iter().zip(&self.order.of) {
            *on.get_mut(*place)? = *push;
        }
        // what it takes to go that far is not there to push
        for (i, (place, off)) in self.order.places.iter().zip(off).enumerate() {
            let (weight, tied) = self.weighs.get(place.at..)?.split_first()?;
            let each = std::iter::once((&i, weight)).chain(place.ties.iter().zip(tied));
            for (to, sixes) in each {
                let to = on.get_mut(*to)?;
                sixes.iter().zip(off).for_each(|(row, off)| more(to, row, -off));
            }
        }
        self.down(on, 1)
    }

    /// Hands on `n` pushes on each body, in the order of their places.
    fn down(&self, mut on: Vec<Six>, n: usize) -> Option<Vec<f64>> {
        let all = self.order.ways;
        let mut out = vec![0.0; n * all];
        for (i, (place, hang)) in self.order.places.iter().zip(&self.hangs).enumerate() {
            let (mine, later) = on.split_at_mut((i + 1) * n);
            let (root, goes) = self.own.get(place.at..)?.split_first()?;
            for (k, (push, out)) in mine.get(i * n..)?.iter().zip(out.chunks_exact_mut(all)).enumerate() {
                if *push == [0.0; 6] {
                    continue;
                }
                let out = out.get_mut(place.ways.clone())?;
                for (r, (way, root)) in hang.ways.iter().zip(root).enumerate().take(out.len()) {
                    let known: f64 = root.iter().zip(&*out).take(r).map(|(a, b)| a * b).sum();
                    *out.get_mut(r)? = (by(way, push) - known) / root.get(r)?;
                }
                for (s, (t, goes)) in place.ties.iter().zip(goes).enumerate() {
                    let to = later.get_mut((t - i - 1) * n + k)?;
                    if place.on == Some(s) {
                        hang.follows.iter().zip(push).for_each(|(row, push)| more(to, row, *push));
                    }
                    goes.iter().zip(&*out).for_each(|(row, out)| more(to, row, -out));
                }
            }
        }
        Some(out)
    }

    /// Where the bodies go for that much of each own way, the joints being `off`, or not.
    pub(crate) fn up(&self, ways: &[f64], off: Option<&[Six]>) -> Option<Vec<Six>> {
        let places = &self.order.places;
        let mut went = vec![[0.0; 6]; places.len()];
        for (i, (place, hang)) in places.iter().zip(&self.hangs).enumerate().rev() {
            let (root, goes) = self.own.get(place.at..)?.split_first()?;
            let mut to = off.and_then(|off| off.get(i)).copied().unwrap_or_default();
            let mut own = [0.0; 6];
            own.iter_mut().zip(ways.get(place.ways.clone())?).for_each(|(own, way)| *own = *way);
            for (k, (t, goes)) in place.ties.iter().zip(goes).enumerate() {
                let there = went.get(*t)?;
                own.iter_mut().zip(goes).for_each(|(own, goes)| *own -= by(goes, there));
                if place.on == Some(k) {
                    to.iter_mut().zip(&hang.follows).for_each(|(to, row)| *to += by(row, there));
                }
            }
            for r in (0..place.ways.len()).rev() {
                let (rest, mine) = own.split_at_mut(r);
                let (mine, root) = (mine.first_mut()?, root.get(r)?);
                *mine /= root.get(r)?;
                rest.iter_mut().zip(root).for_each(|(rest, v)| *rest -= v * *mine);
                more(&mut to, hang.ways.get(r)?, *mine);
            }
            *went.get_mut(i)? = to;
        }
        let all: Option<Vec<Six>> = self.order.of.iter().map(|at| went.get(*at).copied()).collect();
        all.filter(|all| all.iter().flatten().all(|v| v.is_finite()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, Joint, Marker};

    fn numbers(seed: u64) -> impl FnMut() -> f64 {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        }
    }

    /// Any bodies on any joints, some on the ground, some on nothing and some in loops, and any of them tied: those that
    /// hang by joints go as far as these say, nowhere they could go is there anything left that pushes, and an equation
    /// goes with their own ways as it does with their moves.
    #[test]
    fn hung_on_each_other_the_bodies_go_where_nothing_pushes_any_more() {
        let kinds = [JointKind::Revolute, JointKind::Ball, JointKind::Slider, JointKind::Cylindrical, JointKind::Planar, JointKind::Rigid];
        let mut worst = [0.0f64; 4];
        for seed in 1..=300 {
            let mut any = numbers(seed);
            let n = 1 + (seed % 9) as usize;
            let mut one = |n: usize| ((any() * 0.5 + 0.5) * n as f64) as usize % n.max(1);
            let pick: Vec<[usize; 4]> = (0..n + n / 3).map(|_| [one(6), one(12), one(1000), one(3)]).collect();
            let mut v3 = |k: f64| Vec3::new(any(), any(), any()) * k;
            let model = Model {
                bodies: (0..n).map(|_| Body::at_rest(1.0, Vec3::new(1.0, 1.0, 1.0), v3(100.0))).collect(),
                joints: (0..n + n / 3)
                    .filter_map(|j| {
                        let [kind, hangs, on, _] = pick[j];
                        // mostly on one before it; what comes after all bodies closes loops
                        let body = if j < n { j } else { on % n };
                        let on = (hangs != 0 && body > 0).then(|| on / 7 % body);
                        let at = v3(100.0);
                        (hangs != 1 && on != Some(body)).then(|| Joint {
                            kind: kinds[kind],
                            a: Marker::new(on, at, Vec3::Z, Vec3::X),
                            b: Marker::new(Some(body), v3(50.0), Vec3::Z, Vec3::X),
                        })
                    })
                    .collect(),
                ..Model::default()
            };
            let sys = System::new(&model, None).expect("a system");
            // not where the joints hold: in a step they never quite do
            let mut kin = sys.kinematics(&sys.initial_state(&model).expect("a state"));
            kin.iter_mut().for_each(|k| k.rot = Quat::from_rotation_vector(v3(0.1)).to_mat3());
            let rows = sys.lasting_rows(&kin, 0.0, |_| Row::new(None, None, 0.0, 0.0));
            let joints: Vec<_> = model.joints.iter().map(|j| ([j.a.body, j.b.body], j.kind.equations())).collect();
            let ties: Vec<(usize, usize)> = pick.iter().filter(|p| p[3] == 0).map(|p| (p[1] % n, p[2] % n)).collect();
            let order = Arc::new(Order::new(n, &joints, &ties).expect("an order"));

            // every body heavy in its own way, and each tie as something that gives way to some move of its two
            let mut weighs = order.nothing();
            let mut heavy = vec![vec![NONE; n]; n];
            let heavies = (0..n).flat_map(|b| (0..6).map(move |k| (b, b, k))).chain(ties.iter().map(|(a, b)| (*a, *b, 6)));
            for (a, b, k) in heavies {
                let mut row: Vec<(usize, Six)> = [a, b].map(|b| (b, [(); 6].map(|()| v3(1.0).x))).to_vec();
                row.truncate(if a == b { 1 } else { 2 });
                if let Some(own) = row[0].1.get_mut(k) {
                    *own += 5.0;
                }
                for (a, x) in &row {
                    for (b, y) in &row {
                        let to = [Some(&mut heavy[*a][*b]), order.at(*a, *b).map(|at| &mut weighs[at])];
                        to.into_iter().flatten().for_each(|to| to.iter_mut().zip(x).for_each(|(to, x)| more(to, y, *x)));
                    }
                }
            }
            let hung = Hung::new(&order, &rows, weighs).expect("bodies that hang on each other");
            let push: Vec<Six> = (0..n).map(|_| [(); 6].map(|()| v3(10.0).x)).collect();
            let goes: Vec<f64> = rows.iter().map(|_| v3(1.0).x).collect();
            let off = hung.off(&goes).expect("moves");
            let along = |r: &Row, d: &[Six]| holds(r).map(|(b, six)| by(&six, &d[b])).sum::<f64>();
            let others: Vec<usize> = order.others(rows.len()).collect();
            let hang = || (0..rows.len()).filter(|i| !others.contains(i));
            assert_eq!(order.ways, (6 * n - hang().count()).max(1), "{seed}: each joint a body hangs by takes its ways");

            let to = hung.up(&hung.half(&push, &off).expect("half"), Some(&off)).expect("moves");
            hang().for_each(|i| worst[0] = worst[0].max((along(&rows[i], &to) - goes[i]).abs()));
            let left: Vec<Six> = (0..n)
                .map(|a| {
                    let mut left = push[a];
                    (0..n).for_each(|b| left.iter_mut().zip(&heavy[a][b]).for_each(|(left, row)| *left -= by(row, &to[b])));
                    left
                })
                .collect();
            let halves = hung.halves(rows.iter(), rows.len()).expect("halves");
            for _ in 0..4 {
                let ways: Vec<f64> = (0..order.ways).map(|_| v3(1.0).x).collect();
                let moves = hung.up(&ways, None).expect("moves");
                hang().for_each(|i| worst[1] = worst[1].max(along(&rows[i], &moves).abs()));
                worst[2] = worst[2].max(moves.iter().zip(&left).map(|(m, l)| by(m, l)).sum::<f64>().abs());
                for (row, half) in rows.iter().zip(halves.chunks_exact(order.ways)) {
                    let all: f64 = half.iter().zip(&ways).map(|(a, b)| a * b).sum();
                    worst[3] = worst[3].max((along(row, &moves) - all).abs());
                }
            }
        }
        println!("off by {worst:?}");
        assert!(worst.iter().all(|w| *w < 1e-8), "{worst:?}");
    }
}

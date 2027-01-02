//! The soft parts while forces are on. Each one's own thread lends it to the mechanism
//! ([`super::soft_parts::Bending`]), which up to sixteen times in a sixtieth of a second has it say what it will do to
//! what holds it, and then go along with that. A wire takes some thirty microseconds for both, less than it
//! takes to wake a thread: the mechanism's own thread does one after the other, and a few more help it with what
//! is left when they get there. On a busy computer, where they come late, nothing waits for them.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::Thread;

use cad_values::Vec3;
use softcore::part::{Lean, Place};
use solidcraft_engine::cmd::motion_simulate::forces::Places;
use solidcraft_engine::doc::{Mat, SoftHold, SoftTurns, soft_places};
use solidcraft_engine::dynamics::{Give, Quat};
use solidcraft_viewport::vec::Vec3Ops;

use super::soft_parts::{Bending, place};

/// The threads that help, at most.
const HELPERS: usize = 5;
/// How often the mechanism's thread looks whether the others are done before it sleeps: for as long as a wire takes.
const LOOKS: u32 = 2000;

/// Each body's center of mass and axes.
pub(super) type Poses = Vec<(Vec3, Quat)>;

/// What a soft part's own thread is asked to lend it with: where its holds and the other parts it touches go with the
/// mechanism's bodies.
pub(super) struct Lead {
    pub turn: usize,
    pub places: Arc<Places>,
    pub holds: Vec<SoftHold>,
    pub others: Vec<u64>,
    pub lend: Sender<Led>,
}

/// A soft part while the mechanism has it. It goes back to its own thread with the end of this.
pub(super) struct Led {
    lead: (usize, Arc<Places>, Vec<SoftHold>, Vec<u64>),
    part: Option<Bending>,
    home: Sender<Bending>,
    /// What it will do in the next step to the bodies that hold it, and whether it is calm.
    says: Option<(Give, bool)>,
}

impl Drop for Led {
    fn drop(&mut self) {
        if let Some(part) = self.part.take() {
            let _ended = self.home.send(part);
        }
    }
}

impl Lead {
    /// Lends the mechanism `part`; it comes back here once that ends.
    pub(super) fn lend(self, part: Bending) -> Receiver<Bending> {
        let (home, back) = channel();
        let Lead { turn, places, holds, others, lend } = self;
        // one that ended already sends it back at once
        let _ended = lend.send(Led { lead: (turn, places, holds, others), part: Some(part), home, says: None });
        back
    }
}

impl Led {
    fn go(&mut self, work: &Round) {
        let (Some(part), (_, places, holds, others)) = (&mut self.part, &self.lead) else { return };
        let on = |poses: &Poses| soft_places(holds, &|id| places.at(poses, id));
        if let Some((poses, shown)) = &work.follow {
            let others = others.iter().map(|id| place(&places.at(poses, *id)));
            part.soft.follow(&on(poses).iter().map(place).chain(others).collect::<Vec<Place>>(), work.step);
            if *shown {
                part.show();
            }
        }
        if let Some(poses) = &work.lean {
            part.soft.pull(part.hand());
            let at = on(poses);
            let (bodies, ways) = moved_with(places, poses, holds, &at);
            let lean = part.soft.lean(&at.iter().map(place).collect::<Vec<Place>>(), work.step);
            self.says = Some((give(bodies, &ways, &lean), part.soft.calm()));
        }
    }
}

/// What every part does next, each once by whoever gets to it: goes along with the bodies to where they are,
/// showing itself there or not, and says what it will do to them in the next step, were they there after it.
/// Steps are `step` seconds long.
struct Round {
    step: f64,
    follow: Option<(Poses, bool)>,
    lean: Option<Poses>,
    next: AtomicUsize,
    left: AtomicUsize,
    asks: Thread,
}

impl Round {
    fn run(&self, parts: &[Mutex<Led>]) {
        while let Some(part) = parts.get(self.next.fetch_add(1, Ordering::Relaxed)) {
            let mut part = held(part);
            if catch_unwind(AssertUnwindSafe(|| part.go(self))).is_err() {
                // neither the mechanism nor its own thread can go on with it
                (part.part, part.says) = (None, None);
            }
            drop(part);
            if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
                self.asks.unpark();
            }
        }
    }
}

/// What the helpers wait for.
#[derive(Default)]
struct Board {
    count: u64,
    round: Option<Arc<Round>>,
    ended: bool,
}

fn held<T>(what: &Mutex<T>) -> MutexGuard<'_, T> {
    what.lock().unwrap_or_else(|e| e.into_inner())
}

/// All the soft parts, and those who help with them.
pub(super) struct Crew {
    parts: Arc<Vec<Mutex<Led>>>,
    board: Arc<(Mutex<Board>, Condvar)>,
}

impl Drop for Crew {
    fn drop(&mut self) {
        held(&self.board.0).ended = true;
        self.board.1.notify_all();
    }
}

impl Crew {
    /// Of the parts lent here, once each has come: one comes when its joints have it, and not on its way there.
    pub(super) fn of(lent: &Receiver<Led>) -> Crew {
        let mut parts: Vec<Led> = lent.iter().collect();
        // what they do to a body is added up in one order, whoever came first
        parts.sort_by_key(|p| p.lead.0);
        let crew = Crew { parts: Arc::new(parts.into_iter().map(Mutex::new).collect()), board: Arc::default() };
        let helpers = std::thread::available_parallelism().map_or(0, |n| n.get() / 2).min(HELPERS).min(crew.parts.len().saturating_sub(1));
        for _ in 0..helpers {
            let (parts, board) = (crew.parts.clone(), crew.board.clone());
            // one that does not start is not missed
            let _none = std::thread::Builder::new().name("soft parts".into()).spawn(move || {
                let mut last = 0;
                loop {
                    let round = {
                        let b = board.1.wait_while(held(&board.0), |b| !b.ended && b.count == last).unwrap_or_else(|e| e.into_inner());
                        if b.ended {
                            return;
                        }
                        last = b.count;
                        b.round.clone()
                    };
                    if let Some(round) = round {
                        round.run(&parts);
                    }
                }
            });
        }
        crew
    }

    /// Every part goes along to `follow`, shown there or not, and says what it will do by the next step to bodies that
    /// are at `lean` after it. Steps are `step` seconds long.
    pub(super) fn go(&self, step: f64, follow: Option<(Poses, bool)>, lean: Option<Poses>) {
        if self.parts.is_empty() {
            return;
        }
        let asks = std::thread::current();
        let round = Arc::new(Round { step, follow, lean, next: AtomicUsize::new(0), left: AtomicUsize::new(self.parts.len()), asks });
        if self.parts.len() > 1 {
            let mut b = held(&self.board.0);
            (b.count, b.round) = (b.count + 1, Some(round.clone()));
            drop(b);
            self.board.1.notify_all();
        }
        round.run(&self.parts);
        let mut looks = 0;
        while round.left.load(Ordering::Acquire) > 0 {
            if looks < LOOKS {
                looks += 1;
                std::hint::spin_loop();
            } else {
                std::thread::park();
            }
        }
    }

    /// What they said, and whether all of them are calm; none when one of them stopped.
    pub(super) fn says(&self) -> Option<(Vec<Give>, bool)> {
        let said = self.parts.iter().map(|p| held(p).says).collect::<Option<Vec<_>>>()?;
        let calm = said.iter().all(|(_, calm)| *calm);
        Some((said.into_iter().map(|(give, _)| give).collect(), calm))
    }
}

type Six = [f64; 6];
/// For each of a soft part's two holds, how it goes (m, rad) with each move and turn (mm, rad) of each
/// of the two bodies.
type Ways = [[[Six; 6]; 2]; 2];

/// The two bodies that hold a soft part, and how its holds go with them.
fn moved_with(places: &Places, poses: &[(Vec3, Quat)], holds: &[SoftHold], at: &[Mat]) -> ([Option<usize>; 2], Ways) {
    let of = |i: usize| holds.get(i).and_then(|h| places.body(h.by));
    let bodies = [of(0), of(1).filter(|b| of(0) != Some(*b))];
    if holds.iter().any(|h| h.turns != SoftTurns::No) {
        return (bodies, tried(places, poses, holds, at, bodies));
    }
    let mut ways = [[[[0.0; 6]; 6]; 2]; 2];
    for (e, (to, at)) in ways.iter_mut().zip(at).enumerate() {
        // each goes along with the one body it is on
        for (to, body) in to.iter_mut().zip(bodies) {
            let Some((center, _)) = body.filter(|b| of(e) == Some(*b)).and_then(|b| poses.get(b)) else { continue };
            let arm = Vec3::new(at[3][0], at[3][1], at[3][2]) - *center;
            let [moves_x, moves_y, moves_z, turns_x, turns_y, turns_z] = to;
            let turned = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| axis.cross(arm) * 1e-3);
            *moves_x = [1e-3, 0.0, 0.0, turned[0].x, turned[1].x, turned[2].x];
            *moves_y = [0.0, 1e-3, 0.0, turned[0].y, turned[1].y, turned[2].y];
            *moves_z = [0.0, 0.0, 1e-3, turned[0].z, turned[1].z, turned[2].z];
            (turns_x[3], turns_y[4], turns_z[5]) = (1.0, 1.0, 1.0);
        }
    }
    (bodies, ways)
}

/// The same found by moving each body a little: a hold that can turn goes by both.
fn tried(places: &Places, poses: &[(Vec3, Quat)], holds: &[SoftHold], at: &[Mat], bodies: [Option<usize>; 2]) -> Ways {
    let mut ways = [[[[0.0; 6]; 6]; 2]; 2];
    // a micron, and as little a turn: far more than rounding, far less than bends anything
    const LITTLE: f64 = 1e-3;
    const TURN: f64 = 1e-5;
    for (side, body) in bodies.iter().enumerate() {
        let Some(body) = body else { continue };
        for dof in 0..6 {
            let some = if dof < 3 { LITTLE } else { TURN };
            let there = |by: f64| {
                let mut poses = poses.to_vec();
                if let Some((x, q)) = poses.get_mut(*body) {
                    let axis = [Vec3::X, Vec3::Y, Vec3::Z][dof % 3];
                    if dof < 3 { *x += axis * by } else { *q = Quat::from_rotation_vector(axis * by).compose(*q) }
                }
                soft_places(holds, &|id| places.at(&poses, id))
            };
            let (back, on) = (there(-some), there(some));
            for (e, (a, b)) in back.iter().zip(&on).enumerate().take(at.len().min(2)) {
                let col = |m: &Mat, c: usize| Vec3::new(m[c][0], m[c][1], m[c][2]);
                let go = (col(b, 3) - col(a, 3)) * (0.5e-3 / some);
                // the small turn from one to the other
                let turn = (0..3).fold(Vec3::ZERO, |t, c| t + col(a, c).cross(col(b, c))) * (0.25 / some);
                for (r, v) in [go.x, go.y, go.z, turn.x, turn.y, turn.z].into_iter().enumerate() {
                    ways[e][side][r][dof] = v;
                }
            }
        }
    }
    ways
}

/// What a soft part does to the bodies that hold it, by the work it does as they move (J to mN and mm).
fn give(bodies: [Option<usize>; 2], ways: &Ways, lean: &Lean) -> Give {
    let mut out = Give { bodies, force: [[0.0; 6]; 2], stiff: [[[[0.0; 6]; 6]; 2]; 2] };
    for a in 0..2 {
        for i in 0..6 {
            out.force[a][i] = 1e6 * (0..2).map(|e| (0..6).map(|r| ways[e][a][r][i] * lean.force[e][r]).sum::<f64>()).sum::<f64>();
        }
    }
    // the stiffness, half taken to the bodies
    let mut half = [[[[0.0; 6]; 6]; 2]; 2];
    for (e, f, b) in [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)] {
        for r in 0..6 {
            for j in 0..6 {
                half[e][b][r][j] += (0..6).map(|c| lean.stiff[e][f][r][c] * ways[f][b][c][j]).sum::<f64>();
            }
        }
    }
    for (e, a, b) in [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)] {
        for i in 0..6 {
            for j in 0..6 {
                out.stiff[a][b][i][j] += 1e6 * (0..6).map(|r| ways[e][a][r][i] * half[e][b][r][j]).sum::<f64>();
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use softcore::part::STEP;
    use solidcraft_engine::doc::{SoftHold, SoftTurns, soft_places};
    use solidcraft_engine::dynamics::Quat;

    use super::{Vec3, moved_with, tried};
    use crate::scenario::Harness;

    /// Wherever its two holders are and whichever holds which end, one or both: a part held stiffly goes along
    /// with them as it does when each is moved a little.
    #[test]
    fn a_stiff_hold_goes_along_with_the_part_it_is_on() {
        let mut h = Harness::new();
        for (name, corner) in [("One", [0, 0, 0]), ("Two", [40, 10, 0])] {
            for (id, p) in [
                ("component.activate", json!({"component": "root"})),
                ("component.create", json!({"name": name})),
                ("solid.box", json!({"length": 10, "width": 20, "height": 30, "corner": corner})),
            ] {
                crate::test_support::run_around_assemble(&mut h.app, id, p).unwrap();
            }
        }
        h.app.session.forces_with.loose = true;
        let m = h.app.session.mechanism(STEP).unwrap();
        let of: Vec<u64> = h.app.session.doc.occurrences.iter().map(|o| o.id).collect();
        let mut poses = m.poses();
        assert!(poses.len() == 2 && of.len() == 2, "both can move: {poses:?}");
        for ((x, q), k) in poses.iter_mut().zip([1.0, -0.7]) {
            (*x, *q) = (*x + Vec3::new(3.0, -2.0, 5.0) * k, Quat::from_rotation_vector(Vec3::new(0.3, -0.5, 0.8) * k).compose(*q));
        }
        for by in [[0, 1], [1, 0], [0, 0], [1, 1]] {
            let on = [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [7.0, -3.0, 2.0, 1.0]];
            let holds = by.map(|i| SoftHold { by: of[i], on, at: Vec3::new(5.0, 0.0, 0.0), turns: SoftTurns::No });
            let at = soft_places(&holds, &|id| m.places.at(&poses, id));
            let (bodies, ways) = moved_with(&m.places, &poses, &holds, &at);
            let other = tried(&m.places, &poses, &holds, &at, bodies);
            let most =
                ways.iter().zip(&other).flat_map(|(a, b)| a.iter().zip(b)).flat_map(|(a, b)| a.iter().zip(b)).flat_map(|(a, b)| a.iter().zip(b));
            let most = most.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(most < 1e-8 && ways[0][0][0][0] == 1e-3, "{by:?}: {most:e}");
        }
    }
}

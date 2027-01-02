//! Forces on and off (`motion.forces`): the mechanism shown runs by itself, under its weight, its
//! soft parts and its joints' dampers, until they are turned off. Nothing of that is saved: turned off,
//! everything is where the design has it.
//!
//! What stands on something grounded, or has nothing grounded, runs over a level floor under everything
//! shown ([`solidcraft_dynamics::Floor`]); what hangs has one when asked ([`With::floor`]). Its joints swing free, or each
//! holds where it is with what it takes to carry the whole weight ([`With::hold`]): a leg stands, gives way to the
//! pointer, and comes back. They hold by themselves where cables are all that is soft: those carry nothing, and the
//! rest would only fall in a heap, where a spring or a boot is there to be pushed.
//!
//! What ties soft parts to it is worked out in the window, where they are: a [`Mechanism`] is the
//! stiff side, run one step at a time with what the soft ones do to it
//! ([`solidcraft_dynamics::Give`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use solidcraft_doc::{IDENTITY, ModelState, apply_point, apply_vector};
use solidcraft_dynamics::{Floor, Force, Give, Live};
use solidcraft_geom::{Aabb3, Vec3Geom};

use super::*;
use crate::schema::motion_simulate::{ForcesParams, ForcesResult, JointValues};

const CMD: &str = "motion.forces";
const CONTRACT: TypedContract<ForcesParams> = TypedContract::new();

pub static COMMANDS: &[CommandSpec] = &[CommandSpec::new("motion.forces", "Forces", crate::checked!("motion.forces", forces))
    .at("SOLID", "ASSEMBLE")
    .icon("forces")
    .contract(&CONTRACT)
    .output(output_schema_for::<ForcesResult>)
    .params(
        "on?: bool (default: the other of what it is; true when another parameter is given), floor?: bool (the parts land, stand and slide on a level floor under all of them, or \
         at the origin if they are higher; until set: there is one unless the lowest part hangs from something grounded), hold?: bool (every joint holds where it was when forces came on, strong enough to carry \
         the assembly; until set: where soft cables are all that is soft), loose?: bool (false until set: grounded parts are let go, and there is a floor for them) → on, floor, hold, loose, moving: how many rigid groups can move, \
         joints: [{joint, values}] where they are now (degrees, mm), pace?: how fast it runs (1 is real time), warnings?. On, the assembly runs by itself in the \
         window: weight, soft parts that push back on what holds them, the damping and position drives of joint.dynamics, saved limits as hard stops. Without a floor, what no \
         joint or soft part ties to something grounded stays where it is. None of it is saved: off, everything is where the design has it",
    )];

/// A joint that holds carries the whole weight across the whole size without giving way, and as much again for every
/// so much it is pushed aside (rad, and a tenth of that of the size where it slides): of a leg all joints bend, and
/// not one alone. Let go it comes back to a third of the way in this many seconds: what stands and was pressed down
/// gets up by that; much sooner, it would jump.
const BENDS: f64 = 0.07;
const EASES: f64 = 0.2;
/// The joints that hold go to where a motion study has them together, none faster than this (rad/s, and a hundred
/// times that in mm/s), and this share of the way each second: the study's steps come in jumps when the computer
/// is busy.
const GLIDES: f64 = 3.0;
const CATCHES_UP: f64 = 12.0;
/// What one part rubs on the floor with: wood on wood, rubber more, steel less.
const FRICTION: f64 = 0.7;
/// A hand keeps what it holds from swinging under it: it gives way to the whole weight across the whole size in this
/// many seconds for each rad.
const STEADIES: f64 = 0.035;

/// What the mechanism runs with. The session's only, never saved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct With {
    /// A level floor under it, or none; unsaid, one unless its lowest part hangs from something grounded,
    /// which could go no lower.
    pub floor: Option<bool>,
    /// Every joint holds where it was at the start, or none does; unsaid, they do where cables are all that is
    /// soft ([`Session::joints_hold`]).
    pub hold: Option<bool>,
    /// What is grounded is let go, to stand on the floor.
    pub loose: bool,
}

/// Forces on: where the running mechanism has the joints.
#[derive(Clone, Debug, Default)]
pub struct Forces {
    /// Each joint's values (radians, mm).
    pub values: Vec<(u64, Vec<f64>)>,
    /// How fast it runs: 1 is real time.
    pub pace: Option<f64>,
}

fn forces(s: &mut Session, p: &Value) -> Result<Value> {
    let params: ForcesParams = serde_json::from_value(p.clone()).map_err(|e| bad(CMD, e.to_string()))?;
    let asked = [params.floor, params.hold, params.loose];
    let on = params.on.unwrap_or(s.forces.is_none() || asked.iter().any(Option::is_some));
    let had = s.forces_with;
    // what is let go needs a floor, or it would fall for good
    let loose = params.loose.unwrap_or(had.loose && params.floor != Some(false));
    if loose && params.floor == Some(false) {
        return Err(bad(CMD, "what is let go needs the floor: `loose` and no `floor` exclude each other"));
    }
    let with = With { floor: if loose { Some(true) } else { params.floor.or(had.floor) }, hold: params.hold.or(had.hold), loose };
    let doc = s.doc.clone();
    let shown = |(id, q): &(u64, Vec<f64>)| {
        let kind = doc.assembly.joints.iter().find(|j| j.id == *id)?.kind;
        let values = q.iter().enumerate().map(|(i, v)| if kind.is_angle(i) { v.to_degrees() } else { *v }).collect();
        Some(JointValues { joint: *id, values, at_stop: None })
    };
    s.forces_with = with;
    let mut out = ForcesResult {
        on,
        floor: with.floor == Some(true),
        hold: s.joints_hold(),
        loose,
        moving: 0,
        joints: Vec::new(),
        pace: None,
        warnings: Vec::new(),
        param_warnings: Vec::new(),
    };
    if on {
        // one that cannot run leaves what runs as it is
        let mechanism = s.mechanism(1.0 / 960.0).inspect_err(|_| s.forces_with = had)?;
        out.floor = mechanism.floor().is_some();
        (out.moving, out.warnings) = (mechanism.places.start.len(), mechanism.map.warnings);
        let now = s.forces.get_or_insert_default();
        (out.joints, out.pace) = (now.values.iter().filter_map(shown).collect(), now.pace);
    } else if s.forces.take().is_some() {
        // where a drag left the parts before, or the design has them
        s.show_kept_pose();
    }
    serde_json::to_value(out).map_err(|e| EngineError::Other(e.to_string()))
}

/// The stiff parts of the design shown, ready to run.
pub struct Mechanism {
    live: Live,
    floor: Option<Floor>,
    held: Vec<Held>,
    /// How hard a hand that pulls each body turns against its turning (mN·mm for each rad/s).
    steadied: Vec<f64>,
    map: Mapping,
    pub places: Arc<Places>,
    /// What the solver said of each joint at the start, to count its turns as the design does.
    first: Vec<Vec<f64>>,
}

/// What of a joint holds: one of its values, or all of a ball joint's.
struct Held {
    /// The joint's place among the mechanism's, which of its values, and its place among the solver's holds.
    joint: usize,
    value: usize,
    hold: usize,
    /// Where it is held, and where that is on its way to.
    rest: At,
    goal: At,
}

#[derive(Clone, Copy)]
enum At {
    Turned(f64),
    Slid(f64),
    Ball(Quat),
}

impl At {
    /// Value `value` of a joint of this kind that has these.
    fn of(kind: JointKind, value: usize, values: &[f64]) -> Option<At> {
        Some(match (kind, values) {
            (JointKind::Ball, [x, y, z]) => At::Ball(Quat::from_rotation_vector(Vec3::new(*x, *y, *z))),
            _ if kind.is_angle(value) => At::Turned(*values.get(value)?),
            _ => At::Slid(*values.get(value)?),
        })
    }
    /// The way from here to `goal`, an angle's the short one (rad, or mm).
    fn way(self, goal: At) -> Vec3 {
        match (self, goal) {
            (At::Turned(a), At::Turned(b)) => Vec3::X * (b - a - TAU * ((b - a) / TAU).round()),
            (At::Slid(a), At::Slid(b)) => Vec3::X * (b - a),
            (At::Ball(a), At::Ball(b)) => b.compose(a.conjugate()).rotation_vector(),
            _ => Vec3::ZERO,
        }
    }
    fn gone(self, way: Vec3) -> At {
        match self {
            At::Turned(a) => At::Turned(a + way.x),
            At::Slid(a) => At::Slid(a + way.x),
            At::Ball(a) => At::Ball(Quat::from_rotation_vector(way).compose(a)),
        }
    }
}

/// Where the placements are with the bodies anywhere. It stays the same while the mechanism runs, so each
/// soft part has it on its own thread.
pub struct Places {
    /// Each body's center of mass and axes where the design has it.
    start: Vec<(Vec3, Quat)>,
    /// Every placement's body, if it has one that moves, its parent and where the design has it in
    /// the world.
    placed: BTreeMap<u64, (Option<usize>, u64, Mat)>,
}

fn rigid(turn: &Mat3, at: Vec3) -> Mat {
    let col = |c: usize| turn.col(c);
    let [x, y, z] = [col(0), col(1), col(2)];
    [[x.x, x.y, x.z, 0.0], [y.x, y.y, y.z, 0.0], [z.x, z.y, z.z, 0.0], [at.x, at.y, at.z, 1.0]]
}

impl Session {
    /// Whether each joint holds where it is while forces are on.
    pub fn joints_hold(&self) -> bool {
        self.forces_with.hold.unwrap_or_else(|| self.only_cables_soft())
    }
    /// Cables are soft, and nothing else is: they weigh little, and their ends go along with what they are on.
    pub fn only_cables_soft(&self) -> bool {
        self.doc.any_soft() && self.doc.soft_occurrences().is_empty()
    }

    /// The design as it is shown, as a mechanism that runs in steps of `step` seconds: its soft parts
    /// left out, and with them their weight; without a floor, what nothing ties to the ground stays.
    pub fn mechanism(&self, step: f64) -> Result<Mechanism> {
        let (With { floor, loose, .. }, hold) = (self.forces_with, self.joints_hold());
        let mut doc = placed_design(self);
        for o in &mut doc.occurrences {
            if let Some(at) = self.drag_moves().get(&o.id) {
                o.transform = *at;
            }
            o.grounded &= !loose;
        }
        // from where a drag left them, the joints' limits are as far away as they are from there
        if let Some(pose) = self.kept_pose() {
            for j in &mut doc.assembly.joints {
                if let Some(posed) = pose.assembly.joints.iter().find(|p| p.id == j.id) {
                    j.values.clone_from(&posed.values);
                }
            }
        }
        let corners = if floor == Some(false) && !hold { Vec::new() } else { corners_of(&doc, &doc.placements(), &self.model.state()) };
        let soft = self.doc.soft_occurrences();
        let held_by = |joints: &Vec<u64>, soft: u64| {
            let on = self.doc.assembly.joints.iter().filter(|j| joints.contains(&j.id));
            on.map(|j| if j.a.occurrence == soft { j.b.occurrence } else { j.a.occurrence }).collect::<Vec<u64>>()
        };
        let ties: Vec<Vec<u64>> = soft.iter().map(|(id, joints)| held_by(joints, *id)).collect();
        doc.remove_occurrences(&soft.iter().map(|(id, _)| *id).collect());
        let found = |ties: Option<&[Vec<u64>]>| model_from(self, &doc, Vec3::new(0.0, 0.0, -STANDARD_GRAVITY), ties);
        let low = lowest(&corners, |_| true);
        let floor = match floor {
            Some(said) => said,
            // nothing grounded holds anything: all of it stands
            None => found(Some(&ties)).map_or(true, |(_, map)| {
                let hangs = |o: u64| map.group_of.get(&o).is_some_and(|g| map.bodies.contains_key(g)) || soft.iter().any(|(id, _)| *id == o);
                // as low as what stands there, or nothing does
                lowest(&corners, |o| !hangs(o)) < low + 0.1 || !corners.iter().any(|(o, _)| !hangs(*o))
            }),
        };
        let (mut model, mut map) = found(if floor { None } else { Some(&ties) })?;
        let left_out = inputs::dynamics(&map, &mut model);
        map.warnings.extend(left_out);
        let start = model.bodies.iter().map(|b| (b.position, b.orientation)).collect();
        // each body's own, in its axes from its center of mass, and the longest way across all of them
        let (mut touch, mut moving) = (BTreeMap::<usize, Vec<Vec3>>::new(), Aabb3::EMPTY);
        for (on, points) in &corners {
            let Some(body) = map.group_of.get(on).and_then(|g| map.bodies.get(g)) else { continue };
            let back = body.axes.transpose();
            points.iter().for_each(|p| moving.add(*p));
            touch.entry(body.index).or_default().extend(points.iter().map(|p| back.mul_vec(*p - body.center)));
        }
        let size = if moving.is_empty() { 1.0 } else { moving.diagonal().max(1.0) };
        let wrong = |e: solidcraft_dynamics::DynamicsError| bad(CMD, e.to_string());
        let mut live = Live::new(&model, step).map_err(wrong)?;
        let on = |id: &u64| map.group_of.get(id).and_then(|g| map.bodies.get(g)).map(|p| p.index);
        let steady = STEADIES * live.weight().1 * size;
        let steadied =
            ties_to_ground(&model, ties.iter().map(|tie| tie.iter().map(on).collect())).iter().map(|tied| if *tied { 0.0 } else { steady }).collect();
        let first = live.values();
        touch.values_mut().for_each(|points| *points = solidcraft_dynamics::corners(points));
        let under = floor.then(|| low.min(0.0));
        let held = if hold { held(&map, &model, &mut live, size, under.map(|height| (&touch, height))).map_err(wrong)? } else { Vec::new() };
        let floor = under.map(|height| Floor::new(&live, height, FRICTION, touch.into_iter().collect()));
        let placed = doc.occurrences.iter().map(|o| (o.id, (on(&o.id), o.parent, joints::occurrence_world(&doc, o.id)))).collect();
        Ok(Mechanism { first, live, floor, held, steadied, map, places: Arc::new(Places { start, placed }) })
    }
}

/// Whether anything ties each body to what stays: joints, or `others`, each the bodies that one soft part is held by.
fn ties_to_ground(model: &Model, others: impl Iterator<Item = Vec<Option<usize>>>) -> Vec<bool> {
    let ties: Vec<Vec<Option<usize>>> = model.joints.iter().map(|j| vec![j.a.body, j.b.body]).chain(others).collect();
    let mut tied = vec![false; model.bodies.len()];
    // one after the other, until it reaches no further
    while let Some(next) = ties.iter().find(|tie| {
        let to = |b: &Option<usize>| b.is_none_or(|b| tied.get(b).copied().unwrap_or(true));
        tie.iter().any(to) && !tie.iter().all(to)
    }) {
        next.iter().flatten().for_each(|b| tied.iter_mut().skip(*b).take(1).for_each(|t| *t = true));
    }
    tied
}

/// Every joint value that nothing else sets or drives holds from now on, against the whole weight over `size` (mm), the
/// longest way across what moves. What turns a foot of it holds no harder than the floor can push that foot: `on` is each
/// body's points that can touch it, and how high it is.
fn held(
    map: &Mapping,
    model: &Model,
    live: &mut Live,
    size: f64,
    on: Option<(&BTreeMap<usize, Vec<Vec3>>, f64)>,
) -> solidcraft_dynamics::Result<Vec<Held>> {
    let driven: Vec<Coord> = model
        .forces
        .iter()
        .filter_map(|f| if let Force::JointSpring { at, stiffness, .. } = f { (*stiffness > 0.0).then_some(*at) } else { None })
        .chain(model.links.iter().map(|l| l.follower))
        .collect();
    let weight = live.weight().1;
    let (values, mut out) = (live.values(), Vec::new());
    for (joint, ((_, kind), values)) in map.joints.iter().zip(&values).enumerate() {
        let each = if *kind == JointKind::Ball { 1 } else { kind.dofs().len() };
        for value in (0..each).filter(|v| !driven.contains(&Coord::new(joint, *v))) {
            let Some(rest) = At::of(*kind, value, values) else { continue };
            let (most, bends) = if matches!(rest, At::Slid(_)) { (weight, 0.1 * BENDS * size) } else { (weight * size, BENDS) };
            let at = Coord::new(joint, value);
            let hold = live.hold(at, most, bends, EASES)?;
            if let Some(less) = on.and_then(|(points, height)| model.foot(at, points, height)) {
                live.hold_less(hold, &less);
            }
            out.push(Held { joint, value, hold, rest, goal: rest });
        }
    }
    Ok(out)
}

/// The points each part can touch the floor with first, in the world, by its placement: of what
/// `placements` puts there, cables left out.
fn corners_of(doc: &solidcraft_doc::Document, placements: &[(u64, Vec<u64>, Mat)], state: &ModelState) -> Vec<(u64, Vec<Vec3>)> {
    let owners = doc.model_body_components(state);
    let mut all: Vec<(u64, &Mat, &solidcraft_doc::ModelBody)> = Vec::new();
    for (component, path, at) in placements {
        let own = state.bodies.iter().zip(&owners).filter(|(b, of)| *of == component && doc.cable_of(b).is_none());
        all.extend(own.map(|(b, _)| (path.last().copied().unwrap_or(0), at, b)));
    }
    // a part's corners are its mesh's furthest points, wherever it is
    let found = solidcraft_kernel::map_on_threads(&all, 16, |(on, at, b)| {
        (*on, solidcraft_dynamics::corners(&b.mesh().positions).iter().map(|p| apply_point(at, *p)).collect::<Vec<Vec3>>())
    });
    found.into_iter().flatten().collect()
}

fn lowest(of: &[(u64, Vec<Vec3>)], among: impl Fn(u64) -> bool) -> f64 {
    of.iter().filter(|(on, _)| among(*on)).flat_map(|(_, points)| points).map(|p| p.z).fold(f64::INFINITY, f64::min)
}

impl Places {
    /// The body placement `occurrence` moves with; none when it stays.
    pub fn body(&self, occurrence: u64) -> Option<usize> {
        self.placed.get(&occurrence).and_then(|p| p.0)
    }
    /// Where placement `occurrence` is in the world with the bodies at `poses`.
    pub fn at(&self, poses: &[(Vec3, Quat)], occurrence: u64) -> Mat {
        let Some((body, _, world)) = self.placed.get(&occurrence) else { return IDENTITY };
        let Some((now, start)) = body.and_then(|b| Some((poses.get(b)?, self.start.get(b)?))) else { return *world };
        let turn = now.1.compose(start.1.conjugate()).to_mat3();
        mat_mul(&rigid(&turn, now.0 - turn.mul_vec(start.0)), world)
    }
}

impl Mechanism {
    /// How long a step is (s).
    pub fn step_size(&self) -> f64 {
        self.live.step_size()
    }
    /// Where each body would be after the next step if nothing held it ([`Live::guess`]).
    pub fn guess(&self) -> Vec<(Vec3, Quat)> {
        self.live.guess()
    }
    pub fn poses(&self) -> Vec<(Vec3, Quat)> {
        self.live.poses()
    }
    /// How hard a hand that pulls `body` turns against its turning (mN·mm for each rad/s): what nothing ties to
    /// anything that stays would swing under it for long.
    pub fn steadied(&self, body: usize) -> f64 {
        self.steadied.get(body).copied().unwrap_or(0.0)
    }
    /// Runs one step with what the soft parts and the pointer do to the bodies, and the floor.
    pub fn step(&mut self, gives: &[Give]) -> std::result::Result<(), String> {
        let wrong = |e: solidcraft_dynamics::DynamicsError| e.to_string();
        let h = self.live.step_size();
        let furthest =
            self.held.iter().map(|h| h.rest.way(h.goal).length() / if matches!(h.rest, At::Slid(_)) { 100.0 } else { 1.0 }).fold(0.0, f64::max);
        for held in &mut self.held {
            held.rest = held.rest.gone(held.rest.way(held.goal) * (CATCHES_UP * h).min(GLIDES * h / furthest.max(1e-9)));
            match held.rest {
                At::Turned(a) | At::Slid(a) => self.live.hold_to(held.hold, &[a]),
                At::Ball(q) => {
                    let v = q.rotation_vector();
                    self.live.hold_to(held.hold, &[v.x, v.y, v.z]);
                }
            }
        }
        match &mut self.floor {
            Some(floor) => self.live.step_on(floor, gives),
            None => self.live.step(gives),
        }
        .map_err(wrong)
    }
    /// The joints that hold do so from now on as they are with the placements at `at` in the world: a step
    /// of a motion study, which the parts then follow as well as they can, smoothly. An angle goes the short way.
    pub fn hold_at(&mut self, at: &BTreeMap<u64, Mat>) {
        let mut poses = self.places.start.clone();
        for (id, to) in at {
            let Some((Some(body), _, was)) = self.places.placed.get(id) else { continue };
            let (Some(pose), Some(start), Some(back)) = (poses.get_mut(*body), self.places.start.get(*body), mat_inverse(was)) else { continue };
            let gone = mat_mul(to, &back);
            let col = |c: usize| apply_vector(&gone, [Vec3::X, Vec3::Y, Vec3::Z][c]);
            let Some(turn) = Quat::from_mat3(&Mat3::from_cols(col(0), col(1), col(2))) else { continue };
            *pose = (apply_point(&gone, start.0), turn.compose(start.1));
        }
        let values = self.live.values_at(&poses);
        for h in &mut self.held {
            let kind = self.map.joints.get(h.joint).map(|j| j.1);
            h.goal = kind.zip(values.get(h.joint)).and_then(|(kind, q)| At::of(kind, h.value, q)).unwrap_or(h.goal);
        }
    }
    /// Where the floor is (mm, world Z), if there is one.
    pub fn floor(&self) -> Option<f64> {
        self.floor.as_ref().map(Floor::height)
    }
    /// How far the lowest part is over the floor (mm); none without one.
    pub fn over_floor(&self) -> Option<f64> {
        self.floor.as_ref().map(|f| f.clear(&self.live.poses()))
    }
    /// How far the body that went furthest is from where it was in `poses`, a turn counted at 100 mm (mm).
    pub fn gone(&self, poses: &[(Vec3, Quat)]) -> f64 {
        let way = |(a, b): (&(Vec3, Quat), &(Vec3, Quat))| (b.0 - a.0).length() + 100.0 * b.1.compose(a.1.conjugate()).rotation_vector().length();
        poses.iter().zip(&self.live.poses()).map(way).fold(0.0, f64::max)
    }
    /// The placements that are elsewhere than in the design with the bodies at `poses`, each in its parent.
    pub fn moves(&self, poses: &[(Vec3, Quat)]) -> BTreeMap<u64, Mat> {
        let mut out = BTreeMap::new();
        for (id, (body, parent, _)) in &self.places.placed {
            // what moves with what it is in stays there
            if *body == self.places.body(*parent) {
                continue;
            }
            let within = if *parent == 0 { Some(IDENTITY) } else { mat_inverse(&self.places.at(poses, *parent)) };
            if let Some(back) = within {
                out.insert(*id, mat_mul(&back, &self.places.at(poses, *id)));
            }
        }
        out
    }
    /// Where it has the joints now.
    pub fn stand(&self) -> Forces {
        let values = self.live.values();
        let of = |(at, (id, kind)): (usize, &(u64, JointKind))| {
            let (now, first, design) = (values.get(at)?, self.first.get(at)?, self.map.initial_values.get(id)?);
            let q = match (kind, now.as_slice(), design.as_slice()) {
                (JointKind::Ball, [x, y, z], [a, b, c]) => joints::ball_values_from_rotation_vector(Vec3::new(*x, *y, *z), [*a, *b, *c])?.to_vec(),
                _ => {
                    let turns = |i: usize, v: f64| if kind.is_angle(i) { TAU * (v / TAU).round() } else { 0.0 };
                    now.iter().zip(first).zip(design).enumerate().map(|(i, ((now, first), design))| now + turns(i, design - first)).collect()
                }
            };
            Some((*id, q))
        };
        Forces { values: self.map.joints.iter().enumerate().filter_map(of).collect(), pace: None }
    }
}

/// The groups no chain of joints and soft parts (`ties`: what holds each) reaches from a fixed one.
pub(super) fn adrift(doc: &solidcraft_doc::Document, fixed: BTreeSet<usize>, group_of: &BTreeMap<u64, usize>, ties: &[Vec<u64>]) -> BTreeSet<usize> {
    let joints = doc.assembly.joints.iter().filter(|j| !j.suppressed).map(|j| vec![j.a.occurrence, j.b.occurrence]);
    let links: Vec<BTreeSet<usize>> =
        joints.chain(ties.iter().cloned()).map(|some| some.iter().filter_map(|o| group_of.get(o).copied()).collect()).collect();
    let mut reached = fixed;
    loop {
        let before = reached.len();
        for link in &links {
            if link.iter().any(|g| reached.contains(g)) {
                reached.extend(link);
            }
        }
        if reached.len() == before {
            return group_of.values().filter(|g| !reached.contains(g)).copied().collect();
        }
    }
}

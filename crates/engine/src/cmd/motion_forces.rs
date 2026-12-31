//! Forces on and off (`motion.forces`): the mechanism shown runs by itself, under its weight, its
//! soft parts and its joints' dampers, until they are turned off. Nothing of that is saved: turned off,
//! everything is where the design has it.
//!
//! What ties soft parts to it is worked out in the window, where they are: a [`Mechanism`] is the
//! stiff side, run one step at a time with what the soft ones do to it
//! ([`solidcraft_dynamics::Give`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use solidcraft_doc::IDENTITY;
use solidcraft_dynamics::{Give, Live};
use solidcraft_geom::Vec3Geom;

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
        "on?: bool (default: the other of what it is) → on, moving: how many rigid groups can move, joints: [{joint, values}] where they are now (degrees, mm), pace?: how fast it runs (1 is real time), warnings?. On, the assembly runs by itself in the \
         window: weight, soft parts that push back on what holds them, the damping and position drives of joint.dynamics, saved limits as hard stops. What no joint or soft \
         part ties to something grounded stays where it is. None of it is saved: off, everything is where the design has it",
    )];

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
    let on = params.on.unwrap_or(s.forces.is_none());
    let doc = s.doc.clone();
    let shown = |(id, q): &(u64, Vec<f64>)| {
        let kind = doc.assembly.joints.iter().find(|j| j.id == *id)?.kind;
        let values = q.iter().enumerate().map(|(i, v)| if kind.is_angle(i) { v.to_degrees() } else { *v }).collect();
        Some(JointValues { joint: *id, values, at_stop: None })
    };
    let mut out = ForcesResult { on, moving: 0, joints: Vec::new(), pace: None, warnings: Vec::new(), param_warnings: Vec::new() };
    if on {
        let mechanism = s.mechanism(1.0 / 960.0)?;
        (out.moving, out.warnings) = (mechanism.places.start.len(), mechanism.map.warnings);
        let now = s.forces.get_or_insert_default();
        (out.joints, out.pace) = (now.values.iter().filter_map(shown).collect(), now.pace);
    } else if s.forces.take().is_some() {
        s.end_play_preview();
    }
    serde_json::to_value(out).map_err(|e| EngineError::Other(e.to_string()))
}

/// The stiff parts of the design shown, ready to run.
pub struct Mechanism {
    live: Live,
    map: Mapping,
    pub places: Arc<Places>,
    /// What the solver said of each joint at the start, to count its turns as the design does.
    first: Vec<Vec<f64>>,
}

/// Where the placements are with the bodies anywhere. It stays the same while the mechanism runs, so each
/// soft part has it on its own thread.
pub struct Places {
    /// Each body's centre of mass and axes where the design has it.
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
    /// The design as it is shown, as a mechanism that runs in steps of `step` seconds: its soft parts
    /// left out, and with them their weight; what nothing ties to the ground stays.
    pub fn mechanism(&self, step: f64) -> Result<Mechanism> {
        let mut doc = placed_design(self);
        for o in &mut doc.occurrences {
            if let Some(at) = self.drag_moves().get(&o.id) {
                o.transform = *at;
            }
        }
        let soft = self.doc.soft_occurrences();
        let held_by = |joints: &Vec<u64>, soft: u64| {
            let on = self.doc.assembly.joints.iter().filter(|j| joints.contains(&j.id));
            on.map(|j| if j.a.occurrence == soft { j.b.occurrence } else { j.a.occurrence }).collect::<Vec<u64>>()
        };
        let ties: Vec<Vec<u64>> = soft.iter().map(|(id, joints)| held_by(joints, *id)).collect();
        doc.remove_occurrences(&soft.iter().map(|(id, _)| *id).collect());
        let (mut model, mut map) = model_from(self, &doc, Vec3::new(0.0, 0.0, -STANDARD_GRAVITY), Some(&ties))?;
        let left_out = inputs::dynamics(&map, &mut model);
        map.warnings.extend(left_out);
        let start = model.bodies.iter().map(|b| (b.position, b.orientation)).collect();
        let live = Live::new(&model, step).map_err(|e| bad(CMD, e.to_string()))?;
        let body = |id: u64| map.group_of.get(&id).and_then(|g| map.bodies.get(g)).map(|p| p.index);
        let placed = doc.occurrences.iter().map(|o| (o.id, (body(o.id), o.parent, joints::occurrence_world(&doc, o.id)))).collect();
        Ok(Mechanism { first: live.values(), live, map, places: Arc::new(Places { start, placed }) })
    }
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
    /// Where each body would be after the next step if nothing held it ([`Live::guess`]).
    pub fn guess(&self) -> Vec<(Vec3, Quat)> {
        self.live.guess()
    }
    pub fn poses(&self) -> Vec<(Vec3, Quat)> {
        self.live.poses()
    }
    /// Runs one step with what the soft parts and the pointer do to the bodies.
    pub fn step(&mut self, gives: &[Give]) -> std::result::Result<(), String> {
        self.live.step(gives).map_err(|e| e.to_string())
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

//! Soft parts (`Component::soft`) drawn bent between the faces their joints hold, and soft cables
//! (`CableRoute::soft`) between their anchors.
//!
//! The design has each part straight, and the model scene leaves a soft one out while it is drawn
//! here. Softcore measures the straight body once, on a thread of its own (seconds; the part is
//! drawn straight until then), and runs it there; a cable is known from its diameter and length,
//! and is there at once. Every frame tells that thread where the joints
//! have what holds the part: in the design, or in the frame of a joint drag, a drive or a study
//! shown now (`Session::drag_moves`). The bent mesh it gives back goes to the renderer's one
//! moving layer. A part that has come to rest costs nothing until something that holds it moves, or the
//! pointer takes hold of it and pulls ([`start`]).
//! The stiff parts in a contact set with it go to the thread as their own meshes: it gives way to them.
//! Stiff cables that run over joints are drawn here too, along their routes ([`super::laid_cables`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use cad_values::Vec3;
use softcore::part::{Cannot, Place, Soft, Straight, Stuff};
use softcore::{Quat, Solid, V3};
use solidcraft_engine::doc::{Document, IDENTITY, Mat, ModelBody, ModelState, SoftHold, SoftStuff, SoftTurns, mat_inverse, mat_mul};
use solidcraft_engine::geom::{Aabb3, Mesh};
use solidcraft_viewport::vec::Vec3Ops;

use super::forces::{Lead, Order};
use super::laid_cables::{self, Laid};
use super::{GpuScene, Pos2, Proj, SolveApp, c4, forces, look_color};
use crate::gpu::{BlockBuilder, BlockBytes, MovingLayer, PaletteIndex, SceneBlock, SceneSlot};

/// The cubes a part is measured with: some ten seconds for a coil spring, within a sixth of its
/// real stiffness.
const CUBES: f64 = 12_000.0;
/// Measured parts kept for when they come back (an undo, another placement).
const KEPT: usize = 24;
/// The threads the bent parts are made ready for the renderer on.
const THREADS: usize = 4;

/// What a part is measured from.
struct Rest {
    mesh: softcore::Mesh,
    stuff: Stuff,
    held: Vec<Vec<u32>>,
}

/// A soft part or cable of the design.
struct Found {
    /// Its placement, or the cable's route.
    id: u64,
    /// Its body in the world shown, and in its component.
    body: String,
    own: String,
    /// What the design calls it.
    label: String,
    holds: Vec<SoftHold>,
    /// The other parts it touches.
    others: Vec<u64>,
    around: Around,
    straight: Unbent,
    /// The same for what bends alike and is held alike.
    key: u64,
}

/// What a soft part or cable is before it bends.
enum Unbent {
    Part(Rest, Arc<Mesh>),
    /// Its diameter and length (m), and the way its middle lies off the line between its ends.
    Cable([f32; 2], Stuff, V3),
}

/// A part measured once for all its placements: the first thread to ask does it, the others wait.
type Known = Arc<OnceLock<Measured>>;
type Measured = Result<Arc<Straight>, Cannot>;

/// The stiff parts a soft one can touch, as Softcore takes them: of each that clamps it, in the
/// coordinates of the straight part as that hold has it, and the others, each in its own.
#[derive(Default)]
struct Around {
    holds: Vec<Option<softcore::Mesh>>,
    others: Vec<softcore::Mesh>,
    key: u64,
}

/// The bent mesh as the solver last had it, and the places it had then.
struct Bent {
    verts: Vec<V3>,
    normals: Vec<V3>,
    at: Vec<Place>,
    /// The box around it (mm).
    bounds: Aabb3,
    serial: u64,
    /// The same as the app's own mesh (mm), once something asks for it.
    mesh: OnceLock<Arc<Mesh>>,
}

/// What the window and a part's thread tell each other.
#[derive(Default)]
struct Told {
    to: Vec<Place>,
    hand: Hand,
    ended: bool,
    /// Forces are on: the mechanism's thread leads this one from here on.
    lead: Option<Lead>,
    part: Option<Measured>,
    bent: Option<Arc<Bent>>,
}

/// The vertex of a bent mesh the pointer has hold of, and where it pulls it.
type Hand = Option<(usize, V3)>;

/// A part's own thread. It ends with this.
struct Runner {
    told: Arc<(Mutex<Told>, Condvar)>,
}

impl Drop for Runner {
    fn drop(&mut self) {
        self.told.0.lock().unwrap_or_else(|e| e.into_inner()).ended = true;
        self.told.1.notify_all();
    }
}

impl Runner {
    /// Start on what `measure` says of the part. It comes to bow the way `bow` until its holds have it.
    fn start(measure: impl FnOnce() -> Measured + Send + 'static, around: Around, bow: V3, to: Vec<Place>, ctx: egui::Context) -> Option<Runner> {
        let told = Arc::new((Mutex::new(Told { to, ..Told::default() }), Condvar::new()));
        let mine = told.clone();
        std::thread::Builder::new().name("soft part".into()).spawn(move || run(measure, &around, bow, &mine, &ctx)).ok()?;
        Some(Runner { told })
    }

    fn told<T>(&self, f: impl FnOnce(&mut Told) -> T) -> T {
        f(&mut self.told.0.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Tell the thread where what holds the part is now.
    fn hold(&self, to: &[Place]) {
        if self.told(|t| std::mem::replace(&mut t.to, to.to_vec()) != to) {
            self.told.1.notify_all();
        }
    }

    /// Tell the thread what the pointer does with the part.
    fn pull(&self, hand: Hand) {
        self.told(|t| t.hand = hand);
        self.told.1.notify_all();
    }
}

fn run(measure: impl FnOnce() -> Measured, around: &Around, bow: V3, told: &(Mutex<Told>, Condvar), ctx: &egui::Context) {
    let lock = || told.0.lock().unwrap_or_else(|e| e.into_inner());
    let part = measure();
    lock().part = Some(part.clone());
    ctx.request_repaint();
    let Ok(part) = part else { return };
    let Some(first) = lock().to.first().copied() else { return };
    let solid = |m: &softcore::Mesh| Arc::new(Solid::new(m));
    let holds: Vec<_> = around.holds.iter().map(|m| m.as_ref().map(solid)).collect();
    let mut soft = Soft::among(part, first, &holds, &around.others.iter().map(solid).collect::<Vec<_>>());
    soft.bow(bow);
    let (mut last, mut shown) = (Instant::now(), false);
    let mut serial = 0;
    let mut show = |soft: &Soft| {
        let (mut verts, mut normals) = (Vec::new(), Vec::new());
        soft.shape(&mut verts, &mut normals);
        serial += 1;
        let mut bounds = Aabb3::EMPTY;
        verts.iter().for_each(|v| bounds.add(millimeters(v)));
        lock().bent = Some(Arc::new(Bent { verts, normals, at: soft.holds(), bounds, serial, mesh: OnceLock::new() }));
        ctx.request_repaint();
    };
    loop {
        let (to, hand, ended, lead) = {
            let mut t = lock();
            // it is led from where its joints have it, not on its way there
            let lead = if shown && !soft.behind(&t.to) { t.lead.take() } else { None };
            (t.to.clone(), t.hand, t.ended, lead)
        };
        if ended {
            return;
        }
        if let Some(lead) = lead {
            led(&mut soft, &lead, || lock().hand, &mut show);
            last = Instant::now();
            continue;
        }
        let start = Instant::now();
        let gone = start.duration_since(last).as_secs_f32().clamp(1.0 / 120.0, 1.0 / 30.0);
        last = start;
        soft.pull(hand);
        let moves = soft.go(&to, gone);
        // The way from straight to where its joints hold it is not shown.
        if !shown && moves && soft.behind(&to) {
            last = Instant::now().checked_sub(Duration::from_millis(33)).unwrap_or(last);
            continue;
        }
        if moves || !shown {
            shown = true;
            show(&soft);
            if let Some(rest) = Duration::from_millis(8).checked_sub(start.elapsed()) {
                std::thread::sleep(rest);
            }
        } else {
            let t = lock();
            let _unused = told.1.wait_while(t, |t| t.to == to && t.hand == hand && !t.ended && t.lead.is_none());
            last = Instant::now().checked_sub(Duration::from_millis(16)).unwrap_or(last);
        }
    }
}

/// Forces on: the part goes step by step with the mechanism that holds it, until that ends.
fn led(soft: &mut Soft, lead: &Lead, hand: impl Fn() -> Hand, show: &mut impl FnMut(&Soft)) {
    while let Ok(order) = lead.orders.recv() {
        match order {
            Order::Lean(poses) => {
                soft.pull(hand());
                if lead.answers.send((lead.give(soft, &poses), soft.calm())).is_err() {
                    return;
                }
            }
            Order::Follow(poses, shown) => {
                lead.follow(soft, &poses);
                if shown {
                    show(soft);
                }
            }
        }
    }
}

/// A placement of a soft part, or a soft cable.
struct Live {
    /// Its body in the world shown, and in its component.
    body: String,
    own: String,
    holds: Vec<SoftHold>,
    /// The other parts it touches, and what `Around` was made from.
    others: Vec<u64>,
    around: u64,
    key: u64,
    /// What the design calls the part.
    label: String,
    /// It cannot be measured, and that has been said.
    refused: bool,
    mesh: Arc<Mesh>,
    runner: Runner,
    /// The vertices of the bent mesh along each of its edges, once it is measured.
    lines: Option<Vec<Vec<u32>>>,
    skin: Option<Arc<Skin>>,
    /// Its triangles and edges as last drawn, and what they were made from.
    block: Option<(u64, Arc<BlockBytes>)>,
}

/// The soft parts of the design shown.
#[derive(Default)]
pub(crate) struct SoftParts {
    /// The design and model they were found in.
    of: Option<(Arc<Document>, Arc<ModelState>)>,
    live: BTreeMap<u64, Live>,
    laid: Vec<Laid>,
    known: Vec<(u64, Known)>,
    pulled: Option<Pulled>,
    /// The bodies drawn bent this frame, which the model scene leaves out.
    drawn: BTreeSet<String>,
    /// What the scene in the slot was built from.
    built: u64,
    key: u64,
    slot: SceneSlot,
}

/// The soft part the pointer has hold of: its placement, the vertex of its bent mesh, where the pointer
/// was then at its depth and the vertex from there, and the way the view looked: the pointer moves it
/// across that.
#[derive(Clone, Copy)]
struct Pulled {
    occurrence: u64,
    vertex: usize,
    at: Vec3,
    off: Vec3,
    normal: Vec3,
}

/// How far beside a soft part it can still be taken hold of (points): a coil spring is mostly gaps.
const REACH: f32 = 6.0;

/// Take hold of the soft part under `p`, or right beside it and not behind what is there: it bends
/// after the pointer and swings back once let go. The joints and the design stay as they are, for a
/// soft part moves nothing until forces are on; then the stiff parts are pulled in the same way.
/// False where there is no such part.
pub(crate) fn start(app: &mut SolveApp, proj: &Proj, p: Pos2) -> bool {
    start_soft(app, proj, p) || forces::start_pull(app, proj, p)
}

fn start_soft(app: &mut SolveApp, proj: &Proj, p: Pos2) -> bool {
    if app.viewport.soft_parts.drawn.is_empty() || !crate::drag_scope::moves_parts(app) {
        return false;
    }
    let (eye, way) = proj.ray(p);
    let under = crate::occurrence_drag::grabbed_face(app, proj, p);
    let deep = |at: &Vec3| (*at - eye).dot(way);
    let front = under.as_ref().map_or(f64::INFINITY, |(_, at)| deep(at));
    let beside = (0..8).map(|k| p + REACH * egui::Vec2::angled(k as f32 * std::f32::consts::FRAC_PI_4));
    let soft = under.filter(|(body, _)| draws(app, body)).or_else(|| {
        beside.filter_map(|q| crate::occurrence_drag::grabbed_face(app, proj, q)).find(|(body, at)| draws(app, body) && deep(at) < front)
    });
    let Some((body, at)) = soft else { return false };
    let from = |v: &V3| (*v - meters(at)).len();
    let live = &app.viewport.soft_parts.live;
    let nearest = live.iter().find(|(_, l)| l.body == body).and_then(|(id, l)| {
        let bent = l.runner.told(|t| t.bent.clone())?;
        let (vertex, _) = bent.verts.iter().enumerate().min_by(|a, b| from(a.1).total_cmp(&from(b.1)))?;
        Some((*id, vertex, millimeters(bent.verts.get(vertex)?)))
    });
    let Some((occurrence, vertex, from)) = nearest else { return false };
    let at = eye + way * deep(&at);
    app.viewport.hover = None;
    app.viewport.soft_parts.pulled = Some(Pulled { occurrence, vertex, at, off: from - at, normal: way });
    true
}

/// Whether the pointer has hold of a soft part, or of a stiff one with forces on.
pub(crate) fn pulling(app: &SolveApp) -> bool {
    app.viewport.soft_parts.pulled.is_some() || forces::pulling(app)
}

/// The pointer is at `p`: the part it has hold of comes after it.
pub(crate) fn pull_to(app: &SolveApp, proj: &Proj, p: Pos2) {
    forces::pull_to(app, proj, p);
    let s = &app.viewport.soft_parts;
    let Some((h, l)) = s.pulled.and_then(|h| Some((h, s.live.get(&h.occurrence)?))) else { return };
    let (o, way) = proj.ray(p);
    let to = o + way * ((h.at - o).dot(h.normal) / way.dot(h.normal));
    if to.is_finite() {
        l.runner.pull(Some((h.vertex, meters(to + h.off))));
        forces::stir(app);
    }
}

/// Let go of the part the pointer has hold of. False when there is none.
pub(crate) fn let_go(app: &mut SolveApp) -> bool {
    let s = &mut app.viewport.soft_parts;
    let Some(h) = s.pulled.take() else { return forces::let_go(app) };
    if let Some(l) = s.live.get(&h.occurrence) {
        l.runner.pull(None);
    }
    forces::stir(app);
    true
}

/// Whether the soft parts of the design shown are all found and measured, so that they can be led.
pub(super) fn measured(app: &SolveApp) -> bool {
    let (s, now) = (&app.viewport.soft_parts, &app.session);
    let found = s.of.as_ref().is_some_and(|(d, m)| Arc::ptr_eq(d, &now.doc) && Arc::ptr_eq(m, &now.model.state()));
    (found && measuring(app).is_none()) || !now.doc.any_soft()
}

/// Forces are on: each soft part's thread is led from here on, by what `by` makes of its holds and the
/// other parts it touches. One that stays as modeled does nothing.
pub(super) fn led_by(app: &SolveApp, mut by: impl FnMut(&[SoftHold], &[u64]) -> Lead) {
    for l in app.viewport.soft_parts.live.values() {
        if l.runner.told(|t| matches!(t.part, Some(Ok(_)))) {
            // it starts where its holders are shown now, which may be far from where they were last
            l.runner.hold(&places(app, &l.holds, &l.others));
            let lead = by(&l.holds, &l.others);
            l.runner.told(|t| t.lead = Some(lead));
            l.runner.told.1.notify_all();
        }
    }
}

/// Body `name` is drawn bent, not from the model scene.
pub(crate) fn draws(app: &SolveApp, name: &str) -> bool {
    app.viewport.soft_parts.drawn.contains(name)
}

/// The bodies the model scene leaves out.
pub(crate) fn drawn(app: &SolveApp) -> &BTreeSet<String> {
    &app.viewport.soft_parts.drawn
}

/// Body `name` bent as it is drawn, in the app's own terms: faces, edges and millimeters.
pub(crate) fn mesh(app: &SolveApp, name: &str) -> Option<Arc<Mesh>> {
    let s = &app.viewport.soft_parts;
    if let Some(l) = s.laid.iter().find(|l| l.body == name && s.drawn.contains(name)) {
        return Some(l.mesh.clone());
    }
    let l = s.drawn.contains(name).then(|| s.live.values().find(|l| l.body == name)).flatten()?;
    let (part, bent) = l.runner.told(|t| (t.part.clone(), t.bent.clone()));
    let (Some(Ok(part)), Some(bent)) = (part, bent) else { return None };
    let made = bent.mesh.get_or_init(|| {
        let positions: Vec<Vec3> = bent.verts.iter().map(millimeters).collect();
        let normals = bent.normals.iter().map(|n| Vec3::new(f64::from(n.x), f64::from(n.y), f64::from(n.z))).collect();
        let (triangles, from) = part.triangles();
        let tri_face = from.iter().map(|t| l.mesh.tri_face.get(*t as usize).copied().unwrap_or_default()).collect();
        let along = |line: &Vec<u32>| line.iter().filter_map(|i| positions.get(*i as usize).copied()).collect();
        let edges = l.lines.iter().flatten().map(along).collect();
        Arc::new(Mesh { edges, normals, triangles: triangles.to_vec(), tri_face, positions, ..(*l.mesh).clone() })
    });
    Some(made.clone())
}

/// The box around body `name` bent as it is drawn: without its mesh being made for it.
pub(crate) fn bounds(app: &SolveApp, name: &str) -> Option<Aabb3> {
    let s = &app.viewport.soft_parts;
    if let Some(l) = s.laid.iter().find(|l| l.body == name && s.drawn.contains(name)) {
        return Some(l.bounds);
    }
    let l = s.drawn.contains(name).then(|| s.live.values().find(|l| l.body == name)).flatten()?;
    l.runner.told(|t| t.bent.as_ref().map(|b| b.bounds))
}

/// Which shape the soft parts have now: another number, another shape.
pub(crate) fn shape(app: &SolveApp) -> u64 {
    app.viewport.soft_parts.built
}

/// A soft part still being measured, drawn as modeled until then: its placement and what the design calls it.
pub(crate) fn measuring(app: &SolveApp) -> Option<(u64, &str)> {
    let mut live = app.viewport.soft_parts.live.iter();
    live.find(|(_, l)| l.runner.told(|t| t.part.is_none())).map(|(id, l)| (*id, l.label.as_str()))
}

/// This frame's layer: the soft parts bent.
pub(crate) fn layer(app: &SolveApp) -> Option<MovingLayer> {
    let s = &app.viewport.soft_parts;
    let still = std::array::from_fn(|c| std::array::from_fn(|r| if c == r { 1.0 } else { 0.0 }));
    (!s.drawn.is_empty()).then(|| MovingLayer { key: s.key, slot: s.slot.clone(), transform: still })
}

/// Follow the design and the frame shown: which parts are soft, where the joints have what holds
/// them, and the scene of them bent. `free`: the renderer's one moving layer is not taken.
pub(crate) fn follow(app: &mut SolveApp, ctx: &egui::Context, free: bool) {
    let mut s = std::mem::take(&mut app.viewport.soft_parts);
    if app.session.doc.any_soft() && app.viewport.gpu.is_some() {
        find(app, ctx, &mut s);
        for l in s.live.values() {
            l.runner.hold(&places(app, &l.holds, &l.others));
        }
        for l in &mut s.laid {
            l.follow(&app.session.doc, &|o| shown_at(app, o));
        }
        for l in s.live.values_mut() {
            if let (false, Some(Err(cannot))) = (l.refused, l.runner.told(|t| t.part.clone())) {
                l.refused = true;
                app.set_localized_status(solidcraft_ui_text::format("soft.stays_stiff", &[("name", &l.label), ("why", &cannot.to_string())]), true);
            }
        }
        draw(app, &mut s, free);
    } else if s.of.is_some() {
        s = SoftParts { key: s.key, known: std::mem::take(&mut s.known), ..SoftParts::default() };
    }
    app.viewport.soft_parts = s;
}

/// Where a placement is in the frame shown: a preview's, else a drag's or a study's, over the
/// moves not captured, over the design.
pub(crate) fn shown_at(app: &SolveApp, occurrence: u64) -> Mat {
    let s = &app.session;
    let still = BTreeMap::new();
    let (doc, dragged, pending) = app.preview.posed().map_or_else(|| (&*s.doc, s.drag_moves(), &s.pending_moves), |posed| (posed, &still, &still));
    placed_at(doc, occurrence, |o| dragged.get(&o).or_else(|| pending.get(&o)))
}

/// Where a placement is in the world, each one on the way up to it where `moved` has it in its parent.
pub(super) fn placed_at<'a>(doc: &'a Document, occurrence: u64, moved: impl Fn(u64) -> Option<&'a Mat>) -> Mat {
    let mut m = IDENTITY;
    let mut at = doc.occurrences.iter().find(|o| o.id == occurrence);
    for _ in 0..solidcraft_engine::doc::MAX_PLACEMENT_DEPTH {
        let Some(o) = at else { break };
        m = mat_mul(moved(o.id).unwrap_or(&o.transform), &m);
        at = if o.parent == 0 { None } else { doc.occurrence_of(o.parent) };
    }
    m
}

/// Where the holds have the part now, then where the other parts it touches are.
fn places(app: &SolveApp, holds: &[SoftHold], others: &[u64]) -> Vec<Place> {
    let holds = solidcraft_engine::doc::soft_places(holds, &|id| shown_at(app, id));
    holds.iter().map(place).chain(others.iter().map(|other| place(&shown_at(app, *other)))).collect()
}

/// A placement (mm) as Softcore takes it (m).
pub(super) fn place(m: &Mat) -> Place {
    let r = |row: usize, col: usize| m[col][row];
    // the largest of the four parts first, so nothing is divided by a small one
    let four =
        [1.0 + r(0, 0) - r(1, 1) - r(2, 2), 1.0 - r(0, 0) + r(1, 1) - r(2, 2), 1.0 - r(0, 0) - r(1, 1) + r(2, 2), 1.0 + r(0, 0) + r(1, 1) + r(2, 2)];
    let q = if four[3] >= four[0] && four[3] >= four[1] && four[3] >= four[2] {
        [r(2, 1) - r(1, 2), r(0, 2) - r(2, 0), r(1, 0) - r(0, 1), four[3]]
    } else if four[0] >= four[1] && four[0] >= four[2] {
        [four[0], r(0, 1) + r(1, 0), r(0, 2) + r(2, 0), r(2, 1) - r(1, 2)]
    } else if four[1] >= four[2] {
        [r(0, 1) + r(1, 0), four[1], r(1, 2) + r(2, 1), r(0, 2) - r(2, 0)]
    } else {
        [r(0, 2) + r(2, 0), r(1, 2) + r(2, 1), four[2], r(1, 0) - r(0, 1)]
    };
    let [x, y, z, w] = q.map(|v| v as f32);
    let [tx, ty, tz] = [m[3][0], m[3][1], m[3][2]].map(|v| (v * 1e-3) as f32);
    (Quat { v: softcore::v3(x, y, z), w }.unit(), softcore::v3(tx, ty, tz))
}

/// The soft parts and cables of the design, each on a thread of its own: found again when the design
/// or its model changes. One whose body, stiffness and held faces are as they were goes on.
fn find(app: &SolveApp, ctx: &egui::Context, s: &mut SoftParts) {
    let (doc, model) = (app.session.doc.clone(), app.session.model.state());
    if s.of.as_ref().is_some_and(|(d, m)| Arc::ptr_eq(d, &doc) && Arc::ptr_eq(m, &model)) {
        return;
    }
    let mut before = std::mem::take(&mut s.live);
    let (placed, own) = world_names(app, &doc, &model);
    let parts = doc.soft_occurrences();
    let parts = parts.iter().filter_map(|(occurrence, joints)| part(&doc, &model, *occurrence, joints, placed.get(occurrence)?.clone()));
    let cables = model.bodies.iter().filter_map(|b| cable(&doc, b, own.get(&b.name)?.clone()));
    for Found { id, body, own, label, holds, others, around, straight, key } in parts.chain(cables) {
        let live = match before.remove(&id).filter(|l| l.key == key && l.around == around.key) {
            Some(l) => {
                let mesh = if let Unbent::Part(_, mesh) = straight { mesh } else { l.mesh.clone() };
                Live { holds, others, body, own, label, mesh, ..l }
            }
            None => {
                let (to, beside) = (places(app, &holds, &others), around.key);
                let (mesh, runner) = match straight {
                    Unbent::Part(rest, mesh) => {
                        let known = match s.known.iter().find(|(k, _)| *k == key) {
                            Some((_, known)) => known.clone(),
                            None => {
                                let known = Known::default();
                                s.known.push((key, known.clone()));
                                let over = s.known.len().saturating_sub(KEPT);
                                s.known.drain(..over);
                                known
                            }
                        };
                        let measure =
                            move || known.get_or_init(|| Straight::measure(&rest.mesh, rest.stuff, &rest.held, CUBES).map(Arc::new)).clone();
                        (mesh, Runner::start(measure, around, V3::ZERO, to, ctx.clone()))
                    }
                    Unbent::Cable([diameter, length], stuff, bow) => {
                        let part = Straight::wire(diameter, length, stuff).map(Arc::new);
                        let mesh = part.as_ref().map_or_else(|_| Arc::default(), |p| Arc::new(as_drawn(p.mesh())));
                        (mesh, Runner::start(move || part, around, bow, to, ctx.clone()))
                    }
                };
                let Some(runner) = runner else { continue };
                Live { body, own, label, refused: false, holds, others, around: beside, key, mesh, runner, lines: None, skin: None, block: None }
            }
        };
        s.live.insert(id, live);
    }
    s.laid = laid_cables::of(&doc, &model, &own);
    s.of = Some((doc, model));
    s.built = 0;
}

/// The soft part placed as `occurrence`, whose body the world calls `name`.
fn part(doc: &Document, model: &ModelState, occurrence: u64, joints: &[u64], name: String) -> Option<Found> {
    let component = doc.occurrences.iter().find(|o| o.id == occurrence)?.component;
    let body = model.bodies.iter().find(|b| b.component == component)?;
    let stuff = doc.soft_stuff(component, body.definition_name())?;
    let label = doc.components.iter().find(|c| c.id == component).map(|c| c.name.clone()).unwrap_or_default();
    let mesh = body.mesh();
    let (mut holds, mut held) = (Vec::new(), Vec::new());
    for j in joints.iter().filter_map(|id| doc.assembly.joints.iter().find(|j| j.id == *id)) {
        let side = if j.a.occurrence == occurrence { &j.a } else { &j.b };
        let faces: BTreeSet<u32> =
            side.snap.own_faces().into_iter().filter_map(|n| solidcraft_engine::doc::face_called(body, n)).map(|f| f as u32).collect();
        let on: Vec<u32> = (0u32..).zip(&mesh.tri_face).filter(|(_, f)| faces.contains(f)).map(|(t, _)| t).collect();
        if on.is_empty() {
            continue;
        }
        if let Some(hold) = solidcraft_engine::doc::joints::held_from(doc, model, j, occurrence) {
            holds.push(hold);
            held.push(on);
        }
    }
    let (rest, key) = rest(&mesh, stuff, held);
    let mut others = doc.touched_by_soft(occurrence);
    let around = around(doc, model, &holds, &mut others);
    Some(Found { id: occurrence, body: name, own: body.name.clone(), label, holds, others, around, straight: Unbent::Part(rest, mesh), key })
}

/// The soft cable `body` is, which the world calls `name`. It comes to bow the way it is laid.
fn cable(doc: &Document, body: &ModelBody, name: String) -> Option<Found> {
    let route = doc.cable_of(body).filter(|r| r.bends().is_some())?;
    let cable = doc.soft_cable(route).ok()?;
    let stuff = made_of(doc.cable_stuff(route, body.definition_name()));
    let size = [cable.diameter, cable.length].map(|v| (v * 1e-3) as f32);
    let ends = solidcraft_engine::doc::soft_places(&cable.holds, &|id| solidcraft_engine::doc::joints::occurrence_world(doc, id));
    let middle = ends.iter().zip(&cable.holds).fold(Vec3::ZERO, |sum, (m, h)| sum + solidcraft_engine::doc::apply_point(m, h.at) * 0.5);
    let laid = body.mesh();
    let bow = laid.positions.iter().fold(Vec3::ZERO, |sum, p| sum + (*p - middle) / laid.positions.len() as f64);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    [size[0], size[1], stuff.young as f32, stuff.density as f32].map(f32::to_bits).hash(&mut h);
    Some(Found {
        id: route.id,
        body: name,
        own: body.name.clone(),
        label: route.name.clone(),
        holds: cable.holds.to_vec(),
        others: Vec::new(),
        around: Around { holds: vec![None, None], ..Around::default() },
        straight: Unbent::Cable(size, stuff, meters(bow)),
        key: h.finish(),
    })
}

/// A cable's mesh as the app's own: all one face.
fn as_drawn(m: &softcore::Mesh) -> Mesh {
    Mesh { positions: m.verts.iter().map(millimeters).collect(), triangles: m.tris.clone(), tri_face: vec![0; m.tris.len()], ..Mesh::default() }
}

/// The names in the world of the one body each placement puts there, and of the design's own bodies.
fn world_names(app: &SolveApp, doc: &Document, model: &ModelState) -> (HashMap<u64, String>, HashMap<String, String>) {
    let Ok(world) = app.session.world_state() else { return Default::default() };
    let paths = solidcraft_engine::doc::world_body_paths(doc, model);
    let (mut placed, mut own) = (HashMap::new(), HashMap::new());
    for (b, path) in world.bodies.iter().zip(&paths) {
        match path.last() {
            Some(id) => drop(placed.insert(*id, b.name.clone())),
            None => drop(own.insert(b.definition_name().to_string(), b.name.clone())),
        }
    }
    (placed, own)
}

fn millimeters(v: &V3) -> Vec3 {
    Vec3::new(f64::from(v.x) * 1e3, f64::from(v.y) * 1e3, f64::from(v.z) * 1e3)
}

fn meters(p: Vec3) -> V3 {
    softcore::v3((p.x * 1e-3) as f32, (p.y * 1e-3) as f32, (p.z * 1e-3) as f32)
}

/// What a soft part touches: `others`, of which those that clamp it go with their holds and leave the list.
fn around(doc: &Document, model: &ModelState, holds: &[SoftHold], others: &mut Vec<u64>) -> Around {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let mut shape = |occurrence: u64, to: &Mat| {
        let component = doc.occurrences.iter().find(|o| o.id == occurrence)?.component;
        let mut all = softcore::Mesh { verts: Vec::new(), tris: Vec::new() };
        for mesh in model.bodies.iter().filter(|b| b.component == component).map(ModelBody::mesh) {
            let first = all.verts.len() as u32;
            let put = |p: &Vec3| {
                Vec3::new(
                    to[0][0] * p.x + to[1][0] * p.y + to[2][0] * p.z + to[3][0],
                    to[0][1] * p.x + to[1][1] * p.y + to[2][1] * p.z + to[3][1],
                    to[0][2] * p.x + to[1][2] * p.y + to[2][2] * p.z + to[3][2],
                )
            };
            all.verts.extend(mesh.positions.iter().map(|p| meters(put(p))));
            all.tris.extend(mesh.triangles.iter().map(|t| t.map(|i| i + first)));
        }
        // to the micron: the same part in the same place counts as the same
        all.verts.iter().for_each(|v| [v.x, v.y, v.z].map(|a| (a * 1e6).round() as i32).hash(&mut h));
        (occurrence, &all.tris).hash(&mut h);
        (!all.tris.is_empty()).then_some(all)
    };
    let clamps = |h: &SoftHold, id: u64| h.by == id && h.turns == SoftTurns::No;
    let held = holds.iter().map(|h| if others.iter().any(|id| clamps(h, *id)) { shape(h.by, &mat_inverse(&h.on)?) } else { None }).collect();
    others.retain(|id| !holds.iter().any(|h| clamps(h, *id)));
    let mut meshes = Vec::new();
    others.retain(|id| shape(*id, &IDENTITY).map(|m| meshes.push(m)).is_some());
    Around { holds: held, others: meshes, key: h.finish() }
}

fn rest(mesh: &Mesh, stuff: SoftStuff, held: Vec<Vec<u32>>) -> (Rest, u64) {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let verts: Vec<V3> = mesh.positions.iter().map(|p| meters(*p)).collect();
    verts.iter().for_each(|v| [v.x, v.y, v.z].map(f32::to_bits).hash(&mut h));
    (&mesh.triangles, &held).hash(&mut h);
    [stuff.young, stuff.poisson, stuff.density].map(f64::to_bits).hash(&mut h);
    (Rest { mesh: softcore::Mesh { verts, tris: mesh.triangles.clone() }, stuff: made_of(stuff), held }, h.finish())
}

fn made_of(stuff: SoftStuff) -> Stuff {
    Stuff { young: stuff.young, poisson: stuff.poisson, density: stuff.density }
}

/// The scene of the soft parts as they are now, and which bodies it draws. Each is a block of its
/// own, so that one at rest is neither built nor sent to the renderer again.
fn draw(app: &SolveApp, s: &mut SoftParts, free: bool) {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let mut scene = GpuScene::default();
    let (mut drawn, mut due) = (BTreeSet::new(), Vec::new());
    let model = s.of.as_ref().map(|(_, m)| m.clone());
    if free {
        for l in s.laid.iter_mut().filter(|l| l.serial > 0 && app.body_drawn(&l.body)) {
            let Some(body) = model.as_ref().and_then(|m| m.body(&l.own)) else { continue };
            let paint = Paint::of(app, &mut scene, body);
            let mut made = std::collections::hash_map::DefaultHasher::new();
            (&paint, l.serial).hash(&mut made);
            let made = made.finish();
            (&l.body, made).hash(&mut h);
            drawn.insert(l.body.clone());
            if l.block.as_ref().is_none_or(|(of, _)| *of != made) {
                l.block = Some((made, l.bytes(paint.own, paint.ink)));
            }
        }
        for (id, l) in s.live.iter_mut().filter(|(_, l)| app.body_drawn(&l.body)) {
            let (part, bent) = l.runner.told(|t| (t.part.clone(), t.bent.clone()));
            let (Some(Ok(part)), Some(bent)) = (part, bent) else { continue };
            let Some(body) = model.as_ref().and_then(|m| m.body(&l.own)) else { continue };
            l.lines.get_or_insert_with(|| edge_lines(&l.mesh, &part));
            let (paint, to) = (Paint::of(app, &mut scene, body), places(app, &l.holds, &[]));
            let mut made = std::collections::hash_map::DefaultHasher::new();
            paint.hash(&mut made);
            let of = made.finish();
            let skin = match l.skin.take().filter(|s| s.paint == of) {
                Some(skin) => skin,
                None => Arc::new(Skin::new(&l.mesh, &part, &paint, of)),
            };
            l.skin = Some(skin.clone());
            (l.key, bent.serial).hash(&mut made);
            to.iter().for_each(|(q, p)| [q.v.x, q.v.y, q.v.z, q.w, p.x, p.y, p.z].map(f32::to_bits).hash(&mut made));
            let made = made.finish();
            (id, made).hash(&mut h);
            drawn.insert(l.body.clone());
            if l.block.as_ref().is_none_or(|(of, _)| *of != made) {
                due.push(Due { id: *id, made, part, bent, skin, ink: paint.ink, to });
            }
        }
    }
    (Arc::as_ptr(&app.session.doc) as usize, app.ui.visual_style).hash(&mut h);
    let key = h.finish() | 1;
    // A scene the renderer let go of (a frame without this layer) is handed over again.
    if key == s.built && drawn == s.drawn {
        return;
    }
    let built = side_by_side(&due, |d| s.live.get(&d.id).map(|l| (d.made, bend(&l.mesh, l.lines.as_deref().unwrap_or_default(), d))));
    for (d, block) in due.iter().zip(built) {
        if let Some(l) = s.live.get_mut(&d.id) {
            l.block = block;
        }
    }
    for (id, l) in s.live.iter().filter(|(_, l)| drawn.contains(&l.body)) {
        let mut of = std::collections::hash_map::DefaultHasher::new();
        ("soft part", id).hash(&mut of);
        scene.blocks.extend(l.block.as_ref().map(|(_, bytes)| SceneBlock { key: of.finish(), bytes: bytes.clone() }));
    }
    for l in s.laid.iter().filter(|l| drawn.contains(&l.body)) {
        let mut of = std::collections::hash_map::DefaultHasher::new();
        ("laid cable", &l.own).hash(&mut of);
        scene.blocks.extend(l.block.as_ref().map(|(_, bytes)| SceneBlock { key: of.finish(), bytes: bytes.clone() }));
    }
    s.built = if drawn.is_empty() { 0 } else { key };
    s.drawn = drawn;
    if scene.blocks.is_empty() {
        return;
    }
    s.key += 1;
    if let Ok(mut slot) = s.slot.lock() {
        *slot = Some(scene);
    }
}

/// `f` of each of `all`, worked out side by side: this thread and some others take the next one
/// as they come free.
fn side_by_side<T: Sync, R: Send>(all: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let some = || {
        let mut mine = Vec::new();
        while let (i, Some(one)) = {
            let i = next.fetch_add(1, Ordering::Relaxed);
            (i, all.get(i))
        } {
            mine.push((i, f(one)));
        }
        mine
    };
    let others = std::thread::available_parallelism().map_or(1, usize::from).min(THREADS).min(all.len()).saturating_sub(1);
    let mut done = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..others).filter_map(|_| std::thread::Builder::new().spawn_scoped(scope, some).ok()).collect();
        let mut done = some();
        done.extend(threads.into_iter().filter_map(|t| t.join().ok()).flatten());
        done
    });
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, r)| r).collect()
}

/// Along which vertices of the bent mesh each of the body's edges runs.
fn edge_lines(mesh: &Mesh, part: &Straight) -> Vec<Vec<u32>> {
    mesh.edges.iter().map(|e| part.line(&e.iter().map(|p| meters(*p)).collect::<Vec<V3>>()).unwrap_or_default()).collect()
}

/// Which colors of the scene a part is drawn in: its own, those of faces with one of their own,
/// and its edges' where they are drawn.
#[derive(Hash)]
struct Paint {
    own: Option<PaletteIndex>,
    faces: BTreeMap<u32, PaletteIndex>,
    ink: Option<PaletteIndex>,
}

impl Paint {
    fn of(app: &SolveApp, scene: &mut GpuScene, b: &ModelBody) -> Paint {
        let tk = super::Tokens::get();
        let look = super::resolve_appearance(app, &app.session.doc, b);
        let base = look.component.or(look.body).unwrap_or(tk.body);
        let mut color = |c: egui::Color32, pbr| {
            let i = scene.color(c4(c));
            Arc::make_mut(&mut scene.palette).set_material(i, super::finish(c, pbr));
            i
        };
        let (shaded, edges, _) = super::style_flags(app.ui.visual_style);
        let own = shaded.then(|| color(base, look.pbr));
        let faces = look.face_looks.iter().map(|(f, l)| (*f as u32, color(look_color(l), l.pbr))).collect();
        let ink = (edges || !shaded).then(|| scene.color(c4(if shaded { tk.body_edge } else { super::wire_ink() })));
        Paint { own, faces, ink }
    }
}

/// A part to draw anew: as it is bent, in which colors, and where its joints have it now.
struct Due {
    id: u64,
    /// What its block is made from ([`Live::block`]).
    made: u64,
    part: Arc<Straight>,
    bent: Arc<Bent>,
    skin: Arc<Skin>,
    ink: Option<PaletteIndex>,
    to: Vec<Place>,
}

/// How a part's bent mesh goes to the renderer: each vertex once for every color it is drawn in,
/// and the corners of the triangles among them, which stay the same while it bends.
struct Skin {
    /// What it is colored by.
    paint: u64,
    verts: Vec<(u32, PaletteIndex)>,
    corners: Arc<Vec<Range<u32>>>,
}

impl Skin {
    fn new(mesh: &Mesh, part: &Straight, paint: &Paint, of: u64) -> Skin {
        let (mut verts, mut corners, mut at) = (Vec::new(), Vec::new(), HashMap::new());
        if let Some(own) = paint.own {
            let (tris, from) = part.triangles();
            for (t, from) in tris.iter().zip(from) {
                let c = *mesh.tri_face.get(*from as usize).and_then(|f| paint.faces.get(f)).unwrap_or(&own);
                for i in t {
                    let k = *at.entry((*i, c)).or_insert_with(|| {
                        verts.push((*i, c));
                        verts.len() as u32 - 1
                    });
                    corners.push(k..k + 1);
                }
            }
        }
        Skin { paint: of, verts, corners: Arc::new(corners) }
    }
}

/// A part's triangles and edges as bent, brought to where its joints hold it now.
fn bend(mesh: &Mesh, lines: &[Vec<u32>], Due { part, bent, skin, ink, to, .. }: &Due) -> Arc<BlockBytes> {
    let now = part.carried(&bent.verts, &bent.at, to);
    let at = |i: u32| now.get(i as usize).map_or([0.0; 3], |v| [v.x * 1e3, v.y * 1e3, v.z * 1e3]);
    let out = |i: u32| bent.normals.get(i as usize).map_or([0.0; 3], |n| [n.x, n.y, n.z]);
    let mut block = BlockBuilder::default();
    if let Some(ink) = ink {
        let marked = |list: &[bool], i: usize| list.get(i).copied().unwrap_or(false);
        let shown = lines.iter().enumerate().filter(|(i, _)| !marked(&mesh.seams, *i) && !marked(&mesh.smooth_edges, *i));
        for w in shown.flat_map(|(_, l)| l.windows(2)) {
            if let [a, b] = w {
                block.line(at(*a), at(*b), *ink, 1.0);
            }
        }
    }
    block.freeze_sharing(skin.verts.iter().map(|(i, c)| (at(*i), out(*i), *c)), &skin.corners)
}

#[cfg(test)]
mod tests {
    use cad_values::Vec3;
    use serde_json::{Value, json};
    use solidcraft_engine::geom::Vec3Geom as _;

    use crate::scenario::Harness;

    fn run(h: &mut Harness, id: &str, p: Value) {
        crate::test_support::run_around_assemble(&mut h.app, id, p.clone()).unwrap_or_else(|e| panic!("{id} {p}: {e}"));
    }

    /// Frames until `is` holds of the bent mesh of the one soft part, a minute at most.
    fn until(h: &mut Harness, what: &str, is: impl Fn(&super::Mesh) -> bool) {
        for _ in 0..1200 {
            h.frames(1);
            let name = super::drawn(&h.app).iter().next().cloned();
            if name.and_then(|name| super::mesh(&h.app, &name)).is_some_and(|m| is(&m)) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        panic!("{what}: not in a minute");
    }

    /// The far end of the bar, seen from the top.
    fn tip(m: &super::Mesh) -> Vec3 {
        let mut at = m.positions.iter().copied().filter(|p| p.x > 50.0).collect::<Vec<_>>();
        at.sort_by(|a, b| a.y.total_cmp(&b.y));
        at.get(at.len() / 2).copied().unwrap_or(Vec3::ZERO)
    }

    fn drawn_by_the_renderer(h: &mut Harness) {
        h.app.viewport.gpu = Some(crate::gpu::GpuTarget {
            format: egui_wgpu::wgpu::TextureFormat::Rgba8Unorm,
            depth: None,
            samples: 1,
            tess: false,
            oit: false,
            edges: false,
        });
    }

    /// A wire between two blocks, made soft from its right-click menu: it is drawn from one anchor to the
    /// other in place of its body, bows to the side its body does, and goes along when a block moves.
    #[test]
    fn a_soft_cable_goes_along_with_what_it_is_tied_to() {
        let mut h = Harness::new();
        h.app.home.open = false;
        for (name, x) in [("A", 0), ("B", 60)] {
            run(&mut h, "solid.box", json!({"length": 10, "width": 10, "height": 10, "corner": [x, 0, 0], "body_name": name}));
        }
        run(&mut h, "component.from_bodies", json!({"bodies": ["A", "B"]}));
        let on = |o: &str, x: i32| json!({"occurrence": o, "point": [x, 5, 5], "direction": [0, 0, if o == "A" { 1 } else { -1 }]});
        run(&mut h, "route.create", json!({"name": "Wire", "od": 2, "cut_length": 80, "anchors": [on("A", 10), on("B", 60)]}));
        run(&mut h, "route.body", json!({"route": "Wire", "body_name": "Wire"}));
        let row = crate::browser_prompts::cable_rows(&h.app, &["A".into(), "Wire".into()]).into_iter().find(|row| row.label == "Make Soft");
        crate::context_menu::run_item(&mut h.app, &row.expect("a wire can be soft"), egui::Pos2::ZERO);
        assert!(h.app.session.doc.any_soft());
        drawn_by_the_renderer(&mut h);
        let near = |m: &super::Mesh, to: [f64; 3]| m.positions.iter().map(|p| (*p - Vec3::from(to)).length()).fold(f64::INFINITY, f64::min) < 1.2;
        until(&mut h, "it is drawn between its anchors", |m| near(m, [10.0, 5.0, 5.0]) && near(m, [60.0, 5.0, 5.0]));
        until(&mut h, "it stands up from them as its body does", |m| m.positions.iter().any(|p| p.z > 20.0));
        assert_eq!(super::drawn(&h.app).iter().collect::<Vec<_>>(), ["Wire"]);
        let b = h.app.session.doc.occurrences.iter().find(|o| o.name.starts_with('B')).map(|o| o.id).expect("the block");
        run(&mut h, "occurrence.move", json!({"occurrence": b, "translate": [-15, 10, 0], "capture": true}));
        until(&mut h, "it goes along", |m| near(m, [10.0, 5.0, 5.0]) && near(m, [45.0, 15.0, 5.0]) && !near(m, [60.0, 5.0, 5.0]));
    }

    /// A rubber bar held at one end, pulled by the other: the bar itself comes after the pointer, the
    /// design and its history stay as they are, no box is drawn, and let go it swings back.
    #[test]
    fn a_soft_part_is_pulled_itself_and_goes_back_once_let_go() {
        let mut h = Harness::new();
        h.app.home.open = false;
        for (name, corner, length) in [("Base", [-10, -4, 0], 10), ("Bar", [0, -4, 0], 60)] {
            run(&mut h, "component.activate", json!({"component": "root"}));
            run(&mut h, "component.create", json!({"name": name}));
            run(&mut h, "solid.box", json!({"length": length, "width": 8, "height": 8, "corner": corner}));
        }
        run(&mut h, "component.activate", json!({"component": "root"}));
        run(&mut h, "occurrence.ground", json!({"occurrence": "Base", "grounded": true}));
        let on = |o: &str| json!({"occurrence": o, "face": [0, 0, 4]});
        run(&mut h, "joint.create", json!({"type": "rigid", "a": on("Base"), "b": on("Bar"), "name": "Bar on the base"}));
        run(&mut h, "soft.set", json!({"component": "Bar", "stiffness": 2}));
        h.call("ui.view", json!({"view": "top"}));
        h.app.cam.distance = 200.0;
        drawn_by_the_renderer(&mut h);
        until(&mut h, "the bar is drawn bent", |m| tip(m).x > 50.0);
        let (design, undo) = (h.app.session.doc.clone(), h.app.session.undo.len());
        let mut screen = |p: [f64; 3]| {
            let [x, y] = h.at(&json!({"world": p})).expect("on screen");
            egui::pos2(x as f32, y as f32)
        };
        let (a, b) = (screen([50.0, 0.0, 8.0]), screen([50.0, 25.0, 8.0]));
        h.app.synthetic.push(egui::Event::PointerMoved(a));
        h.app.synthetic.push(egui::Event::PointerButton {
            pos: a,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: Default::default(),
        });
        h.app.synthetic.extend((1..=12).map(|k| egui::Event::PointerMoved(a + (b - a) * (k as f32 / 12.0))));
        until(&mut h, "the bar comes after the pointer", |m| tip(m).y > 10.0);
        assert!(super::pulling(&h.app) && h.app.viewport.joint_drag.is_none() && h.app.viewport.boxsel.is_none(), "the bar is pulled, nothing else");
        h.app.synthetic.push(egui::Event::PointerButton {
            pos: b,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: Default::default(),
        });
        until(&mut h, "the bar goes back", |m| tip(m).y.abs() < 1.0);
        assert!(!super::pulling(&h.app));
        assert!(std::sync::Arc::ptr_eq(&design, &h.app.session.doc) && h.app.session.undo.len() == undo, "the design is as it was");
    }
}

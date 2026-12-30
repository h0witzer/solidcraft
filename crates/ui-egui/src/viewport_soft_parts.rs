//! Soft parts (`Component::soft`) drawn bent between the faces their joints hold.
//!
//! The design has each part straight, and the model scene leaves a soft one out while it is drawn
//! here. Softcore measures the straight body once, on a thread of its own (seconds; the part is
//! drawn straight until then), and runs it there. Every frame tells that thread where the joints
//! have what holds the part: in the design, or in the frame of a joint drag, a drive or a study
//! shown now (`Session::drag_moves`). The bent mesh it gives back goes to the renderer's one
//! moving layer. A part that has come to rest costs nothing until something that holds it moves.
//! The stiff parts in a contact set with it go to the thread as their own meshes: it gives way to them.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use cad_values::Vec3;
use softcore::part::{Cannot, Place, Soft, Straight, Stuff};
use softcore::{Quat, Solid, V3};
use solidcraft_engine::doc::{Document, IDENTITY, Mat, ModelBody, ModelState, SoftStuff, mat_inverse, mat_mul};
use solidcraft_engine::geom::Mesh;

use super::{GpuScene, SolveApp, c4, look_color};
use crate::gpu::{MovingLayer, SceneSlot};

/// The cubes a part is measured with: some ten seconds for a coil spring, within a sixth of its
/// real stiffness.
const CUBES: f64 = 12_000.0;
/// Measured parts kept for when they come back (an undo, another placement).
const KEPT: usize = 12;

/// What a part is measured from.
struct Rest {
    mesh: softcore::Mesh,
    stuff: Stuff,
    held: Vec<Vec<u32>>,
    key: u64,
}

/// The stiff parts a soft one can touch, as Softcore takes them: of each that holds it, in the
/// coordinates of the straight part as that hold has it, and the others, each in its own.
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
    serial: u64,
    /// The same as the app's own mesh (mm), once something asks for it.
    mesh: OnceLock<Arc<Mesh>>,
}

/// What the window and a part's thread tell each other.
#[derive(Default)]
struct Told {
    to: Vec<Place>,
    ended: bool,
    part: Option<Result<Arc<Straight>, Cannot>>,
    bent: Option<Arc<Bent>>,
}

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
    fn start(rest: Rest, around: Around, known: Option<Arc<Straight>>, to: Vec<Place>, ctx: egui::Context) -> Option<Runner> {
        let told = Arc::new((Mutex::new(Told { to, ..Told::default() }), Condvar::new()));
        let mine = told.clone();
        std::thread::Builder::new().name("soft part".into()).spawn(move || run(&rest, &around, known, &mine, &ctx)).ok()?;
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
}

fn run(rest: &Rest, around: &Around, known: Option<Arc<Straight>>, told: &(Mutex<Told>, Condvar), ctx: &egui::Context) {
    let lock = || told.0.lock().unwrap_or_else(|e| e.into_inner());
    let part = known.map_or_else(|| Straight::measure(&rest.mesh, rest.stuff, &rest.held, CUBES).map(Arc::new), Ok);
    lock().part = Some(part.clone());
    ctx.request_repaint();
    let Ok(part) = part else { return };
    let Some(first) = lock().to.first().copied() else { return };
    let solid = |m: &softcore::Mesh| Arc::new(Solid::new(m));
    let holds: Vec<_> = around.holds.iter().map(|m| m.as_ref().map(solid)).collect();
    let mut soft = Soft::among(part, first, &holds, &around.others.iter().map(solid).collect::<Vec<_>>());
    let (mut serial, mut last, mut shown) = (0, Instant::now(), false);
    loop {
        let (to, ended) = {
            let t = lock();
            (t.to.clone(), t.ended)
        };
        if ended {
            return;
        }
        let start = Instant::now();
        let gone = start.duration_since(last).as_secs_f32().clamp(1.0 / 120.0, 1.0 / 30.0);
        last = start;
        let moves = soft.go(&to, gone);
        // The way from straight to where its joints hold it is not shown.
        if !shown && moves && soft.behind(&to) {
            last = Instant::now().checked_sub(Duration::from_millis(33)).unwrap_or(last);
            continue;
        }
        if moves || !shown {
            shown = true;
            let (mut verts, mut normals) = (Vec::new(), Vec::new());
            soft.shape(&mut verts, &mut normals);
            serial += 1;
            lock().bent = Some(Arc::new(Bent { verts, normals, at: soft.holds(), serial, mesh: OnceLock::new() }));
            ctx.request_repaint();
            if let Some(rest) = Duration::from_millis(8).checked_sub(start.elapsed()) {
                std::thread::sleep(rest);
            }
        } else {
            let t = lock();
            let _unused = told.1.wait_while(t, |t| t.to == to && !t.ended);
            last = Instant::now().checked_sub(Duration::from_millis(16)).unwrap_or(last);
        }
    }
}

/// A placement of a soft part.
struct Live {
    /// Its body in the world shown, and in its component.
    body: String,
    own: String,
    /// What holds it: the other part of each joint, and where in that part's frame this one would
    /// sit if that joint alone held it.
    holds: Vec<(u64, Mat)>,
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
}

/// The soft parts of the design shown.
#[derive(Default)]
pub(crate) struct SoftParts {
    /// The design and model they were found in.
    of: Option<(Arc<Document>, Arc<ModelState>)>,
    live: BTreeMap<u64, Live>,
    known: Vec<(u64, Arc<Straight>)>,
    /// The bodies drawn bent this frame, which the model scene leaves out.
    drawn: BTreeSet<String>,
    /// What the scene in the slot was built from.
    built: u64,
    key: u64,
    slot: SceneSlot,
}

/// Body `name` is drawn bent, not from the model scene.
pub(crate) fn draws(app: &SolveApp, name: &str) -> bool {
    app.viewport.soft_parts.drawn.contains(name)
}

/// The bodies the model scene leaves out.
pub(crate) fn drawn(app: &SolveApp) -> &BTreeSet<String> {
    &app.viewport.soft_parts.drawn
}

/// Body `name` bent as it is drawn, in the app's own terms: faces, edges and millimetres.
pub(crate) fn mesh(app: &SolveApp, name: &str) -> Option<Arc<Mesh>> {
    let s = &app.viewport.soft_parts;
    let l = s.drawn.contains(name).then(|| s.live.values().find(|l| l.body == name)).flatten()?;
    let (part, bent) = l.runner.told(|t| (t.part.clone(), t.bent.clone()));
    let (Some(Ok(part)), Some(bent)) = (part, bent) else { return None };
    let made = bent.mesh.get_or_init(|| {
        let at = |v: &V3| Vec3::new(f64::from(v.x) * 1e3, f64::from(v.y) * 1e3, f64::from(v.z) * 1e3);
        let positions: Vec<Vec3> = bent.verts.iter().map(at).collect();
        let normals = bent.normals.iter().map(|n| Vec3::new(f64::from(n.x), f64::from(n.y), f64::from(n.z))).collect();
        let (triangles, from) = part.triangles();
        let tri_face = from.iter().map(|t| l.mesh.tri_face.get(*t as usize).copied().unwrap_or_default()).collect();
        let along = |line: &Vec<u32>| line.iter().filter_map(|i| positions.get(*i as usize).copied()).collect();
        let edges = l.lines.iter().flatten().map(along).collect();
        Arc::new(Mesh { edges, normals, triangles: triangles.to_vec(), tri_face, positions, ..(*l.mesh).clone() })
    });
    Some(made.clone())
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
    let any = app.session.doc.components.iter().any(|c| c.soft.is_some());
    if any && app.viewport.gpu.is_some() {
        find(app, ctx, &mut s);
        for l in s.live.values() {
            l.runner.hold(&places(app, &l.holds, &l.others));
        }
        let known = &mut s.known;
        for l in s.live.values_mut() {
            match l.runner.told(|t| t.part.clone()) {
                Some(Ok(part)) if !known.iter().any(|(k, _)| *k == l.key) => {
                    known.push((l.key, part));
                    let over = known.len().saturating_sub(KEPT);
                    known.drain(..over);
                }
                Some(Err(cannot)) if !l.refused => {
                    l.refused = true;
                    app.set_localized_status(
                        solidcraft_ui_text::format("soft.stays_stiff", &[("name", &l.label), ("why", &cannot.to_string())]),
                        true,
                    );
                }
                _ => {}
            }
        }
        draw(app, &mut s, free);
    } else if !s.live.is_empty() || s.of.is_some() {
        s = SoftParts { key: s.key, known: std::mem::take(&mut s.known), ..SoftParts::default() };
    }
    app.viewport.soft_parts = s;
}

/// Where a placement is in the frame shown: a preview's, else a drag's or a study's, over the
/// moves not captured, over the design.
fn shown_at(app: &SolveApp, occurrence: u64) -> Mat {
    let s = &app.session;
    let still = BTreeMap::new();
    let (doc, dragged, pending) = app.preview.posed().map_or_else(|| (&*s.doc, s.drag_moves(), &s.pending_moves), |posed| (posed, &still, &still));
    let mut m = IDENTITY;
    let mut at = doc.occurrences.iter().find(|o| o.id == occurrence);
    for _ in 0..solidcraft_engine::doc::MAX_PLACEMENT_DEPTH {
        let Some(o) = at else { break };
        m = mat_mul(dragged.get(&o.id).or_else(|| pending.get(&o.id)).unwrap_or(&o.transform), &m);
        at = if o.parent == 0 { None } else { doc.occurrence_of(o.parent) };
    }
    m
}

/// Where the holds have the part now, then where the other parts it touches are.
fn places(app: &SolveApp, holds: &[(u64, Mat)], others: &[u64]) -> Vec<Place> {
    let holds = holds.iter().map(|(other, on)| place(&mat_mul(&shown_at(app, *other), on)));
    holds.chain(others.iter().map(|other| place(&shown_at(app, *other)))).collect()
}

/// A placement (mm) as Softcore takes it (m).
fn place(m: &Mat) -> Place {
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

/// The soft parts of the design, each on a thread of its own: found again when the design or its
/// model changes. One whose body, stiffness and held faces are as they were goes on.
fn find(app: &SolveApp, ctx: &egui::Context, s: &mut SoftParts) {
    let (doc, model) = (app.session.doc.clone(), app.session.model.state());
    if s.of.as_ref().is_some_and(|(d, m)| Arc::ptr_eq(d, &doc) && Arc::ptr_eq(m, &model)) {
        return;
    }
    let mut before = std::mem::take(&mut s.live);
    let names = world_names(app, &doc, &model);
    for (occurrence, joints) in doc.soft_occurrences() {
        let Some(component) = doc.occurrences.iter().find(|o| o.id == occurrence).map(|o| o.component) else { continue };
        let Some(body) = model.bodies.iter().find(|b| b.component == component) else { continue };
        let Some(name) = names.get(&occurrence) else { continue };
        let Some(stuff) = doc.soft_stuff(component, body.definition_name()) else { continue };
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
            if let Some(hold) = solidcraft_engine::doc::joints::held_from(&doc, &model, j, occurrence) {
                holds.push(hold);
                held.push(on);
            }
        }
        let rest = rest(&mesh, stuff, held);
        let mut others = doc.touched_by_soft(occurrence);
        let around = around(&doc, &model, &holds, &mut others);
        let live = match before.remove(&occurrence).filter(|l| l.key == rest.key && l.around == around.key) {
            Some(l) => Live { holds, others, body: name.clone(), own: body.name.clone(), label, mesh, ..l },
            None => {
                let (key, known) = (rest.key, s.known.iter().find(|(k, _)| *k == rest.key).map(|(_, p)| p.clone()));
                let (to, beside) = (places(app, &holds, &others), around.key);
                let Some(runner) = Runner::start(rest, around, known, to, ctx.clone()) else { continue };
                Live {
                    body: name.clone(),
                    own: body.name.clone(),
                    label,
                    refused: false,
                    holds,
                    others,
                    around: beside,
                    key,
                    mesh,
                    runner,
                    lines: None,
                }
            }
        };
        s.live.insert(occurrence, live);
    }
    s.of = Some((doc, model));
    s.built = 0;
}

/// The name in the world of the one body each placement puts there.
fn world_names(app: &SolveApp, doc: &Document, model: &ModelState) -> HashMap<u64, String> {
    let Ok(world) = app.session.world_state() else { return HashMap::new() };
    let paths = solidcraft_engine::doc::world_body_paths(doc, model);
    world.bodies.iter().zip(&paths).filter_map(|(b, path)| Some((*path.last()?, b.name.clone()))).collect()
}

fn metres(p: Vec3) -> V3 {
    softcore::v3((p.x * 1e-3) as f32, (p.y * 1e-3) as f32, (p.z * 1e-3) as f32)
}

/// What a soft part touches: `others`, of which those that hold it go with their holds and leave the list.
fn around(doc: &Document, model: &ModelState, holds: &[(u64, Mat)], others: &mut Vec<u64>) -> Around {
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
            all.verts.extend(mesh.positions.iter().map(|p| metres(put(p))));
            all.tris.extend(mesh.triangles.iter().map(|t| t.map(|i| i + first)));
        }
        // to the micron: the same part in the same place counts as the same
        all.verts.iter().for_each(|v| [v.x, v.y, v.z].map(|a| (a * 1e6).round() as i32).hash(&mut h));
        (occurrence, &all.tris).hash(&mut h);
        (!all.tris.is_empty()).then_some(all)
    };
    let held = holds.iter().map(|(by, on)| if others.contains(by) { shape(*by, &mat_inverse(on)?) } else { None }).collect();
    others.retain(|id| !holds.iter().any(|(by, _)| by == id));
    let mut meshes = Vec::new();
    others.retain(|id| shape(*id, &IDENTITY).map(|m| meshes.push(m)).is_some());
    Around { holds: held, others: meshes, key: h.finish() }
}

fn rest(mesh: &Mesh, stuff: SoftStuff, held: Vec<Vec<u32>>) -> Rest {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let verts: Vec<V3> = mesh.positions.iter().map(|p| metres(*p)).collect();
    verts.iter().for_each(|v| [v.x, v.y, v.z].map(f32::to_bits).hash(&mut h));
    (&mesh.triangles, &held).hash(&mut h);
    [stuff.young, stuff.poisson, stuff.density].map(f64::to_bits).hash(&mut h);
    let stuff = Stuff { young: stuff.young, poisson: stuff.poisson, density: stuff.density };
    Rest { mesh: softcore::Mesh { verts, tris: mesh.triangles.clone() }, stuff, held, key: h.finish() }
}

/// The scene of the soft parts as they are now, and which bodies it draws.
fn draw(app: &SolveApp, s: &mut SoftParts, free: bool) {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let mut now = Vec::new();
    if free {
        for l in s.live.values_mut().filter(|l| app.body_drawn(&l.body)) {
            let (part, bent) = l.runner.told(|t| (t.part.clone(), t.bent.clone()));
            let (Some(Ok(part)), Some(bent)) = (part, bent) else { continue };
            let lines = l.lines.get_or_insert_with(|| edge_lines(&l.mesh, &part)).clone();
            let to = places(app, &l.holds, &[]);
            (&l.body, l.key, bent.serial).hash(&mut h);
            to.iter().for_each(|(q, p)| [q.v.x, q.v.y, q.v.z, q.w, p.x, p.y, p.z].map(f32::to_bits).hash(&mut h));
            now.push((l.body.clone(), l.own.clone(), l.mesh.clone(), part, bent, lines, to));
        }
    }
    (Arc::as_ptr(&app.session.doc) as usize, app.ui.visual_style).hash(&mut h);
    let drawn: BTreeSet<String> = now.iter().map(|n| n.0.clone()).collect();
    let key = h.finish() | 1;
    // A scene the renderer let go of (a frame without this layer) is handed over again.
    if key == s.built && drawn == s.drawn {
        return;
    }
    s.built = if drawn.is_empty() { 0 } else { key };
    s.drawn = drawn;
    if now.is_empty() {
        return;
    }
    let mut scene = GpuScene::default();
    for (_, own, mesh, part, bent, lines, to) in &now {
        let Some(b) = s.of.as_ref().and_then(|(_, m)| m.body(own)) else { continue };
        put(app, &mut scene, b, mesh, part, bent, lines, to);
    }
    s.key += 1;
    if let Ok(mut slot) = s.slot.lock() {
        *slot = Some(scene);
    }
}

/// Along which vertices of the bent mesh each of the body's edges runs.
fn edge_lines(mesh: &Mesh, part: &Straight) -> Vec<Vec<u32>> {
    mesh.edges.iter().map(|e| part.line(&e.iter().map(|p| metres(*p)).collect::<Vec<V3>>()).unwrap_or_default()).collect()
}

#[allow(clippy::too_many_arguments)]
fn put(app: &SolveApp, scene: &mut GpuScene, b: &ModelBody, mesh: &Mesh, part: &Straight, bent: &Bent, lines: &[Vec<u32>], to: &[Place]) {
    let tk = super::Tokens::get();
    let look = super::resolve_appearance(app, &app.session.doc, b);
    let base = look.component.or(look.body).unwrap_or(tk.body);
    let mut colour = |c: egui::Color32, pbr| {
        let i = scene.color(c4(c));
        Arc::make_mut(&mut scene.palette).set_material(i, super::finish(c, pbr));
        i
    };
    let own = colour(base, look.pbr);
    let faces: HashMap<u32, _> = look.face_looks.iter().map(|(f, l)| (*f as u32, colour(look_color(l), l.pbr))).collect();
    let mut verts = bent.verts.clone();
    part.carry(&mut verts, &bent.at, to);
    let at = |i: u32| verts.get(i as usize).map_or([0.0; 3], |v| [v.x * 1e3, v.y * 1e3, v.z * 1e3]);
    let out = |i: u32| bent.normals.get(i as usize).map_or([0.0; 3], |n| [n.x, n.y, n.z]);
    let (shaded, edges, _) = super::style_flags(app.ui.visual_style);
    let (tris, from) = part.triangles();
    if shaded {
        for (t, from) in tris.iter().zip(from) {
            let c = mesh.tri_face.get(*from as usize).and_then(|f| faces.get(f)).copied().unwrap_or(own);
            t.iter().for_each(|i| scene.tri(at(*i), out(*i), c));
        }
    }
    if edges || !shaded {
        let ink = scene.color(c4(if shaded { tk.body_edge } else { super::wire_ink() }));
        let marked = |list: &[bool], i: usize| list.get(i).copied().unwrap_or(false);
        let shown = lines.iter().enumerate().filter(|(i, _)| !marked(&mesh.seams, *i) && !marked(&mesh.smooth_edges, *i));
        for w in shown.flat_map(|(_, l)| l.windows(2)) {
            if let [a, b] = w {
                scene.line(at(*a), at(*b), ink, 1.0, false);
            }
        }
    }
}

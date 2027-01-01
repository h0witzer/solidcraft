//! Forces on (`motion.forces`): the mechanism runs by itself on a thread of its own, sixteen steps
//! in a sixtieth of a second, and each soft part on its own as before. In every step the soft parts
//! first say what they will do to what holds them, their own weight and swing with it; the
//! mechanism is solved with that as one; then they go where it went. The window shows the last
//! step as it shows a study's preview, over the design, and saves none of it: forces off,
//! everything is where the design has it. The pointer pulls a part as a stiff spring would. A card in
//! the corner says what it runs with ([`With`]): changed, it starts again from where it did.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use cad_values::Vec3;
use serde_json::json;
use softcore::part::{Lean, Place, STEP, Soft};
use solidcraft_engine::cmd::motion_simulate::forces::{Forces, Mechanism, Places, With};
use solidcraft_engine::doc::{Document, Mat, SoftHold, apply_point, mat_inverse, soft_places};
use solidcraft_engine::dynamics::{Give, Quat};
use solidcraft_engine::{DragPreview, PlayPreview};
use solidcraft_viewport::vec::Vec3Ops;

use super::{Pos2, Proj, SolveApp, soft_parts};

/// Steps in a picture, a sixtieth of a second.
const STEPS: usize = 16;
/// The pointer's pull: N/m (mN/mm), and how far ahead of the part it is felt at most, mm. A hand is only
/// so strong, and with its drag no part comes after it faster than 3 m/s.
const HAND: f64 = 1e6;
const AHEAD: f64 = 30.0;
/// Everything is at rest once nothing got further than this (mm) in this many pictures.
const REST: (f64, u32) = (0.1, 180);

/// Each body's center of mass and axes.
type Poses = Arc<Vec<(Vec3, Quat)>>;

/// What a soft part's thread is told to do next.
pub(super) enum Order {
    /// Say what it will do in the next step to the bodies that hold it, were they all here after it.
    Lean(Poses),
    /// Go along with the bodies to here; and show itself.
    Follow(Poses, bool),
}

/// A soft part's side of the talk: its orders, and what it says it will do, with whether it is calm. Where
/// its holds and the other parts it touches go with the bodies it works out on its own thread.
pub(super) struct Lead {
    places: Arc<Places>,
    holds: Vec<SoftHold>,
    others: Vec<u64>,
    pub orders: Receiver<Order>,
    pub answers: Sender<(Give, bool)>,
}

impl Lead {
    pub(super) fn give(&self, soft: &mut Soft, poses: &[(Vec3, Quat)]) -> Give {
        let at = soft_places(&self.holds, &|id| self.places.at(poses, id));
        let (bodies, ways) = moved_with(&self.places, poses, &self.holds, &at);
        give(bodies, &ways, &soft.lean(&at.iter().map(soft_parts::place).collect::<Vec<Place>>(), STEP))
    }

    pub(super) fn follow(&self, soft: &mut Soft, poses: &[(Vec3, Quat)]) {
        let at = soft_places(&self.holds, &|id| self.places.at(poses, id));
        let others = self.others.iter().map(|id| soft_parts::place(&self.places.at(poses, *id)));
        soft.follow(&at.iter().map(soft_parts::place).chain(others).collect::<Vec<Place>>(), STEP);
    }
}

/// The mechanism's side.
struct Led {
    orders: Sender<Order>,
    answers: Receiver<(Give, bool)>,
}

/// The part the pointer has hold of: its placement, the point on it in the placement's coordinates, and
/// where that is to go.
type Pull = Option<(u64, Vec3, Vec3)>;

#[derive(Default)]
struct Told {
    pull: Pull,
    /// Where a motion study's step has the parts, until the joints have been told.
    step: Option<BTreeMap<u64, Mat>>,
    /// Something was done to it: at rest, it goes on.
    stirred: bool,
    ended: bool,
    /// Where every part is, as last worked out, and which picture that is.
    moves: BTreeMap<u64, Mat>,
    stand: Forces,
    picture: u64,
    failed: Option<String>,
}

/// A running mechanism. It ends with this.
struct Running {
    design: Arc<Document>,
    with: With,
    /// Where the floor is that it runs over (mm, world Z), if there is one.
    floor: Option<f64>,
    told: Arc<(Mutex<Told>, Condvar)>,
    shown: u64,
    /// The placements that can move.
    movable: BTreeSet<u64>,
}

impl Drop for Running {
    fn drop(&mut self) {
        self.told.0.lock().unwrap_or_else(|e| e.into_inner()).ended = true;
        self.told.1.notify_all();
    }
}

impl Running {
    fn told<T>(&self, f: impl FnOnce(&mut Told) -> T) -> T {
        f(&mut self.told.0.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn pull(&self, to: Pull) {
        self.told(|t| (t.pull, t.stirred) = (to, true));
        self.told.1.notify_all();
    }
}

/// Where the pointer took hold of a part: its placement, the point on it in that one's coordinates, and
/// the plane across the view it is moved in.
struct Held {
    occurrence: u64,
    point: Vec3,
    at: Vec3,
    normal: Vec3,
}

#[derive(Default)]
pub(crate) struct Mechanics {
    running: Option<Running>,
    held: Option<Held>,
}

/// Follow the switch and the running mechanism: this frame shows where it is now.
pub(crate) fn follow(app: &mut SolveApp, ctx: &egui::Context) {
    let on = app.session.forces.is_some();
    let mut m = std::mem::take(&mut app.viewport.mechanics);
    if !on {
        m = Mechanics::default();
    } else if m.running.as_ref().is_none_or(|r| !Arc::ptr_eq(&r.design, &app.session.doc) || r.with != app.session.forces_with) {
        // turned on, or what it runs with or the design changed: from where the last drag left
        // everything, or the design has it
        if m.running.is_some() {
            app.session.show_kept_pose();
        }
        m = Mechanics::default();
        if soft_parts::measured(app) {
            match start(app, ctx) {
                Ok(r) => m.running = Some(r),
                Err(why) => fail(app, &why),
            }
        } else {
            // the soft parts are found after this, in the same frame
            ctx.request_repaint();
        }
    }
    if let Some(r) = &mut m.running {
        let news = r.told(|t| (t.picture != r.shown).then(|| (t.picture, t.moves.clone(), t.stand.clone())));
        if let Some((picture, moves, stand)) = news {
            r.shown = picture;
            show(app, moves, stand);
        }
        if let Some(why) = r.told(|t| t.failed.take()) {
            m = Mechanics::default();
            fail(app, &why);
        }
    }
    app.viewport.mechanics = m;
}

fn fail(app: &mut SolveApp, why: &str) {
    let _ = app.run("motion.forces", json!({"on": false}));
    app.set_localized_status(solidcraft_ui_text::format("forces.stopped", &[("why", why)]), true);
}

/// The frame shown: every moved part where the mechanism has it.
fn show(app: &mut SolveApp, moves: BTreeMap<u64, Mat>, stand: Forces) {
    let s = &mut app.session;
    let current = s.play_preview.as_ref().is_some_and(|p| Arc::ptr_eq(&p.design, &s.doc) && p.pending == s.pending_moves);
    if !current {
        s.end_play_preview();
        s.drag_preview = None;
        let Ok(world) = s.world_state() else { return };
        s.play_preview = Some(PlayPreview { design: s.doc.clone(), world, pending: s.pending_moves.clone(), poses: false, warm: None, pose: None });
    }
    s.drag_preview = Some(DragPreview { design: s.doc.clone(), moves });
    if s.forces.is_some() {
        s.forces = Some(stand);
    }
}

fn start(app: &mut SolveApp, ctx: &egui::Context) -> Result<Running, String> {
    let mechanism = app.session.mechanism(STEP).map_err(|e| e.to_string())?;
    let floor = mechanism.floor();
    let mut parts = Vec::new();
    soft_parts::led_by(app, |holds, others| {
        let ((orders, mine), (answers, said)) = (channel(), channel());
        parts.push(Led { orders, answers: said });
        Lead { places: mechanism.places.clone(), holds: holds.to_vec(), others: others.to_vec(), orders: mine, answers }
    });
    let told = Arc::new((Mutex::new(Told::default()), Condvar::new()));
    let (mine, ctx) = (told.clone(), ctx.clone());
    let movable = app.session.doc.occurrences.iter().map(|o| o.id).filter(|id| mechanism.places.body(*id).is_some()).collect();
    let thread = std::thread::Builder::new().name("forces".into()).spawn(move || {
        if let Err(why) = run(mechanism, &parts, &mine, &ctx) {
            mine.0.lock().unwrap_or_else(|e| e.into_inner()).failed = Some(why);
            ctx.request_repaint();
        }
    });
    thread.map_err(|e| e.to_string())?;
    Ok(Running { design: app.session.doc.clone(), with: app.session.forces_with, floor, told, shown: 0, movable })
}

fn run(mut m: Mechanism, parts: &[Led], told: &(Mutex<Told>, Condvar), ctx: &egui::Context) -> Result<(), String> {
    let lock = || told.0.lock().unwrap_or_else(|e| e.into_inner());
    let frame = Duration::from_micros(16_667);
    let (mut picture, mut calm, mut pace) = (0, 0, 1.0);
    // where everything was when it was last seen to move
    let mut was = m.poses();
    let mut due = Instant::now();
    loop {
        let pull = {
            let mut t = lock();
            if calm > REST.1 {
                t = told.1.wait_while(t, |t| !t.stirred && !t.ended).unwrap_or_else(|e| e.into_inner());
                due = Instant::now();
            }
            if std::mem::take(&mut t.stirred) {
                calm = 0;
            }
            if t.ended {
                return Ok(());
            }
            if let Some(at) = t.step.take() {
                m.hold_at(&at);
            }
            t.pull
        };
        let began = Instant::now();
        let mut still = true;
        for k in 1..=STEPS {
            still &= step(&mut m, parts, pull, k == STEPS)?;
        }
        if still && m.gone(&was) < REST.0 {
            calm += 1;
        } else {
            (calm, was) = (0, m.poses());
        }
        picture += 1;
        // over the last dozen pictures or so
        pace += 0.08 * ((frame.as_secs_f64() / began.elapsed().as_secs_f64().max(1e-9)).min(1.0) - pace);
        let (moves, stand) = (m.moves(&m.poses()), Forces { pace: Some(pace), ..m.stand() });
        {
            let mut t = lock();
            (t.moves, t.stand, t.picture) = (moves, stand, picture);
        }
        ctx.request_repaint();
        // Behind the clock, it runs slower rather than in jumps.
        due = (due + frame).max(Instant::now());
        std::thread::sleep(due.saturating_duration_since(Instant::now()));
    }
}

/// One step of everything. Whether every soft part is calm.
fn step(m: &mut Mechanism, parts: &[Led], hand: Pull, show: bool) -> Result<bool, String> {
    let gone = || "a soft part stopped".to_string();
    let guess = Arc::new(m.guess());
    for p in parts {
        p.orders.send(Order::Lean(guess.clone())).map_err(|_| gone())?;
    }
    let mut gives = Vec::with_capacity(parts.len() + 1);
    let mut still = true;
    for p in parts {
        let (give, calm) = p.answers.recv().map_err(|_| gone())?;
        still &= calm;
        gives.push(give);
    }
    gives.extend(hand.and_then(|(part, point, to)| pulled(m, &guess, part, point, to)));
    m.step(&gives)?;
    let now = Arc::new(m.poses());
    for p in parts {
        p.orders.send(Order::Follow(now.clone(), show)).map_err(|_| gone())?;
    }
    Ok(still)
}

type Six = [f64; 6];
/// For each of a soft part's two holds, how it goes (m, rad) with each move and turn (mm, rad) of each
/// of the two bodies.
type Ways = [[[Six; 6]; 2]; 2];

/// The two bodies that hold a soft part, and how its holds go with them: a hold that can turn goes
/// by both.
fn moved_with(places: &Places, poses: &[(Vec3, Quat)], holds: &[SoftHold], at: &[Mat]) -> ([Option<usize>; 2], Ways) {
    let of = |i: usize| holds.get(i).and_then(|h| places.body(h.by));
    let bodies = [of(0), of(1).filter(|b| of(0) != Some(*b))];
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
    (bodies, ways)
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

/// The pointer's pull on a point of a part: stiff, and slowed as it comes there, so that it follows
/// and does not swing about it.
fn pulled(m: &Mechanism, guess: &[(Vec3, Quat)], part: u64, point: Vec3, to: Vec3) -> Option<Give> {
    let body = m.places.body(part)?;
    let [now, then] = [&m.poses()[..], guess].map(|poses| apply_point(&m.places.at(poses, part), point));
    let slow = HAND * 0.01;
    let stiff = HAND + slow / STEP;
    let way = to - then;
    let f = way * (HAND * (AHEAD / way.len().max(1e-9)).min(1.0)) - (then - now) * (slow / STEP);
    let arm = then - guess.get(body)?.0;
    let t = arm.cross(f);
    let mut out = Give { bodies: [Some(body), None], force: [[f.x, f.y, f.z, t.x, t.y, t.z], [0.0; 6]], stiff: [[[[0.0; 6]; 6]; 2]; 2] };
    // how the point goes with each move and turn of the body
    let ways: [Vec3; 6] = [Vec3::X, Vec3::Y, Vec3::Z, Vec3::X.cross(arm), Vec3::Y.cross(arm), Vec3::Z.cross(arm)];
    out.stiff[0][0] = ways.map(|a| ways.map(|b| stiff * a.dot(b)));
    Some(out)
}

/// Take hold of the part under `p` while forces are on: one that can move comes after the pointer, one
/// that cannot stays, and nothing else is dragged. False where there is none, or forces are off.
pub(super) fn start_pull(app: &mut SolveApp, proj: &Proj, p: Pos2) -> bool {
    let Some(r) = &app.viewport.mechanics.running else { return false };
    let Some((body, at)) = crate::occurrence_drag::grabbed_face(app, proj, p) else { return false };
    let held = placement_of(app, &body).filter(|o| r.movable.contains(o)).and_then(|occurrence| {
        let point = apply_point(&mat_inverse(&soft_parts::shown_at(app, occurrence))?, at);
        Some(Held { occurrence, point, at, normal: proj.ray(p).1 })
    });
    app.viewport.hover = None;
    app.viewport.refused_press = held.is_none();
    app.viewport.mechanics.held = held;
    true
}

/// A motion study's step while forces are on, `moves` being where it has the placements in their
/// parents: the joints hold there, and the parts follow as weight and the floor let them. False with
/// forces off: the step is shown as it is.
pub(crate) fn lead(app: &mut SolveApp, moves: &BTreeMap<u64, Mat>) -> bool {
    if app.session.forces.is_none() {
        return false;
    }
    if !app.session.joints_hold() {
        let _ = app.run("motion.forces", json!({"on": true, "hold": true}));
    }
    let Some(r) = &app.viewport.mechanics.running else { return true };
    let at = r.movable.iter().map(|o| (*o, soft_parts::placed_at(&app.session.doc, *o, |o| moves.get(&o)))).collect();
    r.told(|t| (t.step, t.stirred) = (Some(at), true));
    r.told.1.notify_all();
    true
}

/// Where the floor is that the parts land on while forces are on (mm, world Z).
pub(super) fn floor(app: &SolveApp) -> Option<f64> {
    app.viewport.mechanics.running.as_ref()?.floor
}

/// What the mechanism runs with, in the corner of the view while forces are on, and a button to end it.
pub(super) fn card(app: &mut SolveApp, ui: &egui::Ui, view: egui::Rect) {
    let Some(running) = app.viewport.mechanics.running.as_ref().filter(|_| app.session.forces.is_some() && !app.home.open) else { return };
    let (had, t) = ((running.floor.is_some(), app.session.joints_hold(), running.with.loose), super::Tokens::get());
    let ((mut floor, mut hold, mut loose), mut off, mut again) = (had, false, false);
    let host = crate::ui_kit::Container::new(ui.ctx(), crate::ui_kit::Surface::Canvas);
    // beside the browser and over the history, never on them
    let free = crate::viewport_layout::free_rect(crate::shell::content_rect(app, view), &crate::shell::covered_rects(app));
    let at = free.left_bottom() + egui::vec2(t.space_8, -t.space_8);
    host.area(egui::Id::unique("forces_card")).pivot(egui::Align2::LEFT_BOTTOM).fixed_pos(at).show(ui.ctx(), |ui| {
        let frame = host.frame(ui.ctx(), t.overlay, crate::frame::Side::Right).inner_margin(t.space_12);
        crate::ui_kit::Container::show_backing(ui, frame, |ui| {
            ui.label(egui::RichText::new(crate::tr!(app, "cmd.motion_forces")).strong());
            crate::ui_kit::checkbox(ui, crate::tr!(app, "forces.floor"), &mut floor);
            crate::ui_kit::checkbox(ui, crate::tr!(app, "forces.hold"), &mut hold);
            crate::ui_kit::checkbox(ui, crate::tr!(app, "forces.loose"), &mut loose);
            ui.label(egui::RichText::new(crate::tr!(app, "forces.hint")).weak());
            ui.horizontal(|ui| {
                again = crate::ui_kit::button(ui, crate::tr!(app, "ui.start_over"), crate::ui_kit::Button::Normal).clicked();
                off = crate::ui_kit::button(ui, crate::tr!(app, "forces.stop"), crate::ui_kit::Button::Normal).clicked();
            });
        });
    });
    if off {
        let _ = app.run("motion.forces", json!({"on": false}));
    }
    if again {
        // from where it began, what fell over stands again
        app.session.show_kept_pose();
        app.viewport.mechanics = Mechanics::default();
        ui.ctx().request_repaint();
    }
    // only what was clicked is said: what is let go brings its floor, and no floor lets nothing go
    let said = [("floor", floor, had.0), ("hold", hold, had.1), ("loose", loose, had.2)].into_iter().find(|(_, now, was)| now != was);
    if let Some((what, now, _)) = said
        && let Err(why) = app.run("motion.forces", json!({"on": true, what: now}))
    {
        app.set_status(why, true);
    }
}

/// The placement that puts body `name` in the world.
fn placement_of(app: &SolveApp, name: &str) -> Option<u64> {
    let (doc, model) = (&app.session.doc, app.session.model.state());
    let world = app.session.world_state().ok()?;
    let at = world.bodies.iter().position(|b| b.name == name)?;
    solidcraft_engine::doc::world_body_paths(doc, &model).get(at)?.last().copied()
}

/// Whether the pointer has hold of a running part.
pub(super) fn pulling(app: &SolveApp) -> bool {
    app.viewport.mechanics.held.is_some()
}

/// A soft part was taken hold of, pulled or let go: what is at rest goes on.
pub(super) fn stir(app: &SolveApp) {
    if let Some(r) = &app.viewport.mechanics.running {
        r.told(|t| t.stirred = true);
        r.told.1.notify_all();
    }
}

/// The pointer is at `p`: the part it has hold of comes there.
pub(super) fn pull_to(app: &SolveApp, proj: &Proj, p: Pos2) {
    let m = &app.viewport.mechanics;
    let (Some(h), Some(r)) = (&m.held, &m.running) else { return };
    let (o, way) = proj.ray(p);
    let to = o + way * ((h.at - o).dot(h.normal) / way.dot(h.normal));
    if to.is_finite() {
        r.pull(Some((h.occurrence, h.point, to)));
    }
}

/// Let go of the part the pointer has hold of. False when there is none.
pub(super) fn let_go(app: &mut SolveApp) -> bool {
    let m = &mut app.viewport.mechanics;
    if m.held.take().is_none() {
        return false;
    }
    if let Some(r) = &m.running {
        r.pull(None);
    }
    true
}

#[cfg(test)]
mod tests {
    use cad_values::Vec3;
    use serde_json::{Value, json};
    use solidcraft_engine::geom::Aabb3;

    use crate::scenario::Harness;

    fn run(h: &mut Harness, id: &str, p: Value) {
        crate::test_support::run_around_assemble(&mut h.app, id, p.clone()).unwrap_or_else(|e| panic!("{id} {p}: {e}"));
    }

    /// How high the middle of the block at the bar's end is shown over where the design has it, mm. The
    /// block tips as the bar bends, so its placement's own height says something else.
    fn high(h: &Harness, tip: u64) -> f64 {
        super::apply_point(&super::soft_parts::shown_at(&h.app, tip), Vec3::new(65.0, 0.0, 4.0)).z - 4.0
    }

    /// Frames until `is` holds of how high the block is, a minute at most.
    fn until(h: &mut Harness, tip: u64, what: &str, is: impl Fn(f64) -> bool) {
        for _ in 0..1200 {
            h.frames(1);
            if is(high(h, tip)) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        panic!("{what}: not in a minute, now {}", high(h, tip));
    }

    /// A block on the end of a rubber bar, on a floor with its base: forces on, it lies there.
    /// Without the floor it sinks until the bar holds it, comes after the pointer and goes back; off, it is
    /// where the design has it, and nothing was saved.
    #[test]
    fn a_block_on_a_rubber_bar_sinks_until_the_bar_holds_it_and_is_pulled() {
        let mut h = Harness::new();
        h.app.home.open = false;
        for (name, corner, length) in [("Base", [-10, -4, 0], 10), ("Bar", [0, -4, 0], 60), ("Block", [60, -4, 0], 10)] {
            run(&mut h, "component.activate", json!({"component": "root"}));
            run(&mut h, "component.create", json!({"name": name}));
            run(&mut h, "solid.box", json!({"length": length, "width": 8, "height": 8, "corner": corner}));
        }
        run(&mut h, "component.activate", json!({"component": "root"}));
        run(&mut h, "occurrence.ground", json!({"occurrence": "Base", "grounded": true}));
        let on = |o: &str, x: i32| json!({"occurrence": o, "face": [x, 0, 4]});
        run(&mut h, "joint.create", json!({"type": "rigid", "a": on("Base", 0), "b": on("Bar", 0), "name": "Bar on the base"}));
        run(&mut h, "joint.create", json!({"type": "rigid", "a": on("Bar", 60), "b": on("Block", 60), "name": "Block on the bar"}));
        run(&mut h, "soft.set", json!({"component": "Bar", "stiffness": 2}));
        h.call("ui.view", json!({"view": "front"}));
        h.app.cam.distance = 250.0;
        h.app.viewport.gpu = Some(crate::gpu::GpuTarget {
            format: egui_wgpu::wgpu::TextureFormat::Rgba8Unorm,
            depth: None,
            samples: 1,
            tess: false,
            oit: false,
            edges: false,
        });
        let tip = h.app.session.doc.occurrences.last().unwrap().id;
        let (design, undo) = (h.app.session.doc.clone(), h.app.session.undo.len());
        run(&mut h, "motion.forces", json!({"on": true}));
        for _ in 0..40 {
            h.frames(1);
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let running = |h: &Harness| h.app.viewport.mechanics.running.as_ref().map(|r| (r.floor.is_some(), r.shown > 0));
        let ground =
            |h: &Harness, z: f64| super::super::ground_height(&h.app, Aabb3 { min: Vec3::new(-10.0, -4.0, z), max: Vec3::new(70.0, 4.0, 50.0) });
        assert!((ground(&h, 30.0) - ground(&h, 0.0)).abs() < 0.1 && ground(&h, -5.0) > -1.0, "the shadow stays on it, whatever is lifted off it");
        assert!(running(&h) == Some((true, true)) && high(&h, tip) > -0.5, "on the floor: {:?}, {}", running(&h), high(&h, tip));
        run(&mut h, "motion.forces", json!({"floor": false}));
        until(&mut h, tip, "the block sinks", |z| z < -0.5);
        assert_eq!(running(&h), Some((false, true)), "what it runs with changed, and it began again");
        // at rest once a second of pictures shows it nowhere else
        let mut last = f64::NAN;
        let mut rest = 0;
        for _ in 0..1200 {
            h.frames(1);
            std::thread::sleep(std::time::Duration::from_millis(50));
            let now = high(&h, tip);
            rest = if (now - last).abs() < 1e-3 { rest + 1 } else { 0 };
            last = now;
            if rest > 20 {
                break;
            }
        }
        assert!(rest > 20 && last < -0.5 && last > -40.0, "the bar holds it: {last}");
        let mut screen = |p: [f64; 3]| {
            let [x, y] = h.at(&json!({"world": p})).expect("on screen");
            egui::pos2(x as f32, y as f32)
        };
        let (a, b) = (screen([65.0, -4.0, last + 4.0]), screen([65.0, -4.0, last + 24.0]));
        let press = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        h.app.synthetic.push(egui::Event::PointerMoved(a));
        h.app.synthetic.push(press(a, true));
        h.app.synthetic.extend((1..=12).map(|k| egui::Event::PointerMoved(a + (b - a) * (k as f32 / 12.0))));
        until(&mut h, tip, "the block comes after the pointer", |z| z > last + 15.0);
        assert!(
            super::pulling(&h.app) && h.app.viewport.joint_drag.is_none() && h.app.viewport.boxsel.is_none(),
            "the block is pulled, nothing else"
        );
        h.app.synthetic.push(press(b, false));
        until(&mut h, tip, "the block goes back", |z| (z - last).abs() < 1.0);
        run(&mut h, "motion.forces", json!({"on": false}));
        h.frames(2);
        assert!(high(&h, tip).abs() < 1e-9, "it is where the design has it");
        assert!(std::sync::Arc::ptr_eq(&design, &h.app.session.doc) && h.app.session.undo.len() == undo, "nothing was saved");
    }
}

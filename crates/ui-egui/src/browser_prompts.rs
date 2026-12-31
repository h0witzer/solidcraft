//! The prompts the Browser opens over the viewport: the Capture Position question asked before a
//! command or a save while components are moved but not captured (a component moves in Move/Copy,
//! `dialogs_move`), and the stiffness a soft part bends with.

use serde_json::{Value, json};
use solidcraft_engine::doc::SoftPart;

use crate::SolveApp;
use crate::browser::answer_capture;
use crate::context_menu::{act, cmd};
use crate::ui_kit;

/// The Capture Position question: capture, revert or cancel the waiting command (or save).
pub(crate) fn capture_prompt(app: &mut SolveApp, ctx: &egui::Context) {
    if app.tree.capture_prompt.is_none() {
        return;
    }
    let n = app.session.uncaptured_position_count();
    let (closed, action) = ui_kit::Window::new(egui::Id::unique("sc_capture_prompt"), "capture", solidcraft_ui_text::tr_label("Capture Position"))
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, -80.0))
        .actions("Capture Position", "Cancel", Some("Revert"))
        .show(ctx, true, |ui| {
            let question = if n == 1 { tr!("browser.capture_one").to_string() } else { tr!("browser.capture_many", count = &n.to_string()) };
            ui_kit::text(ui, &question, ui_kit::Text::Report("question", false));
            ui_kit::text(ui, tr!("browser.capture_note"), ui_kit::Text::Note("capture"));
        });
    let answer = match action {
        ui_kit::Action::Ok => Some("capture"),
        ui_kit::Action::Apply => Some("revert"),
        ui_kit::Action::Cancel => Some("cancel"),
        ui_kit::Action::None if closed => Some("cancel"),
        ui_kit::Action::None => None,
    };
    if let Some(answer) = answer {
        let _ = answer_capture(app, answer);
    }
}

/// The stiffness of a soft part or of cables, asked before a part is made soft when nothing says how
/// stiff it is, and changed later.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stiffness {
    /// The design it is asked for.
    session: u64,
    /// What it is asked for, as `soft.set` takes it: a `component`, or `cables`.
    of: Value,
    mpa: f64,
}

/// A rubber that bends well by hand, MPa.
const RUBBER: f64 = 3.0;

/// The stiffness `component` bends with when it is soft, MPa: its own, else its material's. None in
/// `Some` when neither has one, None when it has not one body and so cannot be soft.
fn known_stiffness(app: &SolveApp, component: u64) -> Option<Option<f64>> {
    let model = app.session.model.state();
    let mut own = model.bodies.iter().filter(|b| b.component == component);
    let (body, None) = (own.next()?, own.next()) else { return None };
    Some(app.session.doc.soft_stuff(component, body.definition_name()).map(|m| m.young / 1e6))
}

/// The menu rows of a part: Make Soft, or Make Stiff and Stiffness.
pub(crate) fn soft_rows(app: &SolveApp, component: u64) -> Vec<ui_kit::Item> {
    let soft = app.session.doc.components.iter().any(|c| c.id == component && c.bends().is_some());
    rows(app, &json!({ "component": component }), soft, known_stiffness(app, component))
}

/// The same rows for those of `bodies` that are cables which can be soft. None when there are none.
pub(crate) fn cable_rows(app: &SolveApp, bodies: &[String]) -> Vec<ui_kit::Item> {
    let doc = &app.session.doc;
    if doc.cable_routes.is_empty() {
        return Vec::new();
    }
    let model = app.session.model.state();
    let routes = bodies.iter().filter_map(|b| doc.cable_of(model.body(b)?)).filter(|r| doc.soft_cable(r).is_ok()).collect::<Vec<_>>();
    let Some(first) = routes.first() else { return Vec::new() };
    let ids: Vec<u64> = routes.iter().map(|r| r.id).collect();
    let soft = routes.iter().all(|r| r.bends().is_some());
    rows(app, &json!({ "cables": ids }), soft, Some(Some(doc.cable_stuff(first, "").young / 1e6)))
}

fn rows(app: &SolveApp, of: &Value, soft: bool, known: Option<Option<f64>>) -> Vec<ui_kit::Item> {
    let mut asked = of.clone();
    asked["stiffness"] = json!(known.flatten());
    let ask = |label: &str| act("ui.softStiffness", label, "component").with(asked.clone()).on(known.is_some());
    if soft {
        return vec![cmd(app, "soft.clear", "Make Stiff").with(of.clone()), ask(tr!("soft.stiffness_ask"))];
    }
    match known {
        Some(None) => vec![ask(tr!("soft.make_soft_ask"))],
        _ => vec![cmd(app, "soft.set", "Make Soft").with(of.clone()).on(known.is_some())],
    }
}

/// Open the Stiffness window for what `asked` names, with the stiffness it has.
pub(crate) fn ask_stiffness(app: &mut SolveApp, asked: &Value) {
    let mut of = asked.clone();
    let mpa = of.as_object_mut().and_then(|of| of.remove("stiffness")).and_then(|v| v.as_f64()).unwrap_or(RUBBER);
    app.tree.stiffness_prompt = Some(Stiffness { session: app.session.uid, of, mpa });
}

/// What the design calls the part or the cables `of` names; none once they are gone.
fn called(app: &SolveApp, of: &Value) -> Option<String> {
    let doc = &app.session.doc;
    if let Some(id) = of["component"].as_u64() {
        return doc.components.iter().find(|c| c.id == id).map(|c| c.name.clone());
    }
    let ids = of["cables"].as_array()?;
    let names: Option<Vec<&str>> =
        ids.iter().map(|id| doc.cable_routes.iter().find(|r| Some(r.id) == id.as_u64()).map(|r| r.name.as_str())).collect();
    match names?.as_slice() {
        [first, .., last] => Some(format!("{first} … {last}")),
        [one] => Some((*one).to_string()),
        [] => None,
    }
}

/// The Stiffness window: OK makes the part, or the cables, soft with it.
pub(crate) fn stiffness_prompt(app: &mut SolveApp, ctx: &egui::Context) {
    let Some(mut asked) = app.tree.stiffness_prompt.take() else { return };
    // Another design came up, or the part went: there is nothing to ask any more.
    let Some(name) = called(app, &asked.of).filter(|_| app.session.uid == asked.session) else { return };
    let (closed, action) = ui_kit::Window::new(egui::Id::unique("sc_soft_stiffness"), "component", &name)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, -80.0))
        .show(ctx, true, |ui| {
            let speed = (asked.mpa * 0.01).max(0.001);
            ui_kit::row(ui, tr!("soft.stiffness"), |ui| ui_kit::number_field(ui, &mut asked.mpa, SoftPart::STIFFNESS, speed, " MPa"));
            ui_kit::text(ui, tr!("soft.stiffness_guide"), ui_kit::Text::Note("soft_stiffness"));
        });
    match action {
        ui_kit::Action::Ok => {
            asked.of["stiffness"] = json!(asked.mpa);
            drop(app.run("soft.set", asked.of));
        }
        ui_kit::Action::None if !closed => app.tree.stiffness_prompt = Some(asked),
        _ => {}
    }
}

//! The prompts the Browser opens over the viewport: the Capture Position question asked before a
//! command or a save while components are moved but not captured (a component moves in Move/Copy,
//! `dialogs_move`), and the stiffness a soft part bends with.

use serde_json::json;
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

/// The stiffness of a soft part, asked before the part is made soft when nothing says how stiff it
/// is, and changed later.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Stiffness {
    /// The design it is asked for.
    session: u64,
    component: u64,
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
    let (known, on) = (known_stiffness(app, component), json!({ "component": component }));
    let ask = |label: &str| act("ui.softStiffness", label, "component").with(on.clone()).on(known.is_some());
    if app.session.doc.components.iter().any(|c| c.id == component && c.bends().is_some()) {
        return vec![cmd(app, "soft.clear", "Make Stiff").with(on.clone()), ask(tr!("soft.stiffness_ask"))];
    }
    match known {
        Some(None) => vec![ask(tr!("soft.make_soft_ask"))],
        _ => vec![cmd(app, "soft.set", "Make Soft").with(on.clone()).on(known.is_some())],
    }
}

/// Open the Stiffness window for `component`.
pub(crate) fn ask_stiffness(app: &mut SolveApp, component: u64) {
    let mpa = known_stiffness(app, component).flatten().unwrap_or(RUBBER);
    app.tree.stiffness_prompt = Some(Stiffness { session: app.session.uid, component, mpa });
}

/// The Stiffness window: OK makes the part soft with it.
pub(crate) fn stiffness_prompt(app: &mut SolveApp, ctx: &egui::Context) {
    let Some(mut asked) = app.tree.stiffness_prompt.take() else { return };
    // Another design came up, or the part went: there is nothing to ask any more.
    let Some(name) = app.session.doc.components.iter().find(|c| c.id == asked.component && app.session.uid == asked.session).map(|c| c.name.clone())
    else {
        return;
    };
    let (closed, action) = ui_kit::Window::new(egui::Id::unique("sc_soft_stiffness"), "component", &name)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, -80.0))
        .show(ctx, true, |ui| {
            let speed = (asked.mpa * 0.01).max(0.001);
            ui_kit::row(ui, tr!("soft.stiffness"), |ui| ui_kit::number_field(ui, &mut asked.mpa, SoftPart::STIFFNESS, speed, " MPa"));
            ui_kit::text(ui, tr!("soft.stiffness_guide"), ui_kit::Text::Note("soft_stiffness"));
        });
    match action {
        ui_kit::Action::Ok => drop(app.run("soft.set", json!({"component": asked.component, "stiffness": asked.mpa}))),
        ui_kit::Action::None if !closed => app.tree.stiffness_prompt = Some(asked),
        _ => {}
    }
}

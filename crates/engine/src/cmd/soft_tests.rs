//! `soft.set` and `soft.clear`: a part made stiff keeps what it bends as.

use serde_json::Value;
use solidcraft_derive::json;

use crate::Session;

fn run(s: &mut Session, cmd: &str, params: Value) -> Value {
    s.execute(cmd, &params).unwrap_or_else(|e| panic!("{cmd}: {e}"))
}

/// A bar between two posts, held by both, with no stiffness of its own nor of its material.
fn bar() -> Session {
    let mut s = Session::default();
    for (name, corner, length) in [("Left", [-10, 0, 0], 10), ("Right", [60, 0, 0], 10), ("Bar", [0, 0, 0], 60)] {
        run(&mut s, "component.activate", json!({"component": "root"}));
        run(&mut s, "component.create", json!({"name": name, "grounded": name != "Bar"}));
        run(&mut s, "solid.box", json!({"length": length, "width": 8, "height": 8, "corner": corner}));
    }
    run(&mut s, "component.activate", json!({"component": "root"}));
    for (name, x) in [("Left", 0), ("Right", 60)] {
        let at = |o: &str| json!({"occurrence": o, "point": [x, 4, 4]});
        run(&mut s, "joint.create", json!({"type": "ball", "name": name, "a": at(name), "b": at("Bar")}));
    }
    s
}

/// How many joints hold the assembly together.
fn holding(s: &Session) -> usize {
    s.doc.active_assembly().assembly.joints.iter().filter(|j| !j.suppressed).count()
}

#[test]
fn a_part_made_stiff_bends_as_before_when_it_is_soft_again() {
    let mut s = bar();
    let first = run(&mut s, "soft.set", json!({"component": "Bar", "stiffness": 2, "placed_by": "Right"}));
    assert_eq!((first["stiffness"].as_f64(), first["placements"][0]["holds"][0]["name"].as_str()), (Some(2.0), Some("Right")));
    run(&mut s, "soft.clear", json!({"component": "Bar"}));
    // Stiff, it is as any stiff part: in no list of soft ones, and both joints hold it.
    assert_eq!(run(&mut s, "soft.list", json!({}))["parts"], json!([]));
    assert!(s.doc.soft_occurrences().is_empty() && s.doc.soft_placements().is_empty());
    assert_eq!(holding(&s), 2);
    assert!(s.execute("soft.clear", &json!({"component": "Bar"})).is_err(), "it is not soft");
    let again = run(&mut s, "soft.set", json!({"component": "Bar"}));
    assert_eq!(again, first);
    assert_eq!(holding(&s), 1);
}

#[test]
fn a_part_nothing_says_the_stiffness_of_is_not_made_soft() {
    let mut s = bar();
    let (design, undo) = (s.doc.clone(), s.undo.len());
    let refused = s.execute("soft.set", &json!({"component": "Bar"})).expect_err("no stiffness").to_string();
    assert!(refused.contains("`Bar`") && refused.contains("`stiffness` in MPa"), "{refused}");
    assert!(std::sync::Arc::ptr_eq(&s.doc, &design) && s.undo.len() == undo);
}

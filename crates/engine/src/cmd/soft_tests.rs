//! `soft.set` and `soft.clear`: a part or a cable made stiff keeps what it bends as.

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

/// A cable of a set length is soft as it is: its body and the rest of the design stay, the ones that cannot
/// be are named, and made stiff it keeps its stiffness.
#[test]
fn a_cable_is_made_soft_on_its_route_and_its_body_stays() {
    let mut s = Session::default();
    for (name, x) in [("A", 0), ("B", 60)] {
        run(&mut s, "solid.box", json!({"length": 10, "width": 10, "height": 10, "corner": [x, 0, 0], "body_name": name}));
    }
    run(&mut s, "component.from_bodies", json!({"bodies": ["A", "B"]}));
    let anchors = json!([{"occurrence": "A", "point": [10, 5, 5]}, {"occurrence": "B", "point": [60, 5, 5]}]);
    run(&mut s, "route.create", json!({"name": "Wire", "od": 2, "cut_length": 56, "anchors": anchors}));
    run(&mut s, "route.create", json!({"name": "Path", "od": 2, "anchors": anchors}));
    run(&mut s, "route.body", json!({"route": "Wire", "body_name": "Wire"}));
    let body = |s: &Session| s.model.state().body("Wire").expect("the wire's body").mesh();
    let laid = body(&s);
    let refused = s.execute("soft.set", &json!({"cables": ["Wire", "Path"]})).expect_err("a path has no length").to_string();
    assert!(refused.contains("`Path`") && refused.contains("cut_length"), "{refused}");
    assert!(run(&mut s, "soft.list", json!({}))["cables"] == json!([]), "neither is soft then");
    let first = run(&mut s, "soft.set", json!({"cables": ["Wire"], "stiffness": 12}));
    assert_eq!((first["cables"][0]["stiffness"].as_f64(), first["cables"][0]["length"].as_f64()), (Some(12.0), Some(56.0)));
    assert!(std::sync::Arc::ptr_eq(&laid, &body(&s)), "its body was not made again");
    run(&mut s, "soft.clear", json!({"cables": ["Wire"]}));
    assert!(!s.doc.any_soft() && s.execute("soft.clear", &json!({"cables": ["Wire"]})).is_err(), "it is stiff");
    let again = run(&mut s, "soft.set", json!({"cables": ["Wire"]}));
    assert_eq!(again, first);
    run(&mut s, "route.edit", json!({"route": "Wire", "od": 3}));
    assert_eq!(run(&mut s, "soft.list", json!({}))["cables"][0]["diameter"].as_f64(), Some(3.0), "an edit of its route leaves it soft");
    assert!(s.execute("soft.set", &json!({"component": "A", "cables": ["Wire"]})).is_err() && s.execute("soft.set", &json!({})).is_err());
}

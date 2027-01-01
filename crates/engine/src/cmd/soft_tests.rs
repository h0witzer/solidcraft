//! `soft.set` and `soft.clear`: a part or a cable made stiff keeps what it bends as.

use serde_json::Value;
use solidcraft_derive::json;

use crate::Session;
use cad_values::Vec3;
use solidcraft_geom::prelude::*;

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
    // cables carry nothing: where they are all that is soft the joints hold once forces are on, unless told otherwise
    assert_eq!(run(&mut s, "motion.forces", json!({"on": false}))["hold"], json!(true));
    run(&mut s, "soft.set", json!({"component": "A", "stiffness": 2}));
    assert_eq!(run(&mut s, "motion.forces", json!({"on": false}))["hold"], json!(false));
    run(&mut s, "motion.forces", json!({"on": false, "hold": true}));
    assert_eq!(run(&mut s, "motion.forces", json!({"on": false}))["hold"], json!(true));
}

/// A cable drawn by its sections where its parts are shown is where its body is once they are there, a
/// round one and a flat one; and the body of a cable tied to one part goes along with that part.
#[test]
fn a_cable_drawn_where_its_parts_are_shown_is_where_its_body_would_be() {
    use solidcraft_doc::{FeatureKind, IDENTITY, cable_sections};
    use solidcraft_geom::Aabb3;
    let mut s = Session::default();
    for (name, at) in [("A", [0, 0, 0]), ("B", [60, 0, 0]), ("C", [60, 50, 20])] {
        run(&mut s, "solid.box", json!({"length": 10, "width": 10, "height": 10, "corner": at, "body_name": name}));
    }
    run(&mut s, "component.from_bodies", json!({"bodies": ["A", "B", "C"]}));
    let on = |o: &str, p: [i32; 3], n: [i32; 3]| json!({"occurrence": o, "point": p, "normal": n});
    let bare = |o: &str, p: [i32; 3]| json!({"occurrence": o, "point": p});
    let (a, b, c) = ([10, 5, 10], [65, 5, 10], [65, 50, 30]);
    run(&mut s, "route.create", json!({"name": "Round", "od": 3, "anchors": [bare("A", a), bare("B", b), bare("C", c)]}));
    run(&mut s, "route.body", json!({"route": "Round", "body_name": "Round", "corner_radius": 8}));
    let flat = json!({"kind": "ribbon", "width": 6, "thickness": 1});
    run(&mut s, "route.create", json!({"name": "Flat", "section": flat, "anchors": [on("A", a, [0, 0, 1]), on("B", [60, 5, 10], [0, 0, 1])]}));
    run(&mut s, "route.body", json!({"route": "Flat", "body_name": "Flat"}));
    run(&mut s, "route.create", json!({"name": "Own", "od": 2, "anchors": [bare("B", [60, 0, 10]), bare("B", [70, 10, 10])]}));
    run(&mut s, "route.body", json!({"route": "Own", "body_name": "Own"}));
    let near = |a: Aabb3, b: Aabb3| (a.min - b.min).length().max((a.max - b.max).length());
    let body = |s: &Session, name: &str| s.world_state().unwrap().body(name).unwrap_or_else(|| panic!("{name}")).mesh().bounds();
    let drawn = |s: &Session, name: &str, moves: &std::collections::BTreeMap<u64, solidcraft_doc::Mat>| {
        let route = s.doc.cable_routes.iter().find(|r| r.name == name).unwrap();
        let of = |k: &FeatureKind| {
            if let FeatureKind::CableBody { route: r, corner_radius, .. } = k { (*r == route.id).then_some(*corner_radius) } else { None }
        };
        let corner = s.doc.features.iter().find_map(|f| of(&f.kind)).unwrap();
        let place = |path: &[u64]| {
            let o = s.doc.occurrences.iter().find(|o| Some(&o.id) == path.last());
            o.map_or(IDENTITY, |o| *moves.get(&o.id).unwrap_or(&o.transform))
        };
        let mut all = Aabb3::EMPTY;
        cable_sections(&s.doc, route, corner, &place).unwrap().iter().flatten().for_each(|p| all.add(*p));
        all
    };
    let still = std::collections::BTreeMap::new();
    for name in ["Round", "Flat"] {
        let (a, b) = (drawn(&s, name, &still), body(&s, name));
        assert!(near(a, b) < 0.2, "{name}: {a:?} for {b:?}");
    }
    // B somewhere else, shown only and then moved there
    let id = s.doc.occurrences.iter().find(|o| o.name.starts_with('B')).unwrap().id;
    let mut to = s.doc.occurrences.iter().find(|o| o.id == id).unwrap().transform;
    (to[3][0], to[3][1]) = (to[3][0] - 12.0, to[3][1] + 6.0);
    let moves: std::collections::BTreeMap<_, _> = [(id, to)].into();
    let (shown, own) = (["Round", "Flat"].map(|name| drawn(&s, name, &moves)), body(&s, "Own"));
    s.drag_preview = Some(crate::DragPreview { design: s.doc.clone(), moves });
    let along = body(&s, "Own");
    s.drag_preview = None;
    run(&mut s, "occurrence.move", json!({"occurrence": id, "translate": [-12, 6, 0], "capture": true}));
    for (name, a) in ["Round", "Flat"].into_iter().zip(shown) {
        let b = body(&s, name);
        assert!(near(a, b) < 0.2, "{name}: {a:?} for {b:?}");
    }
    assert!((along.min - own.min).dist(Vec3::new(-12.0, 6.0, 0.0)) < 1e-9 && near(along, body(&s, "Own")) < 1e-6, "{along:?}");
}

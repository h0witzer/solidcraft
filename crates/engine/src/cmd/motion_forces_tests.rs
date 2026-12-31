//! `motion.forces`: the mechanism runs by itself, and the design stays as it is.

use cad_geom::det::DetMath;
use serde_json::Value;
use solidcraft_derive::json;

use crate::Session;

const STEP: f64 = 1.0 / 960.0;

fn run(s: &mut Session, cmd: &str, params: Value) -> Value {
    s.execute(cmd, &params).unwrap_or_else(|e| panic!("{cmd}: {e}"))
}

/// A component with one box, grounded or not.
fn part(s: &mut Session, name: &str, grounded: bool, size: [f64; 3], corner: [f64; 3]) {
    run(s, "component.activate", json!({"component": "root"}));
    run(s, "component.create", json!({"name": name, "grounded": grounded}));
    run(s, "solid.box", json!({"length": size[0], "width": size[1], "height": size[2], "corner": corner}));
}

/// The first value of the first joint, in degrees or mm.
fn value(r: &Value) -> f64 {
    r["joints"][0]["values"][0].as_f64().unwrap_or_else(|| panic!("no value: {r}"))
}

fn swinging() -> Session {
    let mut s = Session::default();
    part(&mut s, "Frame", true, [200.0, 20.0, 20.0], [-50.0, 10.0, 0.0]);
    part(&mut s, "Bar", false, [10.0, 10.0, 100.0], [-5.0, -5.0, -100.0]);
    let hinge = |o: &str| json!({"occurrence": o, "point": [0, 0, 0], "z": [0, 1, 0]});
    let joint = run(&mut s, "joint.create", json!({"type": "revolute", "name": "Hinge", "flip": true, "a": hinge("Frame"), "b": hinge("Bar")}));
    run(&mut s, "joint.drive", json!({"joint": joint["joint"], "values": [60]}));
    s
}

#[test]
fn a_bar_falls_as_on_paper_and_nothing_of_it_is_saved() {
    let mut s = swinging();
    let (design, undo) = (s.doc.clone(), s.undo.len());
    let on = run(&mut s, "motion.forces", json!({}));
    assert_eq!((&on["on"], &on["moving"]), (&json!(true), &json!(1)));
    let mut m = s.mechanism(STEP).unwrap();
    for _ in 0..24 {
        m.step(&[]).unwrap();
    }
    s.forces = Some(m.stand());
    let now = value(&run(&mut s, "motion.forces", json!({"on": true})));
    // a bar let go at 60° turns under its weight about its end
    let fast = 9806.65 * 50.0 / (100f64.det_powi(2) / 3.0 + 10f64.det_powi(2) / 12.0) * 60f64.to_radians().det_sin();
    let want = 60.0 - (0.5 * fast * (24.0 * STEP).det_powi(2)).to_degrees();
    assert!((now - want).abs() < 0.2, "{now} for {want}");
    let off = run(&mut s, "motion.forces", json!({}));
    assert_eq!(off["on"], json!(false));
    assert!(s.forces.is_none() && std::sync::Arc::ptr_eq(&design, &s.doc) && s.undo.len() == undo);
}

#[test]
fn what_nothing_ties_to_the_ground_stays() {
    let mut s = swinging();
    part(&mut s, "Loose", false, [10.0; 3], [100.0, 0.0, 0.0]);
    let mut m = s.mechanism(STEP).unwrap();
    for _ in 0..20 {
        m.step(&[]).unwrap();
    }
    let loose = s.doc.occurrences.last().unwrap().id;
    assert_eq!(m.places.body(loose), None);
    let moves = m.moves(&m.poses());
    assert_eq!(moves.len(), 1, "the bar alone moved: {:?}", moves.keys());
}

#[test]
fn a_part_only_a_soft_one_holds_can_move() {
    let mut s = Session::default();
    part(&mut s, "Base", true, [10.0, 8.0, 8.0], [-10.0, -4.0, 0.0]);
    part(&mut s, "Bar", false, [60.0, 8.0, 8.0], [0.0, -4.0, 0.0]);
    part(&mut s, "Tip", false, [10.0, 8.0, 8.0], [60.0, -4.0, 0.0]);
    run(&mut s, "component.activate", json!({"component": "root"}));
    let on = |o: &str, x: i32| json!({"occurrence": o, "face": [x, 0, 4]});
    run(&mut s, "joint.create", json!({"type": "rigid", "a": on("Base", 0), "b": on("Bar", 0)}));
    run(&mut s, "joint.create", json!({"type": "rigid", "a": on("Bar", 60), "b": on("Tip", 60)}));
    run(&mut s, "soft.set", json!({"component": "Bar", "stiffness": 2}));
    let mut m = s.mechanism(STEP).unwrap();
    // nothing holds it here, for the soft bar runs in the window: it falls
    for _ in 0..96 {
        m.step(&[]).unwrap();
    }
    let tip = s.doc.occurrences.last().unwrap().id;
    let fell = -0.5 * 9806.65 * 0.01;
    assert!((m.places.at(&m.poses(), tip)[3][2] - fell).abs() < 0.5, "{:?}", m.places.at(&m.poses(), tip));
}

#[test]
fn a_position_drive_holds_its_joint() {
    let mut s = swinging();
    let warned = run(&mut s, "motion.forces", json!({"on": true}))["warnings"].as_array().map_or(0, Vec::len);
    run(
        &mut s,
        "joint.dynamics",
        json!({"joint": "Hinge", "effort": 1, "drive_stiffness": 5, "drive_damping": 0.05, "drive_target": 60f64.to_radians()}),
    );
    let mut m = s.mechanism(STEP).unwrap();
    for _ in 0..1920 {
        m.step(&[]).unwrap();
    }
    s.forces = Some(m.stand());
    let on = run(&mut s, "motion.forces", json!({"on": true}));
    // 10 × 10 × 100 mm of the default density, held at half its length: the drive gives by as much as it needs
    let now = value(&on);
    assert!(now < 60.0 && now > 58.0, "{on}");
    let was = m.poses();
    for _ in 0..96 {
        m.step(&[]).unwrap();
    }
    assert!(m.gone(&was) < 1e-4, "at rest: {} mm in a tenth of a second", m.gone(&was));
    assert_eq!(on["warnings"].as_array().map_or(0, Vec::len), warned + 1, "its effort limit is said to be left out: {on}");
}

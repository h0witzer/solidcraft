//! `motion.forces`: the mechanism runs by itself, and the design stays as it is.

use cad_geom::det::DetMath;
use serde_json::Value;
use solidcraft_derive::json;

use crate::Session;
use cad_values::Vec3;
use solidcraft_dynamics::Give;
use solidcraft_geom::{MeshGeom as _, Vec3Geom as _};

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

/// Without anything grounded there is a floor, and every part can move on it.
#[test]
fn nothing_grounded_stands_on_the_floor() {
    let mut s = Session::default();
    part(&mut s, "One", false, [10.0; 3], [0.0; 3]);
    part(&mut s, "Two", false, [10.0; 3], [40.0, 0.0, 5.0]);
    let on = run(&mut s, "motion.forces", json!({}));
    assert_eq!((&on["floor"], &on["moving"]), (&json!(true), &json!(2)), "{on}");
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
    assert_eq!(run(&mut s, "motion.forces", json!({}))["floor"], json!(true), "the base stands on it");
    run(&mut s, "motion.forces", json!({"floor": false}));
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

/// Seconds of it, nothing pulling.
fn after(m: &mut crate::cmd::motion_simulate::forces::Mechanism, seconds: f64) {
    for _ in 0..(seconds / STEP) as usize {
        m.step(&[]).unwrap();
    }
}

#[test]
fn what_hangs_swings_and_lands_only_on_a_floor_asked_for() {
    let mut s = swinging();
    let on = run(&mut s, "motion.forces", json!({}));
    assert_eq!(on["floor"], json!(false), "the bar hangs lower than its frame");
    let mut m = s.mechanism(STEP).unwrap();
    assert!(m.over_floor().is_none());
    // asked for, it is under the bar's end, which rests on it
    let on = run(&mut s, "motion.forces", json!({"floor": true}));
    assert_eq!((&on["on"], &on["floor"]), (&json!(true), &json!(true)));
    m = s.mechanism(STEP).unwrap();
    after(&mut m, 2.0);
    assert!(m.over_floor().is_some_and(|d| d.abs() < 0.1), "{:?}", m.over_floor());
    s.forces = Some(m.stand());
    assert!((value(&run(&mut s, "motion.forces", json!({"on": true}))) - 60.0).abs() < 0.2);
    // and it is asked for until it is not
    run(&mut s, "motion.forces", json!({"on": false}));
    assert_eq!(run(&mut s, "motion.forces", json!({"on": true}))["floor"], json!(true));
}

/// A leg in two pieces under a block: limp it folds, holding it carries the block, grounded or let go.
#[test]
fn joints_that_hold_stand_on_the_floor() {
    let mut s = Session::default();
    part(&mut s, "Hip", true, [60.0, 60.0, 30.0], [-30.0, -30.0, 110.0]);
    part(&mut s, "Foot", false, [60.0, 60.0, 10.0], [-30.0, -30.0, 0.0]);
    part(&mut s, "Shin", false, [10.0, 10.0, 50.0], [-5.0, -5.0, 10.0]);
    part(&mut s, "Thigh", false, [10.0, 10.0, 50.0], [-5.0, -5.0, 60.0]);
    run(&mut s, "component.activate", json!({"component": "root"}));
    for (a, b, z) in [("Hip", "Thigh", 110), ("Thigh", "Shin", 60), ("Shin", "Foot", 10)] {
        let at = |o: &str| json!({"occurrence": o, "point": [0, 0, z], "z": [0, 1, 0]});
        run(&mut s, "joint.create", json!({"type": "revolute", "flip": true, "a": at(a), "b": at(b)}));
    }
    let hip = s.doc.occurrences.iter().find(|o| o.name.starts_with("Hip")).unwrap().id;
    // the middle of the block over where the design has it: pressed, the block also tips
    let high = |m: &crate::cmd::motion_simulate::forces::Mechanism| m.poses()[m.places.body(hip).unwrap()].0.z - 125.0;
    let (design, undo) = (s.doc.clone(), s.undo.len());
    let on = run(&mut s, "motion.forces", json!({"hold": true, "loose": true}));
    assert_eq!((&on["on"], &on["floor"], &on["hold"], &on["loose"]), (&json!(true), &json!(true), &json!(true), &json!(true)));
    assert_eq!(on["moving"], json!(4), "the block is let go too");
    let mut m = s.mechanism(STEP).unwrap();
    after(&mut m, 3.0);
    assert!(high(&m).abs() < 2.0, "it stands: the block is {} mm off", high(&m));
    let was = m.poses();
    after(&mut m, 0.5);
    assert!(m.gone(&was) < 0.5, "and is at rest: {} mm", m.gone(&was));
    // pressed down as hard as the pointer does and let go, it gets up again and does not jump
    let (body, stiff) = (m.places.body(hip).unwrap(), 1e6);
    let to = m.poses()[body].0 + Vec3::new(8.0, 0.0, -25.0);
    for _ in 0..960 {
        let f = (to - m.guess()[body].0) * stiff;
        let mut hand = Give { bodies: [Some(body), None], force: [[f.x, f.y, f.z, 0.0, 0.0, 0.0], [0.0; 6]], stiff: [[[[0.0; 6]; 6]; 2]; 2] };
        (0..3).for_each(|i| hand.stiff[0][0][i][i] = stiff);
        m.step(&[hand]).unwrap();
    }
    assert!(high(&m) < -15.0, "pressed: {} mm", high(&m));
    let mut jumps = 0.0f64;
    for _ in 0..1920 {
        after(&mut m, STEP);
        jumps = jumps.max(m.over_floor().unwrap());
    }
    assert!(jumps < 5.0, "let go, it jumps {jumps} mm");
    assert!(high(&m).abs() < 2.0, "it is up again: {} mm off", high(&m));
    // limp, the same leg folds to the floor
    run(&mut s, "motion.forces", json!({"hold": false}));
    m = s.mechanism(STEP).unwrap();
    after(&mut m, 3.0);
    assert!(high(&m) < -60.0, "{}", high(&m));
    assert!(m.over_floor().is_some_and(|d| d > -1.0), "over the floor: {:?}", m.over_floor());
    run(&mut s, "motion.forces", json!({"on": false}));
    assert!(std::sync::Arc::ptr_eq(&design, &s.doc) && s.undo.len() == undo, "nothing of it is saved");
    // without a floor nothing can be let go
    assert!(s.execute("motion.forces", &json!({"floor": false, "loose": true})).is_err());
    assert_eq!(run(&mut s, "motion.forces", json!({"floor": false}))["loose"], json!(false));
}

#[test]
fn a_joint_that_holds_comes_back_and_goes_where_it_is_told() {
    let mut s = swinging();
    run(&mut s, "motion.forces", json!({"hold": true}));
    let mut m = s.mechanism(STEP).unwrap();
    let id = s.doc.assembly.joints[0].id;
    let now = |m: &crate::cmd::motion_simulate::forces::Mechanism| m.stand().values.iter().find(|(j, _)| *j == id).unwrap().1[0].to_degrees();
    after(&mut m, 2.0);
    assert!((now(&m) - 60.0).abs() < 2.0, "{}", now(&m));
    // as a study's step has it at 20 degrees
    let mut other = swinging();
    run(&mut other, "joint.drive", json!({"joint": "Hinge", "values": [20]}));
    m.hold_at(&other.doc.occurrences.iter().map(|o| (o.id, o.transform)).collect());
    let (mut was, mut quickest) = (now(&m), 0.0f64);
    for _ in 0..1920 {
        after(&mut m, STEP);
        quickest = quickest.max((now(&m) - was).abs() / STEP);
        was = now(&m);
    }
    assert!(quickest < 250.0, "a step far off is gone to, not snapped to: {quickest} degrees a second");
    assert!((now(&m) - 20.0).abs() < 2.0, "{}", now(&m));
}

/// Where a drag of a design with soft parts left the parts: shown, never saved, and put back by Undo.
#[test]
fn a_kept_pose_is_shown_until_undo_or_captured() {
    let mut s = swinging();
    // a cable tied to the bar, which goes along with it
    run(&mut s, "component.activate", json!({"component": "root"}));
    let on = |p: [i32; 3]| json!({"occurrence": "Bar", "point": p});
    run(&mut s, "route.create", json!({"name": "Wire", "od": 2, "anchors": [on([-20, 0, -20]), on([-60, 0, -40])]}));
    run(&mut s, "route.body", json!({"route": "Wire", "body_name": "Wire"}));
    let wire = |s: &Session| s.world_state().unwrap().body("Wire").unwrap().mesh().bounds();
    let mut posed = (*s.doc).clone();
    let bar = s.doc.occurrences.iter().find(|o| !o.grounded).unwrap().id;
    let (design, undo) = (s.doc.clone(), s.undo.len());
    // the bar at 30 degrees, as a drag's last frame has it
    let to = {
        let mut other = swinging();
        run(&mut other, "joint.drive", json!({"joint": "Hinge", "values": [30]}));
        other.doc.clone()
    };
    posed.assembly.joints[0].values.clone_from(&to.assembly.joints[0].values);
    posed.occurrences.iter_mut().find(|o| o.id == bar).unwrap().transform = to.occurrences.iter().find(|o| o.id == bar).unwrap().transform;
    let (world, posed) = (s.world_state().unwrap(), std::sync::Arc::new(posed));
    let keep = |s: &mut Session| s.keep_pose(world.clone(), posed.clone());
    keep(&mut s);
    assert!(s.kept_pose().is_some() && s.drag_moves().keys().eq([&bar]));
    let along = wire(&s);
    assert!(std::sync::Arc::ptr_eq(&design, &s.doc) && s.undo.len() == undo, "nothing of it is saved");
    // forces go on from there, its joint too, and off it is there again
    run(&mut s, "motion.forces", json!({"on": true}));
    let first = s.mechanism(STEP).unwrap().stand().values.iter().find(|(j, _)| *j == s.doc.assembly.joints[0].id).unwrap().1[0].to_degrees();
    assert!((first - 30.0).abs() < 1e-6, "{first}");
    run(&mut s, "motion.forces", json!({"on": false}));
    assert!(s.kept_pose().is_some() && s.drag_moves().keys().eq([&bar]));
    assert_eq!(run(&mut s, "edit.undo", json!({}))["undone"], json!("Drag"));
    assert!(s.kept_pose().is_none() && s.drag_moves().is_empty() && s.undo.len() == undo && std::sync::Arc::ptr_eq(&design, &s.doc));
    // the same when a large design has the command run on a copy beside the window
    let beside = |s: &mut Session, id: &str| {
        let done = s.scratch().compute_commands(&[(id.to_owned(), json!({}))], None).unwrap();
        s.accept_commands(done).unwrap();
    };
    for there in [false, true] {
        let go = |s: &mut Session, id: &str| if there { beside(s, id) } else { drop(run(s, id, json!({}))) };
        keep(&mut s);
        go(&mut s, "component.revert_position");
        assert!(s.kept_pose().is_none() && s.drag_moves().is_empty() && s.undo.len() == undo, "{there}");
        keep(&mut s);
        go(&mut s, "component.capture_position");
        assert!(s.kept_pose().is_none() && s.drag_moves().is_empty() && s.undo.len() == undo + 1, "{there}");
        let (joint, at) = (&s.doc.assembly.joints[0], s.doc.occurrences.iter().find(|o| o.id == bar).unwrap().transform);
        assert!((joint.values[0].to_degrees() - 30.0).abs() < 1e-9 && at == posed.occurrences.iter().find(|o| o.id == bar).unwrap().transform);
        let now = wire(&s);
        assert!((now.min - along.min).length() + (now.max - along.max).length() < 1e-6, "{now:?} for {along:?}");
        run(&mut s, "edit.undo", json!({}));
        assert!(std::sync::Arc::ptr_eq(&design, &s.doc), "one step");
    }
}

//! The floor against paper: what lands on it, stands and slides, and a mechanism that stands on
//! it by its held joints.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use cad_geom::det::DetMath;
use solidcraft_kernel_api::Vec3;

use crate::*;

const STEP: f64 = 1.0 / 960.0;
const G: f64 = STANDARD_GRAVITY;

fn ok<T>(r: Result<T>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("the live run failed: {e}"),
    }
}
fn at(live: &Live, i: usize) -> Vec3 {
    live.poses().get(i).map_or(Vec3::new(f64::NAN, 0.0, 0.0), |p| p.0)
}
/// One step on the floor, with what else `gives`.
fn go(live: &mut Live, floor: &mut Floor, more: Option<Give>) {
    ok(live.step_on(floor, more.as_slice()));
}
/// A box's eight corners about its middle.
fn eight(x: f64, y: f64, z: f64) -> Vec<Vec3> {
    (0..8).map(|i| Vec3::new(if i & 1 == 0 { -x } else { x }, if i & 2 == 0 { -y } else { y }, if i & 4 == 0 { -z } else { z }) * 0.5).collect()
}
fn block(mass: f64, [x, y, z]: [f64; 3], at: Vec3) -> Body {
    Body::at_rest(mass, Vec3::new(y * y + z * z, x * x + z * z, x * x + y * y) * (mass / 12.0), at)
}
/// The way down on a floor tilted by `tilt` about Y.
fn slope(tilt: f64) -> Vec3 {
    Vec3::new(tilt.det_sin(), 0.0, -tilt.det_cos()) * G
}

/// Every corner of a box is found, and none inside, also among many points and with the box turned.
#[test]
fn the_corners_of_a_box_are_its_eight() {
    let turned = Quat::from_rotation_vector(Vec3::new(0.3, -0.7, 0.2)).to_mat3();
    let mut points: Vec<Vec3> = eight(30.0, 20.0, 10.0);
    points.extend((0..1000).map(|i| Vec3::new(f64::from(i % 10), f64::from(i / 10 % 10), f64::from(i / 100)) * 0.5));
    for points in [points.clone(), points.iter().map(|p| turned.mul_vec(*p)).collect()] {
        let mut found = corners(&points);
        assert_eq!(found.len(), 8, "{found:?}");
        found.retain(|p| !points.iter().take(8).any(|c| c == p));
        assert!(found.is_empty(), "{found:?}");
    }
}

/// A box let go above the floor, level or on a corner, from 20 g to 50 kg: it lands without going
/// through or jumping off, and comes to rest lying flat.
#[test]
fn a_box_lands_and_lies_still() {
    for (mass, tilt) in [(1.0, 0.0), (0.02, 0.5), (50.0, 0.9)] {
        let size = [60.0, 40.0, 20.0];
        let mut body = block(mass, size, Vec3::new(0.0, 0.0, 100.0));
        body.orientation = Quat::from_rotation_vector(Vec3::new(tilt, 0.6 * tilt, 0.0));
        let model = Model { bodies: vec![body], gravity: slope(0.0), ..Model::default() };
        let mut live = ok(Live::new(&model, STEP));
        let mut floor = Floor::new(&live, 0.0, 0.6, vec![(0, eight(size[0], size[1], size[2]))]);
        let (mut lowest, mut after, mut landed) = (f64::INFINITY, 0.0f64, None);
        for k in 0..(4.0 / STEP) as usize {
            go(&mut live, &mut floor, None);
            let clear = floor.clear(&live.poses());
            lowest = lowest.min(clear);
            if clear < 0.0 {
                landed.get_or_insert(k);
            }
            if landed.is_some() {
                after = after.max(clear);
            }
        }
        let (v, w) = live.speeds().first().copied().unwrap_or_default();
        let z = at(&live, 0).z;
        println!("{mass} kg tilted {tilt}: {lowest:.2} mm into it at worst, {after:.2} mm off it after; lies at {z:.3}, {:.1e} mm/s", v.len());
        assert!(lowest > -2.0 && after < 3.0, "{lowest} {after}");
        assert!((z - 10.0).abs() < 0.1 && v.len() < 0.01 && w.len() < 1e-4, "{z} {v:?} {w:?}");
    }
}

/// On a slope less steep than its friction a box stays where it is, for ten seconds; on a steeper
/// one it slides as on paper.
#[test]
fn a_box_holds_on_a_slope_and_slides_on_a_steeper_one() {
    let friction = 0.6;
    for tilt in [0.3, 0.5, 0.6, 0.9] {
        let size = [60.0, 60.0, 10.0];
        let model = Model { bodies: vec![block(1.0, size, Vec3::new(0.0, 0.0, 5.0))], gravity: slope(tilt), ..Model::default() };
        let mut live = ok(Live::new(&model, STEP));
        let mut floor = Floor::new(&live, 0.0, friction, vec![(0, eight(size[0], size[1], size[2]))]);
        let holds = tilt.det_tan() < friction;
        let seconds = if holds { 10.0 } else { 0.5 };
        let mut settled = 0.0;
        for k in 0..(seconds / STEP) as usize {
            go(&mut live, &mut floor, None);
            if k == 960 {
                settled = at(&live, 0).x;
            }
        }
        let (slides, held) = (0.5 * G * tilt.det_sin() * seconds * seconds, 0.5 * G * friction * tilt.det_cos() * seconds * seconds);
        let (paper, gone) = ((slides - held).max(0.0), at(&live, 0).x);
        println!("a slope of {tilt}: {gone:.3} mm in {seconds} s, {settled:.3} in the first, paper {paper:.3}");
        // it settles into its hold, and then stays
        let fine = if holds { gone < 0.5 && gone - settled < 0.02 } else { (gone - paper).abs() < 0.02 * held };
        assert!(fine, "{gone} for {paper}");
    }
}

/// A body on two legs of two bars each, with feet, its six joints held as the window holds them, on the floor.
fn walker() -> (Live, Floor) {
    let mut model = Model { gravity: slope(0.0), ..Model::default() };
    model.bodies.push(block(0.4, [80.0, 60.0, 30.0], Vec3::new(0.0, 0.0, 215.0)));
    let mut parts = vec![(0, eight(80.0, 60.0, 30.0))];
    for y in [-30.0, 30.0] {
        let mut above = (0, Vec3::new(0.0, y, -15.0));
        for (mass, size, z) in [(0.09, [12.0, 12.0, 90.0], 155.0), (0.03, [10.0, 10.0, 100.0], 60.0), (0.02, [70.0, 30.0, 10.0], 5.0)] {
            let i = model.bodies.len();
            model.bodies.push(block(mass, size, Vec3::new(0.0, y, z)));
            parts.push((i, eight(size[0], size[1], size[2])));
            let top = Vec3::new(0.0, 0.0, size[2] / 2.0);
            let b = Marker::new(Some(i), top, Vec3::Y, Vec3::X);
            model.joints.push(Joint { kind: JointKind::Revolute, a: Marker::new(Some(above.0), above.1, Vec3::Y, Vec3::X), b });
            above = (i, top * -1.0);
        }
    }
    let mut live = ok(Live::new(&model, STEP));
    for joint in 0..model.joints.len() {
        ok(live.hold(Coord::new(joint, 0), 0.68 * G * 230.0, 0.07, 0.2));
    }
    let floor = Floor::new(&live, 0.0, 0.7, parts);
    (live, floor)
}

/// It stands, and pushed aside by a hand that lets go it comes back or falls, but stays together and on the
/// floor.
#[test]
fn a_body_stands_on_held_legs() {
    let (mut live, mut floor) = walker();
    let run = |live: &mut Live, floor: &mut Floor, seconds: f64, pull: Vec3| {
        for _ in 0..(seconds / STEP) as usize {
            let pull = Give { bodies: [Some(0), None], force: [[pull.x, pull.y, pull.z, 0.0, 0.0, 0.0], [0.0; 6]], stiff: [[[[0.0; 6]; 6]; 2]; 2] };
            go(live, floor, Some(pull));
        }
        (at(live, 0), floor.clear(&live.poses()))
    };
    let (stood, clear) = run(&mut live, &mut floor, 5.0, Vec3::ZERO);
    println!("stands at {stood:?}, {clear:.3} mm");
    assert!((stood - Vec3::new(0.0, 0.0, 215.0)).len() < 0.001 && clear > -0.001, "what holds does not sag: {stood:?} {clear}");
    let (pushed, _) = run(&mut live, &mut floor, 0.3, Vec3::new(600.0, 0.0, 0.0));
    let (back, clear) = run(&mut live, &mut floor, 1.0, Vec3::ZERO);
    println!("pushed to {pushed:?}, back at {back:?}, {clear:.3} mm");
    assert!((pushed - stood).len() < 0.01 && (back - stood).len() < 0.001, "{pushed:?} {back:?}");
    // off its feet: it falls and lies there
    run(&mut live, &mut floor, 0.3, Vec3::new(20_000.0, 9000.0, 4000.0));
    let (lies, clear) = run(&mut live, &mut floor, 6.0, Vec3::ZERO);
    let fast = live.speeds().iter().map(|v| v.0.len()).fold(0.0, f64::max);
    println!("thrown: lies at {lies:?}, {clear:.3} mm, {fast:.3} mm/s; {:?}", live.values());
    assert!(lies.z < 150.0 && clear > -0.5 && fast < 1.0);
    // and set back to half a turn of one knee it goes there
    live.hold_to(1, &[TAU / 12.0]);
    run(&mut live, &mut floor, 3.0, Vec3::ZERO);
    let knee = live.values().get(1).and_then(|v| v.first().copied()).unwrap_or(f64::NAN);
    assert!((knee - TAU / 12.0).abs() < 0.05, "{knee}");
}

/// Pressed down by a hand that lets go it gets up again, and does not jump.
#[test]
fn pressed_down_it_gets_up_and_does_not_jump() {
    for down in [20.0, 40.0, 60.0] {
        let (mut live, mut floor) = walker();
        let stood = at(&live, 0);
        let mut jumps = 0.0f64;
        for k in 0..(6.0 / STEP) as usize {
            let t = k as f64 * STEP;
            let mut press = Give { bodies: [Some(0), None], force: [[0.0; 6]; 2], stiff: [[[[0.0; 6]; 6]; 2]; 2] };
            let to = stood + Vec3::new(down / 6.0, 0.0, -down) * (t / 0.5).min(1.0);
            let way = live.guess().first().map_or(Vec3::ZERO, |p| to - p.0);
            press.force[0] = [way.x * 1e6, way.y * 1e6, way.z * 1e6, 0.0, 0.0, 0.0];
            (0..3).for_each(|i| press.stiff[0][0][i][i] = 1e6);
            go(&mut live, &mut floor, (t < 1.5).then_some(press));
            if t > 1.5 {
                jumps = jumps.max(floor.clear(&live.poses()));
            }
        }
        let off = (at(&live, 0) - stood).len();
        println!("pressed {down} mm: jumps {jumps:.2} mm, {off:.2} mm off in the end");
        assert!(jumps < 5.0 && off < 5.0, "{jumps} {off}");
    }
}

/// Yanked about by the pointer as the window pulls, by its body or by a foot: it comes along, hangs together,
/// and let go in the air it falls and comes to rest.
#[test]
fn a_standing_body_yanked_about_comes_to_rest() {
    const HAND: f64 = 1e6;
    let mut ends = Vec::new();
    for (part, far) in [(0, 300.0), (3, 60.0), (3, 400.0), (5, 150.0)] {
        let (mut live, mut floor) = walker();
        let rest = at(&live, part);
        let (mut apart, mut fast, mut low, mut last, mut was) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, None);
        for k in 0..(9.0 / STEP) as usize {
            let t = k as f64 * STEP;
            // up in half a second, then four times about, then let go
            let up = far * (t / 0.5).min(1.0);
            let to = rest + Vec3::new(far * (TAU * 2.0 * (t - 0.5).max(0.0)).det_sin(), 0.5 * far * (TAU * (t - 0.5).max(0.0)).det_sin(), up);
            let then = live.guess().get(part).map_or(rest, |p| p.0);
            let now = at(&live, part);
            let slow = HAND * 0.01;
            let way = to - then;
            let f = way * (HAND * (30.0 / way.len().max(1e-9)).min(1.0)) - (then - now) * (slow / STEP);
            let mut pull = Give { bodies: [Some(part), None], force: [[f.x, f.y, f.z, 0.0, 0.0, 0.0], [0.0; 6]], stiff: [[[[0.0; 6]; 6]; 2]; 2] };
            for (i, row) in pull.stiff[0][0].iter_mut().enumerate().take(3) {
                row[i] = HAND + slow / STEP;
            }
            go(&mut live, &mut floor, (t < 2.5).then_some(pull));
            let speeds = live.speeds().iter().map(|v| v.0.len()).fold(0.0, f64::max);
            (fast, low) = (fast.max(speeds), low.min(floor.clear(&live.poses())));
            if t > 8.0 {
                let gone = live.poses().iter().zip(was.get_or_insert_with(|| live.poses())).map(|(a, b)| (a.0 - b.0).len()).fold(0.0, f64::max);
                last = last.max(gone);
            }
            // a knee's two bars hold together
            let end = |i: usize, z: f64| live.poses().get(i).map_or(Vec3::ZERO, |p| p.0 + p.1.to_mat3().mul_vec(Vec3::new(0.0, 0.0, z)));
            apart = apart.max((end(1, -45.0) - end(2, 50.0)).len());
        }
        println!(
            "part {part} by {far} mm: {fast:.0} mm/s at most, {apart:.4} mm apart, {low:.2} mm into the floor; {last:.4} mm in the last second, at {:?}",
            at(&live, part)
        );
        ends.push((fast, apart, low, last));
    }
    assert!(ends.iter().all(|(fast, apart, low, last)| *fast < 20_000.0 && *apart < 0.05 && *low > -25.0 && *last < 0.01), "{ends:?}");
}

/// With bent knees too: no joint takes the whole bend, and let go the body comes up level again.
#[test]
fn pressed_down_with_bent_knees_it_gets_up_again() {
    for down in [20.0, 40.0, 60.0] {
        let (mut live, mut floor) = walker();
        let bent = TAU / 12.0;
        for k in 0..2880 {
            let now = bent * (k as f64 / 960.0).min(1.0);
            for leg in 0..2 {
                [-now, 2.0 * now, -now].iter().enumerate().for_each(|(j, v)| live.hold_to(3 * leg + j, &[*v]));
            }
            go(&mut live, &mut floor, None);
        }
        let stood = at(&live, 0);
        let degrees = |live: &Live| live.values().concat().iter().map(|v| v.to_degrees()).collect::<Vec<f64>>();
        let first = degrees(&live);
        let (mut tilts, mut jumps) = (0.0f64, 0.0f64);
        let tilt = |live: &Live| live.poses().first().map_or(f64::NAN, |p| p.1.rotation_vector().len().to_degrees());
        for k in 0..1440 {
            let to = stood + Vec3::new(0.0, 0.0, -down) * (k as f64 / 480.0).min(1.0);
            let f = live.guess().first().map_or(Vec3::ZERO, |p| to - p.0) * 1e6;
            let mut hand = Give { bodies: [Some(0), None], force: [[f.x, f.y, f.z, 0.0, 0.0, 0.0], [0.0; 6]], stiff: [[[[0.0; 6]; 6]; 2]; 2] };
            (0..3).for_each(|i| hand.stiff[0][0][i][i] = 1e6);
            go(&mut live, &mut floor, Some(hand));
            tilts = tilts.max(tilt(&live));
        }
        let pressed = degrees(&live);
        for _ in 0..3840 {
            go(&mut live, &mut floor, None);
            jumps = jumps.max(floor.clear(&live.poses()));
        }
        let bends: Vec<f64> = pressed.iter().zip(&first).map(|(a, b)| (a - b).abs()).collect();
        let (off, left) = ((at(&live, 0) - stood).len(), tilt(&live));
        println!(
            "bent and pressed {down} mm: tilts {tilts:.1} degrees, joints {bends:.0?}; then {left:.2} degrees, jumps {jumps:.2} mm, {off:.2} mm off"
        );
        // hip, knee and foot: the body is free to tip about the first
        assert!(bends.chunks(3).all(|leg| leg[2] > 0.4 * leg[1]) && tilts < 30.0, "{bends:?}");
        assert!(left < 0.1 && jumps < 1.0 && off < 1.0, "{left} {jumps} {off}");
    }
}

/// A body on two legs that fold as a bird's do: the lower joint of each turns back as far as the knee turns forward,
/// so that the foot and the body stay level while the body goes down, and forward by more. Its heels reach 20 mm back
/// from the ankle, and its toes 60 mm forward. With the points that may touch the floor.
fn folding() -> (Model, BTreeMap<usize, Vec<Vec3>>) {
    let mut model = Model { gravity: slope(0.0), ..Model::default() };
    model.bodies.push(block(0.4, [80.0, 60.0, 30.0], Vec3::new(0.0, 0.0, 265.0)));
    let mut points = BTreeMap::from([(0, eight(80.0, 60.0, 30.0))]);
    for y in [-30.0, 30.0] {
        let ends = [(0.0, 250.0), (30.0, 190.0), (-30.0, 90.0), (-20.0, 10.0)].map(|(x, z)| Vec3::new(x, y, z));
        let middle = |k: usize| (ends[k] + ends[k + 1]) * 0.5;
        let parts = [
            block(0.08, [12.0, 12.0, 60.0], middle(0)),
            block(0.03, [10.0, 10.0, 110.0], middle(1)),
            block(0.02, [10.0, 10.0, 80.0], middle(2)),
            block(0.02, [80.0, 30.0, 10.0], Vec3::new(0.0, y, 5.0)),
        ];
        let (mut above, first) = (0, model.joints.len());
        for (part, at) in parts.into_iter().zip(ends) {
            let i = model.bodies.len();
            let on = |model: &Model, b: usize| Marker::new(Some(b), at - model.bodies[b].position, Vec3::Y, Vec3::X);
            model.bodies.push(part);
            model.joints.push(Joint { kind: JointKind::Revolute, a: on(&model, above), b: on(&model, i) });
            above = i;
        }
        points.insert(above, eight(80.0, 30.0, 10.0));
        model.links.push(Link { driver: Coord::new(first + 1, 0), follower: Coord::new(first + 2, 0), ratio: -1.0, offset: None });
    }
    (model, points)
}

/// What the floor pushes a foot's joint with is its weight on the heels and on the toes, as on paper, whichever side
/// of the joint the foot is on; no other joint turns a foot, and in the air there is none.
#[test]
fn a_foot_is_pushed_by_the_weight_on_its_edges() {
    let (mut model, points) = folding();
    let ankle = Coord::new(3, 0);
    let foot = |model: &Model, at, height| model.foot(at, &points, height).map(|m| m.concat());
    let all: f64 = model.bodies.iter().map(|b| b.mass).sum();
    // the toes go down as its value grows, and are pushed back
    let paper = [60.0, 20.0].map(|reach| (all * reach + 0.02 * 60.0f64.det_hypot(10.0)) * G);
    let near = |found: Option<Vec<f64>>, paper: [f64; 2]| {
        assert!(
            found.as_ref().is_some_and(|f| f.len() == 2 && f.iter().zip(paper).all(|(f, p)| (f - p).abs() < 1e-6 * p)),
            "{found:?} for {paper:?}"
        );
    };
    near(foot(&model, ankle, 0.0), paper);
    assert_eq!(foot(&model, ankle, -5.0), None, "in the air");
    for other in [0, 1] {
        assert_eq!(foot(&model, Coord::new(other, 0), 0.0), None, "joint {other}");
    }
    let j = model.joints[3];
    model.joints[3] = Joint { a: j.b, b: j.a, ..j };
    near(foot(&model, ankle, 0.0), [paper[1], paper[0]]);
}

/// On legs that fold: pressed straight down by a hand that lets go it stands again. Were its ankles held harder than
/// the floor can push its heels, it would rock back on them, and fall over its toes when it is let go.
#[test]
fn pressed_down_on_folding_legs_it_stands_again() {
    for down in [20.0, 40.0, 60.0] {
        let (model, points) = folding();
        let mut live = ok(Live::new(&model, STEP));
        let most = live.weight().1 * 280.0;
        for joint in [0, 1, 3, 4, 5, 7] {
            let k = ok(live.hold(Coord::new(joint, 0), most, 0.07, 0.2));
            if let Some(less) = model.foot(Coord::new(joint, 0), &points, 0.0) {
                live.hold_less(k, &less);
            }
        }
        let mut floor = Floor::new(&live, 0.0, 0.7, points.into_iter().collect());
        (0..960).for_each(|_| go(&mut live, &mut floor, None));
        let stood = at(&live, 0);
        let tilt = |live: &Live| live.poses().first().map_or(f64::NAN, |p| p.1.rotation_vector().len().to_degrees());
        let still = (stood - Vec3::new(0.0, 0.0, 265.0)).len();
        assert!(still < 0.01 && tilt(&live) < 0.01, "what holds does not sag: {still} mm, {} degrees", tilt(&live));
        let mut tilts = 0.0f64;
        for k in 0..1440 {
            let to = stood + Vec3::new(0.0, 0.0, -down) * (k as f64 / 480.0).min(1.0);
            let f = live.guess().first().map_or(Vec3::ZERO, |p| to - p.0) * 1e6;
            let mut hand = Give { bodies: [Some(0), None], force: [[f.x, f.y, f.z, 0.0, 0.0, 0.0], [0.0; 6]], stiff: [[[[0.0; 6]; 6]; 2]; 2] };
            (0..3).for_each(|i| hand.stiff[0][0][i][i] = 1e6);
            go(&mut live, &mut floor, Some(hand));
            tilts = tilts.max(tilt(&live));
        }
        (0..4800).for_each(|_| go(&mut live, &mut floor, None));
        let (off, left) = ((at(&live, 0) - stood).len(), tilt(&live));
        println!("on folding legs pressed {down} mm: tilts {tilts:.1} degrees; then {left:.2} degrees, {off:.2} mm off");
        assert!(left < 0.1 && off < 1.0, "{left} {off}");
    }
}

/// Chains of so many bars out from the ground, side by side, their joints held but not hard enough, the last one's
/// turn stopped.
fn hung(chains: &[usize]) -> Live {
    let mut model = Model { gravity: slope(0.0), ..Model::default() };
    let mut ends = Vec::new();
    for (c, bars) in chains.iter().enumerate() {
        for k in 0..*bars {
            let (i, y) = (model.bodies.len(), 100.0 * c as f64);
            model.bodies.push(block(0.1, [50.0, 10.0, 10.0], Vec3::new(50.0 * k as f64 + 25.0, y, 0.0)));
            let on = |b: usize, x: f64| Marker::new(Some(b), Vec3::X * x, Vec3::Y, Vec3::X);
            let a = if k == 0 { Marker::ground(Vec3::Y * y, Vec3::Y, Vec3::X) } else { on(i - 1, 25.0) };
            model.joints.push(Joint { kind: JointKind::Revolute, a, b: on(i, -25.0) });
        }
        ends.push(model.joints.len() - 1);
    }
    model.stops.extend(ends.into_iter().map(|j| Stop { at: Coord::new(j, 0), lower: -0.1, upper: 0.1 }));
    let mut live = ok(Live::new(&model, STEP));
    for joint in 0..model.joints.len() {
        ok(live.hold(Coord::new(joint, 0), 0.1 * G * 20.0, 0.07, 0.2));
    }
    live
}

/// What is not joined does not feel the others: each chain goes as it does on its own, wherever it comes among them.
#[test]
fn what_is_not_joined_goes_its_own_way() {
    let chains = [3, 1, 4, 2, 3];
    let run = |chains: &[usize]| {
        let mut live = hung(chains);
        (0..960).for_each(|_| ok(live.step(&[])));
        live.values().concat()
    };
    let alone: Vec<f64> = chains.iter().flat_map(|c| run(&[*c])).collect();
    let together = run(&chains);
    let apart = together.iter().zip(&alone).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    println!("{} joints, {:.3?}: {apart:.1e} rad apart at most", alone.len(), alone);
    assert!(together.len() == alone.len() && apart < 1e-7, "{together:?} for {alone:?}");
}

/// Nothing holds its joints: it falls in a heap, is pushed along the floor and comes to rest, its joints together, with a
/// step twice as long too.
#[test]
fn limp_it_falls_in_a_heap_and_comes_to_rest() {
    for step in [STEP, 2.0 * STEP] {
        let (model, points) = folding();
        let mut live = ok(Live::new(&model, step));
        let mut floor = Floor::new(&live, 0.0, 0.7, points.into_iter().collect());
        let mut deep = 0.0f64;
        for k in 0..(8.0 / step) as usize {
            let t = k as f64 * step;
            let way = Vec3::new((TAU * t).det_sin(), 0.5 * (TAU * t).det_cos(), 0.0) * 3000.0;
            let hand = Give { bodies: [Some(0), None], force: [[way.x, way.y, way.z, 0.0, 0.0, 0.0], [0.0; 6]], stiff: [[[[0.0; 6]; 6]; 2]; 2] };
            go(&mut live, &mut floor, (1.0..4.0).contains(&t).then_some(hand));
            deep = deep.min(floor.clear(&live.poses()));
        }
        let fast = live.speeds().iter().map(|v| v.0.len()).fold(0.0, f64::max);
        let lies = at(&live, 0);
        println!("limp, {:.0} steps a second: {deep:.3} mm into the floor, {fast:.4} mm/s in the end, lies at {lies:?}", 1.0 / step);
        assert!(deep > -0.5 && fast < 1.0 && lies.z < 150.0, "{deep} {fast} {lies:?}");
    }
}

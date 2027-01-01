//! The live steps against paper and against [`simulate`]: pendulums, bodies on parts that give way,
//! closed loops and stops.

use std::f64::consts::TAU;

use cad_geom::det::DetMath;
use solidcraft_kernel_api::Vec3;

use crate::*;

/// Sixteen steps in a sixtieth of a second, as the window runs them.
const STEP: f64 = 1.0 / 960.0;
const G: f64 = STANDARD_GRAVITY;

fn ok<T>(r: Result<T>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("the live run failed: {e}"),
    }
}
fn down() -> Vec3 {
    Vec3::new(0.0, 0.0, -G)
}
fn at(live: &Live, i: usize) -> Vec3 {
    live.poses().get(i).map_or(Vec3::new(f64::NAN, 0.0, 0.0), |p| p.0)
}
/// Beats a second: from the times `f` goes up through 0.
fn beats(values: &[f64]) -> f64 {
    let ups: Vec<f64> = values
        .windows(2)
        .enumerate()
        .filter_map(|(i, w)| match w {
            [a, b] if *a < 0.0 && *b >= 0.0 => Some((i as f64 + a / (a - b)) * STEP),
            _ => None,
        })
        .collect();
    match (ups.first(), ups.last()) {
        (Some(a), Some(b)) if ups.len() > 2 => (ups.len() - 1) as f64 / (b - a),
        _ => 0.0,
    }
}
fn swing(values: &[f64]) -> f64 {
    values.iter().fold(f64::MIN, |a, v| a.max(*v)) - values.iter().fold(f64::MAX, |a, v| a.min(*v))
}

/// A bar hinged at one end about Y, lying along X, its centre of mass 100 mm out.
fn bar(mass: f64) -> Model {
    let length = 200.0;
    let i = mass * length * length / 12.0;
    let body = Body::at_rest(mass, Vec3::new(i * 0.01, i, i), Vec3::new(length / 2.0, 0.0, 0.0));
    let hinge = Joint {
        kind: JointKind::Revolute,
        a: Marker::ground(Vec3::ZERO, Vec3::Y, Vec3::X),
        b: Marker::new(Some(0), Vec3::new(-length / 2.0, 0.0, 0.0), Vec3::Y, Vec3::X),
    };
    Model { bodies: vec![body], joints: vec![hinge], gravity: down(), ..Model::default() }
}

/// A spring without mass between a point of the ground and the centre of mass of a body, mN/mm.
fn upright(k: f64, rest: f64, live: &Live, body: usize) -> Give {
    let z = live.guess().get(body).map_or(0.0, |p| p.0.z);
    let mut g = Give { bodies: [Some(body), None], force: [[0.0; 6]; 2], stiff: [[[[0.0; 6]; 6]; 2]; 2] };
    if let Some([own, _]) = g.stiff.first_mut()
        && let Some(v) = own.get_mut(2).and_then(|r| r.get_mut(2))
    {
        *v = k;
    }
    if let Some(v) = g.force.first_mut().and_then(|f| f.get_mut(2)) {
        *v = -k * (z - rest);
    }
    g
}

/// A bar let go level swings as the same bar does in a study, and twenty seconds on has lost no
/// swing one could see.
#[test]
fn a_bar_let_go_swings_as_in_a_study() {
    let model = bar(0.5);
    let mut live = ok(Live::new(&model, STEP));
    let study = ok(simulate(&model, &Settings::rk4(2.0, 1.0 / 7680.0, 0.25)));
    let mut worst = 0.0f64;
    let mut late = Vec::new();
    for i in 1..=(20.0 / STEP) as usize {
        ok(live.step(&[]));
        if i % 240 == 0
            && let Some(s) = study.samples.get(i / 240)
        {
            worst = worst.max(s.bodies.first().map_or(f64::NAN, |b| b.position.dist(at(&live, 0))));
        }
        assert!((at(&live, 0).len() - 100.0).abs() < 1e-6, "the hinge holds");
        if i as f64 * STEP > 18.0 {
            late.push(at(&live, 0).x);
        }
    }
    println!("{worst:.3} mm off the study in 2 s; swings {:.2} of 200 mm after 18 s", swing(&late));
    assert!(worst < 0.5 && swing(&late) > 199.0);
}

/// A mass on a spring that gives way between it and the ground beats as on paper, at any mass and
/// stiffness, also where the step is far too long to follow the beat: then it comes to rest.
#[test]
fn a_mass_on_a_part_that_gives_way_beats_as_on_paper() {
    for (mass, k) in [(50.0, 44e3), (10.0, 44e3), (0.02, 44e3), (1.0, 7.2e6), (0.001, 7.2e6)] {
        let model =
            Model { bodies: vec![Body::at_rest(mass, Vec3::new(1.0, 1.0, 1.0) * (mass * 100.0), Vec3::ZERO)], gravity: down(), ..Model::default() };
        let mut live = ok(Live::new(&model, STEP));
        let sag = mass * G / k;
        let z: Vec<f64> = (0..1920)
            .map(|_| {
                let give = upright(k, 0.0, &live, 0);
                ok(live.step(&[give]));
                at(&live, 0).z + sag
            })
            .collect();
        let (paper, got) = ((k / mass).sqrt() / TAU, beats(&z));
        let left = swing(z.get(1700..).unwrap_or_default()) / (2.0 * sag);
        println!("{mass} kg on {:.0} N/mm: {got:.2} beats a second, paper {paper:.2}; {:.1} % left after 2 s", k * 1e-3, 100.0 * left);
        assert!(z.iter().all(|z| z.abs() < 1.1 * sag), "it never goes past where it started");
        if paper < 15.0 {
            assert!((got / paper - 1.0).abs() < 0.01 && left > 0.95);
        }
    }
}

/// Two bodies in line, a stiff part between them that gives way to moves and turns of either: it
/// pushes both by the same, so that nothing outside is moved by it.
#[test]
fn what_gives_way_between_two_bodies_moves_neither_away() {
    let body = |x: f64, mass: f64| Body::at_rest(mass, Vec3::new(1.0, 1.0, 1.0) * (mass * 50.0), Vec3::new(x, 0.0, 0.0));
    let model = Model { bodies: vec![body(0.0, 2.0), body(100.0, 0.05)], ..Model::default() };
    let mut live = ok(Live::new(&model, STEP));
    let (k, rest) = (5e5, 90.0);
    let mut apart = Vec::new();
    for _ in 0..960 {
        let x: Vec<f64> = live.guess().iter().map(|p| p.0.x).collect();
        let (Some(a), Some(b)) = (x.first(), x.get(1)) else { panic!("two bodies") };
        let pull = k * (b - a - rest);
        let one = |v: f64| {
            let mut m = [[0.0; 6]; 6];
            m[0][0] = v;
            m
        };
        let give = Give {
            bodies: [Some(0), Some(1)],
            force: [[pull, 0.0, 0.0, 0.0, 0.0, 0.0], [-pull, 0.0, 0.0, 0.0, 0.0, 0.0]],
            stiff: [[one(k), one(-k)], [one(-k), one(k)]],
        };
        ok(live.step(&[give]));
        apart.push(at(&live, 1).x - at(&live, 0).x);
    }
    let middle = (at(&live, 0) * 2.0 + at(&live, 1) * 0.05) * (1.0 / 2.05);
    println!("middle at {:.9} mm, {:.4} mm apart", middle.x, apart.last().copied().unwrap_or(0.0));
    assert!((middle.x - 100.0 * 0.05 / 2.05).abs() < 1e-6 && (apart.last().copied().unwrap_or(0.0) - rest).abs() < 0.5);
}

/// A bar that falls onto its stop stays there: no bounce, nothing past the stop, and lifted by a
/// part that gives way it leaves it.
#[test]
fn a_bar_falls_onto_its_stop_and_is_lifted_off() {
    let mut model = bar(0.5);
    let limit = 0.5;
    model.stops.push(Stop { at: Coord::new(0, 0), lower: -1.0, upper: limit });
    let mut live = ok(Live::new(&model, STEP));
    let low = -100.0 * limit.det_sin();
    let mut lowest = 0.0f64;
    for _ in 0..960 {
        ok(live.step(&[]));
        lowest = lowest.min(at(&live, 0).z);
    }
    assert!((lowest - low).abs() < 1e-3 && (at(&live, 0).z - low).abs() < 1e-3, "{lowest} {} {low}", at(&live, 0).z);
    let mut top = f64::MIN;
    for _ in 0..960 {
        let give = upright(2e3, 0.0, &live, 0);
        ok(live.step(&[give]));
        top = top.max(at(&live, 0).z);
    }
    println!("rests at {low:.3} mm, lifted to {top:.2} mm");
    assert!(top > low + 20.0);
}

/// A four-bar linkage of steel bars, all hinges about Y: a closed loop, whose equations repeat each other.
#[test]
fn a_closed_loop_swings_as_in_a_study() {
    let bar = |a: Vec3, b: Vec3| {
        let length = a.dist(b);
        let (mass, turn) = (0.002 * length, -(b.z - a.z).det_atan2(b.x - a.x));
        let i = mass * length * length / 12.0;
        let mut body = Body::at_rest(mass, Vec3::new(i * 0.01, i, i), (a + b) * 0.5);
        body.orientation = Quat::from_axis_angle(Vec3::Y, turn);
        body
    };
    let p = [Vec3::ZERO, Vec3::new(40.0, 0.0, 60.0), Vec3::new(170.0, 0.0, 90.0), Vec3::new(150.0, 0.0, 0.0)];
    let bodies = vec![bar(p[0], p[1]), bar(p[1], p[2]), bar(p[2], p[3])];
    let on = |body: usize, w: Vec3| {
        let b = &bodies[body];
        let back = b.orientation.to_mat3().transpose();
        Marker::new(Some(body), b.local_point(w), back.mul_vec(Vec3::Y), back.mul_vec(Vec3::X))
    };
    let hinge = |a: Marker, b: Marker| Joint { kind: JointKind::Revolute, a, b };
    let joints = vec![
        hinge(Marker::ground(p[0], Vec3::Y, Vec3::X), on(0, p[0])),
        hinge(on(0, p[1]), on(1, p[1])),
        hinge(on(1, p[2]), on(2, p[2])),
        hinge(Marker::ground(p[3], Vec3::Y, Vec3::X), on(2, p[3])),
    ];
    let model = Model { bodies: bodies.clone(), joints, gravity: down(), ..Model::default() };
    let study = ok(simulate(&model, &Settings::rk4(2.0, 1.0 / 7680.0, 0.25)));
    let off = |finer: usize| {
        let mut live = ok(Live::new(&model, STEP / finer as f64));
        let start = std::time::Instant::now();
        let mut worst = 0.0f64;
        for i in 1..=1920 * finer {
            ok(live.step(&[]));
            if i % (240 * finer) == 0
                && let Some(s) = study.samples.get(i / (240 * finer))
            {
                worst = s.bodies.iter().zip(live.poses()).map(|(b, l)| b.position.dist(l.0)).fold(worst, f64::max);
            }
        }
        println!("{worst:.3} mm off the study in 2 s; {:.3} ms a frame", start.elapsed().as_secs_f64() * 1e3 / 120.0);
        worst
    };
    let (once, twice) = (off(1), off(2));
    assert!(once < 3.0 && twice < 0.35 * once, "half the step, a quarter of the error");
}

/// A joint's own damper brings a bar to rest hanging down, however strong it is.
#[test]
fn a_damped_hinge_comes_to_rest() {
    for damping in [2e4, 1e9] {
        let mut model = bar(0.5);
        model.forces.push(Force::JointSpring { at: Coord::new(0, 0), stiffness: 0.0, damping, rest: 0.0 });
        let mut live = ok(Live::new(&model, STEP));
        (0..4800).for_each(|_| ok(live.step(&[])));
        let speed = live.speeds().first().map_or(f64::NAN, |v| v.0.len());
        println!("damping {damping}: at {:?}, {speed:.4} mm/s", at(&live, 0));
        assert!(speed < 5.0 && (damping > 1e8 || (at(&live, 0).z + 100.0).abs() < 0.1));
    }
}

/// A hand on a point of a body (its own axes, from its centre of mass), as the window's pointer pulls,
/// as if what it goes to were `lead` mm ahead at most.
fn hand(live: &Live, body: usize, point: Vec3, to: Vec3, lead: f64) -> Give {
    let near = |way: Vec3| way * (lead / way.len().max(1e-9)).min(1.0);
    let (stiff, slow) = (1e6, 1e6 * 0.01 / STEP);
    let [now, then] = [live.poses(), live.guess()].map(|p| p.get(body).copied().unwrap_or((Vec3::ZERO, Quat::IDENTITY)));
    let of = |p: (Vec3, Quat)| p.0 + p.1.to_mat3().mul_vec(point);
    let (arm, f) = (of(then) - then.0, near(to - of(then)) * stiff - (of(then) - of(now)) * slow);
    let t = arm.cross(f);
    let ways = [Vec3::X, Vec3::Y, Vec3::Z, Vec3::X.cross(arm), Vec3::Y.cross(arm), Vec3::Z.cross(arm)];
    let none = [[0.0; 6]; 6];
    Give {
        bodies: [Some(body), None],
        force: [[f.x, f.y, f.z, t.x, t.y, t.z], [0.0; 6]],
        stiff: [[ways.map(|a| ways.map(|b| (stiff + slow) * a.dot(b))), none], [none; 2]],
    }
}

/// An arm of three bars with limits, the last turning across the others, yanked to anywhere within 900 mm
/// five times in two thirds of a second and let go, over and over: its joints hold in every step, also
/// under a hand without a limit, of a thousand newtons for every millimeter.
#[test]
fn an_arm_yanked_about_stays_together() {
    let length = 200.0;
    let half = Vec3::new(length / 2.0, 0.0, 0.0);
    let link = |i: usize, mass: f64| {
        Body::at_rest(mass, Vec3::new(0.02, 1.0, 1.0) * (mass * length * length / 12.0), half + Vec3::new(length * i as f64, 0.0, 0.0))
    };
    let hinge = |i: usize, z: Vec3| Joint {
        kind: JointKind::Revolute,
        a: if i == 0 { Marker::ground(Vec3::ZERO, z, Vec3::X) } else { Marker::new(Some(i - 1), half, z, Vec3::X) },
        b: Marker::new(Some(i), half * -1.0, z, Vec3::X),
    };
    let stop = |joint: usize, by: f64| Stop { at: Coord { joint, dof: 0 }, lower: -by, upper: by };
    let model = Model {
        bodies: vec![link(0, 1.5), link(1, 0.8), link(2, 0.1)],
        joints: vec![hinge(0, Vec3::Y), hinge(1, Vec3::Y), hinge(2, Vec3::Z)],
        stops: vec![stop(0, 1.2), stop(1, 1.6), stop(2, 0.8)],
        gravity: down(),
        ..Model::default()
    };
    for (seed, lead) in (1u64..=24).zip([30.0, 1e9].into_iter().cycle()) {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut any = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut live = ok(Live::new(&model, STEP));
        let (mut who, mut from, mut to) = (0, Vec3::ZERO, Vec3::ZERO);
        let point = Vec3::new(40.0, 10.0, 0.0);
        let (mut apart, mut fast) = (0.0f64, 0.0f64);
        for k in 0..(6.0 / STEP) as usize {
            let phase = k % 1920;
            if phase == 0 {
                who = (any() * 3.0) as usize;
                from = live.poses().get(who).map_or(Vec3::ZERO, |p| p.0 + p.1.to_mat3().mul_vec(point));
            }
            if phase < 640 && phase % 128 == 0 {
                let (u, v, r) = (any() * TAU, any() * 2.0 - 1.0, 900.0 * any());
                let c = (1.0 - v * v).sqrt();
                to = from + Vec3::new(c * u.det_cos(), c * u.det_sin(), v) * r;
            }
            let gives: Vec<Give> = (phase < 640).then(|| hand(&live, who, point, to, lead)).into_iter().collect();
            ok(live.step(&gives));
            let poses = live.poses();
            let end = |i: usize, s: f64| poses.get(i).map_or(Vec3::ZERO, |p| p.0 + p.1.to_mat3().mul_vec(half * s));
            let gap = (0..3).map(|i| end(i, -1.0).dist(if i == 0 { Vec3::ZERO } else { end(i - 1, 1.0) })).fold(0.0, f64::max);
            let v = live.speeds().iter().map(|s| s.0.len()).fold(0.0, f64::max);
            (apart, fast) = (apart.max(gap), fast.max(v));
        }
        println!("{seed}: joints {apart:.1e} mm apart at most, fastest {:.1} m/s", fast * 1e-3);
        assert!(apart < 1e-3 && fast < if lead < 1e3 { 5e4 } else { 5e5 }, "run {seed}, lead {lead}");
    }
}

/// A level arm on a joint of each kind that holds, heavier or lighter: it stays level under its weight, gives way
/// to a hand that pulls it down, by as much more as it pushes back harder, and let go it comes back without going past.
#[test]
fn a_joint_that_holds_stands_gives_way_and_comes_back() {
    for (kind, dof) in [(JointKind::Revolute, 0), (JointKind::Ball, 0), (JointKind::Slider, 0), (JointKind::Cylindrical, 1)] {
        for mass in [0.02, 1.0, 50.0] {
            let slides = matches!(kind, JointKind::Slider | JointKind::Cylindrical);
            let mut model = bar(mass);
            // the one turns about Y, the other slides along Z
            let z = if slides { Vec3::Z } else { Vec3::Y };
            model.joints =
                vec![Joint { kind, a: Marker::ground(Vec3::ZERO, z, Vec3::X), b: Marker::new(Some(0), Vec3::new(-100.0, 0.0, 0.0), z, Vec3::X) }];
            let most = 2.0 * mass * G * if slides { 1.0 } else { 100.0 };
            let mut live = ok(Live::new(&model, STEP));
            ok(live.hold(Coord::new(0, dof), most, if slides { 7.0 } else { 0.07 }, 0.2));
            if kind == JointKind::Cylindrical {
                ok(live.hold(Coord::new(0, 0), most * 100.0, 0.07, 0.2));
            }
            let run = |live: &mut Live, seconds: f64, pull: f64| {
                let mut z = Vec::new();
                for _ in 0..(seconds / STEP) as usize {
                    let force = [[0.0, 0.0, -pull, 0.0, 0.0, 0.0], [0.0; 6]];
                    ok(live.step(&[Give { bodies: [Some(0), None], force, stiff: [[[[0.0; 6]; 6]; 2]; 2] }]));
                    z.push(at(live, 0).z);
                }
                z
            };
            let end = |z: &[f64]| z.last().copied().unwrap_or(f64::NAN);
            let stands = end(&run(&mut live, 2.0, 0.0));
            let nearly = end(&run(&mut live, 1.0, 0.9 * mass * G));
            let down = end(&run(&mut live, 2.0, 5.0 * mass * G));
            // six times its weight, of which it holds two and as much again for every 7 mm it goes, or 0.07 rad it turns
            let gone = if slides { down / -7.0 } else { (down / -100.0).det_asin() / 0.07 };
            let carries = if slides { 6.0 } else { 6.0 * (1.0 - down * down / 1e4).sqrt() };
            let back = run(&mut live, 3.0, 0.0);
            let past = back.iter().fold(f64::MIN, |a, z| a.max(*z));
            println!(
                "{kind:?} {mass} kg: stands {stands:.5}, nearly {nearly:.5}, pulled {down:.2} ({gone:.3} for {carries:.3}), back {:.5}, past {past:.5} mm",
                end(&back)
            );
            assert!(
                stands.abs() < 0.01 && nearly.abs() < 0.01 && (2.0 * (1.0 + gone) - carries).abs() < 0.01 && end(&back).abs() < 0.01 && past < 0.01
            );
        }
    }
}

/// A ball joint holds however it is turned, and goes the short way to where it is told to hold.
#[test]
fn a_ball_joint_goes_to_where_it_is_told_to_hold() {
    let mut model = bar(0.5);
    model.joints = vec![Joint {
        kind: JointKind::Ball,
        a: Marker::ground(Vec3::ZERO, Vec3::Z, Vec3::X),
        b: Marker::new(Some(0), Vec3::new(-100.0, 0.0, 0.0), Vec3::Z, Vec3::X),
    }];
    let mut live = ok(Live::new(&model, STEP));
    let k = ok(live.hold(Coord::new(0, 0), 2.0 * 0.5 * G * 100.0, 0.07, 0.1));
    for to in [[0.3, -0.8, 0.5], [1.5, 1.0, -1.0], [0.0, 0.0, 3.0]] {
        live.hold_to(k, &to);
        (0..2880).for_each(|_| ok(live.step(&[])));
        let now = live.values().concat();
        println!("told {to:?}, at {now:?}");
        assert!(now.iter().zip(&to).all(|(a, b)| (a - b).abs() < 1e-3));
    }
}

/// Every hinge of a closed loop holds, one more than it takes: they share the weight and nothing moves; and a
/// stop that is in the way of what holds wins.
#[test]
fn a_closed_loop_with_every_joint_held_stands_still() {
    let level = |a: Vec3, b: Vec3, turn: f64| {
        let length = a.dist(b);
        let (mass, i) = (0.002 * length, 0.002 * length * length * length / 12.0);
        let mut body = Body::at_rest(mass, Vec3::new(i * 0.01, i, i), (a + b) * 0.5);
        body.orientation = Quat::from_axis_angle(Vec3::Y, turn);
        body
    };
    let p = [Vec3::ZERO, Vec3::new(0.0, 0.0, 80.0), Vec3::new(100.0, 0.0, 80.0), Vec3::new(100.0, 0.0, 0.0)];
    let bodies = vec![level(p[0], p[1], -TAU / 4.0), level(p[1], p[2], 0.0), level(p[3], p[2], -TAU / 4.0)];
    let on = |body: usize, w: Vec3| {
        let b = &bodies[body];
        let back = b.orientation.to_mat3().transpose();
        Marker::new(Some(body), b.local_point(w), back.mul_vec(Vec3::Y), back.mul_vec(Vec3::X))
    };
    let hinge = |a: Marker, b: Marker| Joint { kind: JointKind::Revolute, a, b };
    let joints = vec![
        hinge(Marker::ground(p[0], Vec3::Y, Vec3::X), on(0, p[0])),
        hinge(on(0, p[1]), on(1, p[1])),
        hinge(on(1, p[2]), on(2, p[2])),
        hinge(Marker::ground(p[3], Vec3::Y, Vec3::X), on(2, p[3])),
    ];
    let gravity = Vec3::new(G, 0.0, -G);
    let mut model = Model { bodies: bodies.clone(), joints, gravity, ..Model::default() };
    let weight = model.bodies.iter().map(|b| b.mass).sum::<f64>() * G;
    let run = |model: &Model, to: f64| {
        let mut live = ok(Live::new(model, STEP));
        for joint in 0..4 {
            ok(live.hold(Coord::new(joint, 0), weight * 100.0, 0.07, 0.1));
        }
        live.hold_to(0, &[to]);
        live.hold_to(3, &[to]);
        live.hold_to(1, &[-to]);
        live.hold_to(2, &[-to]);
        (0..2880).for_each(|_| ok(live.step(&[])));
        (live.values().concat(), live.speeds().iter().map(|v| v.0.len()).fold(0.0, f64::max))
    };
    let (stands, speed) = run(&model, 0.0);
    println!("{stands:?}, {speed:.1e} mm/s");
    assert!(stands.iter().all(|v| v.abs() < 1e-4) && speed < 1e-4);
    model.stops.push(Stop { at: Coord::new(0, 0), lower: -0.1, upper: 0.2 });
    let (stopped, speed) = run(&model, 0.5);
    println!("{stopped:?}, {speed:.1e} mm/s");
    assert!((stopped[0] - 0.2).abs() < 1e-5 && speed < 1e-4);
}

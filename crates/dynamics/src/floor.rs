//! A level floor under a mechanism that runs live: its bodies land, stand and slide on it by their
//! corners. It only pushes up, and holds a corner sideways where it stands until the pull there is
//! more than friction carries. It gives way a little ([`Give`]), so that it is solved with the
//! joints like everything else that does.

use std::collections::BTreeMap;

use solidcraft_geom::prelude::*;
use solidcraft_kernel_api::Vec3;

use crate::math::Quat;
use crate::{Give, Live};

/// How far the whole weight on one corner presses into the floor (mm).
const SINKS: f64 = 0.1;
/// Slower than this (mm/s) a corner's way says little: friction goes by what it held against.
const CREEPS: f64 = 5.0;
/// What was pressed into the floor comes out no faster than this (mm/s), which carries nothing up into the air.
const RISES: f64 = 200.0;
/// A corner that goes up or down faster than this (mm/s) while it touches is still landing.
const LANDS: f64 = 50.0;

/// See the module notes.
pub struct Floor {
    height: f64,
    friction: f64,
    /// mN/mm, and mN·s/mm against a corner that comes down or slides.
    stiff: f64,
    slow: f64,
    step: f64,
    /// Each body's corners in its own axes, from its center of mass, and how far the furthest is.
    bodies: Vec<(usize, Vec<Vec3>, f64)>,
    /// Where each corner that stands holds on: by place in `bodies` and among its corners.
    grips: BTreeMap<(usize, usize), Vec3>,
}

/// The points of `points` that can touch a plane first, whichever way the body they are of turns: the
/// furthest in each of some six hundred directions.
pub fn corners(points: &[Vec3]) -> Vec<Vec3> {
    let ways = (-4..=4i32).flat_map(|x| (-4..=4i32).flat_map(move |y| (-4..=4i32).map(move |z| [x, y, z])));
    // twice the same way is once too often
    let once = |w: &[i32; 3]| (2..=4).all(|n| w.iter().any(|v| v % n != 0)) && w.iter().any(|v| *v != 0);
    let mut out: Vec<Vec3> = Vec::new();
    for [x, y, z] in ways.filter(once) {
        let way = Vec3::new(f64::from(x), f64::from(y), f64::from(z));
        let far = points.iter().map(|p| (p.dot(way), p)).max_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((_, p)) = far.filter(|(_, p)| !out.contains(p)) {
            out.push(*p);
        }
    }
    out
}

impl Floor {
    /// A floor at `height` (mm, world Z) under `live`, whose bodies have `corners` (each body's own axes,
    /// from its center of mass), with that much friction.
    pub fn new(live: &Live, height: f64, friction: f64, bodies: Vec<(usize, Vec<Vec3>)>) -> Floor {
        let (mass, weight) = live.weight();
        let stiff = (weight / SINKS).max(1.0);
        let far = |corners: &[Vec3]| corners.iter().map(|c| c.len()).fold(0.0, f64::max);
        let bodies =
            bodies.into_iter().map(|(body, corners)| (body, far(&corners), corners)).map(|(body, far, corners)| (body, corners, far)).collect();
        Floor { height, friction, stiff, slow: (stiff * mass).sqrt(), step: live.step_size(), bodies, grips: BTreeMap::new() }
    }

    /// A corner lands on it in the next step: how the bodies went before says nothing of how they go on
    /// ([`Live::knock`]).
    pub fn lands(&self, live: &Live) -> bool {
        let (now, then) = (live.poses(), live.guess());
        let lands = |(body, corners, far): &(usize, Vec<Vec3>, f64)| {
            let near = now.get(*body).zip(then.get(*body)).filter(|(_, then)| then.0.z - far < self.height);
            let Some((was, turn)) = near.map(|(a, b)| ((a.0, a.1.to_mat3()), (b.0, b.1.to_mat3()))) else { return false };
            corners.iter().any(|c| {
                let at = (turn.0 + turn.1.mul_vec(*c)).z;
                at < self.height && (at - (was.0 + was.1.mul_vec(*c)).z).abs() > LANDS * self.step
            })
        };
        self.bodies.iter().any(lands)
    }

    /// What it does to the bodies in the next step of `live`. Asked for once a step.
    pub fn gives(&mut self, live: &Live) -> Vec<Give> {
        let (now, then, speeds) = (live.poses(), live.guess(), live.speeds());
        let mut out = Vec::new();
        for (b, (body, corners, far)) in self.bodies.iter().enumerate() {
            let (Some(now), Some(then), Some((v, w))) = (now.get(*body), then.get(*body), speeds.get(*body)) else { continue };
            if then.0.z - far >= self.height {
                self.grips.retain(|(of, _), _| *of != b);
                continue;
            }
            let (was, turn) = (now.1.to_mat3(), then.1.to_mat3());
            let mut give = Give { bodies: [Some(*body), None], force: [[0.0; 6]; 2], stiff: [[[[0.0; 6]; 6]; 2]; 2] };
            let mut stands = false;
            for (c, corner) in corners.iter().enumerate() {
                let arm = turn.mul_vec(*corner);
                let at = then.0 + arm;
                let reach = was.mul_vec(*corner);
                let from = now.0 + reach;
                let goes = (at - from) * (1.0 / self.step);
                // slowed on its way down and up again, but never held back
                let slow = self.slow.max(self.stiff * (self.height - at.z) / RISES);
                let up = self.stiff * (self.height - at.z) - slow * goes.z;
                if at.z >= self.height || up <= 0.0 {
                    self.grips.remove(&(b, c));
                    continue;
                }
                stands = true;
                // What friction carries, and what it is asked to, are taken where the corner is now: on
                // its own way, which the floor and the joints do not let it go, it would be asked for more.
                let flat = |v: Vec3| Vec3::new(v.x, v.y, 0.0);
                let most = self.friction * if from.z < self.height { self.stiff * (self.height - from.z) } else { up };
                let speed = flat(*v + w.cross(reach));
                let grip = self.grips.entry((b, c)).or_insert(from);
                let held = flat(*grip - from) * self.stiff - speed * self.slow;
                let (back, side) = if held.len() <= most {
                    (flat(*grip - at) * self.stiff - flat(goes) * self.slow, self.stiff + self.slow / self.step)
                } else {
                    // it slides, with as much against its way as friction carries
                    let back = held * (most / held.len());
                    *grip = from + back * (1.0 / self.stiff);
                    let drag = most / speed.len();
                    if speed.len() > CREEPS { (flat(goes) * -drag, drag / self.step) } else { (back, 0.0) }
                };
                let less = [side, side, self.stiff + slow / self.step];
                let push = [back.x, back.y, up];
                // how the corner goes with each move and turn of the body
                let ways = [Vec3::X, Vec3::Y, Vec3::Z, Vec3::X.cross(arm), Vec3::Y.cross(arm), Vec3::Z.cross(arm)].map(|w| [w.x, w.y, w.z]);
                let [[own, _], _] = &mut give.stiff;
                for ((way, f), row) in ways.iter().zip(&mut give.force[0]).zip(own) {
                    *f += way.iter().zip(push).map(|(w, p)| w * p).sum::<f64>();
                    for (other, k) in ways.iter().zip(row) {
                        *k += way.iter().zip(other).zip(less).map(|((a, b), l)| a * b * l).sum::<f64>();
                    }
                }
            }
            if stands {
                out.push(give);
            }
        }
        out
    }

    /// Where it is (mm, world Z).
    pub fn height(&self) -> f64 {
        self.height
    }

    /// How far the lowest corner is over the floor with the bodies at `poses` (mm).
    pub fn clear(&self, poses: &[(Vec3, Quat)]) -> f64 {
        let low = |(body, corners, _): &(usize, Vec<Vec3>, f64)| {
            let (at, turn) = poses.get(*body).map(|p| (p.0, p.1.to_mat3()))?;
            corners.iter().map(|c| (at + turn.mul_vec(*c)).z).reduce(f64::min)
        };
        self.bodies.iter().filter_map(low).fold(f64::INFINITY, f64::min) - self.height
    }
}

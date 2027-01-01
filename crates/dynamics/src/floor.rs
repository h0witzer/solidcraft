//! A level floor under a mechanism that runs live: its bodies land, stand and slide on it by their
//! corners. It only pushes up, and holds a corner sideways where it stands until the pull there is
//! more than friction carries ([`Live::step_on`]).

use std::collections::BTreeMap;

use solidcraft_geom::prelude::*;
use solidcraft_kernel_api::Vec3;

use crate::Live;
use crate::math::Quat;
use crate::system::{Kin, SINKS};

/// See the module notes.
pub struct Floor {
    pub(crate) height: f64,
    pub(crate) friction: f64,
    /// What all the bodies weigh (mN).
    pub(crate) weight: f64,
    /// Each body's corners in its own axes, from its center of mass, and how far the furthest is.
    pub(crate) bodies: Vec<(usize, Vec<Vec3>, f64)>,
    /// Where each corner that stands holds on: by place in `bodies` and among its corners.
    pub(crate) grips: BTreeMap<(usize, usize), Vec3>,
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
        let far = |corners: &[Vec3]| corners.iter().map(|c| c.len()).fold(0.0, f64::max);
        let bodies =
            bodies.into_iter().map(|(body, corners)| (body, far(&corners), corners)).map(|(body, far, corners)| (body, corners, far)).collect();
        Floor { height, friction, weight: live.weight().1.max(1e-3), bodies, grips: BTreeMap::new() }
    }

    /// The corners in `pushed` stand after a step, each pushed that hard (up, along x and y), the bodies as in
    /// `then` and before it as in `was`: one that is held stays held where it was, one that slid is where it is.
    pub(crate) fn grip(&mut self, was: &[Kin], then: &[Kin], pushed: impl Iterator<Item = ((usize, usize), [f64; 3])>) {
        let mut grips = BTreeMap::new();
        for (key, [up, x, y]) in pushed {
            let Some((body, corner)) = self.bodies.get(key.0).and_then(|(body, corners, _)| Some((*body, *corners.get(key.1)?))) else { continue };
            let at = |kin: &[Kin]| kin.get(body).map(|k| k.x + k.rot.mul_vec(corner));
            let held = self.grips.get(&key).copied().or_else(|| at(was));
            let slides = (x * x + y * y).sqrt() >= self.friction * up * (1.0 - 1e-9);
            // what slid goes on pulling as hard as it did
            let pulls = Vec3::new(x, y, 0.0) * self.gives();
            grips.extend(if slides { at(then).map(|at| at - pulls) } else { held }.map(|at| (key, at)));
        }
        self.grips = grips;
    }

    /// How far a corner goes for what pushes it (mm/mN).
    pub(crate) fn gives(&self) -> f64 {
        SINKS / self.weight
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

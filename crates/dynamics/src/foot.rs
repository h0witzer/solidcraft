//! How strongly a foot has to be held: no more than the floor can push on its edges.

use std::collections::BTreeMap;

use solidcraft_geom::prelude::*;
use solidcraft_kernel_api::Vec3;

use crate::model::marker_axes;
use crate::*;

/// The floor is this close under what stands on it (mm).
const STANDS: f64 = 1.0;

/// How what is past a joint goes for a unit of its value: its turn, and how the point of it in the world's origin
/// moves.
type Way = (Vec3, Vec3);

impl Model {
    /// When joint `at` turns a foot: what the whole weight on its edges pushes that turn back and forward with (mN·mm,
    /// both positive; about each axis of a ball joint), and the foot's own weight either way round. A foot is one piece
    /// on one side of the joint, but for joints that go along with it, and stands on a level floor at `height`; `points`
    /// are each body's, from its center of mass in its own axes. Held harder than that, a foot pressed down does not
    /// stay flat: it stands on its edge, and what is on it leans.
    pub fn foot(&self, at: Coord, points: &BTreeMap<usize, Vec<Vec3>>, height: f64) -> Option<Vec<[f64; 2]>> {
        let joint = self.joints.get(at.joint)?;
        let axes = if joint.kind == JointKind::Ball { 3 } else { 1 };
        let each = (0..axes).map(|axis| {
            let ways = self.along(at, axis)?;
            let side = |from: Option<usize>, back: bool| self.edges(at.joint, from, back, &ways, points, height);
            match (side(joint.b.body, false), side(joint.a.body, true)) {
                (Some(foot), None) | (None, Some(foot)) => Some(foot),
                // neither, or nothing but two feet
                _ => None,
            }
        });
        each.collect()
    }

    /// How each joint that turns with `at` goes, `at` itself about `axis` if it is a ball; nothing when one slides.
    fn along(&self, at: Coord, axis: usize) -> Option<BTreeMap<usize, Way>> {
        let (mut along, mut next) = (vec![(at, 1.0)], 0);
        while let Some(&(driver, share)) = along.get(next) {
            let found: Vec<Coord> = along.iter().map(|(c, _)| *c).collect();
            along.extend(self.links.iter().filter(|l| l.driver == driver && !found.contains(&l.follower)).map(|l| (l.follower, l.ratio * share)));
            next += 1;
        }
        let way = |(c, share): (Coord, f64)| {
            let j = self.joints.get(c.joint)?;
            let (x, q) = self.place(j.a.body);
            let axis = match (j.kind, c.dof) {
                (JointKind::Ball, _) => axis,
                (JointKind::Revolute | JointKind::Cylindrical, 0) | (JointKind::Planar, 2) => 2,
                _ => return None,
            };
            let about = q.rotate(marker_axes(&j.a)?.col(axis)) * share;
            Some((c.joint, (about, (x + q.rotate(j.a.origin)).cross(about))))
        };
        along.into_iter().map(way).collect()
    }

    fn place(&self, body: Option<usize>) -> (Vec3, Quat) {
        body.and_then(|b| self.bodies.get(b)).map_or((Vec3::ZERO, Quat::IDENTITY), |b| (b.position, b.orientation))
    }

    /// What is on `from`'s side of `joint`, when it is a foot.
    fn edges(
        &self,
        joint: usize,
        from: Option<usize>,
        back: bool,
        ways: &BTreeMap<usize, Way>,
        points: &BTreeMap<usize, Vec<Vec3>>,
        height: f64,
    ) -> Option<[f64; 2]> {
        let way = |k: usize, back: bool| ways.get(&k).map(|(turn, goes)| if back { (-*turn, -*goes) } else { (*turn, *goes) });
        let (mut piece, mut next) = (vec![(from?, way(joint, back)?)], 0);
        while let Some(&(body, (turn, goes))) = piece.get(next) {
            next += 1;
            for (k, j) in self.joints.iter().enumerate().filter(|(k, _)| *k != joint) {
                let back = j.b.body == Some(body);
                if !back && j.a.body != Some(body) {
                    continue;
                }
                let other = if back { j.a.body } else { j.b.body }?;
                if !piece.iter().any(|(b, _)| *b == other) {
                    let (t, g) = if j.kind == JointKind::Rigid { (Vec3::ZERO, Vec3::ZERO) } else { way(k, back)? };
                    piece.push((other, (turn + t, goes + g)));
                }
            }
        }
        // where the other side of the joint is in it too, the joint is part of a loop
        let other = self.joints.get(joint).map(|j| if back { j.b.body } else { j.a.body })?;
        if piece.iter().any(|(b, _)| Some(*b) == other) {
            return None;
        }
        let (mut low, mut edge, mut far) = (f64::INFINITY, [0.0f64; 2], 0.0f64);
        for (body, (turn, goes)) in &piece {
            let (x, q) = self.place(Some(*body));
            for p in points.get(body).into_iter().flatten() {
                let p = x + q.rotate(*p);
                let goes = *goes + turn.cross(p);
                low = low.min(p.z);
                far = far.max(goes.length());
                edge = [edge[0].max(-goes.z), edge[1].max(goes.z)];
            }
        }
        let mass = |bodies: &mut dyn Iterator<Item = &Body>| bodies.map(|b| b.mass).sum::<f64>();
        let own = mass(&mut piece.iter().filter_map(|(b, _)| self.bodies.get(*b))) * far;
        let all = mass(&mut self.bodies.iter());
        ((low - height).abs() < STANDS).then(|| edge.map(|e| (all * e + own) * self.gravity.length()))
    }
}

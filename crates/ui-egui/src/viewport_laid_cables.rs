//! The stiff cables that go from part to part, in a design with soft ones.
//!
//! What moves in such a design is only shown (a drag's pose, forces), and a cable's body is where the
//! design has the parts. One tied to a single part goes along with it; one that runs over joints, as a
//! pull line does, is laid again here for the parts as they are shown, and drawn beside the soft parts
//! in place of its body. It follows its route as its body would; where that cannot be laid, it stays
//! as it last was.

use std::collections::HashMap;
use std::sync::Arc;

use cad_values::Vec3;
use solidcraft_engine::doc::{Document, FeatureKind, Mat, ModelState, cable_sections};
use solidcraft_engine::geom::{Aabb3, Mesh, MeshGeom as _};
use solidcraft_viewport::vec::Vec3Ops;

use crate::gpu::{BlockBuilder, BlockBytes, PaletteIndex};

pub(super) struct Laid {
    /// Its body in the world shown, and in the design.
    pub body: String,
    pub own: String,
    route: u64,
    corner_radius: Option<f64>,
    /// The parts it runs over, by their occurrence paths, and where they were when it was laid.
    over: Vec<Vec<u64>>,
    at: Vec<Mat>,
    /// As it lies now, and which time it was laid.
    pub mesh: Arc<Mesh>,
    pub bounds: Aabb3,
    pub serial: u64,
    /// The long edges of a flat one.
    lines: Vec<Vec<Vec3>>,
    /// Its triangles as last drawn, and what they were made from.
    pub block: Option<(u64, Arc<BlockBytes>)>,
}

/// The cables of `doc` to lay, whose bodies the world calls as `own` says.
pub(super) fn of(doc: &Document, model: &ModelState, own: &HashMap<String, String>) -> Vec<Laid> {
    let laid = model.bodies.iter().filter_map(|b| {
        let route = doc.cable_of(b).filter(|r| r.bends().is_none() && r.carried_by().is_none() && r.support.is_none())?;
        let FeatureKind::CableBody { corner_radius, .. } = doc.feature(b.feature)?.kind else { return None };
        let mut over: Vec<Vec<u64>> = route.anchors.iter().map(|a| a.occurrence.clone()).collect();
        over.sort_unstable();
        over.dedup();
        Some(Laid {
            body: own.get(&b.name)?.clone(),
            own: b.name.clone(),
            route: route.id,
            corner_radius,
            over,
            at: Vec::new(),
            mesh: Arc::default(),
            bounds: Aabb3::EMPTY,
            serial: 0,
            lines: Vec::new(),
            block: None,
        })
    });
    laid.collect()
}

impl Laid {
    /// Lay it for the parts where `at` has them, unless they are where they were.
    pub(super) fn follow(&mut self, doc: &Document, at: &dyn Fn(u64) -> Mat) {
        let of = |path: &[u64]| path.last().map_or(solidcraft_engine::doc::IDENTITY, |o| at(*o));
        let now: Vec<Mat> = self.over.iter().map(|path| of(path)).collect();
        if now == self.at {
            return;
        }
        self.at = now;
        let Some(route) = doc.cable_routes.iter().find(|r| r.id == self.route) else { return };
        if let Ok(sections) = cable_sections(doc, route, self.corner_radius, &of) {
            let (mesh, lines) = tube(&sections);
            (self.bounds, self.mesh, self.lines) = (mesh.bounds(), Arc::new(mesh), lines);
            self.serial += 1;
        }
    }

    /// Its triangles in `own` color, and its edges in `ink`.
    pub(super) fn bytes(&self, own: Option<PaletteIndex>, ink: Option<PaletteIndex>) -> Arc<BlockBytes> {
        let mut block = BlockBuilder::default();
        for w in self.lines.iter().flat_map(|l| l.windows(2)) {
            if let ([a, b], Some(ink)) = (w, ink) {
                block.line(a.to_f32(), b.to_f32(), ink, 1.0);
            }
        }
        let (verts, corners) = own.map_or_else(Default::default, |own| {
            let verts = self.mesh.positions.iter().zip(&self.mesh.normals).map(|(p, n)| (p.to_f32(), n.to_f32(), own));
            (verts.collect::<Vec<_>>(), self.mesh.triangles.iter().flatten().map(|i| *i..*i + 1).collect::<Vec<_>>())
        });
        block.freeze_sharing(verts.into_iter(), &Arc::new(corners))
    }
}

/// A closed skin over `sections`, each going around it the same way: smooth around, unless there are
/// only four corners, whose edges it has then.
fn tube(sections: &[Vec<Vec3>]) -> (Mesh, Vec<Vec<Vec3>>) {
    let mut mesh = Mesh::default();
    let around = sections.first().map_or(0, Vec::len);
    let flat = around == 4;
    let middle = |s: &[Vec3]| s.iter().fold(Vec3::ZERO, |sum, p| sum + *p) * (1.0 / s.len().max(1) as f64);
    let unit = |v: Vec3| v * (1.0 / v.len().max(1e-12));
    let corner = |s: &[Vec3], k: usize| s.get(k % around.max(1)).copied().unwrap_or(Vec3::ZERO);
    // every side has vertices of its own where it is flat
    let mut row = |s: &[Vec3]| {
        let first = mesh.positions.len() as u32;
        let c = middle(s);
        for k in 0..around {
            let (a, b) = (corner(s, k), corner(s, k + 1));
            if flat {
                let out = unit((a + b) * 0.5 - c);
                mesh.positions.extend([a, b]);
                mesh.normals.extend([out, out]);
            } else {
                mesh.positions.push(a);
                mesh.normals.push(unit(a - c));
            }
        }
        first
    };
    let rows: Vec<u32> = sections.iter().map(|s| row(s)).collect();
    for w in rows.windows(2) {
        let [from, to] = *w else { continue };
        for k in 0..around as u32 {
            let (i, j) = if flat { (2 * k, 2 * k + 1) } else { (k, (k + 1) % around as u32) };
            mesh.triangles.extend([[from + i, from + j, to + j], [from + i, to + j, to + i]]);
        }
    }
    // the two ends, each facing away from the next section
    for (end, next, back) in [(0, 1, true), (sections.len().wrapping_sub(1), sections.len().wrapping_sub(2), false)] {
        let (Some(s), Some(next)) = (sections.get(end), sections.get(next)) else { continue };
        let (c, first) = (middle(s), mesh.positions.len() as u32);
        let out = unit(c - middle(next));
        mesh.positions.push(c);
        mesh.positions.extend(s);
        mesh.normals.extend(std::iter::repeat_n(out, around + 1));
        for k in 0..around as u32 {
            let (i, j) = (first + 1 + k, first + 1 + (k + 1) % around as u32);
            mesh.triangles.push(if back { [first, j, i] } else { [first, i, j] });
        }
    }
    mesh.tri_face = vec![0; mesh.triangles.len()];
    let lines = if flat { (0..around).map(|k| sections.iter().map(|s| corner(s, k)).collect()).collect() } else { Vec::new() };
    (mesh, lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tube and a band are closed, and face outwards: their volume is what they hold.
    #[test]
    fn a_cable_is_drawn_closed_and_facing_outwards() {
        let ring = |x: f64, n: usize, r: [f64; 2]| -> Vec<Vec3> {
            let at = |k: usize| std::f64::consts::TAU * (k as f64 + if n == 4 { 0.5 } else { 0.0 }) / n as f64;
            (0..n).map(|k| Vec3::new(x, r[0] * cad_geom::det::DetMath::det_cos(at(k)), r[1] * cad_geom::det::DetMath::det_sin(at(k)))).collect()
        };
        let half = std::f64::consts::SQRT_2 / 2.0;
        for (n, r, holds) in [(12, [1.0, 1.0], 3.0 * 10.0), (4, [6.0 * half / 0.5, 0.5], 12.0 * half * 10.0)] {
            let (mesh, lines) = tube(&[ring(0.0, n, r), ring(4.0, n, r), ring(10.0, n, r)]);
            let volume: f64 = mesh
                .triangles
                .iter()
                .map(|t| {
                    let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
                    a.dot(b.cross(c)) / 6.0
                })
                .sum();
            assert!((volume - holds).abs() < 0.01 * holds, "{n}: {volume} for {holds}");
            for t in &mesh.triangles {
                let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
                let lit = t.iter().map(|i| mesh.normals[*i as usize]).fold(Vec3::ZERO, |sum, v| sum + v);
                assert!((b - a).cross(c - a).dot(lit) > 0.0, "{n}: a triangle lit from inside");
            }
            assert_eq!((lines.len(), mesh.positions.len()), if n == 4 { (4, 3 * 8 + 2 * 5) } else { (0, 3 * 12 + 2 * 13) });
        }
    }
}

//! Soft parts and cables: what holds them, which joint places a part, and what they are made of.

use std::collections::{BTreeMap, BTreeSet};

use cad_values::Vec3;
use solidcraft_geom::prelude::*;

use crate::assembly::{IDENTITY, Mat, apply_point, apply_vector, mat_inverse, mat_mul};
use crate::joints::Joint;
use crate::physical_material::{Elasticity, PropertyData};
use crate::routes::{CableRoute, RouteAnchor};
use crate::{Component, Document, FeatureKind, ModelBody, SoftPart};

/// What a soft part bends as: Young's modulus (Pa), Poisson's ratio and density (kg/m³).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftStuff {
    pub young: f64,
    pub poisson: f64,
    pub density: f64,
}

/// How a joint holds a soft part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftHold {
    /// The part that holds it.
    pub by: u64,
    /// Where in that part's frame the whole soft part would sit if this joint alone held it.
    pub on: Mat,
    /// The joint's origin on the soft part, in the soft part's coordinates.
    pub at: Vec3,
    pub turns: SoftTurns,
}

/// Which ways a joint lets a soft part turn where it holds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SoftTurns {
    No,
    /// About this axis, in the soft part's coordinates (a swivel fitting).
    About(Vec3),
    /// Any way (a spring's hook on a pin).
    Any,
}

/// A cable of a set length between the two parts it is anchored to. Straight, it runs along x from
/// the origin.
#[derive(Clone, Debug, PartialEq)]
pub struct SoftCable {
    pub diameter: f64,
    pub length: f64,
    pub holds: [SoftHold; 2],
}

/// Young's modulus of a cable that is given none, MPa: a stranded wire in silicone, over its whole
/// section. Its strands slide on each other, so its material says nothing of how it bends.
const WIRE: f64 = 30.0;

/// Where in the world each of `holds` has the whole soft part, with the parts that hold it where
/// `placed` says. An end that can turn points along the line between the two joints' origins.
pub fn soft_places(holds: &[SoftHold], placed: &dyn Fn(u64) -> Mat) -> Vec<Mat> {
    let on = |h: &SoftHold| mat_mul(&placed(h.by), &h.on);
    let [a, b] = holds else { return holds.iter().map(on).collect() };
    let (ma, mb) = (on(a), on(b));
    let (pa, pb) = (apply_point(&ma, a.at), apply_point(&mb, b.at));
    let (own, way) = (b.at - a.at, pb - pa);
    let swivelled = |h: &SoftHold, m: Mat, pin: Vec3| match h.turns {
        SoftTurns::About(axis) => {
            let axis = apply_vector(&m, axis);
            let across = |v: Vec3| v - axis * (v.dot(axis) / axis.dot(axis));
            turned(&m, h.at, pin, across(apply_vector(&m, own)), across(way))
        }
        _ => m,
    };
    let (ma, mb) = (swivelled(a, ma, pa), swivelled(b, mb, pb));
    // An end free to turn any way takes its turn about the line from the other end, so that it
    // twists nothing; with two such ends the part goes round with what holds the first.
    let free = |h: &SoftHold| h.turns == SoftTurns::Any;
    let from_a = if free(a) && !free(b) { mb } else { ma };
    let from_b = if free(b) { from_a } else { mb };
    let aimed = |h: &SoftHold, m: Mat, pin: Vec3| if free(h) { turned(&m, h.at, pin, apply_vector(&m, own), way) } else { m };
    vec![aimed(a, from_a, pa), aimed(b, from_b, pb)]
}

/// `m` turned by the shortest way that brings direction `from` to `to`, and moved so that `at` is
/// on `pin`. It is only moved when the two are opposite or one has no length.
fn turned(m: &Mat, at: Vec3, pin: Vec3, from: Vec3, to: Vec3) -> Mat {
    let far = (from.dot(from) * to.dot(to)).sqrt();
    let (about, along) = (from.cross(to) / far, from.dot(to) / far);
    let turns = far > 1e-12 && along > -1.0 + 1e-9;
    let [x, y, z, o] = *m;
    let turn = |c: [f64; 4]| {
        let v = Vec3::new(c[0], c[1], c[2]);
        let w = if turns { v + about.cross(v) + about.cross(about.cross(v)) / (1.0 + along) } else { v };
        [w.x, w.y, w.z, c[3]]
    };
    let mut out = [turn(x), turn(y), turn(z), o];
    let off = pin - apply_point(&out, at);
    out[3] = [o[0] + off.x, o[1] + off.y, o[2] + off.z, o[3]];
    out
}

/// Young's modulus (GPa) and Poisson's ratio of the built-in materials, as common handbooks give
/// them for the plain grade.
const ELASTIC: &[(&str, f64, f64)] = &[
    ("Steel", 205.0, 0.29),
    ("Stainless Steel", 193.0, 0.30),
    ("Aluminum", 69.0, 0.33),
    ("Brass", 100.0, 0.34),
    ("Copper", 117.0, 0.34),
    ("Titanium", 114.0, 0.34),
    ("Cast Iron", 110.0, 0.26),
    ("ABS Plastic", 2.3, 0.35),
    ("PLA", 3.5, 0.36),
    ("Nylon", 2.8, 0.39),
    ("Polycarbonate", 2.4, 0.37),
    ("Oak", 12.0, 0.35),
    ("Glass", 70.0, 0.22),
];

/// Poisson's ratio of a part given only a stiffness: rubber's when it is as soft as rubber.
fn poisson(young: f64) -> f64 {
    if young < 1e8 { 0.45 } else { 0.3 }
}

impl CableRoute {
    /// How the cable bends. None for a stiff one, also one that was soft before.
    pub fn bends(&self) -> Option<SoftPart> {
        self.soft.filter(|soft| !soft.stiff)
    }
}

impl Component {
    /// How the part bends. None for a stiff one, also one that was soft before.
    pub fn bends(&self) -> Option<SoftPart> {
        self.soft.filter(|soft| !soft.stiff)
    }
}

impl Document {
    /// Whether any part or cable is soft.
    pub fn any_soft(&self) -> bool {
        self.components.iter().any(|c| c.bends().is_some()) || self.cable_routes.iter().any(|r| r.bends().is_some())
    }

    /// Whether `body` is a soft part's or a soft cable's: it is drawn as it bends.
    pub fn is_soft(&self, body: &ModelBody) -> bool {
        self.components.iter().any(|c| c.id == body.component && c.bends().is_some()) || self.cable_of(body).is_some_and(|r| r.bends().is_some())
    }

    /// The route of the cable `body` is.
    pub fn cable_of(&self, body: &ModelBody) -> Option<&CableRoute> {
        let FeatureKind::CableBody { route, .. } = self.feature(body.feature)?.kind else { return None };
        self.cable_routes.iter().find(|r| r.id == route)
    }

    /// The cable of `route` as its anchors hold it, or why it cannot be soft. It leaves an anchor along
    /// its direction; one without lets it turn any way.
    pub fn soft_cable(&self, route: &CableRoute) -> std::result::Result<SoftCable, &'static str> {
        let Some(lengths) = &route.lengths else { return Err("it has no length of its own: give its route `lengths` or a `cut_length`") };
        let ([a, b], [length]) = (&route.anchors[..], &lengths[..]) else { return Err("it has more than two anchors") };
        let (Some(diameter), None) = (route.od, route.section.as_ref()) else { return Err("it is not round") };
        if route.support.is_some() {
            return Err("it lies on a guide");
        }
        let placed = |a: &RouteAnchor| {
            let on = a.occurrence.last().map_or(Some((0, 0)), |id| self.occurrences.iter().find(|o| o.id == *id).map(|o| (o.id, o.component)));
            // the part is found again by its own placement alone
            let (by, _) =
                on.filter(|(id, made_on)| *made_on == a.component && (*id == 0 || self.occurrence_path(*id).as_ref() == Some(&a.occurrence)))?;
            Some((by, self.placement_frame(&a.occurrence).ok()?))
        };
        let (Some((by_a, ma)), Some((by_b, mb))) = (placed(a), placed(b)) else { return Err("an anchor is not on its part any more") };
        let (pa, pb) = (apply_point(&ma, a.point), apply_point(&mb, b.point));
        let leaves = |m: &Mat, a: &RouteAnchor| a.direction.map_or(pb - pa, |d| apply_vector(m, d));
        let (da, db) = (leaves(&ma, a), leaves(&mb, b));
        // Seen from the part, so that the part moving turns it no other way.
        let (Some(from_a), Some(from_b)) = (mat_inverse(&ma), mat_inverse(&mb)) else { return Err("an anchor is not on its part any more") };
        let own = apply_vector(&from_a, da);
        let near = if own.x < 0.0 { [[-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], IDENTITY[2], IDENTITY[3]] } else { IDENTITY };
        let on_a = turned(&near, Vec3::ZERO, a.point, apply_vector(&near, Vec3::X), own);
        let start = mat_mul(&ma, &on_a);
        // Its far end is turned with it by the shortest way, so that it is not twisted. One that comes
        // straight back does so in the plane of its two ends.
        let back = da.cross(pb - pa);
        let half = if da.dot(db) < 0.0 && back.len() > 1e-9 { turned(&start, Vec3::ZERO, pa, da, back.cross(da)) } else { start };
        let far = Vec3::new(*length, 0.0, 0.0);
        let on_b = mat_mul(&from_b, &turned(&half, far, pb, apply_vector(&half, Vec3::X), db));
        let turns = |a: &RouteAnchor| if a.direction.is_some() { SoftTurns::No } else { SoftTurns::Any };
        let holds = [SoftHold { by: by_a, on: on_a, at: Vec3::ZERO, turns: turns(a) }, SoftHold { by: by_b, on: on_b, at: far, turns: turns(b) }];
        Ok(SoftCable { diameter, length: *length, holds })
    }

    /// What the cable of `route`, whose body is `body`, bends as.
    pub fn cable_stuff(&self, route: &CableRoute, body: &str) -> SoftStuff {
        let young = route.soft.and_then(|soft| soft.stiffness).unwrap_or(WIRE) * 1e6;
        SoftStuff { young, poisson: poisson(young), density: self.density(body) * 1000.0 }
    }

    /// The placements of soft parts, each with the joints that hold it: first the one that places
    /// it, then the others, which only pull on it.
    pub fn soft_occurrences(&self) -> Vec<(u64, Vec<u64>)> {
        let soft: BTreeMap<u64, SoftPart> = self.components.iter().filter_map(|c| Some((c.id, c.bends()?))).collect();
        if soft.is_empty() {
            return Vec::new();
        }
        let placements = self.occurrences.iter().filter_map(|o| Some((o.id, soft.get(&o.component)?)));
        placements
            .map(|(occurrence, part)| {
                let mut joints: Vec<u64> = self.joints_on(occurrence).map(|j| j.id).collect();
                if let Some(first) = joints.iter().position(|id| Some(*id) == part.placed_by) {
                    joints[..=first].rotate_right(1);
                }
                (occurrence, joints)
            })
            .collect()
    }

    /// The placements of soft parts. A contact set stops no joint at them: they give way.
    pub fn soft_placements(&self) -> BTreeSet<u64> {
        let soft: BTreeSet<u64> = self.components.iter().filter(|c| c.bends().is_some()).map(|c| c.id).collect();
        self.occurrences.iter().filter(|o| soft.contains(&o.component)).map(|o| o.id).collect()
    }

    /// Whether a contact set can stop a joint: sets are on, and one has two stiff parts to stop it
    /// with. A set of a soft part and what it touches checks nothing while a joint moves.
    pub fn contact_stops_joints(&self) -> bool {
        let (a, soft) = (&self.assembly, self.soft_placements());
        let stiff = |set: &[u64]| set.iter().filter(|o| !soft.contains(o)).count();
        a.contact_enabled && (soft.is_empty() || a.contact_all || a.contact_sets.iter().any(|s| !s.suppressed && stiff(&s.occurrences) > 1))
    }

    /// The stiff placements that soft `occurrence` touches: those under another member of a contact
    /// set it is in, by the pairing contact sets have for stiff parts.
    pub fn touched_by_soft(&self, occurrence: u64) -> Vec<u64> {
        let a = &self.assembly;
        let sets: Vec<&Vec<u64>> = a.contact_sets.iter().filter(|s| !s.suppressed).map(|s| &s.occurrences).collect();
        if !a.contact_enabled || (sets.is_empty() && !a.contact_all) {
            return Vec::new();
        }
        let soft = self.soft_placements();
        let up = |id: u64| {
            let first = self.occurrences.iter().find(|o| o.id == id);
            let above = |o: &&crate::Occurrence| if o.parent == 0 { None } else { self.occurrence_of(o.parent) };
            std::iter::successors(first, above).take(crate::MAX_PLACEMENT_DEPTH).map(|o| o.id).collect::<Vec<u64>>()
        };
        let own = up(occurrence);
        let member = |path: &[u64], set: &[u64]| path.iter().find(|id| set.contains(id)).copied();
        let meets =
            |other: &[u64]| a.contact_all || sets.iter().any(|set| matches!((member(&own, set), member(other, set)), (Some(x), Some(y)) if x != y));
        self.occurrences.iter().map(|o| o.id).filter(|id| *id != occurrence && !soft.contains(id) && meets(&up(*id))).collect()
    }

    /// The joints between placement `occurrence` and something else.
    fn joints_on(&self, occurrence: u64) -> impl Iterator<Item = &Joint> {
        self.assembly.joints.iter().filter(move |j| !j.suppressed && (j.a.occurrence == occurrence) != (j.b.occurrence == occurrence))
    }

    /// The joints on any placement of `component`.
    pub fn soft_joints(&self, component: u64) -> Vec<&Joint> {
        self.occurrences.iter().filter(|o| o.component == component).flat_map(|o| self.joints_on(o.id)).collect()
    }

    /// The joints of soft parts that do not place them.
    pub(crate) fn joints_pulling_soft_parts(&self) -> Vec<u64> {
        self.soft_occurrences().into_iter().flat_map(|(_, joints)| joints.into_iter().skip(1)).collect()
    }

    /// What `component`, whose body is `body`, bends as when it is soft: its own stiffness, else
    /// its material's. None when neither has one.
    pub fn soft_stuff(&self, component: u64, body: &str) -> Option<SoftStuff> {
        let own = self.components.iter().find(|c| c.id == component)?.soft.and_then(|soft| soft.stiffness).map(|mpa| mpa * 1e6);
        let density = self.density(body) * 1000.0;
        let material = self.body_material(body);
        let card = self.user_material(&material).and_then(|m| m.physical_card.as_ref()).and_then(|card| {
            card.card().properties.iter().find_map(|p| match &p.data {
                PropertyData::Elasticity { model: Elasticity::Isotropic { young_modulus_pa, poisson_ratio } } => {
                    Some((*young_modulus_pa, *poisson_ratio))
                }
                _ => None,
            })
        });
        let known = card.or_else(|| ELASTIC.iter().find(|(name, ..)| *name == material).map(|(_, gpa, nu)| (gpa * 1e9, *nu)));
        match (own, known) {
            (Some(young), _) => Some(SoftStuff { young, poisson: poisson(young), density }),
            (None, Some((young, poisson))) => Some(SoftStuff { young, poisson: poisson.clamp(0.0, 0.47), density }),
            (None, None) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use cad_geom::det::DetMath;

    use super::*;

    /// A pin at `at`, turned about Z by `deg`.
    fn pin(at: Vec3, deg: f64) -> Mat {
        let (s, c) = deg.to_radians().det_sin_cos();
        [[c, s, 0.0, 0.0], [-s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [at.x, at.y, at.z, 1.0]]
    }

    /// Part 1 holds the end at the part's origin, part 2 the end 50 along its Z.
    fn holds(a: SoftTurns, b: SoftTurns) -> [SoftHold; 2] {
        let far = Vec3::new(0.0, 0.0, 50.0);
        let on = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, -50.0, 1.0]];
        [SoftHold { by: 1, on: IDENTITY, at: Vec3::ZERO, turns: a }, SoftHold { by: 2, on, at: far, turns: b }]
    }

    fn near(a: Vec3, b: Vec3) -> bool {
        (a - b).len() < 1e-9
    }

    #[test]
    fn a_spring_between_two_pins_points_from_one_to_the_other_and_keeps_its_ends_on_them() {
        let (p, q) = (Vec3::new(3.0, -4.0, 5.0), Vec3::new(40.0, 20.0, 60.0));
        let holds = holds(SoftTurns::Any, SoftTurns::Any);
        let at = soft_places(&holds, &|id| if id == 1 { pin(p, 20.0) } else { pin(q, -75.0) });
        let [a, b] = &at[..] else { panic!("two places") };
        let way = (q - p) / (q - p).len();
        assert!(near(apply_point(a, holds[0].at), p) && near(apply_point(b, holds[1].at), q));
        assert!(near(apply_vector(a, Vec3::Z), way) && near(apply_vector(b, Vec3::Z), way));
        // neither pin twists it
        assert!(near(apply_vector(a, Vec3::X), apply_vector(b, Vec3::X)));
    }

    #[test]
    fn a_free_end_takes_its_twist_from_the_held_one_and_leaves_that_alone() {
        let (p, q) = (Vec3::ZERO, Vec3::new(30.0, 0.0, 30.0));
        let at = soft_places(&holds(SoftTurns::No, SoftTurns::Any), &|id| if id == 1 { pin(p, 90.0) } else { pin(q, 0.0) });
        let [a, b] = &at[..] else { panic!("two places") };
        assert_eq!(*a, pin(p, 90.0));
        assert!(near(apply_vector(b, Vec3::X), Vec3::Y), "{b:?}");
    }

    #[test]
    fn a_swivel_turns_about_its_own_axis_only() {
        let at = soft_places(&holds(SoftTurns::About(Vec3::Y), SoftTurns::No), &|id| {
            if id == 1 { IDENTITY } else { pin(Vec3::new(30.0, 30.0, 30.0), 0.0) }
        });
        let [a, _] = &at[..] else { panic!("two places") };
        assert!(near(apply_vector(a, Vec3::Y), Vec3::Y));
        assert!(near(apply_vector(a, Vec3::Z), Vec3::new(1.0, 0.0, 1.0) / 2f64.sqrt()));
    }

    #[test]
    fn pins_at_one_point_or_the_wrong_way_round_give_no_nonsense() {
        for q in [Vec3::ZERO, Vec3::new(0.0, 0.0, -40.0)] {
            let at = soft_places(&holds(SoftTurns::Any, SoftTurns::Any), &|id| if id == 1 { IDENTITY } else { pin(q, 0.0) });
            assert!(at.iter().flatten().flatten().all(|v| v.is_finite()));
        }
    }

    /// A cable leaves each anchor along its direction, or along the line between them, ends where they
    /// are, and is as little twisted as can be, also where it comes straight back.
    #[test]
    fn a_soft_cable_ends_where_its_anchors_are_and_leaves_along_them() {
        let place = |id: u64, at: [f64; 3]| {
            let m = pin(Vec3::new(at[0], at[1], at[2]), 30.0 * id as f64);
            serde_json::from_value(serde_json::json!({"id": id, "component": id, "name": "part", "transform": m})).unwrap()
        };
        let (from, to) = ([1.0, 2.0, 3.0], [21.0, 2.0, 3.0]);
        for (da, db) in [
            (None, None),
            (Some([0.0, 0.0, 1.0]), None),
            (Some([0.0, 0.0, 1.0]), Some([0.0, 0.0, -1.0])),
            (Some([0.0, 1.0, 0.0]), Some([0.0, 1.0, 0.0])),
        ] {
            let anchor = |id: u64, d: Option<[f64; 3]>| serde_json::json!({"occurrence": [id], "component": id, "point": [0, 0, 0], "direction": d});
            let route = serde_json::json!({"id": 9, "name": "wire", "anchors": [anchor(1, da), anchor(2, db)], "od": 1.3, "lengths": [30]});
            let route: CableRoute = serde_json::from_value(route).unwrap();
            let doc = Document {
                components: (1..3).map(|id| crate::Component { id, ..Default::default() }).collect::<Vec<_>>().into(),
                occurrences: vec![place(1, from), place(2, to)],
                ..Default::default()
            };
            let cable = doc.soft_cable(&route).unwrap();
            let at = soft_places(&cable.holds, &|id| doc.placement_frame(&[id]).unwrap());
            let [a, b] = &at[..] else { panic!("two places") };
            assert!(near(apply_point(a, cable.holds[0].at), Vec3::from(from)) && near(apply_point(b, cable.holds[1].at), Vec3::from(to)));
            // as the anchor's part turns it
            let way = |id: u64, d: Option<[f64; 3]>| d.map_or(Vec3::X, |d| apply_vector(&doc.placement_frame(&[id]).unwrap(), Vec3::from(d)));
            let (wa, wb) = (way(1, da), way(2, db));
            assert!(near(apply_vector(a, Vec3::X), wa) && near(apply_vector(b, Vec3::X), wb), "{da:?} {db:?}");
            // what is square to both ways is the same at both ends
            let square = if wa.cross(wb).len() > 1e-6 { wa.cross(wb) } else { wa.cross(Vec3::from(to) - Vec3::from(from)) };
            let own = |m: &Mat| [Vec3::X, Vec3::Y, Vec3::Z].map(|e| apply_vector(m, e).dot(square));
            assert!(own(a).iter().zip(own(b)).all(|(a, b)| (a - b).abs() < 1e-9 * (1.0 + square.len())), "{da:?} {db:?}");
            // soft or not, its body is the same
            assert!(route.lies_as(&CableRoute { soft: Some(SoftPart::default()), ..route.clone() }));
        }
    }

    #[test]
    fn a_contact_set_stops_joints_only_with_two_stiff_parts() {
        // components 1 and 2 stiff, 3 soft where asked, each placed once under its own number
        let stops = |enabled, soft: Option<SoftPart>, set: &[u64]| {
            let part = |id| crate::Component { id, soft: soft.filter(|_| id == 3), ..Default::default() };
            let place = |id| serde_json::from_value(serde_json::json!({"id": id, "component": id, "name": "part"})).unwrap();
            let parts: Vec<_> = (1..4).map(part).collect();
            let mut doc = Document { components: parts.into(), occurrences: (1..4).map(place).collect(), ..Default::default() };
            doc.assembly.contact_enabled = enabled;
            doc.assembly.contact_sets = vec![crate::motion::ContactSet { id: 1, name: "set".into(), occurrences: set.to_vec(), suppressed: false }];
            doc.contact_stops_joints()
        };
        let soft = Some(SoftPart::default());
        assert!(!stops(true, soft, &[1, 3]), "the soft part gives way");
        assert!(stops(true, soft, &[1, 2, 3]));
        assert!(stops(true, None, &[1, 3]), "a design with no soft part checks its sets as before");
        assert!(!stops(false, None, &[1, 2]));
    }
}

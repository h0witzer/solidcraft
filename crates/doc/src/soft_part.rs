//! Soft parts: which joints hold them, which one places them, and what they are made of.

use std::collections::{BTreeMap, BTreeSet};

use crate::joints::Joint;
use crate::physical_material::{Elasticity, PropertyData};
use crate::{Document, SoftPart};

/// What a soft part bends as: Young's modulus (Pa), Poisson's ratio and density (kg/m³).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftStuff {
    pub young: f64,
    pub poisson: f64,
    pub density: f64,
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

impl Document {
    /// The placements of soft parts, each with the joints that hold it: first the one that places
    /// it, then the others, which only pull on it.
    pub fn soft_occurrences(&self) -> Vec<(u64, Vec<u64>)> {
        let soft: BTreeMap<u64, SoftPart> = self.components.iter().filter_map(|c| Some((c.id, c.soft?))).collect();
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
        let soft: BTreeSet<u64> = self.components.iter().filter(|c| c.soft.is_some()).map(|c| c.id).collect();
        self.occurrences.iter().filter(|o| soft.contains(&o.component)).map(|o| o.id).collect()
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

    /// What soft `component`, whose body is `body`, bends as: its own stiffness, else its
    /// material's. None when neither has one.
    pub fn soft_stuff(&self, component: u64, body: &str) -> Option<SoftStuff> {
        let own = self.components.iter().find(|c| c.id == component)?.soft?.stiffness.map(|mpa| mpa * 1e6);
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

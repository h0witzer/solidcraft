//! Contract and reply types for `soft.*` in `cmd/soft.rs`: parts that bend between the faces their
//! joints hold, and cables that bend between their anchors.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::types::IdOrName;

/// Make a component soft: it is drawn bent, stretched or squashed between the faces its joints
/// hold, live while the assembly moves. Its body stays as modeled, straight. One joint places it;
/// the others only pull on it, so it never holds the mechanism. Given for a soft component, it
/// changes what is given and keeps the rest. Or make cables soft: each is drawn moving between its
/// two anchors, at the length its route sets. One undo step.
#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SoftSetParams {
    /// The component, by id or name. Not the root design. Give this or `cables`.
    #[serde(default)]
    pub component: Option<IdOrName>,
    /// The routes of the cables, each by id or name.
    #[serde(default)]
    pub cables: Vec<IdOrName>,
    /// Young's modulus in MPa (steel 205000, soft rubber 1 to 5). 0 goes back to its material's, for a
    /// cable to that of stranded wire (30).
    #[serde(default)]
    pub stiffness: Option<f64>,
    /// The joint that places it, by id or name. Default: the first joint made on it.
    #[serde(default)]
    pub placed_by: Option<IdOrName>,
}

/// Make a soft component, or soft cables, stiff again. They keep their stiffness, and a component the
/// joint that places it, for when they are next made soft. One undo step.
#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SoftClearParams {
    /// The component, by id or name. Give this or `cables`.
    #[serde(default)]
    pub component: Option<IdOrName>,
    /// The routes of the cables, each by id or name.
    #[serde(default)]
    pub cables: Vec<IdOrName>,
}

/// No parameters: `soft.list` lists every soft component and cable.
#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SoftListParams {}

/// A joint on a soft part.
#[derive(Clone, Debug, Serialize, JsonSchema)]
pub struct SoftHold {
    pub joint: u64,
    pub name: String,
    /// Whether it is the joint that places the part. The others only pull on it.
    pub places: bool,
    /// The faces of the part it holds, by name. Empty when its origin names no face there: it
    /// then holds nothing.
    pub faces: Vec<String>,
}

/// A placement of a soft component.
#[derive(Clone, Debug, Serialize, JsonSchema)]
pub struct SoftPlacement {
    pub occurrence: u64,
    pub name: String,
    pub holds: Vec<SoftHold>,
}

/// A soft component.
#[derive(Clone, Debug, Serialize, JsonSchema)]
pub struct SoftPartInfo {
    pub component: u64,
    pub name: String,
    /// Young's modulus it bends with, MPa. Absent when neither the component nor its material
    /// has one: it is then drawn straight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stiffness: Option<f64>,
    /// Whether that stiffness is its material's.
    pub from_material: bool,
    pub placements: Vec<SoftPlacement>,
}

/// A soft cable.
#[derive(Clone, Debug, Serialize, JsonSchema)]
pub struct SoftCableInfo {
    pub route: u64,
    pub name: String,
    /// Young's modulus it bends with, MPa.
    pub stiffness: f64,
    /// Outside diameter and length, mm.
    pub diameter: f64,
    pub length: f64,
}

/// What `soft.set` returns.
#[derive(Debug, Serialize, JsonSchema)]
pub struct SoftSetResult {
    #[serde(flatten)]
    pub part: Option<SoftPartInfo>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cables: Vec<SoftCableInfo>,
    /// In the warn parameter-check mode: what the call's parameters got wrong.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_warnings: Vec<String>,
}

/// What `soft.clear` returns.
#[derive(Debug, Serialize, JsonSchema)]
pub struct SoftClearResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<u64>,
    /// The routes of the cables.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cables: Vec<u64>,
    /// In the warn parameter-check mode: what the call's parameters got wrong.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_warnings: Vec<String>,
}

/// What `soft.list` returns.
#[derive(Debug, Serialize, JsonSchema)]
pub struct SoftListResult {
    pub parts: Vec<SoftPartInfo>,
    pub cables: Vec<SoftCableInfo>,
    /// In the warn parameter-check mode: what the call's parameters got wrong.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_warnings: Vec<String>,
}

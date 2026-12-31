//! Soft parts (`soft.set`, `soft.clear`, `soft.list`): a component that is drawn bent between the
//! faces its joints hold. The design keeps the part straight and says only that it is soft, how
//! stiff its material is and which joint places it ([`solidcraft_doc::SoftPart`]). A cable of a set
//! length is made soft as it is, on its route: its anchors hold it.

use serde_json::Value;
use solidcraft_doc::SoftPart;
use solidcraft_doc::routes::CableRoute;

use super::CommandSpec;
use super::component::component;
use crate::params::bad;
use crate::schema::soft::{
    SoftCableInfo, SoftClearParams, SoftClearResult, SoftHold, SoftListParams, SoftListResult, SoftPartInfo, SoftPlacement, SoftSetParams,
    SoftSetResult,
};
use crate::schema::{TypedContract, output_schema_for};
use crate::{Result, Session};

const SET_CONTRACT: TypedContract<SoftSetParams> = TypedContract::new();
const CLEAR_CONTRACT: TypedContract<SoftClearParams> = TypedContract::new();
const LIST_CONTRACT: TypedContract<SoftListParams> = TypedContract::new();

pub static COMMANDS: &[CommandSpec] = &[
    CommandSpec::new("soft.set", "Make Soft", crate::checked!("soft.set", set))
        .icon("component")
        .contract(&SET_CONTRACT)
        .output(output_schema_for::<SoftSetResult>)
        .params(
            "component: id or name, or cables: [route id or name]; stiffness?: Young's modulus in MPa (default: its material's, for a cable 30; 0 \
             goes back to that); placed_by?: the joint that places it (default: the first made on it) → component, name, stiffness, from_material, placements: [{occurrence, name, holds: [{joint, \
             name, places, faces}]}], or cables: [{route, name, stiffness, diameter, length}]. The part is drawn bent between the faces its \
             joints hold, live while the assembly moves; its body stays as modeled. Only the joint that places it counts in the assembly: the others \
             pull on the part and hold nothing. A cable needs a round section, two anchors and a set length (route.edit `lengths` or `cut_length`)",
        ),
    CommandSpec::new("soft.clear", "Make Stiff", crate::checked!("soft.clear", clear))
        .icon("component")
        .contract(&CLEAR_CONTRACT)
        .output(output_schema_for::<SoftClearResult>)
        .params(
            "component: id or name, or cables: [route id or name] → component, cables. The part is stiff again and all its joints hold it. It \
                 keeps its stiffness and the joint that places it for the next soft.set",
        ),
    CommandSpec::new("soft.list", "List Soft Parts", crate::checked!("soft.list", list))
        .icon("list")
        .noundo()
        .read_only()
        .contract(&LIST_CONTRACT)
        .output(output_schema_for::<SoftListResult>)
        .params("→ parts: [{component, name, stiffness, from_material, placements: [{occurrence, name, holds: [{joint, name, places, faces}]}]}], cables: [{route, name, stiffness, diameter, length}]"),
];

fn reply(cmd: &str, reply: impl serde::Serialize) -> Result<Value> {
    serde_json::to_value(reply).map_err(|e| bad(cmd, e.to_string()))
}

/// The component `p` names, never the design itself.
fn part(s: &Session, p: &Value, cmd: &str) -> Result<u64> {
    match component(s, p, "component", cmd)? {
        0 => Err(bad(cmd, "the design itself cannot be soft: move the body into a component of its own")),
        id => Ok(id),
    }
}

/// What the design says of a soft component.
fn info(s: &Session, id: u64) -> Option<SoftPartInfo> {
    let doc = &s.doc;
    let c = doc.components.iter().find(|c| c.id == id)?;
    let soft = c.bends()?;
    let stuff = s.model.state().bodies.iter().find(|b| b.component == id).and_then(|b| doc.soft_stuff(id, b.definition_name()));
    let placements = doc.soft_occurrences().into_iter().filter_map(|(occurrence, joints)| {
        let o = doc.occurrences.iter().find(|o| o.id == occurrence && o.component == id)?;
        let holds = joints.iter().enumerate().filter_map(|(nth, id)| {
            let j = doc.assembly.joints.iter().find(|j| j.id == *id)?;
            let side = if j.a.occurrence == occurrence { &j.a } else { &j.b };
            Some(SoftHold { joint: j.id, name: j.name.clone(), places: nth == 0, faces: side.snap.own_faces().into_iter().cloned().collect() })
        });
        Some(SoftPlacement { occurrence, name: o.name.clone(), holds: holds.collect() })
    });
    Some(SoftPartInfo {
        component: id,
        name: c.name.clone(),
        stiffness: stuff.map(|m| m.young / 1e6),
        from_material: soft.stiffness.is_none(),
        placements: placements.collect(),
    })
}

/// The routes `p` names, or none when it names a component.
fn cables(s: &Session, p: &Value, cmd: &str) -> Result<Vec<u64>> {
    let named = p.get("cables").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    if named.is_empty() == p.get("component").is_none_or(Value::is_null) {
        return Err(bad(cmd, "give `component`, or `cables` with the routes of one or more"));
    }
    named.iter().map(|key| super::motion::route_id(s, key, cmd)).collect()
}

/// What the design says of a soft cable; nothing while it cannot bend.
fn cable_info(s: &Session, route: &CableRoute) -> Option<SoftCableInfo> {
    route.bends()?;
    let cable = s.doc.soft_cable(route).ok()?;
    let stiffness = s.doc.cable_stuff(route, "").young / 1e6;
    Some(SoftCableInfo { route: route.id, name: route.name.clone(), stiffness, diameter: cable.diameter, length: cable.length })
}

/// The stiffness `p` gives, in place of the one `soft` has.
fn stiffness(p: &Value, soft: SoftPart, cmd: &str) -> Result<SoftPart> {
    let stiffness = match crate::params::num(p, "stiffness") {
        None => soft.stiffness,
        Some(0.0) => None,
        Some(mpa) if SoftPart::STIFFNESS.contains(&mpa) => Some(mpa),
        Some(_) => {
            return Err(bad(cmd, format!("`stiffness` must be {} to {} MPa", SoftPart::STIFFNESS.start(), SoftPart::STIFFNESS.end())));
        }
    };
    Ok(SoftPart { stiffness, stiff: false, ..soft })
}

fn set_cables(s: &mut Session, p: &Value, ids: &[u64], cmd: &str) -> Result<Value> {
    if p.get("placed_by").is_some_and(|v| !v.is_null()) {
        return Err(bad(cmd, "a cable is held by its anchors: no joint places it"));
    }
    let mut routes = s.doc.cable_routes.clone();
    let mut done = Vec::new();
    for route in routes.iter_mut().filter(|r| ids.contains(&r.id)) {
        s.doc.soft_cable(route).map_err(|why| bad(cmd, format!("cable `{}` cannot be soft: {why}", route.name)))?;
        route.soft = Some(stiffness(p, route.soft.unwrap_or_default(), cmd)?);
        done.extend(cable_info(s, route));
    }
    s.doc_mut().cable_routes = routes;
    reply(cmd, SoftSetResult { part: None, cables: done, param_warnings: Vec::new() })
}

fn set(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "soft.set";
    let ids = cables(s, p, cmd)?;
    if !ids.is_empty() {
        return set_cables(s, p, &ids, cmd);
    }
    let id = part(s, p, cmd)?;
    let own = s.model.state().bodies.iter().filter(|b| b.component == id).count();
    if own != 1 {
        return Err(bad(cmd, format!("a soft component has one body, this one has {own}: put each soft body into a component of its own")));
    }
    let mut soft = stiffness(p, s.doc.components.iter().find(|c| c.id == id).and_then(|c| c.soft).unwrap_or_default(), cmd)?;
    if let Some(v) = p.get("placed_by").filter(|v| !v.is_null()) {
        let called = v.as_str().map_or_else(|| v.to_string(), str::to_string);
        let on = s.doc.soft_joints(id);
        let found = on.iter().find(|j| j.id.to_string() == called || j.name == called);
        soft.placed_by = Some(found.ok_or_else(|| bad(cmd, format!("no joint `{called}` on this component")))?.id);
    }
    let Some(c) = s.doc_mut().components.iter_mut().find(|c| c.id == id) else { return Err(bad(cmd, format!("no component `{id}`"))) };
    c.soft = Some(soft);
    let part = info(s, id).ok_or_else(|| bad(cmd, format!("no component `{id}`")))?;
    if part.stiffness.is_none() {
        let name = &part.name;
        return Err(bad(cmd, format!("nothing says how stiff `{name}` is, nor does its material: give `stiffness` in MPa (soft rubber 1 to 5)")));
    }
    reply(cmd, SoftSetResult { part: Some(part), cables: Vec::new(), param_warnings: Vec::new() })
}

fn clear(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "soft.clear";
    let ids = cables(s, p, cmd)?;
    let stiff = |soft: SoftPart| (soft != SoftPart::default()).then_some(SoftPart { stiff: true, ..soft });
    if !ids.is_empty() {
        if let Some(r) = s.doc.cable_routes.iter().find(|r| ids.contains(&r.id) && r.bends().is_none()) {
            return Err(bad(cmd, format!("`{}` is not soft", r.name)));
        }
        for route in s.doc_mut().cable_routes.iter_mut().filter(|r| ids.contains(&r.id)) {
            route.soft = route.bends().and_then(stiff);
        }
        return reply(cmd, SoftClearResult { component: None, cables: ids, param_warnings: Vec::new() });
    }
    let id = part(s, p, cmd)?;
    let Some(c) = s.doc_mut().components.iter_mut().find(|c| c.id == id) else { return Err(bad(cmd, format!("no component `{id}`"))) };
    let Some(soft) = c.bends() else { return Err(bad(cmd, format!("`{}` is not soft", c.name))) };
    c.soft = stiff(soft);
    reply(cmd, SoftClearResult { component: Some(id), cables: Vec::new(), param_warnings: Vec::new() })
}

fn list(s: &mut Session, _p: &Value) -> Result<Value> {
    let parts = s.doc.components.iter().filter_map(|c| info(s, c.id)).collect();
    let cables = s.doc.cable_routes.iter().filter_map(|r| cable_info(s, r)).collect();
    reply("soft.list", SoftListResult { parts, cables, param_warnings: Vec::new() })
}

#[cfg(test)]
#[path = "soft_tests.rs"]
mod tests;

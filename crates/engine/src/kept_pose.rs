//! Where a joint drag left the parts of a design with soft ones.
//!
//! Such a design is there to be moved about, and its wires are drawn where they hang anyway: a drag
//! saves nothing and has nothing built again. The parts stay where it left them, shown over the
//! design as a study's step is ([`PlayPreview`]), and the next drag goes on from there. Undo and
//! Revert Position put them back, Capture Position writes them into the design, and so a change of
//! the design shows it as it is saved.

use std::collections::BTreeMap;
use std::sync::Arc;

use solidcraft_doc::{Document, Mat, ModelState};

use crate::{DragPreview, PlayPreview, Session};

/// The occurrences `pose` places otherwise than `design`, and where (in their parents).
pub fn moved_between(design: &Document, pose: &Document) -> BTreeMap<u64, Mat> {
    let mine: BTreeMap<u64, &Mat> = design.occurrences.iter().map(|o| (o.id, &o.transform)).collect();
    pose.occurrences.iter().filter(|o| mine.get(&o.id).is_some_and(|m| **m != o.transform)).map(|o| (o.id, o.transform)).collect()
}

impl Session {
    /// The pose the last drag left the parts in, while it is shown.
    pub fn kept_pose(&self) -> Option<&Arc<Document>> {
        let shown = self.play_preview.as_ref()?;
        (Arc::ptr_eq(&shown.design, &self.doc) && shown.pending == self.pending_moves).then_some(shown.pose.as_ref())?
    }

    /// Show the parts where `pose` has them, over `world`, the design placed as it is saved.
    pub fn keep_pose(&mut self, world: Arc<ModelState>, pose: Arc<Document>) {
        self.end_play_preview();
        let moves = moved_between(&self.doc, &pose);
        self.drag_preview = (!moves.is_empty()).then(|| DragPreview { design: self.doc.clone(), moves });
        if self.drag_preview.is_some() {
            let (design, pending) = (self.doc.clone(), self.pending_moves.clone());
            self.play_preview = Some(PlayPreview { design, world, pending, poses: false, warm: None, pose: Some(pose) });
        }
    }

    /// Show the kept pose again after something else was shown over it, or the design if there is none.
    pub fn show_kept_pose(&mut self) {
        match self.play_preview.take() {
            Some(PlayPreview { design, world, pose: Some(pose), .. }) if Arc::ptr_eq(&design, &self.doc) => self.keep_pose(world, pose),
            shown => {
                self.play_preview = shown;
                self.end_play_preview();
            }
        }
    }

    /// Writes the kept pose into the design, as the drag that left it would have. How many parts and joints
    /// it moved, if there is one.
    pub(crate) fn save_kept_pose(&mut self) -> Option<(usize, usize)> {
        let pose = self.kept_pose().cloned()?;
        let (moved, mut driven) = (moved_between(&self.doc, &pose).len(), 0);
        self.end_play_preview();
        let mut bases = std::mem::take(&mut self.pending_joint_bases);
        let doc = self.doc_mut();
        for posed in &pose.assembly.joints {
            if let Some(j) = doc.assembly.joints.iter_mut().find(|j| j.id == posed.id && j.values != posed.values) {
                let saved = || (j.values.clone(), crate::normalize_joint_exprs(&j.exprs.values, j.kind.dofs().len()));
                bases.entry(j.id).or_insert_with(saved);
                j.values.clone_from(&posed.values);
                driven += 1;
            }
        }
        for posed in &pose.occurrences {
            if let Some(o) = doc.occurrences.iter_mut().find(|o| o.id == posed.id) {
                o.transform = posed.transform;
            }
        }
        self.pending_joint_bases = bases;
        Some((moved, driven))
    }
}

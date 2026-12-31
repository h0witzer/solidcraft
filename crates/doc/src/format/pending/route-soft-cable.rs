//! A cable route saves `soft` ([`crate::SoftPart`], its `stiffness` and `stiff`): the cable bends and
//! is drawn moving between its anchors, at its length. Its body stays the cable at rest. An older
//! design has no such field and its cables stay as they are. The last release warns about the newer
//! format number, opens what it can read and keeps the rest: it draws the cable at rest.

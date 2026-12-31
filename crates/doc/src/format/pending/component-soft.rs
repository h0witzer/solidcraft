//! A component saves `soft` ([`crate::SoftPart`]): the part bends between the faces its joints hold,
//! with a stiffness of its own and the joint that places it. One made stiff again keeps both, with
//! `stiff`, for when it is next made soft. An older design has no such field and
//! its parts stay stiff, as before. The last release warns about the newer format number, opens what
//! it can read and keeps the rest: it draws the part straight, and a mechanism with a part held at
//! both ends is locked there.

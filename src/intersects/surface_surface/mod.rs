//! The intersection of two surfaces.
//!
//! * `crease` divides a surface where its tangents turn.
//! * `patch` divides a surface into patches, with a bound on where each of them is and on its
//!   normals.
//! * `seed` divides both surfaces into pairs of patches that may meet, until how they meet is
//!   plain: at an angle, along a single branch, or tangentially. It finds a point there.
//! * `evaluate` evaluates a surface, fast.
//! * `contact` is what is known at one point of the two surfaces, and how to get onto their
//!   intersection from near it.
//! * `trace` follows a branch from a point on it to where it ends.
//! * `intersect` puts them together.
//! * `intersection_surface_surface` is the intersection as it is given to the user.
//! * `intersection_trimmed_surface` keeps of it what is in the regions of trimmed surfaces.

mod contact;
mod crease;
mod evaluate;
mod intersect;
pub mod intersection_surface_surface;
pub mod intersection_trimmed_surface;
mod patch;
mod seed;
mod trace;

pub use intersection_surface_surface::*;

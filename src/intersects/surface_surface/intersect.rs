use nalgebra::Vector3;

use crate::{bounding_box::BoundingBox, surface::NurbsSurface3D};

use super::{
    contact::{Contact, Parameters, Surfaces, Touch},
    crease::smooth_parts,
    evaluate::BezierSurface,
    patch::Patches,
    seed::Seeds,
    trace::{blur, Branch, Tracer},
};

/// What two surfaces have in common, before it is made into curves.
#[derive(Default)]
pub(super) struct Found {
    pub branches: Vec<Branch>,
    pub points: Vec<(Parameters, Vector3<f64>)>,
    pub overlaps: Vec<[(f64, f64); 2]>,
}

impl Found {
    /// A curve along the seam of a surface, or along a crease, is found on both sides of it: keep
    /// one of them, and only the points that are on no curve.
    fn without_duplicates(mut self, tolerance: f64) -> Self {
        let mut branches: Vec<Branch> = vec![];
        self.branches
            .sort_by(|x, y| y.length().total_cmp(&x.length()));
        for branch in self.branches {
            let again = branches.iter().any(|other| {
                let mut knots = branch.knots.iter();
                knots.all(|knot| other.passes(&knot.point, None))
            });
            if !again {
                branches.push(branch);
            }
        }
        let mut points: Vec<(Parameters, Vector3<f64>)> = vec![];
        for (x, point) in self.points {
            let again = branches.iter().any(|branch| branch.passes(&point, None))
                || points
                    .iter()
                    .any(|(_, other)| (other - point).norm() < tolerance * 4.);
            if !again {
                points.push((x, point));
            }
        }
        Self {
            branches,
            points,
            overlaps: self.overlaps,
        }
    }
}

/// The intersection of two surfaces, with the `tolerance` of its curves and how far apart the
/// surfaces may be where they are in `contact`, both relative to the size of the surfaces.
pub(super) fn intersect(
    a: &NurbsSurface3D<f64>,
    b: &NurbsSurface3D<f64>,
    tolerance: f64,
    contact: f64,
) -> anyhow::Result<Found> {
    let boxes = [BoundingBox::from(a), BoundingBox::from(b)];
    let size = boxes
        .iter()
        .map(|b| b.size().norm())
        .fold(f64::MAX, f64::min);
    anyhow::ensure!(
        size.is_finite() && size > 0.,
        "A surface to intersect has no size"
    );
    // far from the origin, the points on the surfaces are less exact
    let distance = boxes
        .iter()
        .map(|b| b.min().amax().max(b.max().amax()))
        .fold(0., f64::max);
    let contact = (contact * size).max(distance * f64::EPSILON * 64.);
    let tolerance = (tolerance * size).max(contact * 4.);

    // A curve has a corner where it goes across a crease, and is divided there.
    let (a_parts, b_parts) = (smooth_parts(a)?, smooth_parts(b)?);
    let mut found = Found::default();
    let mut b_parts = b_parts
        .iter()
        .map(|b| BezierSurface::new(b).map(|b| (Patches::new(&b), b)))
        .collect::<anyhow::Result<Vec<_>>>()?;
    for a in &a_parts {
        let a = &BezierSurface::new(a)?;
        let mut a_patches = Patches::new(a);
        for (b_patches, b) in &mut b_parts {
            if a_patches.nodes[0].is_apart(&b_patches.nodes[0], contact) {
                continue;
            }
            let ([u, v], [s, t]) = (a_patches.nodes[0].range, b_patches.nodes[0].range);
            let surfaces = Surfaces {
                a,
                b,
                domain: [u, v, s, t],
                size,
                tolerance,
                contact,
            };
            intersect_smooth(&surfaces, &mut a_patches, b_patches, &mut found)?;
        }
    }

    Ok(found.without_duplicates(tolerance))
}

/// The points where the surfaces touch, with how far around each they are still in contact.
#[derive(Default)]
struct Touched(Vec<(Vector3<f64>, f64)>);

impl Touched {
    fn is_near(&self, point: &Vector3<f64>) -> bool {
        self.0
            .iter()
            .any(|(touched, near)| (touched - point).norm() < *near)
    }
}

/// The intersection of two surfaces without creases, added to what is `found`.
fn intersect_smooth(
    surfaces: &Surfaces,
    a_patches: &mut Patches,
    b_patches: &mut Patches,
    found: &mut Found,
) -> anyhow::Result<()> {
    let tracer = Tracer::new(surfaces);
    let mut seeds = Seeds::find(surfaces, a_patches, b_patches)?;
    found.overlaps.append(&mut seeds.overlaps);

    // Where the surfaces touch comes first: around there they are so close that crossing them is
    // no more than a rounding error away.
    let mut branches = vec![];
    let mut touched = Touched::default();
    for (x, contact, touch) in &seeds.touching {
        match touch {
            Touch::Point { curvature } => {
                let near = blur(surfaces, *curvature) + surfaces.tolerance * 4.;
                if !touched.is_near(&contact.point) {
                    touched.0.push((contact.point, near));
                    found.points.push((surfaces.clamp(x), contact.point));
                }
            }
            Touch::Curve { .. } => {
                trace_seed(&tracer, x, contact, Some(*touch), &mut branches, found)
            }
            Touch::Crossing | Touch::Flat => {}
        }
    }
    for (x, contact) in &seeds.crossing {
        if !touched.is_near(&contact.point) {
            trace_seed(&tracer, x, contact, None, &mut branches, found);
        }
    }
    found.branches.append(&mut branches);
    Ok(())
}

/// Trace the branch through a point, unless it is on one already.
fn trace_seed(
    tracer: &Tracer,
    x: &Parameters,
    contact: &Contact,
    touch: Option<Touch>,
    branches: &mut Vec<Branch>,
    found: &mut Found,
) {
    let surfaces = tracer.surfaces;
    let known = |branch: &Branch| branch.passes(&contact.point, Some((x, surfaces)));
    if branches.iter().any(known) {
        return;
    }
    match tracer.trace(*x, contact, touch) {
        Some(branch) => branches.push(branch),
        None => found.points.push((surfaces.clamp(x), contact.point)),
    }
}

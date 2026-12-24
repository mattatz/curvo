use crate::{
    split::{Split, SplitSurfaceOption},
    surface::{NurbsSurface3D, UVDirection},
};

/// The parts of a surface between its creases: the knots across which its tangents turn.
pub(super) fn smooth_parts(
    surface: &NurbsSurface3D<f64>,
) -> anyhow::Result<Vec<NurbsSurface3D<f64>>> {
    let mut parts = vec![surface.clone()];
    for direction in [UVDirection::U, UVDirection::V] {
        let (knots, degree) = match direction {
            UVDirection::U => (surface.u_knots(), surface.u_degree()),
            UVDirection::V => (surface.v_knots(), surface.v_degree()),
        };
        let (start, end) = surface.knots_domain_at(direction);
        let creases: Vec<f64> = knots
            .multiplicity()
            .iter()
            .filter(|m| m.multiplicity() >= degree && *m.knot() > start && *m.knot() < end)
            .map(|m| *m.knot())
            .filter(|knot| is_crease(surface, *knot, direction).unwrap_or(true))
            .collect();
        for knot in creases {
            let mut next = Vec::with_capacity(parts.len() * 2);
            for part in parts {
                let (start, end) = part.knots_domain_at(direction);
                if start < knot && knot < end {
                    let (head, tail) = part.try_split(SplitSurfaceOption::new(knot, direction))?;
                    next.extend([head, tail]);
                } else {
                    next.push(part);
                }
            }
            parts = next;
        }
    }
    Ok(parts)
}

/// Whether the surface turns by an angle where it goes across `knot`.
fn is_crease(
    surface: &NurbsSurface3D<f64>,
    knot: f64,
    direction: UVDirection,
) -> anyhow::Result<bool> {
    const SAMPLES: usize = 16;
    let (head, tail) = surface.try_split(SplitSurfaceOption::new(knot, direction))?;
    let (start, end) = surface.knots_domain_at(direction.opposite());
    let tangents: Vec<_> = (0..=SAMPLES)
        .map(|i| {
            let s = start + (end - start) * i as f64 / SAMPLES as f64;
            [&head, &tail].map(|side| match direction {
                UVDirection::U => side.rational_derivatives(knot, s, 1)[1][0],
                UVDirection::V => side.rational_derivatives(s, knot, 1)[0][1],
            })
        })
        .collect();
    let longest = tangents
        .iter()
        .flatten()
        .map(|t| t.norm())
        .fold(0., f64::max);
    Ok(tangents.iter().any(|[before, after]| {
        // a derivative that vanishes, at the pole of a sphere, has no direction to turn from
        let least = longest * 1e-6;
        before.norm() > least && after.norm() > least && before.angle(after) > 1e-4
    }))
}

use std::collections::HashSet;

use super::{
    contact::{Constraint, Contact, Parameters, Surfaces, Touch},
    patch::{Node, NormalCone, Patches, Range},
};

/// Where to look for the intersection from.
#[derive(Default)]
pub(super) struct Seeds {
    /// Points on it, where the surfaces cross.
    pub crossing: Vec<(Parameters, Contact)>,
    /// Points where they touch.
    pub touching: Vec<(Parameters, Contact, Touch)>,
    /// The parts of the first surface that are on the second one.
    pub overlaps: Vec<[Range; 2]>,
}

/// What there is to do about two patches.
enum Outcome {
    /// Nothing more: a seed is found on all they have in common, if there is anything.
    Done,
    /// The first one is on the second surface.
    Overlap,
    /// It takes smaller patches to tell how they meet.
    Divide,
}

impl Seeds {
    /// Divide the surfaces into the pairs of patches that may meet, and find a point on every
    /// branch of the intersection.
    pub fn find(
        surfaces: &Surfaces,
        a_patches: &mut Patches,
        b_patches: &mut Patches,
    ) -> anyhow::Result<Self> {
        const MAX_PAIRS: usize = 4_000_000;
        let mut seeds = Self::default();
        let mut overlapping = HashSet::new();
        let mut pairs = vec![(0, 0)];
        let mut visited = 0;
        while let Some((i, j)) = pairs.pop() {
            visited += 1;
            anyhow::ensure!(
                visited <= MAX_PAIRS,
                "The surfaces are close to each other in too many places to intersect them"
            );
            let (a, b) = (&a_patches.nodes[i], &b_patches.nodes[j]);
            if a.is_apart(b, surfaces.contact) {
                continue;
            }
            match seeds.examine(surfaces, a, b) {
                Outcome::Done => {}
                Outcome::Overlap => {
                    if overlapping.insert(i) {
                        seeds.overlaps.push(a.range);
                    }
                }
                Outcome::Divide => {
                    let divide_a = match (a.span_size(), b.span_size()) {
                        // several spans are divided first
                        (None, Some(_)) => true,
                        (Some(_), None) => false,
                        _ => a.size() >= b.size(),
                    };
                    if divide_a {
                        let (head, tail) = a_patches.halves(i);
                        pairs.extend([(head, j), (tail, j)]);
                    } else {
                        let (head, tail) = b_patches.halves(j);
                        pairs.extend([(i, head), (i, tail)]);
                    }
                }
            }
        }
        Ok(seeds)
    }

    /// Look for seeds in two patches that may meet, if it is plain enough how they do.
    fn examine(&mut self, surfaces: &Surfaces, a: &Node, b: &Node) -> Outcome {
        let (Some(a_span), Some(b_span)) = (a.span_size(), b.span_size()) else {
            return Outcome::Divide;
        };
        let small = (surfaces.size / 128.).min(a_span / 8.).min(b_span / 8.);
        let is_small = a.size() <= small && b.size() <= small;
        let cones = a.cone().zip(b.cone());
        let ranges = [a.range[0], a.range[1], b.range[0], b.range[1]];

        if cones.is_some_and(|(a, b)| is_single_branch(&a, &b)) {
            let middle = Parameters::from_fn(|i, _| middle(ranges[i]));
            // In the patches or next to them, it is the branch that is in them.
            let found = surfaces
                .solve(&middle, Constraint::Nearest)
                .filter(|(x, _)| is_near(x, &ranges, 0.5) && surfaces.is_inside(x));
            if found.is_none() && !is_small {
                return Outcome::Divide;
            }
            if let Some((x, contact)) = found {
                self.push_crossing(surfaces, x, contact);
            }
            self.find_at_boundary(surfaces, &ranges);
            return Outcome::Done;
        }

        let is_parallel = cones.is_some_and(|(a, b)| {
            a.axis.cross(&b.axis).norm() < (a.angle + b.angle).min(1.).sin() + 1e-3
        });
        if is_parallel && overlaps(surfaces, a.range, b.middle()) {
            return Outcome::Overlap;
        }
        if !is_small {
            return Outcome::Divide;
        }
        self.find_at_boundary(surfaces, &ranges);
        self.find_in_small(surfaces, &ranges)
    }

    /// Keep a point if it is in the domains and the surfaces cross there.
    fn push_crossing(&mut self, surfaces: &Surfaces, x: Parameters, contact: Contact) {
        let crosses = contact.crossing().is_some();
        if crosses && surfaces.is_inside(&x) && surfaces.pole(&contact).is_none() {
            self.crossing.push((surfaces.clamp(&x), contact));
        }
    }

    /// Look for where the boundary of one surface meets the other in two patches: an end of a
    /// branch, that may be all there is of it in the patches.
    ///
    /// `ranges` are the parameters of the patches.
    fn find_at_boundary(&mut self, surfaces: &Surfaces, ranges: &[Range; 4]) {
        for i in 0..4 {
            let (start, end) = surfaces.domain[i];
            // the parameter along the boundary, on the same surface
            let along = i ^ 1;
            for bound in [
                (ranges[i].0 <= start).then_some(start),
                (ranges[i].1 >= end).then_some(end),
            ]
            .into_iter()
            .flatten()
            {
                // the boundary may meet the other patch twice, where the branch turns back to it
                for from in [ranges[along].0, ranges[along].1] {
                    let mut x = Parameters::from_fn(|i, _| middle(ranges[i]));
                    x[along] = from;
                    if let Some((x, contact)) = surfaces.solve(&x, Constraint::Fixed(i, bound)) {
                        if is_near(&x, ranges, 0.5) {
                            self.push_crossing(surfaces, x, contact);
                        }
                    }
                }
            }
        }
    }

    /// Look for where the surfaces touch or cross in two small patches, from several places.
    fn find_in_small(&mut self, surfaces: &Surfaces, ranges: &[Range; 4]) -> Outcome {
        let is_near =
            |x: &Parameters| is_near(x, &[ranges[0], ranges[1]], 1.) && surfaces.is_inside(x);
        let middle = Parameters::from_fn(|i, _| middle(ranges[i]));
        if let Some((x, contact, touch)) = surfaces.solve_touch(&middle, None) {
            if is_near(&x) {
                if let Touch::Flat = touch {
                    return Outcome::Overlap;
                }
                self.touching.push((x, contact, touch));
                return Outcome::Done;
            }
        }
        let [u, v, ..] = *ranges;
        for (u, v) in [
            (middle[0], middle[1]),
            (u.0, v.0),
            (u.1, v.0),
            (u.0, v.1),
            (u.1, v.1),
        ] {
            let x = Parameters::new(u, v, middle[2], middle[3]);
            if let Some((x, contact)) = surfaces.solve(&x, Constraint::Nearest) {
                if is_near(&x) {
                    self.push_crossing(surfaces, x, contact);
                }
            }
        }
        Outcome::Done
    }
}

fn middle(range: Range) -> f64 {
    (range.0 + range.1) * 0.5
}

/// Whether the first of the parameters are in their ranges, or out by no more than `slack` times
/// as much as a range is long.
fn is_near(x: &Parameters, ranges: &[Range], slack: f64) -> bool {
    ranges.iter().zip(x.iter()).all(|((start, end), x)| {
        let slack = (end - start) * slack;
        *x >= start - slack && *x <= end + slack
    })
}

/// Whether two patches with these normals cross along a single branch, and one that is close to
/// straight.
///
/// With the normals in the two cones, the cross product of any two of them is within a right
/// angle of that of the axes. So a branch goes steadily along that direction and does not close,
/// and two points in common are apart along it, not beside each other.
fn is_single_branch(a: &NormalCone, b: &NormalCone) -> bool {
    const STRAIGHT: f64 = 0.5;
    if a.angle + b.angle > STRAIGHT {
        return false;
    }
    let angle = a.axis.dot(&b.axis).abs().min(1.).acos();
    let nearest = |half: f64| (angle - half).max(0.).cos();
    a.angle.cos() * b.angle.cos() > nearest(a.angle) * nearest(b.angle)
}

/// Whether all of a part of the first surface is on the second one, which is looked for there from
/// `(s, t)`.
fn overlaps(surfaces: &Surfaces, [u, v]: [Range; 2], (s, t): (f64, f64)) -> bool {
    // the middle first, where most that do not overlap are apart
    const SAMPLES: [f64; 5] = [0.5, 0., 1., 0.23, 0.81];
    SAMPLES.iter().all(|i| {
        SAMPLES.iter().all(|j| {
            let (u, v) = (u.0 + (u.1 - u.0) * i, v.0 + (v.1 - v.0) * j);
            let point = surfaces.a.point(u, v);
            let (s, t) = surfaces.project(&point, (s, t));
            surfaces.is_inside(&Parameters::new(u, v, s, t))
                && (surfaces.b.point(s, t) - point).norm() < surfaces.contact
        })
    })
}

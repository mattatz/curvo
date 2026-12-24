use nalgebra::{SVector, Vector3};

use super::contact::{Constraint, Contact, Parameters, Section, Surfaces, Touch};

/// A point of a branch of the intersection.
#[derive(Clone, Copy, Debug)]
pub(super) struct Knot {
    pub parameters: Parameters,
    pub point: Vector3<f64>,
    /// The unit tangent of the branch, and the change of the parameters along it.
    pub tangent: Vector3<f64>,
    pub velocity: Parameters,
}

/// A branch of the intersection. Between two knots it is the cubic with their tangents, as long
/// as the chord between them: in space, and in the parameters of each surface.
#[derive(Clone, Debug)]
pub(super) struct Branch {
    pub knots: Vec<Knot>,
    pub closed: bool,
    /// Whether the surfaces touch along it, instead of crossing.
    pub tangential: bool,
    /// The knots within this distance of a point of the surfaces are taken for it.
    pub reach: f64,
    /// For every piece, where it starts and the square of how far from there it reaches.
    pieces: Vec<(Vector3<f64>, f64)>,
    min: Vector3<f64>,
    max: Vector3<f64>,
}

/// The value at `t`, from 0 to 1, of the cubic from `a` to `b` with the derivatives `da` and `db`.
fn hermite<const N: usize>(
    a: &SVector<f64, N>,
    da: &SVector<f64, N>,
    b: &SVector<f64, N>,
    db: &SVector<f64, N>,
    t: f64,
) -> SVector<f64, N> {
    let s = 1. - t;
    a * (s * s * (1. + 2. * t)) + da * (s * s * t) + b * (t * t * (3. - 2. * t)) - db * (t * t * s)
}

/// The piece of a branch between two knots.
struct Piece<'a> {
    a: &'a Knot,
    b: &'a Knot,
    length: f64,
}

impl<'a> Piece<'a> {
    fn new(a: &'a Knot, b: &'a Knot) -> Self {
        let length = (b.point - a.point).norm();
        Self { a, b, length }
    }

    fn point(&self, t: f64) -> Vector3<f64> {
        let (a, b, l) = (self.a, self.b, self.length);
        hermite(&a.point, &(a.tangent * l), &b.point, &(b.tangent * l), t)
    }

    fn parameters(&self, t: f64) -> Parameters {
        let (a, b, l) = (self.a, self.b, self.length);
        hermite(
            &a.parameters,
            &(a.velocity * l),
            &b.parameters,
            &(b.velocity * l),
            t,
        )
    }

    /// Where the piece is closest to `point`, and how far from it. A point beyond an end is
    /// closest to that end.
    fn closest(&self, point: &Vector3<f64>) -> (f64, f64) {
        let chord = self.b.point - self.a.point;
        let square = chord.norm_squared();
        if square == 0. {
            return (0., (point - self.a.point).norm());
        }
        let mut t = ((point - self.a.point).dot(&chord) / square).clamp(0., 1.);
        for _ in 0..4 {
            t = (t + (point - self.point(t)).dot(&chord) / square).clamp(0., 1.);
        }
        (t, (point - self.point(t)).norm())
    }
}

impl Branch {
    fn new(knots: Vec<Knot>, closed: bool, touch: Option<f64>, surfaces: &Surfaces) -> Self {
        let first = knots[0].point;
        let (min, max) = knots.iter().fold((first, first), |(min, max), knot| {
            (min.inf(&knot.point), max.sup(&knot.point))
        });
        let reach = 4. * surfaces.tolerance + touch.map_or(0., |c| blur(surfaces, c));
        let pieces = knots
            .windows(2)
            .map(|w| {
                let near = reach + (w[1].point - w[0].point).norm() * 1.1;
                (w[0].point, near * near)
            })
            .collect();
        Self {
            knots,
            closed,
            tangential: touch.is_some(),
            reach,
            pieces,
            min,
            max,
        }
    }

    pub fn length(&self) -> f64 {
        self.knots
            .windows(2)
            .map(|w| (w[1].point - w[0].point).norm())
            .sum()
    }

    /// Whether the branch goes through `point`, and through `parameters` if there are any: at the
    /// seam of a surface, two branches go through the same point and not the same parameters.
    pub fn passes(
        &self,
        point: &Vector3<f64>,
        parameters: Option<(&Parameters, &Surfaces)>,
    ) -> bool {
        // a piece is no further from its chord than a small part of its length
        let slack = Vector3::repeat(self.reach + (self.max - self.min).norm() * 0.05);
        if point.inf(&(self.min - slack)) != self.min - slack
            || point.sup(&(self.max + slack)) != self.max + slack
        {
            return false;
        }
        self.pieces.iter().enumerate().any(|(i, (start, near))| {
            if (point - start).norm_squared() > *near {
                return false;
            }
            let piece = Piece::new(&self.knots[i], &self.knots[i + 1]);
            let (t, distance) = piece.closest(point);
            distance <= self.reach
                && parameters.is_none_or(|(parameters, surfaces)| {
                    let there = piece.parameters(t);
                    (0..4).all(|i| (there[i] - parameters[i]).abs() < surfaces.length(i) * 0.2)
                })
        })
    }
}

/// How far from where two surfaces of a relative `curvature` touch they are still in contact.
pub(super) fn blur(surfaces: &Surfaces, curvature: f64) -> f64 {
    2. * (2. * surfaces.contact / curvature).sqrt()
}

/// How the end of a trace was reached.
enum End {
    /// It is back where it started.
    Closed,
    /// At the boundary of a surface, or where it cannot go on.
    Open,
}

/// Follows the branches of the intersection of two surfaces.
pub(super) struct Tracer<'a> {
    pub surfaces: &'a Surfaces<'a>,
    /// The knots of each of the parameters.
    spans: [&'a [f64]; 4],
    /// The shortest span of each.
    shortest: [f64; 4],
}

/// The cosine of how much a branch may turn in one step.
const MAX_TURN: f64 = 0.9;

impl<'a> Tracer<'a> {
    pub fn new(surfaces: &'a Surfaces<'a>) -> Self {
        let (a, b) = (surfaces.a, surfaces.b);
        let spans: [&[f64]; 4] = [&a.u_breaks, &a.v_breaks, &b.u_breaks, &b.v_breaks];
        let shortest = spans.map(|knots| {
            let spans = knots.windows(2).map(|w| w[1] - w[0]);
            spans.fold(f64::MAX, f64::min)
        });
        Self {
            surfaces,
            spans,
            shortest,
        }
    }

    /// The knot at a point of the intersection, on the way along `heading`.
    fn knot(
        &self,
        parameters: Parameters,
        contact: &Contact,
        touch: Option<Touch>,
        heading: Option<&Vector3<f64>>,
    ) -> Option<Knot> {
        let tangent = match touch {
            Some(Touch::Curve { tangent, .. }) => tangent,
            Some(_) => return None,
            // Where the surfaces touch, two branches cross, and at a pole there is no telling the
            // normal: go straight on.
            None => match contact.crossing() {
                Some(tangent) if self.surfaces.pole(contact).is_none() => tangent,
                _ => *heading?,
            },
        };
        let tangent = match heading {
            Some(heading) if heading.dot(&tangent) < 0. => -tangent,
            _ => tangent,
        };
        Some(Knot {
            parameters,
            point: contact.point,
            tangent,
            velocity: contact.velocity(&tangent),
        })
    }

    /// The knot in a plane across the branch, from `x`.
    fn solve(
        &self,
        x: &Parameters,
        section: Section,
        heading: &Vector3<f64>,
        tangential: bool,
    ) -> Option<Knot> {
        if tangential {
            let (x, contact, touch) = self.surfaces.solve_touch(x, Some(section))?;
            self.knot(x, &contact, Some(touch), Some(heading))
        } else {
            let (x, contact) = self.surfaces.solve(x, Constraint::Plane(section))?;
            self.knot(x, &contact, None, Some(heading))
        }
    }

    /// How far to go from `knot` for every parameter to stay in its span: at a knot the
    /// curvature of a surface may jump.
    fn reach(&self, knot: &Knot) -> f64 {
        (0..4)
            .map(|i| {
                let (x, speed) = (knot.parameters[i], knot.velocity[i]);
                if speed == 0. {
                    return f64::MAX;
                }
                let knots = &self.spans[i];
                // The next knot, or the one after it from close to it, and past the end of the
                // domain by a little, to find it.
                let near = self.surfaces.length(i) * 1e-3;
                let next = if speed > 0. {
                    let k = knots.partition_point(|k| *k <= x + near.min(self.shortest[i] * 0.1));
                    knots.get(k).copied().unwrap_or(f64::MAX)
                } else {
                    let k = knots.partition_point(|k| *k < x - near.min(self.shortest[i] * 0.1));
                    k.checked_sub(1).map_or(f64::MIN, |k| knots[k])
                };
                let (start, end) = self.surfaces.domain[i];
                let next = if next <= start || next >= end {
                    let margin = self.surfaces.length(i) * 0.02;
                    if speed > 0. {
                        end + margin
                    } else {
                        start - margin
                    }
                } else {
                    next
                };
                (next - x).abs() / speed.abs()
            })
            .fold(f64::MAX, f64::min)
    }

    /// The knot a step of `h` from `from`, or `None` for a step too long to tell what is
    /// between. With it, how far the piece between is from the intersection.
    fn step(&self, from: &Knot, h: f64, tangential: bool) -> Option<(Knot, f64)> {
        let to = self.solve(
            &(from.parameters + from.velocity * h),
            Section {
                origin: from.point + from.tangent * h,
                normal: from.tangent,
            },
            &from.tangent,
            tangential,
        )?;
        let chord = to.point - from.point;
        if from.tangent.dot(&to.tangent) < MAX_TURN
            || chord.dot(&from.tangent) < chord.norm() * MAX_TURN
        {
            return None;
        }

        let error = self.error(from, &to, tangential)?;
        Some((to, error))
    }

    /// How far the piece between two knots is from the intersection, in space and in the
    /// parameters: `None` if it is further than the tolerance.
    fn error(&self, from: &Knot, to: &Knot, tangential: bool) -> Option<f64> {
        let surfaces = self.surfaces;
        let piece = Piece::new(from, to);
        let normal = (to.point - from.point) / piece.length;
        // Across a knot the piece may be the furthest off on either side of it.
        let across = (0..4).any(|i| {
            let (x, y) = (from.parameters[i], to.parameters[i]);
            let slack = self.shortest[i] * 1e-6;
            let past = |x: f64| self.spans[i].partition_point(|k| *k <= x);
            past(x.min(y) + slack) != past(x.max(y) - slack)
        });
        let places: &[f64] = if across { &[0.5, 0.2, 0.8] } else { &[0.5] };
        let mut error = 0f64;
        for t in places {
            let (point, x) = (piece.point(*t), piece.parameters(*t));
            let contact = surfaces.contact(&x);
            let off = (contact.point - point).norm().max(contact.gap.norm());
            if off > surfaces.tolerance * 64. {
                return None;
            }
            let section = Section {
                origin: point,
                normal,
            };
            let there = self.solve(&x, section, &from.tangent, tangential)?;
            let on_a = contact.point + contact.gap * 0.5 - there.point;
            let on_b = contact.point - contact.gap * 0.5 - there.point;
            error = error
                .max((point - there.point).norm())
                .max(on_a.norm())
                .max(on_b.norm());
        }
        // where that is measured is not quite where the piece is the furthest off
        (error <= surfaces.tolerance * 0.6).then_some(error)
    }

    /// The end of the branch between `from`, in the domains, and `to`, out of them.
    fn boundary(&self, from: &Knot, to: &Knot, tangential: bool) -> Option<Knot> {
        let surfaces = self.surfaces;
        let piece = Piece::new(from, to);
        let mut best: Option<(f64, Knot)> = None;
        for i in 0..4 {
            let (start, end) = surfaces.domain[i];
            let bound = if to.parameters[i] < start {
                start
            } else if to.parameters[i] > end {
                end
            } else {
                continue;
            };
            // where the piece crosses the boundary
            let (mut inside, mut outside) = (0., 1.);
            let sign = (to.parameters[i] - bound).signum();
            for _ in 0..30 {
                let t = (inside + outside) * 0.5;
                if (piece.parameters(t)[i] - bound) * sign > 0. {
                    outside = t;
                } else {
                    inside = t;
                }
            }
            let x = piece.parameters(inside);
            let found = if tangential {
                // on the curve already, to within the tolerance
                let section = Section {
                    origin: piece.point(inside),
                    normal: to.tangent,
                };
                self.solve(&x, section, &from.tangent, tangential)
            } else {
                surfaces
                    .solve(&x, Constraint::Fixed(i, bound))
                    .and_then(|(x, contact)| self.knot(x, &contact, None, Some(&from.tangent)))
            };
            // along the boundary there is no telling where it is crossed
            let found = found.filter(|knot| {
                (knot.point - piece.point(inside)).norm() < piece.length * 0.1 + surfaces.tolerance
            });
            let Some(mut knot) = found else { continue };
            knot.parameters[i] = bound;
            if best.as_ref().is_none_or(|(t, _)| inside < *t) {
                best = Some((inside, knot));
            }
        }
        best.map(|(_, mut knot)| {
            knot.parameters = surfaces.clamp(&knot.parameters);
            knot
        })
    }

    /// Whether the parameters are out of their domains by more than the surfaces are in contact.
    fn is_outside(&self, knot: &Knot) -> bool {
        let surfaces = self.surfaces;
        (0..4).any(|i| {
            let (start, end) = surfaces.domain[i];
            let slack = surfaces.length(i) * 1e-9;
            knot.parameters[i] < start - slack || knot.parameters[i] > end + slack
        })
    }

    /// Whether the piece between two knots goes through the `first` one of the branch again.
    fn closes(&self, first: &Knot, from: &Knot, to: &Knot) -> bool {
        let piece = Piece::new(from, to);
        let near = piece.length * 1.1;
        if (first.point - from.point).norm_squared() >= near * near
            || first.tangent.dot(&from.tangent) <= 0.
        {
            return false;
        }
        let (t, distance) = piece.closest(&first.point);
        let there = piece.parameters(t);
        distance < self.surfaces.tolerance * 4.
            && (0..4)
                .all(|i| (there[i] - first.parameters[i]).abs() < self.surfaces.length(i) * 0.05)
    }

    /// Follow the branch from the last of `knots` on.
    fn follow(&self, knots: &mut Vec<Knot>, tangential: bool) -> End {
        const MAX_KNOTS: usize = 100_000;
        let surfaces = self.surfaces;
        let first = knots[0];
        let start = knots.len();
        let shortest = surfaces.size * 1e-7;
        let longest = surfaces.size / 6.;
        let mut h = surfaces.size * 0.02;

        while knots.len() < MAX_KNOTS {
            let from = knots[knots.len() - 1];
            let room = self.reach(&from);
            h = h.min(longest).min(room);
            let (mut to, error) = loop {
                if h < shortest {
                    return End::Open;
                }
                match self.step(&from, h, tangential) {
                    Some(step) => break step,
                    None => h *= 0.5,
                }
            };

            if self.is_outside(&to) {
                let Some(end) = self.boundary(&from, &to, tangential) else {
                    h *= 0.5;
                    continue;
                };
                if (end.point - from.point).norm() <= surfaces.tolerance {
                    return End::Open;
                }
                // next to a pole the parameters may turn on the last stretch to it
                if self.error(&from, &end, tangential).is_none() {
                    h *= 0.5;
                    continue;
                }
                knots.push(end);
                return End::Open;
            }
            to.parameters = surfaces.clamp(&to.parameters);

            // back at the start?
            if knots.len() - start >= 2 && self.closes(&first, &from, &to) {
                if (from.point - first.point).norm() < surfaces.tolerance {
                    knots.pop();
                }
                knots.push(first);
                return End::Closed;
            }
            knots.push(to);

            // the error goes with the fourth power of the step
            let ratio = surfaces.tolerance * 0.2 / error.max(surfaces.tolerance * 1e-3);
            h *= ratio.powf(0.25).clamp(0.4, 2.5);
        }
        End::Open
    }

    /// The branch through a point of the intersection, `None` if it is no longer than a point.
    /// `touch` is how the surfaces touch there, if they do.
    pub fn trace(
        &self,
        parameters: Parameters,
        contact: &Contact,
        touch: Option<Touch>,
    ) -> Option<Branch> {
        let curvature = match touch {
            Some(Touch::Curve { curvature, .. }) => Some(curvature),
            _ => None,
        };
        let seed = self.knot(parameters, contact, touch, None)?;
        let tangential = curvature.is_some();
        let mut knots = vec![seed];
        if let End::Closed = self.follow(&mut knots, tangential) {
            return Some(Branch::new(knots, true, curvature, self.surfaces));
        }

        let back = |knot: &Knot| Knot {
            tangent: -knot.tangent,
            velocity: -knot.velocity,
            ..*knot
        };
        let mut before = vec![back(&seed)];
        self.follow(&mut before, tangential);
        let mut all: Vec<_> = before.iter().skip(1).rev().map(back).collect();
        all.append(&mut knots);
        if all.len() < 2 {
            return None;
        }
        let ends = (all[0], all[all.len() - 1]);
        let closed = (ends.0.point - ends.1.point).norm() < self.surfaces.tolerance;
        Some(Branch::new(all, closed, curvature, self.surfaces))
    }
}

/// The control points and knots of the cubic B-spline a branch is, for a value of its knots and
/// the derivative of that value along the branch.
pub(super) fn spline<const N: usize>(
    knots: &[Knot],
    value: impl Fn(&Knot) -> (SVector<f64, N>, SVector<f64, N>),
) -> (Vec<SVector<f64, N>>, Vec<f64>) {
    let mut points = vec![value(&knots[0]).0];
    let mut parameters = vec![0.; 4];
    let mut t = 0.;
    for w in knots.windows(2) {
        let third = (w[1].point - w[0].point).norm() / 3.;
        let ((a, da), (b, db)) = (value(&w[0]), value(&w[1]));
        points.push(a + da * third);
        points.push(b - db * third);
        t += third * 3.;
        parameters.extend([t, t]);
    }
    points.push(value(&knots[knots.len() - 1]).0);
    parameters.extend([t, t]);
    (points, parameters)
}

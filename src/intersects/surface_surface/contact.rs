use nalgebra::{Matrix2, Matrix4, Vector2, Vector3, Vector4};

use super::evaluate::{BezierSurface, Derivatives};

/// The parameters of a point on both surfaces: u and v on the first, u and v on the second.
pub(super) type Parameters = Vector4<f64>;

/// The two surfaces, and what counts as the same place on them.
pub(super) struct Surfaces<'a> {
    pub a: &'a BezierSurface,
    pub b: &'a BezierSurface,
    /// The domain of each of the [`Parameters`].
    pub domain: [(f64, f64); 4],
    /// The size of the smaller of the two.
    pub size: f64,
    /// How far what is found may be from the intersection.
    pub tolerance: f64,
    /// How far apart the two surfaces may be where they are in contact.
    pub contact: f64,
}

/// What a point of the intersection is looked for with, besides that it is on both surfaces.
#[derive(Clone, Copy)]
pub(super) enum Constraint {
    /// Nothing: the one closest to where the search starts.
    Nearest,
    /// In a plane.
    Plane(Section),
    /// With one of the parameters fixed to a value.
    Fixed(usize, f64),
}

/// A plane across a branch, through `origin`.
#[derive(Clone, Copy)]
pub(super) struct Section {
    pub origin: Vector3<f64>,
    pub normal: Vector3<f64>,
}

impl Section {
    fn distance(&self, point: &Vector3<f64>) -> f64 {
        (point - self.origin).dot(&self.normal)
    }
}

/// How two surfaces that touch go apart from where they do.
#[derive(Clone, Copy, Debug)]
pub(super) enum Touch {
    /// They touch at a point only, and are this far apart at the square root of a distance.
    Point { curvature: f64 },
    /// They touch all along a curve of this tangent.
    Curve {
        tangent: Vector3<f64>,
        curvature: f64,
    },
    /// They cross along two curves that meet at the point.
    Crossing,
    /// They do not go apart, to the second order.
    Flat,
}

/// The two surfaces to the first order.
pub(super) struct Contact {
    /// Halfway between the points on the two surfaces.
    pub point: Vector3<f64>,
    /// The vector from the second point to the first.
    pub gap: Vector3<f64>,
    /// The derivative of each surface in its parameters.
    pub derivatives: [Vector3<f64>; 4],
}

impl Contact {
    /// From a point on each surface, and the derivatives there.
    fn new(a: Vector3<f64>, b: Vector3<f64>, derivatives: [Vector3<f64>; 4]) -> Self {
        Self {
            point: (a + b) * 0.5,
            gap: a - b,
            derivatives,
        }
    }

    /// The direction in which the surfaces cross. `None` where they touch, to within what the
    /// normals are exact to, or where a surface has no normal.
    pub fn crossing(&self) -> Option<Vector3<f64>> {
        let cross = self.cross()?;
        (cross.norm() > 1e-5).then(|| cross.normalize())
    }

    /// The cross product of the two unit normals: along the intersection, and as long as the sine
    /// of the angle between the surfaces. `None` where a surface has no normal.
    fn cross(&self) -> Option<Vector3<f64>> {
        let [au, av, bu, bv] = &self.derivatives;
        Some(unit_normal(au, av)?.cross(&unit_normal(bu, bv)?))
    }

    /// The change of the parameters along `direction`, for each surface.
    pub fn velocity(&self, direction: &Vector3<f64>) -> Parameters {
        let [au, av, bu, bv] = &self.derivatives;
        let (a, b) = (along(au, av, direction), along(bu, bv, direction));
        Vector4::new(a.x, a.y, b.x, b.y)
    }
}

fn unit_normal(du: &Vector3<f64>, dv: &Vector3<f64>) -> Option<Vector3<f64>> {
    du.try_normalize(0.)?
        .cross(&dv.try_normalize(0.)?)
        .try_normalize(1e-9)
}

/// The least change of two parameters that goes along `direction`.
fn along(du: &Vector3<f64>, dv: &Vector3<f64>, direction: &Vector3<f64>) -> Vector2<f64> {
    let (uu, uv, vv) = (du.norm_squared(), du.dot(dv), dv.norm_squared());
    let (u, v) = (du.dot(direction), dv.dot(direction));
    let determinant = uu * vv - uv * uv;
    if determinant > uu * vv * 1e-18 {
        Vector2::new(vv * u - uv * v, uu * v - uv * u) / determinant
    } else if uu >= vv && uu > 0. {
        Vector2::new(u / uu, 0.)
    } else if vv > 0. {
        Vector2::new(0., v / vv)
    } else {
        Vector2::zeros()
    }
}

/// The least squares problem of one step, one equation after the other.
struct Step {
    normal: Matrix4<f64>,
    slope: Vector4<f64>,
}

impl Step {
    fn new() -> Self {
        Self {
            normal: Matrix4::zeros(),
            slope: Vector4::zeros(),
        }
    }

    /// `value` is to be zero, and changes by `gradient`.
    fn equation(&mut self, value: f64, gradient: Vector4<f64>) {
        self.normal += gradient * gradient.transpose();
        self.slope += gradient * value;
    }

    /// The points on the two surfaces are to be the same, with the parameters in units of `unit`.
    fn close_gap(&mut self, contact: &Contact, unit: &Vector4<f64>) {
        let [au, av, bu, bv] = &contact.derivatives;
        for i in 0..3 {
            let row = Vector4::new(au[i], av[i], -bu[i], -bv[i]);
            self.equation(contact.gap[i], row.component_mul(unit));
        }
    }

    /// The point between the two surfaces is to be in a plane.
    fn meet(&mut self, section: &Section, contact: &Contact, unit: &Vector4<f64>) {
        let row = Vector4::from_fn(|i, _| contact.derivatives[i].dot(&section.normal));
        // the point moves by half of what each surface does
        self.equation(
            section.distance(&contact.point),
            row.component_mul(unit) * 0.5,
        );
    }

    /// The least step that solves the equations best.
    fn solve(mut self) -> Option<Vector4<f64>> {
        // Hardly damped: enough for the step to exist where it is not determined, between two
        // surfaces that touch or where one has a pole.
        let damping = self.normal.trace() * 1e-13;
        for i in 0..4 {
            self.normal[(i, i)] += damping;
        }
        Some(-self.normal.cholesky()?.solve(&self.slope))
    }
}

impl Surfaces<'_> {
    pub fn contact(&self, x: &Parameters) -> Contact {
        let [a, au, av] = self.a.tangents(x[0], x[1]);
        let [b, bu, bv] = self.b.tangents(x[2], x[3]);
        Contact::new(a, b, [au, av, bu, bv])
    }

    /// The parameter, if any, that a surface hardly moves with: at the pole of a sphere every
    /// value of it is the same point.
    pub fn pole(&self, contact: &Contact) -> Option<usize> {
        (0..4).find(|i| contact.derivatives[*i].norm() * self.length(*i) < self.size * 1e-6)
    }

    pub fn length(&self, i: usize) -> f64 {
        self.domain[i].1 - self.domain[i].0
    }

    /// Whether all the parameters are in their domains, or no more than a rounding error out.
    pub fn is_inside(&self, x: &Parameters) -> bool {
        (0..4).all(|i| {
            let slack = self.length(i) * 1e-10;
            x[i] >= self.domain[i].0 - slack && x[i] <= self.domain[i].1 + slack
        })
    }

    pub fn clamp(&self, x: &Parameters) -> Parameters {
        Vector4::from_fn(|i, _| x[i].clamp(self.domain[i].0, self.domain[i].1))
    }

    /// Bring parameters out of their domains back to a twentieth of the domain from it: what a
    /// surface goes on as past its ends is of use only so far.
    fn limit(&self, x: &mut Parameters) {
        for i in 0..4 {
            let margin = self.length(i) * 0.05;
            x[i] = x[i].clamp(self.domain[i].0 - margin, self.domain[i].1 + margin);
        }
    }

    fn unit(&self) -> Vector4<f64> {
        Vector4::from_fn(|i, _| self.length(i) / self.size)
    }

    /// Take a step from `x`, and return the change it asked for.
    fn advance(&self, x: &mut Parameters, step: Step, unit: &Vector4<f64>) -> Option<Parameters> {
        let change = step.solve()?.component_mul(unit);
        if !change.iter().all(|c| c.is_finite()) {
            return None;
        }
        *x += change;
        self.limit(x);
        Some(change)
    }

    /// The point of the intersection there is from `x`, where the surfaces cross.
    pub fn solve(&self, x: &Parameters, constraint: Constraint) -> Option<(Parameters, Contact)> {
        const STEPS: usize = 12;
        let unit = self.unit();
        let mut x = *x;
        if let Constraint::Fixed(i, value) = constraint {
            x[i] = value;
        }
        let mut contact = self.contact(&x);
        for _ in 0..STEPS {
            let mut step = Step::new();
            step.close_gap(&contact, &unit);
            let mut off = contact.gap.norm();
            match constraint {
                Constraint::Nearest => {}
                Constraint::Plane(section) => {
                    step.meet(&section, &contact, &unit);
                    off = off.max(section.distance(&contact.point).abs());
                }
                Constraint::Fixed(i, _) => {
                    // no change of the parameter, whatever the others ask for
                    for j in 0..4 {
                        step.normal[(i, j)] = 0.;
                        step.normal[(j, i)] = 0.;
                    }
                    step.slope[i] = 0.;
                    step.normal[(i, i)] = step.normal.trace();
                }
            }
            if off < self.contact * 1e-4 {
                break;
            }
            let change = self.advance(&mut x, step, &unit)?;
            contact = self.contact(&x);
            // no more than the rounding error of the parameters
            if (0..4).all(|i| change[i].abs() <= self.length(i) * 1e-15) {
                break;
            }
        }
        if contact.gap.norm() > self.contact {
            return None;
        }
        if let Constraint::Plane(section) = constraint {
            if section.distance(&contact.point).abs() > self.tolerance {
                return None;
            }
        }
        Some((x, contact))
    }

    /// The point where the surfaces touch there is from `x`: in contact, and with one normal.
    /// Where the surfaces touch their distance is zero to the first order, and that alone says
    /// next to nothing about where the point is.
    pub fn solve_touch(
        &self,
        x: &Parameters,
        section: Option<Section>,
    ) -> Option<(Parameters, Contact, Touch)> {
        const STEPS: usize = 16;
        let unit = self.unit();
        let mut x = *x;
        for step_index in 0..=STEPS {
            let a = self.a.derivatives(x[0], x[1]);
            let b = self.b.derivatives(x[2], x[3]);
            let contact = Contact::new(a.point, b.point, [a.u, a.v, b.u, b.v]);
            let [au, av, bu, bv] = &contact.derivatives;
            let area = bu.cross(bv);
            let normal = unit_normal(bu, bv)?;
            let tilt = [au.dot(&normal) / au.norm(), av.dot(&normal) / av.norm()];
            if !tilt.iter().all(|t| t.is_finite()) {
                return None;
            }

            let in_plane = section.is_none_or(|section| {
                section.distance(&contact.point).abs() < self.tolerance * 1e-3
            });
            // The tilt is as exact as the second derivatives make it: this far from the point
            // where the surfaces touch, they are apart by a square of it.
            if contact.gap.norm() < self.contact && tilt.iter().all(|t| t.abs() < 1e-9) && in_plane
            {
                let touch = touch(&a, &b, &normal, self.size);
                return Some((x, contact, touch));
            }
            if step_index == STEPS {
                break;
            }

            // how the unit normal of the second surface changes with its parameters
            let turn = |area_change: Vector3<f64>| {
                (area_change - normal * normal.dot(&area_change)) / area.norm()
            };
            let normal_u = turn(b.uu.cross(bv) + bu.cross(&b.uv));
            let normal_v = turn(b.uv.cross(bv) + bu.cross(&b.vv));

            let mut step = Step::new();
            step.close_gap(&contact, &unit);
            for (d, second, tilt) in [(au, [a.uu, a.uv], tilt[0]), (av, [a.uv, a.vv], tilt[1])] {
                let row = Vector4::new(
                    second[0].dot(&normal),
                    second[1].dot(&normal),
                    d.dot(&normal_u),
                    d.dot(&normal_v),
                );
                // a tilt of one weighs as much as a gap of the size of the surfaces
                let weight = self.size / d.norm();
                step.equation(tilt * self.size, row.component_mul(&unit) * weight);
            }
            if let Some(section) = section {
                step.meet(&section, &contact, &unit);
            }
            self.advance(&mut x, step, &unit)?;
        }
        None
    }

    /// The parameters of the point of the second surface closest to a point, from `(u, v)`.
    pub fn project(&self, point: &Vector3<f64>, uv: (f64, f64)) -> (f64, f64) {
        let (mut u, mut v) = uv;
        for _ in 0..10 {
            let [b, bu, bv] = self.b.tangents(u, v);
            let change = along(&bu, &bv, &(point - b));
            let mut x = Vector4::new(
                self.domain[0].0,
                self.domain[1].0,
                u + change.x,
                v + change.y,
            );
            self.limit(&mut x);
            (u, v) = (x[2], x[3]);
            if change.x.abs() < self.length(2) * 1e-12 && change.y.abs() < self.length(3) * 1e-12 {
                break;
            }
        }
        (u, v)
    }
}

/// How two surfaces that share a point and a `normal` go apart, from their second derivatives.
fn touch(a: &Derivatives, b: &Derivatives, normal: &Vector3<f64>, size: f64) -> Touch {
    let Some(e1) = a.u.try_normalize(0.) else {
        return Touch::Flat;
    };
    let e2 = normal.cross(&e1);
    // the height of a surface over the tangent plane, as a quadratic form of e1 and e2
    let height = |d: &Derivatives| {
        let frame = Matrix2::from_columns(&[along(&d.u, &d.v, &e1), along(&d.u, &d.v, &e2)]);
        let (uu, uv, vv) = (d.uu.dot(normal), d.uv.dot(normal), d.vv.dot(normal));
        frame.transpose() * Matrix2::new(uu, uv, uv, vv) * frame
    };
    let eigen = (height(a) - height(b)).symmetric_eigen();
    let (l0, l1) = (eigen.eigenvalues[0], eigen.eigenvalues[1]);
    let (small, large, index) = if l0.abs() < l1.abs() {
        (l0, l1, 0)
    } else {
        (l1, l0, 1)
    };
    let curvature = large.abs();
    if curvature * size < 1e-6 {
        Touch::Flat
    } else if small.abs() < curvature * 1e-4 {
        let e = eigen.eigenvectors.column(index);
        let tangent = e1 * e[0] + e2 * e[1];
        Touch::Curve { tangent, curvature }
    } else if small * large > 0. {
        Touch::Point {
            curvature: small.abs(),
        }
    } else {
        Touch::Crossing
    }
}

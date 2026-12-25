use argmin::core::ArgminFloat;
use nalgebra::{allocator::Allocator, DefaultAllocator, DimName, Point3, Point4};
use simba::scalar::SupersetOf;

use crate::{
    curve::{NurbsCurve, NurbsCurve2D, NurbsCurve3D},
    intersects::{Intersection, Intersects},
    misc::{FloatingPoint, Invertible},
    region::CompoundCurve3D,
    split::Split,
    surface::NurbsSurface3D,
};

use super::{
    contact::Parameters,
    intersect::intersect,
    trace::{spline, Branch},
};

/// Options for the intersection of two surfaces.
///
/// The distances are relative to the size of the geometry, the diagonal of the bounding box of
/// the smaller of the two surfaces.
#[derive(Clone, Debug)]
pub struct SurfaceSurfaceIntersectionOptions<T: FloatingPoint> {
    /// How far the curves may be from the intersection, in space and, once evaluated on its
    /// surface, in the parameters of each surface. A smaller tolerance takes more control points.
    pub tolerance: T,
    /// How far apart the surfaces may be where they touch without crossing.
    pub contact_tolerance: T,
}

impl<T: FloatingPoint> Default for SurfaceSurfaceIntersectionOptions<T> {
    fn default() -> Self {
        Self {
            tolerance: T::from_f64(1e-6).unwrap(),
            contact_tolerance: T::from_f64(1e-9).unwrap(),
        }
    }
}

impl<T: FloatingPoint> SurfaceSurfaceIntersectionOptions<T> {
    pub fn with_tolerance(mut self, tolerance: T) -> Self {
        self.tolerance = tolerance;
        self
    }

    pub fn with_contact_tolerance(mut self, contact_tolerance: T) -> Self {
        self.contact_tolerance = contact_tolerance;
        self
    }
}

/// A curve two surfaces have in common: in space, and in the parameters of each surface. The three
/// have the same domain, and the same parameter is the same place in all of them.
#[derive(Clone, Debug)]
pub struct SurfaceSurfaceIntersectionCurve<T: FloatingPoint> {
    curve: NurbsCurve3D<T>,
    a_curve: NurbsCurve2D<T>,
    b_curve: NurbsCurve2D<T>,
    is_closed: bool,
    is_tangential: bool,
}

impl<T: FloatingPoint> SurfaceSurfaceIntersectionCurve<T> {
    /// The curve in space.
    ///
    /// Where the surfaces cross, it goes along the cross product of the normal of the first
    /// surface and that of the second.
    pub fn curve(&self) -> &NurbsCurve3D<T> {
        &self.curve
    }

    /// The curve in the parameters of the first surface.
    pub fn a_curve(&self) -> &NurbsCurve2D<T> {
        &self.a_curve
    }

    /// The curve in the parameters of the second surface.
    pub fn b_curve(&self) -> &NurbsCurve2D<T> {
        &self.b_curve
    }

    /// Whether the curve ends where it starts, in space. In the parameters of a closed surface
    /// it may go from one side of the domain to the other.
    pub fn is_closed(&self) -> bool {
        self.is_closed
    }

    /// Whether the surfaces touch along the curve, instead of crossing.
    pub fn is_tangential(&self) -> bool {
        self.is_tangential
    }
}

impl<T: FloatingPoint> SurfaceSurfaceIntersectionCurve<T> {
    /// The part of the curve over a range of its domain: in space and in the parameters of each
    /// surface, which keep the same domain.
    ///
    /// The curve is not cut at an end of the range that is an end of its domain.
    pub fn try_trim_range(&self, (start, end): (T, T)) -> anyhow::Result<Self> {
        let domain = self.curve.knots_domain();
        anyhow::ensure!(
            domain.0 <= start && start < end && end <= domain.1,
            "The range is not a part of the domain of the curve"
        );
        if (start, end) == domain {
            return Ok(self.clone());
        }
        fn part<T: FloatingPoint, D: DimName>(
            curve: &NurbsCurve<T, D>,
            (start, end): (T, T),
        ) -> anyhow::Result<NurbsCurve<T, D>>
        where
            DefaultAllocator: Allocator<D>,
        {
            let domain = curve.knots_domain();
            let mut part = curve.clone();
            if end < domain.1 {
                part = part.try_split(end)?.0;
            }
            if start > domain.0 {
                part = part.try_split(start)?.1;
            }
            Ok(part)
        }
        Ok(Self {
            curve: part(&self.curve, (start, end))?,
            a_curve: part(&self.a_curve, (start, end))?,
            b_curve: part(&self.b_curve, (start, end))?,
            is_closed: false,
            is_tangential: self.is_tangential,
        })
    }

    fn try_from_branch(branch: &Branch) -> anyhow::Result<Self> {
        let from = |x: f64| T::from_f64(x).unwrap();
        let cast = |knots: Vec<f64>| knots.into_iter().map(from).collect::<Vec<T>>();

        let (points, knots) = spline(&branch.knots, |knot| (knot.point, knot.tangent));
        let points = points
            .iter()
            .map(|p| Point4::new(from(p.x), from(p.y), from(p.z), T::one()))
            .collect();
        let curve = NurbsCurve::try_new(3, points, cast(knots))?;

        // the curve in the parameters of a surface, the first of which is at `i`
        let curve_on = |i: usize| {
            let (points, knots) = spline(&branch.knots, |knot| {
                let part = |x: &Parameters| x.fixed_rows::<2>(i).into_owned();
                (part(&knot.parameters), part(&knot.velocity))
            });
            let points = points
                .iter()
                .map(|p| Point3::new(from(p.x), from(p.y), T::one()))
                .collect();
            NurbsCurve::try_new(3, points, cast(knots))
        };
        Ok(Self {
            curve,
            a_curve: curve_on(0)?,
            b_curve: curve_on(2)?,
            is_closed: branch.closed,
            is_tangential: branch.tangential,
        })
    }
}

/// A point two surfaces have in common, with its parameters on each.
pub type SurfaceSurfaceIntersectionPoint<T> = Intersection<Point3<T>, (T, T), (T, T)>;

/// A part of the domain of a surface, in u and in v.
pub type SurfaceRange<T> = ((T, T), (T, T));

/// What two surfaces have in common.
#[derive(Clone, Debug)]
pub struct SurfaceSurfaceIntersection<T: FloatingPoint> {
    /// The curves the surfaces have in common.
    ///
    /// No curve goes across the boundary of the domain of a surface, nor across a crease of one.
    /// So a curve around a closed surface is divided at its seam: see [`Self::try_join`].
    pub curves: Vec<SurfaceSurfaceIntersectionCurve<T>>,
    /// The points the surfaces have in common that are on none of the curves: where they touch,
    /// or where a corner or an edge of one touches the other.
    pub points: Vec<SurfaceSurfaceIntersectionPoint<T>>,
    /// The parts of the domain of the first surface where the surfaces are the same. What they
    /// have in common there is a region instead of a curve, and these boxes cover it: to where
    /// they end at the boundary of the region, they are as exact as the smallest of them is
    /// small.
    pub overlaps: Vec<SurfaceRange<T>>,
}

impl<T: FloatingPoint> SurfaceSurfaceIntersection<T> {
    /// Whether the surfaces have nothing in common.
    pub fn is_empty(&self) -> bool {
        self.curves.is_empty() && self.points.is_empty() && self.overlaps.is_empty()
    }

    /// The curves in space, those that go on from one another as one.
    ///
    /// Ends closer than `tolerance` are the same place.
    pub fn try_join(&self, tolerance: T) -> anyhow::Result<Vec<CompoundCurve3D<T>>> {
        let ends = |curve: &NurbsCurve3D<T>| {
            let (start, end) = curve.knots_domain();
            (curve.point_tangent_at(start), curve.point_tangent_at(end))
        };
        let mut rest: Vec<_> = self.curves.iter().map(|c| c.curve.clone()).collect();
        let mut joined = vec![];
        while !rest.is_empty() {
            let mut chain = vec![rest.remove(0)];
            // on from the end, then back from the start
            for forward in [true, false] {
                loop {
                    let start = ends(&chain[0]).0;
                    let end = ends(&chain[chain.len() - 1]).1;
                    if (start.0 - end.0).norm() < tolerance {
                        break;
                    }
                    // the direction to go on in
                    let (from, heading) = if forward { end } else { (start.0, -start.1) };
                    let heading = heading.normalize();
                    // where several go on, the one that turns the least
                    let mut next: Option<(T, usize, bool)> = None;
                    for (i, curve) in rest.iter().enumerate() {
                        let (start, end) = ends(curve);
                        for (point, tangent, at_start) in
                            [(start.0, start.1, true), (end.0, -end.1, false)]
                        {
                            let along = tangent.normalize().dot(&heading);
                            if (point - from).norm() < tolerance
                                && next.is_none_or(|(best, ..)| along > best)
                            {
                                next = Some((along, i, at_start));
                            }
                        }
                    }
                    let Some((_, i, at_start)) = next else { break };
                    let curve = rest.remove(i);
                    let curve = if at_start == forward {
                        curve
                    } else {
                        curve.inverse()
                    };
                    if forward {
                        chain.push(curve);
                    } else {
                        chain.insert(0, curve);
                    }
                }
            }
            joined.push(CompoundCurve3D::new_unchecked_aligned(chain));
        }
        Ok(joined)
    }
}

impl<'a, T> Intersects<'a, &'a NurbsSurface3D<T>> for NurbsSurface3D<T>
where
    T: FloatingPoint + ArgminFloat + SupersetOf<f64>,
    f64: SupersetOf<T>,
{
    type Output = anyhow::Result<SurfaceSurfaceIntersection<T>>;
    type Option = Option<SurfaceSurfaceIntersectionOptions<T>>;

    /// Find what the surface has in common with another one: the curves along which they cross or
    /// touch, the points at which they touch, and the parts where they are the same.
    ///
    /// The surfaces are divided until every pair of patches that may meet either crosses along a
    /// single branch, by the cones of their normals, or is a small part of its surface. That is
    /// how small loops are found as well as the curves that end at a boundary.
    ///
    /// # Errors
    /// Returns an error if a weight of a surface is not positive.
    ///
    /// # Example
    /// ```
    /// use curvo::prelude::*;
    /// use nalgebra::{Point3, Vector3};
    /// use approx::assert_relative_eq;
    /// let sphere = NurbsSurface3D::try_sphere(
    ///     &Point3::origin(),
    ///     &Vector3::z(),
    ///     &Vector3::x(),
    ///     1.
    /// ).unwrap();
    /// let plane = NurbsSurface3D::plane(
    ///     Point3::new(0., 0., 0.6),
    ///     Vector3::x() * 2.,
    ///     Vector3::y() * 2.
    /// );
    /// let intersection = sphere.find_intersection(&plane, None).unwrap();
    ///
    /// // a circle of radius 0.8
    /// assert_eq!(intersection.curves.len(), 1);
    /// let circle = &intersection.curves[0];
    /// assert!(circle.is_closed());
    /// let (start, end) = circle.curve().knots_domain();
    /// for i in 0..=10 {
    ///     let t = start + (end - start) * i as f64 / 10.;
    ///     let point = circle.curve().point_at(t);
    ///     assert_relative_eq!(point.x.hypot(point.y), 0.8, epsilon = 1e-5);
    ///     // the same place in the parameters of the sphere
    ///     let uv = circle.a_curve().point_at(t);
    ///     assert_relative_eq!(sphere.point_at(uv.x, uv.y), point, epsilon = 1e-5);
    /// }
    /// ```
    fn find_intersection(
        &'a self,
        other: &'a NurbsSurface3D<T>,
        option: Self::Option,
    ) -> Self::Output {
        let options = option.unwrap_or_default();
        // The tolerances are no smaller than what the numbers of the surfaces are exact to. The
        // rest is done with twice the digits, if they are of single precision.
        let epsilon = to_f64(T::default_epsilon());
        let tolerance = to_f64(options.tolerance).max(epsilon * 256.);
        let contact = to_f64(options.contact_tolerance).max(epsilon * 32.);
        let found = intersect(
            &self.cast::<f64>(),
            &other.cast::<f64>(),
            tolerance,
            contact,
        )?;

        let from = |x: f64| T::from_f64(x).unwrap();
        let curves = found
            .branches
            .iter()
            .map(SurfaceSurfaceIntersectionCurve::try_from_branch)
            .collect::<anyhow::Result<Vec<_>>>()?;
        let points = found
            .points
            .iter()
            .map(|(x, _)| {
                let (a, b) = ((from(x[0]), from(x[1])), (from(x[2]), from(x[3])));
                Intersection::new((self.point_at(a.0, a.1), a), (other.point_at(b.0, b.1), b))
            })
            .collect();
        let overlaps = found
            .overlaps
            .iter()
            .map(|[u, v]| ((from(u.0), from(u.1)), (from(v.0), from(v.1))))
            .collect();
        Ok(SurfaceSurfaceIntersection {
            curves,
            points,
            overlaps,
        })
    }
}

fn to_f64<T: FloatingPoint>(x: T) -> f64 {
    num_traits::ToPrimitive::to_f64(&x).unwrap()
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{PI, TAU};

    use nalgebra::{Matrix4, Vector3, Vector4};

    use crate::{bounding_box::BoundingBox, intersects::HasIntersection, misc::Transformable};

    use super::*;

    type Surface = NurbsSurface3D<f64>;

    fn sphere(center: Point3<f64>, radius: f64) -> Surface {
        Surface::try_sphere(&center, &Vector3::z(), &Vector3::x(), radius).unwrap()
    }

    fn cylinder(x: Vector3<f64>, y: Vector3<f64>, radius: f64, height: f64) -> Surface {
        let axis = x.cross(&y) * height;
        let base = Point3::from(axis * -0.5);
        let circle = NurbsCurve3D::try_circle(&base, &x, &y, radius).unwrap();
        Surface::extrude(&circle, &axis)
    }

    fn torus() -> Surface {
        let (x, y) = (Vector3::x(), Vector3::y());
        Surface::try_torus(&Point3::origin(), &x, &y, 1., 0.4, (0., TAU), (0., TAU)).unwrap()
    }

    fn plane(center: Point3<f64>, x: Vector3<f64>, y: Vector3<f64>) -> Surface {
        Surface::plane(center, x * 3., y * 3.)
    }

    /// The intersection, once its curves are checked against both surfaces.
    fn intersect(a: &Surface, b: &Surface) -> SurfaceSurfaceIntersection<f64> {
        let found = a.find_intersection(b, None).unwrap();
        let size = BoundingBox::from(a)
            .size()
            .norm()
            .min(BoundingBox::from(b).size().norm());
        for curve in &found.curves {
            let (start, end) = curve.curve().knots_domain();
            assert_eq!(curve.a_curve().knots_domain(), (start, end));
            assert_eq!(curve.b_curve().knots_domain(), (start, end));
            for i in 0..=200 {
                let t = start + (end - start) * i as f64 / 200.;
                let point = curve.curve().point_at(t);
                let (uv, st) = (curve.a_curve().point_at(t), curve.b_curve().point_at(t));
                assert!((a.point_at(uv.x, uv.y) - point).norm() < size * 2e-6);
                assert!((b.point_at(st.x, st.y) - point).norm() < size * 2e-6);
            }
        }
        found
    }

    fn length(found: &SurfaceSurfaceIntersection<f64>) -> f64 {
        let lengths = found.curves.iter().map(|c| c.curve().try_length().unwrap());
        lengths.sum()
    }

    /// The curves are as many as `loops` once joined, all closed, and `expected` long in all.
    fn assert_loops(found: &SurfaceSurfaceIntersection<f64>, loops: usize, expected: f64) {
        assert!(found.points.is_empty() && found.overlaps.is_empty());
        let joined = found.try_join(1e-5).unwrap();
        assert_eq!(joined.len(), loops);
        assert!(joined.iter().all(|curve| curve.is_closed(Some(1e-5))));
        let length = length(found);
        assert!(
            (length - expected).abs() < expected * 1e-4 + 1e-5,
            "{length}"
        );
    }

    #[test]
    fn two_spheres_meet_in_a_circle_at_any_scale_and_place() {
        let (a, b) = (
            sphere(Point3::origin(), 1.),
            sphere(Point3::new(1., 0., 0.), 1.),
        );
        for scale in [1e-3, 1., 1e3] {
            for offset in [0., 1e3] {
                let moved =
                    Matrix4::new_translation(&(Vector3::new(1., -2., 0.5) * offset * scale))
                        * Matrix4::new_scaling(scale);
                let found = intersect(&a.transformed(&moved), &b.transformed(&moved));
                let joined = found.try_join(1e-5 * scale).unwrap();
                assert_eq!(joined.len(), 1);
                let expected = TAU * 0.75f64.sqrt();
                assert!((length(&found) / scale - expected).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn a_curve_goes_through_the_poles_of_a_sphere() {
        let unit = sphere(Point3::origin(), 1.);
        // along the seam
        let across = plane(Point3::origin(), Vector3::x(), Vector3::z());
        assert_loops(&intersect(&unit, &across), 1, TAU);
        // through a pole at an angle
        let direction = Vector3::new(1., 0., 0.5);
        let tilted = plane(Point3::new(0., 0., 1.), direction, Vector3::y());
        let radius = (1. - 1. / 1.25f64).sqrt();
        assert_loops(&intersect(&unit, &tilted), 1, TAU * radius);
    }

    #[test]
    fn curves_that_cross_each_other_are_followed_through_the_crossing() {
        let (x, y, z) = (Vector3::x(), Vector3::y(), Vector3::z());
        // two ellipses
        let (a, b) = (cylinder(x, y, 1., 4.), cylinder(y, z, 1., 4.));
        assert_loops(&intersect(&a, &b), 2, 15.28079);
        // the two circles of Villarceau
        let angle = 0.4f64.asin();
        let direction = Vector3::new(angle.cos(), 0., angle.sin());
        let through = plane(Point3::origin(), direction, y);
        assert_loops(&intersect(&torus(), &through), 2, TAU * 2.);
    }

    #[test]
    fn surfaces_touch_at_a_point() {
        let floor = plane(Point3::origin(), Vector3::x(), Vector3::y());
        let resting = sphere(Point3::new(0.1, 0.2, 1.), 1.);
        let found = intersect(&resting, &floor);
        assert!(found.curves.is_empty() && found.overlaps.is_empty());
        assert_eq!(found.points.len(), 1);
        assert!((found.points[0].a().0 - Point3::new(0.1, 0.2, 0.)).norm() < 1e-6);

        // a little lower it is a loop, a little higher nothing
        let sinking = sphere(Point3::new(0.1, 0.2, 1. - 1e-6), 1.);
        assert_loops(&intersect(&sinking, &floor), 1, TAU * 2e-6f64.sqrt());
        let floating = sphere(Point3::new(0.1, 0.2, 1. + 1e-6), 1.);
        assert!(intersect(&floating, &floor).is_empty());
    }

    #[test]
    fn surfaces_touch_along_a_curve() {
        let (x, y, z) = (Vector3::x(), Vector3::y(), Vector3::z());
        let lying = cylinder(y, z, 1., 4.);
        let line = intersect(&lying, &plane(Point3::new(0., 0., -1.), x, y));
        assert_eq!(line.curves.len(), 1);
        assert!(line.curves[0].is_tangential());
        assert!((length(&line) - 4.).abs() < 1e-6);

        let ring = intersect(&torus(), &plane(Point3::new(0., 0., 0.4), x, y));
        assert!(ring.curves.iter().all(|curve| curve.is_tangential()));
        assert_loops(&ring, 1, TAU);
    }

    #[test]
    fn surfaces_that_are_the_same_overlap() {
        let square = |x: f64| Surface::plane(Point3::new(x, 0., 0.), Vector3::x(), Vector3::y());
        let found = intersect(&square(0.), &square(1.));
        assert!(found.curves.is_empty() && found.points.is_empty());
        // half of the domain
        let area: f64 = found
            .overlaps
            .iter()
            .map(|((u0, u1), (v0, v1))| (u1 - u0) * (v1 - v0))
            .sum();
        assert!((area - 0.5).abs() < 0.02, "{area}");
    }

    #[test]
    fn a_curve_ends_at_the_boundaries_and_is_divided_at_the_creases() {
        // only a corner of one plane is past the other
        let corner = Surface::plane(Point3::origin(), Vector3::x(), Vector3::y());
        let cut = plane(
            Point3::new(0.95, 0.95, 0.),
            Vector3::new(1., -1., 0.),
            Vector3::z(),
        );
        let found = intersect(&corner, &cut);
        assert_eq!(found.curves.len(), 1);
        assert!((length(&found) - 0.1 * 2f64.sqrt()).abs() < 1e-9);

        // an edge of one plane is on the other
        let wall = Surface::plane(Point3::new(1., 0., 1.), Vector3::y(), Vector3::z());
        let found = intersect(&corner, &wall);
        assert_eq!(found.curves.len(), 1);
        assert!((length(&found) - 2.).abs() < 1e-9);

        // the sides of a box
        let corners = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.), (-1., -1.)];
        let base = corners.map(|(x, y)| Point3::new(x, y, -1.));
        let sides = Surface::extrude(&NurbsCurve3D::polyline(&base, true), &(Vector3::z() * 2.));
        let tilted = plane(Point3::origin(), Vector3::new(1., 0., 0.2), Vector3::y());
        let found = intersect(&sides, &tilted);
        assert_eq!(found.curves.len(), 4);
        assert_loops(&found, 1, 4. + 4. * 1.04f64.sqrt());
    }

    #[test]
    fn small_loops_are_found() {
        let large = sphere(Point3::origin(), 1.);
        let small = sphere(Point3::new(0.6, 0., 0.8), 0.003);
        let found = intersect(&large, &small);
        assert_loops(&found, 1, TAU * 0.003);
    }

    /// z = sin(a x) sin(b y) or so, over a square from -1 to 1.
    fn egg_box(waves: f64) -> Surface {
        let count = 24;
        let mut knots = vec![0.; 3];
        knots.extend((0..count - 2).map(|i| i as f64));
        knots.extend([(count - 3) as f64; 3]);
        let points = (0..count)
            .map(|i| {
                let at = |i: usize| -> f64 {
                    let knots: &[f64] = &knots;
                    (knots[i + 1] + knots[i + 2] + knots[i + 3]) / 3. / (count - 3) as f64 * 2. - 1.
                };
                (0..count)
                    .map(|j| {
                        let (x, y) = (at(i), at(j));
                        let z = 0.2 * (waves * PI * x).sin() * (waves * PI * y).sin();
                        Point4::from(Vector4::new(x, y, z, 1.))
                    })
                    .collect()
            })
            .collect();
        Surface::try_new(3, 3, knots.clone(), knots, points).unwrap()
    }

    #[test]
    fn every_loop_around_the_bumps_of_a_surface_is_found() {
        // 4 by 4 bumps, every other one up
        let bumps = egg_box(2.);
        let found = intersect(
            &bumps,
            &plane(Point3::new(0., 0., 0.12), Vector3::x(), Vector3::y()),
        );
        assert_eq!(found.curves.len(), 8);
        assert!(found.curves.iter().all(|curve| curve.is_closed()));
    }

    #[test]
    fn a_curve_has_no_corners_between_its_pieces() {
        let found = intersect(&torus(), &sphere(Point3::new(0.9, 0.2, 0.1), 0.7));
        assert!(!found.curves.is_empty());
        for curve in found.curves.iter().map(|curve| curve.curve()) {
            let (start, end) = curve.knots_domain();
            let knots = curve.knots().iter().filter(|k| **k > start && **k < end);
            for knot in knots {
                let h = (end - start) * 1e-9;
                let [before, after] = [knot - h, knot + h].map(|t| curve.tangent_at(t));
                assert!(before.angle(&after) < 1e-5);
            }
        }
    }

    #[test]
    fn surfaces_of_single_precision_intersect() {
        let a = sphere(Point3::new(0.3, 0., 0.), 1.).cast::<f32>();
        let b = cylinder(Vector3::x(), Vector3::y(), 0.5, 4.).cast::<f32>();
        let found = a.find_intersection(&b, None).unwrap();
        assert_eq!(found.try_join(1e-3).unwrap().len(), 2);
        assert!(found.points.is_empty() && found.overlaps.is_empty());
    }
}

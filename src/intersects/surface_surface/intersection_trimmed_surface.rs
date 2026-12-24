use std::cmp::Ordering;

use argmin::core::ArgminFloat;
use nalgebra::{Point2, RealField};
use simba::scalar::SupersetOf;

use crate::{
    bounding_box::BoundingBox,
    contains::Contains,
    curve::NurbsCurve2D,
    intersects::{
        CurveIntersectionSolverOptions, HasIntersection, HasIntersectionParameter, Intersects,
    },
    misc::FloatingPoint,
    region::CompoundCurve2D,
    surface::{NurbsSurface3D, TrimmedSurface},
};

use super::{SurfaceSurfaceIntersection, SurfaceSurfaceIntersectionOptions};

/// How many times a curve is sampled for the side of the trimming curves it is on, besides where
/// it crosses them.
const SAMPLES: usize = 32;

/// The part of the parameters of a surface that its trimming curves keep.
struct Region<'a, T: FloatingPoint> {
    exterior: Option<&'a CompoundCurve2D<T>>,
    interiors: &'a [CompoundCurve2D<T>],
}

impl<'a, T: FloatingPoint + ArgminFloat> Region<'a, T> {
    fn of(surface: &'a TrimmedSurface<T>) -> Self {
        Self {
            exterior: surface.exterior(),
            interiors: surface.interiors(),
        }
    }

    /// All of the parameters of a surface that is not trimmed.
    fn whole() -> Self {
        Self {
            exterior: None,
            interiors: &[],
        }
    }

    fn is_whole(&self) -> bool {
        self.exterior.is_none() && self.interiors.is_empty()
    }

    /// A point on a trimming curve is in the region.
    fn contains(&self, uv: &Point2<T>) -> anyhow::Result<bool> {
        if let Some(exterior) = self.exterior {
            if !exterior.contains(uv, None)? {
                return Ok(false);
            }
        }
        for interior in self.interiors {
            if on_boundary(interior, uv)? {
                return Ok(true);
            }
            if interior.contains(uv, None)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Where a curve leaves the region is found from the side of the points of the curve, and a
    /// point next to a trimming curve is on it: the parameter `t` found is as far past the
    /// trimming curve as that. It is brought back to where the curve is the closest to the
    /// trimming curve it leaves, if that is in `range`.
    fn snap(&self, curve: &NurbsCurve2D<T>, t: T, range: (T, T)) -> T {
        let point = curve.point_at(t);
        let closest = self
            .exterior
            .into_iter()
            .chain(self.interiors)
            .filter_map(|boundary| boundary.find_closest_point(&point).ok())
            .min_by(|x, y| {
                let (x, y) = ((x - point).norm(), (y - point).norm());
                x.partial_cmp(&y).unwrap_or(Ordering::Equal)
            });
        closest
            .and_then(|closest| curve.find_closest_parameter(&closest).ok())
            .filter(|snapped| range.0 <= *snapped && *snapped <= range.1)
            .unwrap_or(t)
    }

    /// The ranges of the domain of `curve`, a curve in the parameters of the surface, over which
    /// it is in the region.
    ///
    /// The curve changes side where it crosses a trimming curve. It is cut there, and at regular
    /// samples as well: a curve that goes along a trimming curve before it leaves the region has
    /// no single crossing with it, and such a change of side between two samples is found by
    /// bisection instead.
    fn ranges(&self, curve: &NurbsCurve2D<T>) -> anyhow::Result<Vec<(T, T)>> {
        let (start, end) = curve.knots_domain();
        if self.is_whole() {
            return Ok(vec![(start, end)]);
        }
        let epsilon = (end - start) * T::from_f64(1e-9).unwrap();

        // where the curve is cut, and whether it crosses a trimming curve there
        let mut cuts: Vec<(T, bool)> = (0..=SAMPLES)
            .map(|i| {
                let t = T::from_usize(i).unwrap() / T::from_usize(SAMPLES).unwrap();
                (start + (end - start) * t, false)
            })
            .collect();
        for boundary in self.exterior.into_iter().chain(self.interiors) {
            for crossing in boundary.find_intersection(curve, None)? {
                let t = RealField::clamp(crossing.b_parameter(), start, end);
                cuts.push((t, true));
            }
        }
        cuts.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(Ordering::Equal));
        cuts.dedup_by(|next, kept| {
            let same = next.0 - kept.0 <= epsilon;
            kept.1 |= same && next.1;
            same
        });

        let half = T::from_f64(0.5).unwrap();
        let inside = |t: T| self.contains(&curve.point_at(t));
        let mut ranges: Vec<(T, T)> = vec![];
        // the middle of the piece before, and whether it is in the region
        let mut before: Option<(T, bool)> = None;
        for cut in cuts.windows(2) {
            let ((from, crossing), (to, _)) = (cut[0], cut[1]);
            let middle = (from + to) * half;
            let is_inside = inside(middle)?;
            // where the side changes on the way into this piece
            let change = match before {
                Some((middle_before, was_inside)) if was_inside != is_inside && !crossing => {
                    let (mut low, mut high) = (middle_before, middle);
                    while high - low > epsilon {
                        let t = (low + high) * half;
                        if inside(t)? == was_inside {
                            low = t;
                        } else {
                            high = t;
                        }
                    }
                    self.snap(curve, (low + high) * half, (middle_before, middle))
                }
                _ => from,
            };
            match (before.is_some_and(|(_, was_inside)| was_inside), is_inside) {
                (true, true) => ranges.last_mut().unwrap().1 = to,
                (true, false) => ranges.last_mut().unwrap().1 = change,
                (false, true) => ranges.push((change, to)),
                (false, false) => {}
            }
            before = Some((middle, is_inside));
        }
        ranges.retain(|(from, to)| *to - *from > epsilon);
        Ok(ranges)
    }
}

/// Whether a point is on a trimming curve: as close to it as a point is on a curve that contains
/// it.
fn on_boundary<T: FloatingPoint + ArgminFloat>(
    boundary: &CompoundCurve2D<T>,
    uv: &Point2<T>,
) -> anyhow::Result<bool> {
    let closest = boundary.find_closest_point(uv)?;
    let size = BoundingBox::from(boundary).size().norm();
    let minimum_distance = CurveIntersectionSolverOptions::<T>::default().minimum_distance;
    Ok((closest - uv).norm() < size * minimum_distance)
}

/// The ranges that are in both of two lists of ranges, each in order.
fn common<T: FloatingPoint>(a: &[(T, T)], b: &[(T, T)]) -> Vec<(T, T)> {
    let (mut i, mut j) = (0, 0);
    let mut ranges = vec![];
    while i < a.len() && j < b.len() {
        let (from, to) = (a[i].0.max(b[j].0), a[i].1.min(b[j].1));
        if from < to {
            ranges.push((from, to));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    ranges
}

/// What is left of the intersection of two surfaces in the regions of their parameters.
fn clip<T: FloatingPoint + ArgminFloat>(
    found: SurfaceSurfaceIntersection<T>,
    a: &Region<T>,
    b: &Region<T>,
) -> anyhow::Result<SurfaceSurfaceIntersection<T>> {
    if a.is_whole() && b.is_whole() {
        return Ok(found);
    }
    let mut curves = vec![];
    for curve in &found.curves {
        let ranges = common(&a.ranges(curve.a_curve())?, &b.ranges(curve.b_curve())?);
        for range in ranges {
            curves.push(curve.try_trim_range(range)?);
        }
    }
    let mut points = vec![];
    for point in found.points {
        let ((u, v), (s, t)) = (point.a().1, point.b().1);
        if a.contains(&Point2::new(u, v))? && b.contains(&Point2::new(s, t))? {
            points.push(point);
        }
    }
    Ok(SurfaceSurfaceIntersection {
        curves,
        points,
        overlaps: found.overlaps,
    })
}

impl<'a, T> Intersects<'a, &'a TrimmedSurface<T>> for TrimmedSurface<T>
where
    T: FloatingPoint + ArgminFloat + SupersetOf<f64>,
    f64: SupersetOf<T>,
{
    type Output = anyhow::Result<SurfaceSurfaceIntersection<T>>;
    type Option = Option<SurfaceSurfaceIntersectionOptions<T>>;

    /// Find what the trimmed surface has in common with another one: what their surfaces have
    /// in common, of which only the parts in the regions that the trimming curves of both keep
    /// are left.
    ///
    /// A curve is cut where it leaves a region, and a curve that goes along a trimming curve is
    /// in the region. The overlaps are those of the surfaces: they are not cut to the regions.
    ///
    /// # Example
    /// ```
    /// use curvo::prelude::*;
    /// use nalgebra::{Point2, Point3, Vector2, Vector3};
    /// use approx::assert_relative_eq;
    /// // a disk of radius 1, a quarter of the size of the plane it is in
    /// let plane = NurbsSurface3D::plane(Point3::origin(), Vector3::x() * 2., Vector3::y() * 2.);
    /// let circle = NurbsCurve2D::try_circle(
    ///     &Point2::new(0.5, 0.5),
    ///     &Vector2::x(),
    ///     &Vector2::y(),
    ///     0.25
    /// ).unwrap();
    /// let disk = TrimmedSurface::new(plane, Some(circle.into()), vec![]);
    /// let wall = NurbsSurface3D::plane(Point3::origin(), Vector3::x() * 3., Vector3::z() * 3.);
    /// let wall = TrimmedSurface::new(wall, None, vec![]);
    ///
    /// // of the line the planes have in common, the diameter of the disk is left
    /// let intersection = disk.find_intersection(&wall, None).unwrap();
    /// assert_eq!(intersection.curves.len(), 1);
    /// let length = intersection.curves[0].curve().try_length().unwrap();
    /// assert_relative_eq!(length, 2., epsilon = 1e-6);
    /// ```
    fn find_intersection(
        &'a self,
        other: &'a TrimmedSurface<T>,
        option: Self::Option,
    ) -> Self::Output {
        let found = self.surface().find_intersection(other.surface(), option)?;
        clip(found, &Region::of(self), &Region::of(other))
    }
}

impl<'a, T> Intersects<'a, &'a NurbsSurface3D<T>> for TrimmedSurface<T>
where
    T: FloatingPoint + ArgminFloat + SupersetOf<f64>,
    f64: SupersetOf<T>,
{
    type Output = anyhow::Result<SurfaceSurfaceIntersection<T>>;
    type Option = Option<SurfaceSurfaceIntersectionOptions<T>>;

    /// Find what the trimmed surface has in common with a surface.
    fn find_intersection(
        &'a self,
        other: &'a NurbsSurface3D<T>,
        option: Self::Option,
    ) -> Self::Output {
        let found = self.surface().find_intersection(other, option)?;
        clip(found, &Region::of(self), &Region::whole())
    }
}

impl<'a, T> Intersects<'a, &'a TrimmedSurface<T>> for NurbsSurface3D<T>
where
    T: FloatingPoint + ArgminFloat + SupersetOf<f64>,
    f64: SupersetOf<T>,
{
    type Output = anyhow::Result<SurfaceSurfaceIntersection<T>>;
    type Option = Option<SurfaceSurfaceIntersectionOptions<T>>;

    /// Find what the surface has in common with a trimmed surface.
    fn find_intersection(
        &'a self,
        other: &'a TrimmedSurface<T>,
        option: Self::Option,
    ) -> Self::Output {
        let found = self.find_intersection(other.surface(), option)?;
        clip(found, &Region::whole(), &Region::of(other))
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use nalgebra::{Matrix4, Point3, Vector2, Vector3};

    use crate::misc::Transformable;

    use super::*;

    type Surface = NurbsSurface3D<f64>;
    type Trimmed = TrimmedSurface<f64>;

    /// The plane z = 0 from -2 to 2, its parameters from 0 to 1.
    fn floor() -> Surface {
        Surface::plane(Point3::origin(), Vector3::x() * 2., Vector3::y() * 2.)
    }

    /// The plane y = `y`, larger than anything it meets.
    fn wall(y: f64) -> Surface {
        Surface::plane(Point3::new(0., y, 0.), Vector3::x() * 5., Vector3::z() * 5.)
    }

    /// A circle on the floor around `center`, in the parameters of the floor.
    fn circle(center: (f64, f64), radius: f64) -> CompoundCurve2D<f64> {
        let center = Point2::new(0.5 + center.0 / 4., 0.5 + center.1 / 4.);
        NurbsCurve2D::try_circle(&center, &Vector2::x(), &Vector2::y(), radius / 4.)
            .unwrap()
            .into()
    }

    /// A square on the floor from -1 to 1, in the parameters of the floor.
    fn square() -> CompoundCurve2D<f64> {
        let corners = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.), (-1., -1.)];
        let points = corners.map(|(x, y)| Point2::new(0.5 + x / 4., 0.5 + y / 4.));
        NurbsCurve2D::polyline(&points, true).into()
    }

    fn sphere() -> Surface {
        Surface::try_sphere(&Point3::origin(), &Vector3::z(), &Vector3::x(), 1.).unwrap()
    }

    fn length(found: &SurfaceSurfaceIntersection<f64>) -> f64 {
        let lengths = found.curves.iter().map(|c| c.curve().try_length().unwrap());
        lengths.sum()
    }

    /// Every curve is on both surfaces, in space and in their parameters.
    fn assert_on_both(found: &SurfaceSurfaceIntersection<f64>, a: &Surface, b: &Surface) {
        for curve in &found.curves {
            let (start, end) = curve.curve().knots_domain();
            assert_eq!(curve.a_curve().knots_domain(), (start, end));
            assert_eq!(curve.b_curve().knots_domain(), (start, end));
            for i in 0..=50 {
                let t = start + (end - start) * i as f64 / 50.;
                let point = curve.curve().point_at(t);
                let (uv, st) = (curve.a_curve().point_at(t), curve.b_curve().point_at(t));
                assert!((a.point_at(uv.x, uv.y) - point).norm() < 1e-5);
                assert!((b.point_at(st.x, st.y) - point).norm() < 1e-5);
            }
        }
    }

    #[test]
    fn a_surface_that_is_not_trimmed_intersects_as_its_surface() {
        let (a, b) = (sphere(), wall(0.3));
        let trimmed = Trimmed::new(a.clone(), None, vec![]);
        let found = trimmed.find_intersection(&b, None).unwrap();
        assert_eq!(found.try_join(1e-5).unwrap().len(), 1);
        assert!((length(&found) - TAU * 0.91f64.sqrt()).abs() < 1e-4);
    }

    #[test]
    fn a_curve_is_cut_by_the_exterior_and_by_the_interiors() {
        // at any place: the trimming curves are in the parameters, which do not move
        for offset in [0., 1e3] {
            let moved = Matrix4::new_translation(&(Vector3::new(1., -2., 0.5) * offset));
            let (floor, wall) = (floor().transformed(&moved), wall(0.).transformed(&moved));
            let annulus = Trimmed::new(
                floor.clone(),
                Some(circle((0., 0.), 1.5)),
                vec![circle((0., 0.), 0.5)],
            );
            for found in [
                annulus.find_intersection(&wall, None).unwrap(),
                annulus
                    .find_intersection(&Trimmed::new(wall.clone(), None, vec![]), None)
                    .unwrap(),
            ] {
                assert_eq!(found.curves.len(), 2);
                assert!((length(&found) - 2.).abs() < 1e-6);
                assert_on_both(&found, &floor, &wall);
            }
            // the other way around, the parameters are the other way around too
            let found = wall.find_intersection(&annulus, None).unwrap();
            assert_eq!(found.curves.len(), 2);
            assert_on_both(&found, &wall, &floor);
        }
    }

    #[test]
    fn a_curve_is_cut_by_the_regions_of_both_surfaces() {
        // two disks of radius 1 in planes at a right angle, their centers 1 apart along the line
        // the planes have in common
        let disk = Trimmed::new(floor(), Some(circle((0., 0.), 1.)), vec![]);
        let upright = Surface::plane(Point3::origin(), Vector3::x() * 2., Vector3::z() * 2.);
        let other = Trimmed::new(upright, Some(circle((1., 0.), 1.)), vec![]);
        let found = disk.find_intersection(&other, None).unwrap();
        assert_eq!(found.curves.len(), 1);
        assert!((length(&found) - 1.).abs() < 1e-6);
    }

    #[test]
    fn a_curve_along_a_trimming_curve_is_kept_and_ends_where_it_leaves_it() {
        let trimmed = Trimmed::new(floor(), Some(square()), vec![]);
        let found = trimmed.find_intersection(&wall(1.), None).unwrap();
        assert_eq!(found.curves.len(), 1);
        assert!((length(&found) - 2.).abs() < 1e-6);

        // along the edge of a hole as well
        let holed = Trimmed::new(floor(), None, vec![square()]);
        let found = holed.find_intersection(&wall(1.), None).unwrap();
        assert_eq!(found.try_join(1e-5).unwrap().len(), 1);
        assert!((length(&found) - 4.).abs() < 1e-6);
    }

    #[test]
    fn the_parts_of_a_curve_divided_at_a_seam_join_once_cut() {
        // the circle of radius 0.8 of the sphere, of which a disk keeps an arc: across the seam
        // of the sphere on one side, away from it on the other
        for x in [0.8, -0.8] {
            let center = Point3::new(x, 0., 0.6);
            let plane = Surface::plane(center, Vector3::x() * 2., Vector3::y() * 2.);
            let disk = Trimmed::new(plane, Some(circle((0., 0.), 1.)), vec![]);
            let found = sphere().find_intersection(&disk, None).unwrap();
            let joined = found.try_join(1e-5).unwrap();
            assert_eq!(joined.len(), 1);
            assert!(!joined[0].is_closed(Some(1e-5)));
            let expected = 0.8 * 4. * 0.625f64.asin();
            assert!((length(&found) - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn a_point_is_kept_only_in_the_regions() {
        let resting =
            Surface::try_sphere(&Point3::new(0., 0., 1.), &Vector3::z(), &Vector3::x(), 1.)
                .unwrap();
        let under = Trimmed::new(floor(), Some(circle((0., 0.), 1.)), vec![]);
        let found = resting.find_intersection(&under, None).unwrap();
        assert!(found.curves.is_empty());
        assert_eq!(found.points.len(), 1);

        let aside = Trimmed::new(floor(), Some(circle((1.5, 0.), 0.4)), vec![]);
        assert!(resting.find_intersection(&aside, None).unwrap().is_empty());
        let holed = Trimmed::new(floor(), None, vec![circle((0., 0.), 1.)]);
        assert!(resting.find_intersection(&holed, None).unwrap().is_empty());
    }

    #[test]
    fn a_range_of_a_curve_keeps_the_same_domain_on_both_surfaces() {
        let (a, b) = (sphere(), wall(0.3));
        let found = a.find_intersection(&b, None).unwrap();
        let curve = &found.curves[0];
        let (start, end) = curve.curve().knots_domain();
        let range = (start + (end - start) * 0.2, start + (end - start) * 0.7);
        let part = curve.try_trim_range(range).unwrap();
        assert_eq!(part.curve().knots_domain(), range);
        assert!(!part.is_closed());
        let whole = SurfaceSurfaceIntersection {
            curves: vec![part],
            points: vec![],
            overlaps: vec![],
        };
        assert_on_both(&whole, &a, &b);
        // all of the domain is the curve itself
        assert!(curve.try_trim_range((start, end)).is_ok());
        assert!(curve.try_trim_range((end, start)).is_err());
    }
}

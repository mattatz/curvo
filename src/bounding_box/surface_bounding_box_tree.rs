use std::borrow::Cow;

use nalgebra::{
    allocator::Allocator, Const, DefaultAllocator, DimName, DimNameDiff, DimNameSub, U1,
};

use crate::{
    misc::{FloatingPoint, Plane},
    split::{Split, SplitSurfaceOption},
    surface::{NurbsSurface, UVDirection},
};

use super::{
    is_winding, leaves_reaching_plane, middle_interior_knot, BoundingBox, BoundingBoxTree,
    WINDING_DIVISIONS,
};

/// A struct representing a bounding box tree with surface in D space.
#[derive(Clone)]
pub struct SurfaceBoundingBoxTree<'a, T: FloatingPoint, D: DimName>
where
    DefaultAllocator: Allocator<D>,
{
    surface: Cow<'a, NurbsSurface<T, D>>,
    tolerance: (T, T),
    direction: UVDirection,
}

impl<'a, T: FloatingPoint, D: DimName> SurfaceBoundingBoxTree<'a, T, D>
where
    D: DimNameSub<U1>,
    DefaultAllocator: Allocator<D>,
    DefaultAllocator: Allocator<DimNameDiff<D, U1>>,
{
    /// Create a new bounding box tree from a surface.
    pub fn new(
        surface: &'a NurbsSurface<T, D>,
        direction: UVDirection,
        tolerance: Option<(T, T)>,
    ) -> Self {
        let tol = tolerance.unwrap_or_else(|| {
            let (u, v) = surface.knots_domain_interval();
            let div = T::from_usize(64).unwrap();
            (u / div, v / div)
        });
        Self {
            surface: Cow::Borrowed(surface),
            tolerance: tol,
            direction,
        }
    }

    /// Create a new bounding box tree from a surface, divided down to one `divisions`-th of its
    /// domain in u and in v.
    pub fn with_divisions(
        surface: &'a NurbsSurface<T, D>,
        direction: UVDirection,
        divisions: usize,
    ) -> Self {
        let (u, v) = surface.knots_domain_interval();
        let divisions = T::from_usize(divisions).unwrap();
        Self::new(surface, direction, Some((u / divisions, v / divisions)))
    }

    /// The knot this node is divided at once it is as small as the tolerance.
    fn interior_knot(&self) -> Option<(T, UVDirection)> {
        let s = &self.surface;
        let u = middle_interior_knot(s.u_knots(), s.u_degree(), self.tolerance.0);
        let v = || middle_interior_knot(s.v_knots(), s.v_degree(), self.tolerance.1);
        u.map(|u| (u, UVDirection::U))
            .or_else(|| v().map(|v| (v, UVDirection::V)))
    }

    /// The two parts on either side of `at` in `direction`, to be divided along `next`.
    fn halves(
        &self,
        at: T,
        direction: UVDirection,
        next: UVDirection,
    ) -> anyhow::Result<(Self, Self)> {
        let (head, tail) = self
            .surface()
            .try_split(SplitSurfaceOption::new(at, direction))?;
        let half = |surface| Self {
            surface: Cow::Owned(surface),
            tolerance: self.tolerance,
            direction: next,
        };
        Ok((half(head), half(tail)))
    }

    /// The direction the surface turns too much along, if it does in either.
    fn winding_direction(&self) -> Option<UVDirection> {
        let interval = self.surface.knots_domain_interval();
        let divisions = T::from_usize(WINDING_DIVISIONS).unwrap();
        let points = self.surface.control_points();
        let columns = points.first().map_or(0, |row| row.len());
        let u = interval.0 * divisions > self.tolerance.0
            && (0..columns).any(|j| is_winding(points.iter().map(|row| &row[j])));
        let v = || {
            interval.1 * divisions > self.tolerance.1
                && points.iter().any(|row| is_winding(row.iter()))
        };
        if u {
            Some(UVDirection::U)
        } else {
            v().then_some(UVDirection::V)
        }
    }

    pub fn surface(&self) -> &NurbsSurface<T, D> {
        self.surface.as_ref()
    }

    pub fn surface_owned(self) -> NurbsSurface<T, D> {
        self.surface.into_owned()
    }
}

impl<T: FloatingPoint, D: DimName> BoundingBoxTree<T, D> for SurfaceBoundingBoxTree<'_, T, D>
where
    D: DimNameSub<U1>,
    DefaultAllocator: Allocator<D>,
    DefaultAllocator: Allocator<DimNameDiff<D, U1>>,
{
    /// Check if the surface is dividable or not: until it is as small as the tolerance, is a
    /// single span in u and in v and hardly turns. However small, a patch that turns back and
    /// forth may meet something several times.
    fn is_dividable(&self) -> bool {
        let interval = self.surface.knots_domain_interval();
        let (utol, vtol) = self.tolerance;
        interval.0 > utol
            || interval.1 > vtol
            || self.interior_knot().is_some()
            || self.winding_direction().is_some()
    }

    /// Try to divide the surface into two parts.
    fn try_divide(&self) -> anyhow::Result<(Self, Self)> {
        let interval = self.surface.knots_domain_interval();
        let is_small = interval.0 <= self.tolerance.0 && interval.1 <= self.tolerance.1;
        if let Some((knot, direction)) = is_small.then(|| self.interior_knot()).flatten() {
            return self.halves(knot, direction, self.direction);
        }

        let winding = is_small.then(|| self.winding_direction()).flatten();
        let direction = winding.unwrap_or(self.direction);
        let (start, end) = self.surface.knots_domain_at(direction);
        let middle = (start + end) * T::from_f64(0.5).unwrap();
        self.halves(middle, direction, direction.opposite())
    }

    /// Get the bounding box of the surface.
    fn bounding_box(&self) -> BoundingBox<T, DimNameDiff<D, U1>> {
        self.surface.as_ref().into()
    }
}

impl<'a, T: FloatingPoint> SurfaceBoundingBoxTree<'a, T, Const<4>> {
    /// Recursively traverse all leaf nodes from a bounding box tree that intersect the plane
    pub fn traverse_leaf_nodes_with_plane(&self, plane: &Plane<T>) -> Vec<Self> {
        leaves_reaching_plane(self.clone(), plane, T::zero())
    }
}

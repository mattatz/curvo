use itertools::Itertools;
use nalgebra::{
    allocator::Allocator, Const, DefaultAllocator, DimName, DimNameDiff, DimNameSub, OPoint, U1,
};

use crate::{
    bounding_box::BoundingBox,
    curve::nurbs_curve::dehomogenize,
    knot::KnotVector,
    misc::{FloatingPoint, Plane},
};

/// A trait representing a bounding box tree.
pub trait BoundingBoxTree<T: FloatingPoint, D: DimName>: Clone
where
    D: DimNameSub<U1>,
    DefaultAllocator: Allocator<D>,
    DefaultAllocator: Allocator<DimNameDiff<D, U1>>,
    Self: Sized,
{
    fn is_dividable(&self) -> bool;
    fn try_divide(&self) -> anyhow::Result<(Self, Self)>;
    fn bounding_box(&self) -> BoundingBox<T, DimNameDiff<D, U1>>;
}

/// Collect the leaves of a bounding box tree in 3D that reach within `tolerance` of a plane: those
/// whose bounding box is not all further than that on one side of it. With a tolerance, a curve
/// or a surface that ends on the plane or touches it is not left out.
pub fn leaves_reaching_plane<T, N>(tree: N, plane: &Plane<T>, tolerance: T) -> Vec<N>
where
    T: FloatingPoint,
    N: BoundingBoxTree<T, Const<4>>,
{
    let corners = tree.bounding_box().corners();
    let distances = || corners.iter().map(|corner| plane.signed_distance(corner));
    let above = distances().any(|d| d >= -tolerance);
    let below = distances().any(|d| d <= tolerance);
    if !above || !below {
        // all on one side of the plane
        return vec![];
    }

    if tree.is_dividable() {
        if let Ok((left, right)) = tree.try_divide() {
            let mut leaves = leaves_reaching_plane(left, plane, tolerance);
            leaves.extend(leaves_reaching_plane(right, plane, tolerance));
            return leaves;
        }
    }
    vec![tree]
}

/// The middle one of the knots inside the domain of `knots`, if there is any, where a node that
/// is as small as the `tolerance` of its tree is divided into its spans.
///
/// A knot next to an end of the domain, closer than a rounding error of the tolerance, is taken
/// to be at that end: it leaves nothing on the other side to divide from.
pub(super) fn middle_interior_knot<T: FloatingPoint>(
    knots: &KnotVector<T>,
    degree: usize,
    tolerance: T,
) -> Option<T> {
    let (start, end) = knots.domain(degree);
    let gap = tolerance * T::default_epsilon().sqrt();
    let knots = knots.as_slice();
    let first = knots.partition_point(|knot| *knot <= start + gap);
    let last = knots.partition_point(|knot| *knot < end - gap);
    (first < last).then(|| knots[(first + last) / 2])
}

/// Whether a polygon through homogeneous control points turns by more than an eighth of a turn
/// in all, and with it possibly the geometry it controls, which turns by no more than that.
///
/// Geometry that turns back and forth within a node may meet something there several times.
pub(super) fn is_winding<'a, T: FloatingPoint, D>(
    control_points: impl Iterator<Item = &'a OPoint<T, D>>,
) -> bool
where
    D: DimName + DimNameSub<U1>,
    DefaultAllocator: Allocator<D>,
    DefaultAllocator: Allocator<DimNameDiff<D, U1>>,
{
    let turn: T = control_points
        .filter_map(dehomogenize)
        .tuple_windows()
        .map(|(a, b)| b - a)
        // points in the same place, at the pole of a sphere for one, are no leg of the polygon
        .filter(|leg| leg.norm_squared() > T::zero())
        .tuple_windows()
        .map(|(a, b)| a.angle(&b))
        .fold(T::zero(), |a, b| a + b);
    turn > T::frac_pi_4()
}

/// How many times smaller than the tolerance of its tree a node that is winding is divided. A
/// cusp turns by as much however small the node around it is.
pub(super) const WINDING_DIVISIONS: usize = 16;

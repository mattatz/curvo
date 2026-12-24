use nalgebra::{Vector3, Vector4};

use super::evaluate::BezierSurface;

/// The start and the end of a parameter.
pub(super) type Range = (f64, f64);

/// The cone all the normals of a patch are in, given as its axis and half its angle.
#[derive(Clone, Copy, Debug)]
pub(super) struct NormalCone {
    pub axis: Vector3<f64>,
    pub angle: f64,
}

/// A Bezier patch, by its homogeneous control points and by those points in space.
struct Patch {
    /// The number of control points along u and along v.
    count: (usize, usize),
    /// The control points, those along v next to each other.
    net: Vec<Vector4<f64>>,
    points: Vec<Vector3<f64>>,
    /// The size of the span of the surface this is a part of.
    span_size: f64,
    /// `None` where the normals are not within a quarter turn of each other.
    cone: Option<NormalCone>,
}

enum Kind {
    /// Several spans, which are the two halves of this node.
    Group,
    Patch(Patch),
}

/// A part of a surface: some of its spans, a span, or a part of one.
pub(super) struct Node {
    /// The parameters of this part, in u and in v.
    pub range: [Range; 2],
    min: Vector3<f64>,
    max: Vector3<f64>,
    children: Option<(usize, usize)>,
    kind: Kind,
}

impl Node {
    fn new(range: [Range; 2], points: &[Vector3<f64>], kind: Kind) -> Self {
        let (min, max) = points.iter().fold((points[0], points[0]), |(min, max), p| {
            (min.inf(p), max.sup(p))
        });
        Self {
            range,
            min,
            max,
            children: None,
            kind,
        }
    }

    pub fn size(&self) -> f64 {
        (self.max - self.min).norm()
    }

    /// The size of the span this is a part of, or `None` for several spans.
    pub fn span_size(&self) -> Option<f64> {
        match &self.kind {
            Kind::Group => None,
            Kind::Patch(patch) => Some(patch.span_size),
        }
    }

    pub fn cone(&self) -> Option<NormalCone> {
        match &self.kind {
            Kind::Group => None,
            Kind::Patch(patch) => patch.cone,
        }
    }

    pub fn middle(&self) -> (f64, f64) {
        let [u, v] = self.range;
        ((u.0 + u.1) * 0.5, (v.0 + v.1) * 0.5)
    }

    /// Whether a plane shows the two to be more than `tolerance` apart.
    pub fn is_apart(&self, other: &Self, tolerance: f64) -> bool {
        if (0..3).any(|i| {
            self.min[i] > other.max[i] + tolerance || other.min[i] > self.max[i] + tolerance
        }) {
            return true;
        }
        let (Kind::Patch(a), Kind::Patch(b)) = (&self.kind, &other.kind) else {
            return false;
        };
        // The box around a slanted patch is a lot thicker than the patch is along its normal.
        let apart_along = |axis: &Vector3<f64>| {
            let extent = |points: &[Vector3<f64>]| {
                points
                    .iter()
                    .map(|p| p.dot(axis))
                    .fold((f64::MAX, f64::MIN), |(min, max), d| {
                        (min.min(d), max.max(d))
                    })
            };
            let (a, b) = (extent(&a.points), extent(&b.points));
            a.0 > b.1 + tolerance || b.0 > a.1 + tolerance
        };
        a.cone.is_some_and(|cone| apart_along(&cone.axis))
            || b.cone.is_some_and(|cone| apart_along(&cone.axis))
    }
}

/// The parts of a surface, divided on demand and at most once each.
pub(super) struct Patches {
    pub nodes: Vec<Node>,
}

impl Patches {
    /// The parts of `surface`, all of it at index 0.
    pub fn new(surface: &BezierSurface) -> Self {
        let mut this = Self { nodes: vec![] };
        let range = [
            (0, surface.u_breaks.len() - 1),
            (0, surface.v_breaks.len() - 1),
        ];
        this.group(surface, range);
        this
    }

    /// Add the node of the spans in `range` and the nodes under it, and return its index.
    fn group(&mut self, surface: &BezierSurface, [u, v]: [(usize, usize); 2]) -> usize {
        let domain = [
            (surface.u_breaks[u.0], surface.u_breaks[u.1]),
            (surface.v_breaks[v.0], surface.v_breaks[v.1]),
        ];
        let index = self.nodes.len();
        let (nu, nv) = (u.1 - u.0, v.1 - v.0);
        if nu == 1 && nv == 1 {
            let net = surface.net(u.0, v.0).to_vec();
            self.nodes
                .push(patch_node(domain, surface.count, net, None));
            return index;
        }

        self.nodes
            .push(Node::new(domain, &[Vector3::zeros()], Kind::Group));
        let halves = if nu >= nv {
            let middle = (u.0 + u.1) / 2;
            [[(u.0, middle), v], [(middle, u.1), v]]
        } else {
            let middle = (v.0 + v.1) / 2;
            [[u, (v.0, middle)], [u, (middle, v.1)]]
        };
        let [a, b] = halves.map(|half| self.group(surface, half));
        let (min, max) = {
            let (a, b) = (&self.nodes[a], &self.nodes[b]);
            (a.min.inf(&b.min), a.max.sup(&b.max))
        };
        let node = &mut self.nodes[index];
        (node.min, node.max, node.children) = (min, max, Some((a, b)));
        index
    }

    /// The two halves of the node at `index`, along the direction it is longer in.
    pub fn halves(&mut self, index: usize) -> (usize, usize) {
        let node = &self.nodes[index];
        if let Some(children) = node.children {
            return children;
        }
        let Kind::Patch(patch) = &node.kind else {
            unreachable!("a group is made with its halves");
        };

        let (nu, nv) = patch.count;
        let length = |step: usize, starts: &mut dyn Iterator<Item = usize>, count: usize| {
            starts
                .map(|start| {
                    (1..count)
                        .map(|i| {
                            let at = |i: usize| patch.points[start + i * step];
                            (at(i) - at(i - 1)).norm()
                        })
                        .sum::<f64>()
                })
                .fold(0., f64::max)
        };
        let along_u = length(nv, &mut (0..nv), nu) >= length(1, &mut (0..nu).map(|i| i * nv), nv);
        let (mut head, mut tail) = (patch.net.clone(), patch.net.clone());
        if along_u {
            for j in 0..nv {
                halve(&mut head, &mut tail, j, nv, nu);
            }
        } else {
            for i in 0..nu {
                halve(&mut head, &mut tail, i * nv, 1, nv);
            }
        }
        let [u, v] = node.range;
        let (um, vm) = node.middle();
        let (head_range, tail_range) = if along_u {
            ([(u.0, um), v], [(um, u.1), v])
        } else {
            ([u, (v.0, vm)], [u, (vm, v.1)])
        };
        let (count, span_size) = (patch.count, Some(patch.span_size));
        let first = self.nodes.len();
        self.nodes
            .push(patch_node(head_range, count, head, span_size));
        self.nodes
            .push(patch_node(tail_range, count, tail, span_size));
        self.nodes[index].children = Some((first, first + 1));
        (first, first + 1)
    }
}

fn patch_node(
    range: [Range; 2],
    count: (usize, usize),
    net: Vec<Vector4<f64>>,
    span_size: Option<f64>,
) -> Node {
    let points: Vec<_> = net.iter().map(|p| p.xyz() / p.w).collect();
    let cone = normal_cone(count, &net, &points);
    let patch = Patch {
        count,
        net,
        points: vec![],
        span_size: 0.,
        cone,
    };
    let mut node = Node::new(range, &points, Kind::Patch(patch));
    let size = node.size();
    if let Kind::Patch(patch) = &mut node.kind {
        patch.points = points;
        patch.span_size = span_size.unwrap_or(size);
    }
    node
}

/// The cone of the normals of a patch: they are a mean of the cross products of the legs of its
/// control polygons along u and those along v.
fn normal_cone(
    (nu, nv): (usize, usize),
    net: &[Vector4<f64>],
    points: &[Vector3<f64>],
) -> Option<NormalCone> {
    let legs = |step: usize, starts: &mut dyn Iterator<Item = usize>| -> (Vec<Vector3<f64>>, f64) {
        let mut legs = Vec::with_capacity(points.len());
        legs.extend(starts.map(|i| points[i + step] - points[i]));
        let longest = legs.iter().map(|leg| leg.norm()).fold(0., f64::max);
        // points in the same place, at the pole of a sphere for one, are no leg
        legs.retain_mut(|leg| leg.normalize_mut() > longest * 1e-9);
        (legs, longest)
    };
    let (along_u, longest_u) = legs(nv, &mut (0..(nu - 1) * nv));
    let (along_v, longest_v) = legs(1, &mut (0..nu * nv).filter(|i| i % nv != nv - 1));

    let length_u = longest_u * (nu - 1) as f64;
    let length_v = longest_v * (nv - 1) as f64;
    let mut normals = Vec::with_capacity(along_u.len() * along_v.len());
    for u in &along_u {
        normals.extend(
            along_v
                .iter()
                .filter_map(|v| u.cross(v).try_normalize(1e-9)),
        );
    }
    let axis = normals
        .iter()
        .sum::<Vector3<f64>>()
        .try_normalize(1e-9 * normals.len() as f64)?;
    let cos = normals.iter().map(|n| n.dot(&axis)).fold(1., f64::min);

    // The legs bound the derivatives of a patch whose weights are all the same. Where they differ,
    // the derivative along one direction takes in as much of the extent along the other. That
    // vanishes as the patch is divided, with how much the weights differ.
    let (min, max) = net.iter().fold((f64::MAX, f64::MIN), |(min, max), p| {
        (min.min(p.w), max.max(p.w))
    });
    let slant = match max / min - 1. {
        differ if differ > 1e-12 => differ * (length_u / length_v + length_v / length_u),
        _ => 0.,
    };
    let angle = cos.acos() + slant;
    (angle < std::f64::consts::FRAC_PI_2).then_some(NormalCone { axis, angle })
}

/// Divide the Bezier curve of the `count` control points from `start`, `step` apart, in half.
/// Both `head` and `tail` hold its control points, and are left with those of the halves.
fn halve(
    head: &mut [Vector4<f64>],
    tail: &mut [Vector4<f64>],
    start: usize,
    step: usize,
    count: usize,
) {
    for level in 1..count {
        for i in 0..count - level {
            let at = start + i * step;
            tail[at] = (tail[at] + tail[at + step]) * 0.5;
        }
        head[start + level * step] = tail[start];
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::Point3;

    use super::{super::evaluate::tests::surface, *};

    #[test]
    fn the_corners_of_every_part_are_on_the_surface_and_its_normals_in_the_cone() {
        let surface = surface();
        let mut patches = Patches::new(&BezierSurface::new(&surface).unwrap());
        let mut index = 0;
        while index < 200 {
            let node = &patches.nodes[index];
            if let Kind::Patch(patch) = &node.kind {
                let (nu, nv) = patch.count;
                let [u, v] = node.range;
                for (i, u) in [(0, u.0), (nu - 1, u.1)] {
                    for (j, v) in [(0, v.0), (nv - 1, v.1)] {
                        let corner = Point3::from(patch.points[i * nv + j]);
                        assert!((corner - surface.point_at(u, v)).norm() < 1e-12);
                    }
                }
                if let Some(cone) = patch.cone {
                    for i in 0..=4 {
                        for j in 0..=4 {
                            // short of the end, where the surface has a crease
                            let u = u.0 + (u.1 - u.0) * i as f64 / 4.001;
                            let v = v.0 + (v.1 - v.0) * j as f64 / 4.001;
                            let normal = surface.normal_at(u, v);
                            assert!(normal.angle(&cone.axis) <= cone.angle + 1e-6);
                        }
                    }
                }
            }
            patches.halves(index);
            index += 1;
        }
    }
}

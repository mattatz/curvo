use nalgebra::{Vector3, Vector4};

use crate::surface::NurbsSurface3D;

/// The highest degree a surface may have to be intersected.
const MAX_DEGREE: usize = 31;

/// A surface as the Bezier patches it is made of, one for each of its spans. It evaluates many
/// times to find an intersection, which takes no memory this way and less time.
pub(super) struct BezierSurface {
    /// The number of control points of a patch along u and along v.
    pub count: (usize, usize),
    /// Where the spans start and end.
    pub u_breaks: Vec<f64>,
    pub v_breaks: Vec<f64>,
    /// The homogeneous control points, patch by patch.
    nets: Vec<Vector4<f64>>,
}

/// The basis functions of a degree and their derivatives.
///
/// `N` is the most functions there may be: the few of a usual degree take less time to clear.
struct Basis<const N: usize>([[f64; N]; 3]);

impl<const N: usize> Basis<N> {
    /// At `x` in the span from `start` to `end`, with derivatives up to `order`, 2 at most.
    fn new(count: usize, (start, end): (f64, f64), x: f64, order: usize) -> Self {
        let length = end - start;
        let t = (x - start) / length;
        let s = 1. - t;
        let degree = count - 1;
        let mut values = [[0.; N]; 3];
        let [value, first, second] = &mut values;
        value[0] = 1.;
        for n in 1..=degree {
            // `value` is of the degree n - 1
            if order >= 2 && n + 1 == degree {
                let factor = (degree * n) as f64 / (length * length);
                for i in 0..=degree {
                    let before = if i >= 2 { value[i - 2] } else { 0. };
                    let middle = if i >= 1 && i <= n { value[i - 1] } else { 0. };
                    let after = if i < n { value[i] } else { 0. };
                    second[i] = (before - 2. * middle + after) * factor;
                }
            }
            if order >= 1 && n == degree {
                let factor = degree as f64 / length;
                for i in 0..=degree {
                    let before = if i >= 1 { value[i - 1] } else { 0. };
                    let after = if i < n { value[i] } else { 0. };
                    first[i] = (before - after) * factor;
                }
            }
            for i in (0..=n).rev() {
                let before = if i >= 1 { value[i - 1] } else { 0. };
                let after = if i < n { value[i] } else { 0. };
                value[i] = before * t + after * s;
            }
        }
        Self(values)
    }
}

/// The point of a surface and its derivatives.
pub(super) struct Derivatives {
    pub point: Vector3<f64>,
    pub u: Vector3<f64>,
    pub v: Vector3<f64>,
    pub uu: Vector3<f64>,
    pub uv: Vector3<f64>,
    pub vv: Vector3<f64>,
}

impl BezierSurface {
    pub fn new(surface: &NurbsSurface3D<f64>) -> anyhow::Result<Self> {
        let (degree_u, degree_v) = (surface.u_degree(), surface.v_degree());
        anyhow::ensure!(
            degree_u.max(degree_v) <= MAX_DEGREE && degree_u.min(degree_v) >= 1,
            "A surface of degree {degree_u} and {degree_v} cannot be intersected"
        );
        let rows = surface.control_points();
        anyhow::ensure!(
            rows.iter().flatten().all(|p| p.w > 0.),
            "The weights of a surface to intersect have to be positive"
        );
        let (u_knots, v_knots) = (surface.u_knots().as_slice(), surface.v_knots().as_slice());
        let (u_breaks, v_breaks) = (breaks(u_knots, degree_u), breaks(v_knots, degree_v));
        anyhow::ensure!(
            u_breaks.len() > 1 && v_breaks.len() > 1,
            "The domain of the surface is empty"
        );

        // Bezier along u for every column, then along v for every row of what that gives
        let columns: Vec<_> = (0..rows[0].len())
            .map(|j| {
                let column: Vec<_> = rows.iter().map(|row| row[j].coords).collect();
                to_bezier(u_knots, degree_u, &column)
            })
            .collect();
        let count = (degree_u + 1, degree_v + 1);
        let (u_spans, v_spans) = (u_breaks.len() - 1, v_breaks.len() - 1);
        let mut nets = Vec::with_capacity(u_spans * v_spans * count.0 * count.1);
        for iu in 0..u_spans {
            let strip: Vec<_> = (0..count.0)
                .map(|i| {
                    let row: Vec<_> = columns.iter().map(|c| c[iu * count.0 + i]).collect();
                    to_bezier(v_knots, degree_v, &row)
                })
                .collect();
            for iv in 0..v_spans {
                for row in &strip {
                    nets.extend_from_slice(&row[iv * count.1..(iv + 1) * count.1]);
                }
            }
        }
        Ok(Self {
            count,
            u_breaks,
            v_breaks,
            nets,
        })
    }

    /// The control points of the patch of a span, those along v next to each other.
    pub fn net(&self, iu: usize, iv: usize) -> &[Vector4<f64>] {
        let size = self.count.0 * self.count.1;
        let start = (iu * (self.v_breaks.len() - 1) + iv) * size;
        &self.nets[start..start + size]
    }

    fn evaluate(&self, u: f64, v: f64, order: usize) -> [Vector4<f64>; 6] {
        match self.count.0.max(self.count.1) {
            0..=4 => self.evaluate_within::<4>(u, v, order),
            5..=8 => self.evaluate_within::<8>(u, v, order),
            _ => self.evaluate_within::<{ MAX_DEGREE + 1 }>(u, v, order),
        }
    }

    #[inline]
    fn evaluate_within<const N: usize>(&self, u: f64, v: f64, order: usize) -> [Vector4<f64>; 6] {
        let (iu, iv) = (span(&self.u_breaks, u), span(&self.v_breaks, v));
        let (nu, nv) = self.count;
        let bu = Basis::<N>::new(nu, (self.u_breaks[iu], self.u_breaks[iu + 1]), u, order).0;
        let bv = Basis::<N>::new(nv, (self.v_breaks[iv], self.v_breaks[iv + 1]), v, order).0;
        let mut sums = [Vector4::zeros(); 6];
        for (i, row) in self.net(iu, iv).chunks_exact(nv).enumerate() {
            let mut along = [Vector4::zeros(); 3];
            for (k, sum) in along.iter_mut().enumerate().take(order + 1) {
                for (point, b) in row.iter().zip(&bv[k]) {
                    *sum += point * *b;
                }
            }
            sums[0] += along[0] * bu[0][i];
            if order >= 1 {
                sums[1] += along[0] * bu[1][i];
                sums[2] += along[1] * bu[0][i];
            }
            if order >= 2 {
                sums[3] += along[0] * bu[2][i];
                sums[4] += along[1] * bu[1][i];
                sums[5] += along[2] * bu[0][i];
            }
        }
        sums
    }

    pub fn point(&self, u: f64, v: f64) -> Vector3<f64> {
        let p = self.evaluate(u, v, 0)[0];
        p.xyz() / p.w
    }

    /// The point and the first derivatives in u and in v.
    pub fn tangents(&self, u: f64, v: f64) -> [Vector3<f64>; 3] {
        let [p, du, dv, ..] = self.evaluate(u, v, 1);
        let point = p.xyz() / p.w;
        [
            point,
            (du.xyz() - point * du.w) / p.w,
            (dv.xyz() - point * dv.w) / p.w,
        ]
    }

    /// The derivatives up to the second ones.
    pub fn derivatives(&self, u: f64, v: f64) -> Derivatives {
        let [p, du, dv, duu, duv, dvv] = self.evaluate(u, v, 2);
        let point = p.xyz() / p.w;
        let u = (du.xyz() - point * du.w) / p.w;
        let v = (dv.xyz() - point * dv.w) / p.w;
        Derivatives {
            point,
            u,
            v,
            uu: (duu.xyz() - u * (2. * du.w) - point * duu.w) / p.w,
            uv: (duv.xyz() - v * du.w - u * dv.w - point * duv.w) / p.w,
            vv: (dvv.xyz() - v * (2. * dv.w) - point * dvv.w) / p.w,
        }
    }
}

/// The span a parameter is in. Out of the domain it is the first or the last one, which goes on.
fn span(breaks: &[f64], x: f64) -> usize {
    breaks[1..breaks.len() - 1].partition_point(|b| *b <= x)
}

/// Where the spans of a knot vector that are not empty start and end.
fn breaks(knots: &[f64], degree: usize) -> Vec<f64> {
    let mut breaks = knots[degree..knots.len() - degree].to_vec();
    breaks.dedup();
    breaks
}

/// The control points of the Bezier curves a B-spline curve is made of, one after the other, by
/// blossoming.
fn to_bezier(knots: &[f64], degree: usize, points: &[Vector4<f64>]) -> Vec<Vector4<f64>> {
    let mut bezier = vec![];
    let mut work = vec![Vector4::zeros(); degree + 1];
    for k in degree..knots.len() - degree - 1 {
        let (start, end) = (knots[k], knots[k + 1]);
        if start >= end {
            continue;
        }
        for i in 0..=degree {
            // the blossom at `degree - i` times the start of the span and `i` times its end
            work.copy_from_slice(&points[k - degree..=k]);
            for level in 1..=degree {
                let t = if level <= i { end } else { start };
                for j in (level..=degree).rev() {
                    let (k0, k1) = (knots[k + j - degree], knots[k + 1 + j - level]);
                    let alpha = (t - k0) / (k1 - k0);
                    work[j] = work[j - 1] * (1. - alpha) + work[j] * alpha;
                }
            }
            bezier.push(work[degree]);
        }
    }
    bezier
}

#[cfg(test)]
pub(super) mod tests {
    use nalgebra::Point4;

    use super::*;

    /// Rational, of a different degree in u and in v, with a repeated interior knot, and knots
    /// that are not clamped in u.
    pub fn surface() -> NurbsSurface3D<f64> {
        let u_knots = vec![-1., -0.5, 0., 1., 2., 2., 3., 4., 4.5];
        let v_knots = vec![0., 0., 0., 0., 1., 3., 3., 3., 3.];
        let points = (0..6)
            .map(|i| {
                (0..5)
                    .map(|j| {
                        let (x, y) = (i as f64, j as f64);
                        let w = 1. + 0.2 * (x - y).sin();
                        Point4::new(x * w, y * w, (x * 0.9).sin() * (y * 0.8).cos() * w, w)
                    })
                    .collect()
            })
            .collect();
        NurbsSurface3D::new(2, 3, u_knots, v_knots, points)
    }

    #[test]
    fn it_evaluates_as_the_surface_does() {
        let surface = surface();
        let bezier = BezierSurface::new(&surface).unwrap();
        let ((u0, u1), (v0, v1)) = surface.knots_domain();
        for i in 0..=23 {
            for j in 0..=23 {
                let u = u0 + (u1 - u0) * i as f64 / 23.;
                let v = v0 + (v1 - v0) * j as f64 / 23.;
                let expected = surface.rational_derivatives(u, v, 2);
                let d = bezier.derivatives(u, v);
                let [point, du, dv] = bezier.tangents(u, v);
                for (found, expected) in [
                    (bezier.point(u, v), expected[0][0]),
                    (point, expected[0][0]),
                    (du, expected[1][0]),
                    (dv, expected[0][1]),
                    (d.point, expected[0][0]),
                    (d.u, expected[1][0]),
                    (d.v, expected[0][1]),
                    (d.uu, expected[2][0]),
                    (d.uv, expected[1][1]),
                    (d.vv, expected[0][2]),
                ] {
                    assert!((found - expected).norm() < 1e-11);
                }
            }
        }
    }
}

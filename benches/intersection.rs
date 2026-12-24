//! Intersection benchmarks: two curves that cross several times, and a surface with a curve that
//! goes through it again and again, and two surfaces that cross along several curves.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};
use curvo::prelude::*;
use nalgebra::{Point3, Rotation3, Vector3};

mod common;
use common::{bicubic, piercing, wave};

fn intersections(c: &mut Criterion) {
    let (wave_a, wave_b) = (wave(0.), wave(1.3));
    c.bench_function("curve/find_intersection/cubic", |b| {
        b.iter(|| black_box(wave_a.find_intersection(&wave_b, None).unwrap()))
    });

    let (surface, piercing) = (bicubic(), piercing());
    c.bench_function("surface/find_intersection/bicubic", |b| {
        b.iter(|| black_box(surface.find_intersection(&piercing, None).unwrap()))
    });

    let turn = Rotation3::from_axis_angle(&Vector3::x_axis(), 0.2);
    let turned = surface.transformed(&turn.to_homogeneous());
    c.bench_function("surface/find_intersection/bicubic x bicubic", |b| {
        b.iter(|| black_box(surface.find_intersection(&turned, None).unwrap()))
    });

    let sphere = |x: f64| {
        let center = Point3::new(x, 0.2, 0.1);
        NurbsSurface3D::try_sphere(&center, &Vector3::z(), &Vector3::x(), 1.).unwrap()
    };
    let (sphere_a, sphere_b) = (sphere(0.), sphere(0.7));
    c.bench_function("surface/find_intersection/sphere x sphere", |b| {
        b.iter(|| black_box(sphere_a.find_intersection(&sphere_b, None).unwrap()))
    });
}

criterion_group!(benches, intersections);
criterion_main!(benches);

use bevy::dev_tools::infinite_grid::{InfiniteGrid, InfiniteGridPlugin, InfiniteGridSettings};
use bevy::{color::palettes::css::TOMATO, prelude::*, window::WindowResolution};
use bevy_normal_material::{plugin::NormalMaterialPlugin, prelude::NormalMaterial};
use bevy_panorbit_camera::{PanOrbitCamera, PanOrbitCameraPlugin};
use itertools::Itertools;
use nalgebra::{Matrix4, Point3, Point4, Vector3};
use rand::RngExt;
use std::f64::consts::TAU;

use curvo::prelude::*;

mod materials;
mod misc;

use materials::*;
use misc::surface_2_mesh;

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                resolution: WindowResolution::new(640, 480),
                ..Default::default()
            }),
            ..Default::default()
        }))
        .add_plugins(NormalMaterialPlugin)
        .add_plugins(LineMaterialPlugin)
        .add_plugins(InfiniteGridPlugin)
        .add_plugins(PanOrbitCameraPlugin)
        .add_plugins(AppPlugin)
        .run();
}
struct AppPlugin;

impl Plugin for AppPlugin {
    fn build(&self, app: &mut bevy::prelude::App) {
        app.add_systems(Startup, setup)
            .add_systems(Update, (animate, draw_intersection).chain());
    }
}

#[derive(Component)]
struct FreeForm(NurbsSurface3D<f64>);

#[derive(Component)]
struct Torus(NurbsSurface3D<f64>);

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut normal_materials: ResMut<Assets<NormalMaterial>>,
    mut gizmos: ResMut<GizmoConfigStore>,
) {
    // the curves are on the surfaces: draw them in front
    gizmos.config_mut::<DefaultGizmoConfigGroup>().0.depth_bias = -1.;

    let material = normal_materials.add(NormalMaterial {
        opacity: 0.35,
        cull_mode: None,
        alpha_mode: AlphaMode::Blend,
        ..Default::default()
    });

    // a bicubic surface through random heights
    let degree = 3;
    let n: usize = 8;
    let knots = KnotVector::uniform(n + 1 - degree, degree);
    let half = (n - 1) as f64 / 2.;
    let mut rng: rand::rngs::StdRng = rand::SeedableRng::from_seed([0; 32]);
    let points = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let y = (rng.random::<f64>() - 0.5) * 3.;
                    Point4::new(i as f64 - half, y, j as f64 - half, 1.)
                })
                .collect_vec()
        })
        .collect_vec();
    let free_form = NurbsSurface3D::new(degree, degree, knots.to_vec(), knots.to_vec(), points);
    commands.spawn((
        Mesh3d(meshes.add(surface_2_mesh(&free_form, None))),
        MeshMaterial3d(material.clone()),
        FreeForm(free_form),
    ));

    let torus = NurbsSurface3D::try_torus(
        &Point3::origin(),
        &Vector3::x(),
        &Vector3::y(),
        1.5,
        0.5,
        (0., TAU),
        (0., TAU),
    )
    .unwrap();
    commands.spawn((
        Mesh3d(meshes.add(surface_2_mesh(&torus, None))),
        MeshMaterial3d(material),
        Torus(torus),
    ));

    commands.spawn((
        Transform::from_translation(Vec3::new(4., 4., 4.)).looking_at(Vec3::ZERO, Vec3::Y),
        PanOrbitCamera::default(),
    ));
    commands.spawn((
        InfiniteGrid,
        InfiniteGridSettings {
            x_axis_color: Color::BLACK,
            z_axis_color: Color::BLACK,
            ..Default::default()
        },
    ));
}

fn animate(time: Res<Time>, mut torus: Query<&mut Transform, With<Torus>>) {
    let elapsed = time.elapsed_secs();
    for mut transform in torus.iter_mut() {
        transform.translation = Vec3::new(elapsed.cos(), 0., elapsed.sin());
        transform.rotate_local_x(time.delta_secs() * 0.5);
    }
}

fn draw_intersection(
    free_form: Single<(&FreeForm, &Transform)>,
    torus: Single<(&Torus, &Transform)>,
    mut gizmos: Gizmos,
) {
    let transformed = |surface: &NurbsSurface3D<f64>, transform: &Transform| {
        surface.transformed(&Matrix4::from(transform.to_matrix()).cast::<f64>())
    };
    let free_form = transformed(&free_form.0 .0, free_form.1);
    let torus = transformed(&torus.0 .0, torus.1);

    let intersection = match free_form.find_intersection(&torus, None) {
        Ok(intersection) => intersection,
        Err(e) => {
            warn!("failed to intersect the surfaces: {e}");
            return;
        }
    };
    for curve in &intersection.curves {
        // the surfaces touch along a tangential curve, instead of crossing
        let color = if curve.is_tangential() {
            Color::from(TOMATO)
        } else {
            Color::WHITE
        };
        let points = curve.curve().tessellate(Some(1e-8));
        gizmos.linestrip(points.iter().map(|p| Vec3::from(p.cast::<f32>())), color);
    }
    for point in &intersection.points {
        gizmos.sphere(Vec3::from(point.a().0.cast::<f32>()), 0.025, TOMATO);
    }
}

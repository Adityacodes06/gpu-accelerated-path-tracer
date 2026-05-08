// Scene builder: Cornell box with GGX metal sphere, glass sphere, and area light.

use crate::gpu_types::{GpuMaterial, GpuTriangle};
use std::f32::consts::PI;

/// Material type constants
pub const MAT_DIFFUSE: u32 = 0;
pub const MAT_METAL: u32 = 1;
pub const MAT_DIELECTRIC: u32 = 2;
pub const MAT_EMISSIVE: u32 = 3;

pub struct Scene {
    pub triangles: Vec<GpuTriangle>,
    pub materials: Vec<GpuMaterial>,
    pub light_indices: Vec<u32>, // indices of emissive triangles
}

impl Scene {
    /// Build the default Cornell box scene.
    pub fn cornell_box() -> Self {
        let mut triangles = Vec::new();
        let mut materials = Vec::new();
        let mut light_indices = Vec::new();

        // --- Materials ---
        // 0: White diffuse (floor, ceiling, back wall)
        materials.push(GpuMaterial {
            albedo: [0.73, 0.73, 0.73],
            material_type: MAT_DIFFUSE,
            emission: [0.0; 3],
            roughness: 1.0,
            metallic: 0.0,
            ior: 1.0,
            _pad0: 0.0,
            _pad1: 0.0,
        });
        // 1: Red diffuse (left wall)
        materials.push(GpuMaterial {
            albedo: [0.65, 0.05, 0.05],
            material_type: MAT_DIFFUSE,
            emission: [0.0; 3],
            roughness: 1.0,
            metallic: 0.0,
            ior: 1.0,
            _pad0: 0.0,
            _pad1: 0.0,
        });
        // 2: Green diffuse (right wall)
        materials.push(GpuMaterial {
            albedo: [0.12, 0.45, 0.15],
            material_type: MAT_DIFFUSE,
            emission: [0.0; 3],
            roughness: 1.0,
            metallic: 0.0,
            ior: 1.0,
            _pad0: 0.0,
            _pad1: 0.0,
        });
        // 3: Emissive (ceiling light)
        materials.push(GpuMaterial {
            albedo: [1.0, 1.0, 1.0],
            material_type: MAT_EMISSIVE,
            emission: [15.0, 13.5, 10.0],
            roughness: 1.0,
            metallic: 0.0,
            ior: 1.0,
            _pad0: 0.0,
            _pad1: 0.0,
        });
        // 4: Gold metal (GGX, low roughness)
        materials.push(GpuMaterial {
            albedo: [1.0, 0.766, 0.336],
            material_type: MAT_METAL,
            emission: [0.0; 3],
            roughness: 0.15,
            metallic: 1.0,
            ior: 1.0,
            _pad0: 0.0,
            _pad1: 0.0,
        });
        // 5: Glass (dielectric)
        materials.push(GpuMaterial {
            albedo: [1.0, 1.0, 1.0],
            material_type: MAT_DIELECTRIC,
            emission: [0.0; 3],
            roughness: 0.02,
            metallic: 0.0,
            ior: 1.5,
            _pad0: 0.0,
            _pad1: 0.0,
        });
        // 6: Rough copper metal
        materials.push(GpuMaterial {
            albedo: [0.95, 0.64, 0.54],
            material_type: MAT_METAL,
            emission: [0.0; 3],
            roughness: 0.4,
            metallic: 1.0,
            ior: 1.0,
            _pad0: 0.0,
            _pad1: 0.0,
        });

        // --- Cornell Box Geometry ---
        // Box dimensions: 0..5 in X, 0..5 in Y, 0..5 in Z (camera looks from +Z toward -Z)
        let s = 5.0f32;

        // Floor (white, y=0)
        add_quad(&mut triangles, 0,
            [0.0, 0.0, 0.0], [s, 0.0, 0.0], [s, 0.0, s], [0.0, 0.0, s],
            [0.0, 1.0, 0.0],
        );
        // Ceiling (white, y=s)
        add_quad(&mut triangles, 0,
            [0.0, s, s], [s, s, s], [s, s, 0.0], [0.0, s, 0.0],
            [0.0, -1.0, 0.0],
        );
        // Back wall (white, z=0)
        add_quad(&mut triangles, 0,
            [0.0, 0.0, 0.0], [0.0, s, 0.0], [s, s, 0.0], [s, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        );
        // Left wall (red, x=0)
        add_quad(&mut triangles, 1,
            [0.0, 0.0, s], [0.0, s, s], [0.0, s, 0.0], [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        );
        // Right wall (green, x=s)
        add_quad(&mut triangles, 2,
            [s, 0.0, 0.0], [s, s, 0.0], [s, s, s], [s, 0.0, s],
            [-1.0, 0.0, 0.0],
        );

        // --- Ceiling light (small quad) ---
        let l0 = 1.5;
        let l1 = 3.5;
        let ly = s - 0.01; // slightly below ceiling to avoid z-fighting
        let light_start = triangles.len();
        add_quad(&mut triangles, 3,
            [l0, ly, l0], [l1, ly, l0], [l1, ly, l1], [l0, ly, l1],
            [0.0, -1.0, 0.0],
        );
        for i in 0..2 {
            light_indices.push((light_start + i) as u32);
        }

        // --- Gold metal sphere (left side) ---
        add_sphere(&mut triangles, 4, [1.5, 1.0, 2.0], 1.0, 32, 24);

        // --- Glass sphere (right side) ---
        add_sphere(&mut triangles, 5, [3.5, 1.0, 2.5], 1.0, 32, 24);

        // --- Rough copper box (back center) ---
        add_box_mesh(
            &mut triangles,
            6,
            [1.8, 0.0, 0.5],
            [3.2, 2.5, 1.8],
        );

        log::info!(
            "Scene: {} triangles, {} materials, {} light tris",
            triangles.len(),
            materials.len(),
            light_indices.len()
        );

        Scene {
            triangles,
            materials,
            light_indices,
        }
    }
}

fn make_tri(
    v0: [f32; 3], v1: [f32; 3], v2: [f32; 3],
    n0: [f32; 3], n1: [f32; 3], n2: [f32; 3],
    mat: u32,
) -> GpuTriangle {
    GpuTriangle {
        v0, material_id: mat,
        v1, _pad1: 0,
        v2, _pad2: 0,
        n0, _pad3: 0,
        n1, _pad4: 0,
        n2, _pad5: 0,
    }
}

fn add_quad(
    tris: &mut Vec<GpuTriangle>,
    mat: u32,
    a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3],
    normal: [f32; 3],
) {
    tris.push(make_tri(a, b, c, normal, normal, normal, mat));
    tris.push(make_tri(a, c, d, normal, normal, normal, mat));
}

fn add_sphere(
    tris: &mut Vec<GpuTriangle>,
    mat: u32,
    center: [f32; 3],
    radius: f32,
    slices: u32,
    stacks: u32,
) {
    let cx = center[0];
    let cy = center[1];
    let cz = center[2];

    for i in 0..stacks {
        let theta0 = PI * i as f32 / stacks as f32;
        let theta1 = PI * (i + 1) as f32 / stacks as f32;
        let st0 = theta0.sin();
        let ct0 = theta0.cos();
        let st1 = theta1.sin();
        let ct1 = theta1.cos();

        for j in 0..slices {
            let phi0 = 2.0 * PI * j as f32 / slices as f32;
            let phi1 = 2.0 * PI * (j + 1) as f32 / slices as f32;
            let sp0 = phi0.sin();
            let cp0 = phi0.cos();
            let sp1 = phi1.sin();
            let cp1 = phi1.cos();

            // Four corners of the quad on the sphere
            let n00 = [st0 * cp0, ct0, st0 * sp0];
            let n10 = [st0 * cp1, ct0, st0 * sp1];
            let n01 = [st1 * cp0, ct1, st1 * sp0];
            let n11 = [st1 * cp1, ct1, st1 * sp1];

            let v00 = [cx + radius * n00[0], cy + radius * n00[1], cz + radius * n00[2]];
            let v10 = [cx + radius * n10[0], cy + radius * n10[1], cz + radius * n10[2]];
            let v01 = [cx + radius * n01[0], cy + radius * n01[1], cz + radius * n01[2]];
            let v11 = [cx + radius * n11[0], cy + radius * n11[1], cz + radius * n11[2]];

            if i != 0 {
                tris.push(make_tri(v00, v10, v11, n00, n10, n11, mat));
            }
            if i != stacks - 1 {
                tris.push(make_tri(v00, v11, v01, n00, n11, n01, mat));
            }
        }
    }
}

fn add_box_mesh(
    tris: &mut Vec<GpuTriangle>,
    mat: u32,
    min: [f32; 3],
    max: [f32; 3],
) {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;

    // Front face (z = z1)
    add_quad(tris, mat,
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        [0.0, 0.0, 1.0],
    );
    // Back face (z = z0)
    add_quad(tris, mat,
        [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0],
        [0.0, 0.0, -1.0],
    );
    // Left face (x = x0)
    add_quad(tris, mat,
        [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0],
        [-1.0, 0.0, 0.0],
    );
    // Right face (x = x1)
    add_quad(tris, mat,
        [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1],
        [1.0, 0.0, 0.0],
    );
    // Top face (y = y1)
    add_quad(tris, mat,
        [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0],
        [0.0, 1.0, 0.0],
    );
    // Bottom face (y = y0)
    add_quad(tris, mat,
        [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1],
        [0.0, -1.0, 0.0],
    );
}

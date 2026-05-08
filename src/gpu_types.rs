// GPU-compatible struct layouts with exact WGSL alignment.
// Every vec3<f32> field is followed by a u32/f32 to fill the 16-byte row.

use bytemuck::{Pod, Zeroable};

/// GPU BVH node — 32 bytes.
/// Internal: left_or_first = left child (right = left+1), tri_count = 0
/// Leaf: left_or_first = first triangle index, tri_count > 0
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuBvhNode {
    pub aabb_min: [f32; 3],
    pub left_or_first: u32,
    pub aabb_max: [f32; 3],
    pub tri_count: u32,
}

/// GPU triangle — 96 bytes. Packed so each vec3 + pad = 16 bytes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuTriangle {
    pub v0: [f32; 3],
    pub material_id: u32,
    pub v1: [f32; 3],
    pub _pad1: u32,
    pub v2: [f32; 3],
    pub _pad2: u32,
    pub n0: [f32; 3],
    pub _pad3: u32,
    pub n1: [f32; 3],
    pub _pad4: u32,
    pub n2: [f32; 3],
    pub _pad5: u32,
}

/// GPU material — 48 bytes.
/// material_type: 0=diffuse, 1=metal/GGX, 2=dielectric, 3=emissive
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuMaterial {
    pub albedo: [f32; 3],
    pub material_type: u32,
    pub emission: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub ior: f32,
    pub _pad0: f32,
    pub _pad1: f32,
}

/// Uniforms — 80 bytes. Passed each frame.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Uniforms {
    pub camera_pos: [f32; 3],
    pub frame_count: u32,
    pub camera_forward: [f32; 3],
    pub width: u32,
    pub camera_right: [f32; 3],
    pub height: u32,
    pub camera_up: [f32; 3],
    pub max_bounces: u32,
    pub fov_factor: f32,
    pub num_triangles: u32,
    pub num_lights: u32,
    pub _pad: u32,
}

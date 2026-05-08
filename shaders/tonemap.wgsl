// Tonemapping + display shader.
// Full-screen triangle with ACES tonemapping applied to the accumulation buffer.

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// Full-screen triangle trick: 3 vertices cover the entire screen, no vertex buffer needed.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    var out: VertexOutput;
    // Triangle that covers [-1,1] clip space:
    // vi=0: (-1,-1), vi=1: (3,-1), vi=2: (-1,3)
    let x = f32(i32(vi & 1u)) * 4.0 - 1.0;
    let y = f32(i32(vi >> 1u)) * 4.0 - 1.0;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    // UV: (0,0) top-left to (1,1) bottom-right
    out.uv = vec2<f32>((x + 1.0) * 0.5, 1.0 - (y + 1.0) * 0.5);
    return out;
}

struct DisplayUniforms {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> accumulation: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> display_uniforms: DisplayUniforms;

// ACES filmic tonemapping (fitted curve by Krzysztof Narkowicz)
fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// sRGB gamma
fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let px = u32(in.uv.x * f32(display_uniforms.width));
    let py = u32(in.uv.y * f32(display_uniforms.height));
    let idx = py * display_uniforms.width + px;

    if idx >= display_uniforms.width * display_uniforms.height {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let acc = accumulation[idx];
    let sample_count = max(acc.w, 1.0);
    var color = acc.xyz / sample_count;

    // Exposure adjustment
    color *= 1.0;

    // ACES tonemapping
    color = aces_tonemap(color);

    // sRGB gamma
    color = vec3<f32>(
        linear_to_srgb(color.x),
        linear_to_srgb(color.y),
        linear_to_srgb(color.z),
    );

    return vec4<f32>(color, 1.0);
}

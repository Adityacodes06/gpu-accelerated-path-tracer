// GPU Path Tracer — Monte Carlo integration with BVH traversal,
// GGX microfacet BRDF, importance sampling, NEE + MIS.

// ===== Struct Definitions (must match Rust gpu_types.rs) =====

struct Uniforms {
    camera_pos: vec3<f32>,
    frame_count: u32,
    camera_forward: vec3<f32>,
    width: u32,
    camera_right: vec3<f32>,
    height: u32,
    camera_up: vec3<f32>,
    max_bounces: u32,
    fov_factor: f32,
    num_triangles: u32,
    num_lights: u32,
    _pad: u32,
};

struct BvhNode {
    aabb_min: vec3<f32>,
    left_or_first: u32,
    aabb_max: vec3<f32>,
    tri_count: u32,
};

struct Triangle {
    v0: vec3<f32>,
    material_id: u32,
    v1: vec3<f32>,
    _p1: u32,
    v2: vec3<f32>,
    _p2: u32,
    n0: vec3<f32>,
    _p3: u32,
    n1: vec3<f32>,
    _p4: u32,
    n2: vec3<f32>,
    _p5: u32,
};

struct Material {
    albedo: vec3<f32>,
    material_type: u32,
    emission: vec3<f32>,
    roughness: f32,
    metallic: f32,
    ior: f32,
    _p0: f32,
    _p1: f32,
};

struct Ray {
    origin: vec3<f32>,
    dir: vec3<f32>,
};

struct HitRecord {
    t: f32,
    u: f32,
    v: f32,
    tri_idx: u32,
    hit: bool,
};

// ===== Bindings =====

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

@group(1) @binding(0) var<storage, read> bvh_nodes: array<BvhNode>;
@group(1) @binding(1) var<storage, read> triangles: array<Triangle>;
@group(1) @binding(2) var<storage, read> materials: array<Material>;
@group(1) @binding(3) var<storage, read> light_indices: array<u32>;

@group(2) @binding(0) var<storage, read_write> accumulation: array<vec4<f32>>;

// ===== Constants =====

const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const EPSILON: f32 = 0.0001;
const MAX_STACK: i32 = 32;

// ===== RNG: PCG hash =====

var<private> rng_state: u32;

fn pcg_hash(input: u32) -> u32 {
    var state = input * 747796405u + 2891336453u;
    var word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn init_rng(pixel: vec2<u32>, frame: u32) {
    rng_state = pcg_hash(pixel.x + pixel.y * uniforms.width + frame * uniforms.width * uniforms.height);
}

fn rand() -> f32 {
    rng_state = pcg_hash(rng_state);
    return f32(rng_state) / 4294967295.0;
}

fn rand2() -> vec2<f32> {
    return vec2<f32>(rand(), rand());
}

// ===== Ray-Triangle Intersection (Möller-Trumbore) =====

fn intersect_triangle(ray: Ray, tri_idx: u32) -> HitRecord {
    var rec: HitRecord;
    rec.hit = false;
    rec.t = 1e30;
    rec.tri_idx = tri_idx;

    let tri = triangles[tri_idx];
    let e1 = tri.v1 - tri.v0;
    let e2 = tri.v2 - tri.v0;
    let h = cross(ray.dir, e2);
    let a = dot(e1, h);

    if abs(a) < 1e-8 {
        return rec;
    }

    let f = 1.0 / a;
    let s = ray.origin - tri.v0;
    let u = f * dot(s, h);
    if u < 0.0 || u > 1.0 {
        return rec;
    }

    let q = cross(s, e1);
    let v = f * dot(ray.dir, q);
    if v < 0.0 || u + v > 1.0 {
        return rec;
    }

    let t = f * dot(e2, q);
    if t > EPSILON {
        rec.hit = true;
        rec.t = t;
        rec.u = u;
        rec.v = v;
    }
    return rec;
}

// ===== Ray-AABB Intersection =====

fn intersect_aabb(ray: Ray, inv_dir: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_max: f32) -> f32 {
    let t1 = (bmin - ray.origin) * inv_dir;
    let t2 = (bmax - ray.origin) * inv_dir;
    let tmin = max(max(min(t1.x, t2.x), min(t1.y, t2.y)), min(t1.z, t2.z));
    let tmax = min(min(max(t1.x, t2.x), max(t1.y, t2.y)), max(t1.z, t2.z));
    if tmax >= max(tmin, 0.0) && tmin < t_max {
        return tmin;
    }
    return 1e30;
}

// ===== BVH Traversal (iterative with explicit stack) =====

fn trace_bvh(ray: Ray) -> HitRecord {
    var closest: HitRecord;
    closest.hit = false;
    closest.t = 1e30;

    let inv_dir = 1.0 / ray.dir;

    var stack: array<u32, 32>;
    var stack_ptr: i32 = 0;
    stack[0] = 0u;
    stack_ptr = 1;

    while stack_ptr > 0 {
        stack_ptr -= 1;
        let node_idx = stack[stack_ptr];
        let node = bvh_nodes[node_idx];

        let t_aabb = intersect_aabb(ray, inv_dir, node.aabb_min, node.aabb_max, closest.t);
        if t_aabb >= closest.t {
            continue;
        }

        if node.tri_count > 0u {
            // Leaf node — test triangles
            for (var i = 0u; i < node.tri_count; i++) {
                let rec = intersect_triangle(ray, node.left_or_first + i);
                if rec.hit && rec.t < closest.t {
                    closest = rec;
                }
            }
        } else {
            // Internal node — push children (near child last for better traversal order)
            let left = node.left_or_first;
            let right = left + 1u;

            let t_left = intersect_aabb(ray, inv_dir, bvh_nodes[left].aabb_min, bvh_nodes[left].aabb_max, closest.t);
            let t_right = intersect_aabb(ray, inv_dir, bvh_nodes[right].aabb_min, bvh_nodes[right].aabb_max, closest.t);

            // Push far child first, near child second (so near is popped first)
            if t_left < t_right {
                if t_right < closest.t && stack_ptr < MAX_STACK {
                    stack[stack_ptr] = right;
                    stack_ptr += 1;
                }
                if t_left < closest.t && stack_ptr < MAX_STACK {
                    stack[stack_ptr] = left;
                    stack_ptr += 1;
                }
            } else {
                if t_left < closest.t && stack_ptr < MAX_STACK {
                    stack[stack_ptr] = left;
                    stack_ptr += 1;
                }
                if t_right < closest.t && stack_ptr < MAX_STACK {
                    stack[stack_ptr] = right;
                    stack_ptr += 1;
                }
            }
        }
    }

    return closest;
}

// ===== Shading Normals =====

fn get_normal(rec: HitRecord) -> vec3<f32> {
    let tri = triangles[rec.tri_idx];
    let w = 1.0 - rec.u - rec.v;
    return normalize(tri.n0 * w + tri.n1 * rec.u + tri.n2 * rec.v);
}

// ===== Sampling Utilities =====

fn cosine_sample_hemisphere(n: vec3<f32>) -> vec3<f32> {
    let r = rand2();
    let phi = 2.0 * PI * r.x;
    let cos_theta = sqrt(r.y);
    let sin_theta = sqrt(1.0 - r.y);

    // Build orthonormal basis
    var t: vec3<f32>;
    if abs(n.y) < 0.999 {
        t = normalize(cross(n, vec3<f32>(0.0, 1.0, 0.0)));
    } else {
        t = normalize(cross(n, vec3<f32>(1.0, 0.0, 0.0)));
    }
    let b = cross(n, t);

    return normalize(t * cos(phi) * sin_theta + b * sin(phi) * sin_theta + n * cos_theta);
}

// ===== GGX Microfacet BRDF =====

fn ggx_d(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d + 1e-7);
}

fn ggx_g1(n_dot_v: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = n_dot_v + sqrt(a2 + (1.0 - a2) * n_dot_v * n_dot_v);
    return 2.0 * n_dot_v / (denom + 1e-7);
}

fn ggx_g(n_dot_v: f32, n_dot_l: f32, alpha: f32) -> f32 {
    return ggx_g1(n_dot_v, alpha) * ggx_g1(n_dot_l, alpha);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let t = 1.0 - cos_theta;
    let t2 = t * t;
    return f0 + (1.0 - f0) * (t2 * t2 * t);
}

fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    var c = cos_i;
    var e = eta;
    if c < 0.0 {
        e = 1.0 / e;
        c = -c;
    }
    let sin2_t = e * e * (1.0 - c * c);
    if sin2_t > 1.0 {
        return 1.0; // Total internal reflection
    }
    let cos_t = sqrt(1.0 - sin2_t);
    let r_s = (c - e * cos_t) / (c + e * cos_t);
    let r_p = (e * c - cos_t) / (e * c + cos_t);
    return 0.5 * (r_s * r_s + r_p * r_p);
}

// ===== GGX VNDF Importance Sampling =====
// Samples the visible normal distribution function for GGX.

fn sample_ggx_vndf(v_local: vec3<f32>, alpha: f32) -> vec3<f32> {
    let r = rand2();

    // Stretch view
    let v_h = normalize(vec3<f32>(alpha * v_local.x, v_local.y, alpha * v_local.z));

    // Orthonormal basis
    let len2 = v_h.x * v_h.x + v_h.z * v_h.z;
    var t1: vec3<f32>;
    if len2 > 1e-7 {
        t1 = vec3<f32>(-v_h.z, 0.0, v_h.x) / sqrt(len2);
    } else {
        t1 = vec3<f32>(1.0, 0.0, 0.0);
    }
    let t2 = cross(v_h, t1);

    // Sample point on disk
    let a = 1.0 / (1.0 + v_h.y);
    let rr = sqrt(r.x);
    var phi: f32;
    if r.y < a {
        phi = PI * r.y / a;
    } else {
        phi = PI + PI * (r.y - a) / (1.0 - a);
    }
    let p1 = rr * cos(phi);
    var p2 = rr * sin(phi);
    if r.y >= a {
        p2 *= v_h.y;
    }
    let p3 = sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2));

    let h = p1 * t1 + p2 * t2 + p3 * v_h;
    return normalize(vec3<f32>(alpha * h.x, max(0.0, h.y), alpha * h.z));
}

fn build_tangent_basis(n: vec3<f32>) -> mat3x3<f32> {
    var t: vec3<f32>;
    if abs(n.y) < 0.999 {
        t = normalize(cross(n, vec3<f32>(0.0, 1.0, 0.0)));
    } else {
        t = normalize(cross(n, vec3<f32>(1.0, 0.0, 0.0)));
    }
    let b = cross(n, t);
    return mat3x3<f32>(t, n, b); // column-major: t=col0, n=col1, b=col2
}

fn world_to_local(v: vec3<f32>, tbn: mat3x3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(v, tbn[0]), dot(v, tbn[1]), dot(v, tbn[2]));
}

fn local_to_world(v: vec3<f32>, tbn: mat3x3<f32>) -> vec3<f32> {
    return tbn[0] * v.x + tbn[1] * v.y + tbn[2] * v.z;
}

// ===== Next Event Estimation (Direct Light Sampling) =====

fn sample_light_triangle(tri_idx: u32) -> vec3<f32> {
    let tri = triangles[tri_idx];
    var r1 = rand();
    var r2 = rand();
    if r1 + r2 > 1.0 {
        r1 = 1.0 - r1;
        r2 = 1.0 - r2;
    }
    return tri.v0 * (1.0 - r1 - r2) + tri.v1 * r1 + tri.v2 * r2;
}

fn triangle_area(tri_idx: u32) -> f32 {
    let tri = triangles[tri_idx];
    return 0.5 * length(cross(tri.v1 - tri.v0, tri.v2 - tri.v0));
}

fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    return a2 / (a2 + pdf_b * pdf_b + 1e-10);
}

fn nee(hit_pos: vec3<f32>, normal: vec3<f32>, wo: vec3<f32>, mat: Material, alpha: f32) -> vec3<f32> {
    if uniforms.num_lights == 0u {
        return vec3<f32>(0.0);
    }

    // Pick a random light triangle
    let light_pick = u32(rand() * f32(uniforms.num_lights));
    let light_tri_idx = light_indices[min(light_pick, uniforms.num_lights - 1u)];
    let light_mat = materials[triangles[light_tri_idx].material_id];

    // Sample point on light
    let light_pos = sample_light_triangle(light_tri_idx);
    let to_light = light_pos - hit_pos;
    let dist2 = dot(to_light, to_light);
    let dist = sqrt(dist2);
    let wi = to_light / dist;

    let n_dot_l = dot(normal, wi);
    if n_dot_l <= 0.0 {
        return vec3<f32>(0.0);
    }

    // Shadow ray
    let shadow_ray = Ray(hit_pos + normal * EPSILON, wi);
    let shadow_hit = trace_bvh(shadow_ray);

    if !shadow_hit.hit || abs(shadow_hit.t - dist) > EPSILON * 10.0 {
        return vec3<f32>(0.0); // Occluded or missed
    }

    // Check we actually hit the light
    if shadow_hit.tri_idx != light_tri_idx {
        return vec3<f32>(0.0);
    }

    // Light normal and cosine
    let light_normal = get_normal(shadow_hit);
    let cos_light = abs(dot(light_normal, -wi));
    if cos_light <= 0.0 {
        return vec3<f32>(0.0);
    }

    let area = triangle_area(light_tri_idx);
    let pdf_light = dist2 / (cos_light * area * f32(uniforms.num_lights));

    // Evaluate BRDF
    var brdf: vec3<f32>;
    var pdf_brdf: f32;

    if mat.material_type == 0u {
        // Diffuse
        brdf = mat.albedo * INV_PI;
        pdf_brdf = n_dot_l * INV_PI;
    } else if mat.material_type == 1u {
        // Metal GGX
        let h = normalize(wo + wi);
        let n_dot_h = max(dot(normal, h), 0.0);
        let n_dot_v = max(dot(normal, wo), 0.001);
        let v_dot_h = max(dot(wo, h), 0.0);

        let d = ggx_d(n_dot_h, alpha);
        let g = ggx_g(n_dot_v, n_dot_l, alpha);
        let f = fresnel_schlick(v_dot_h, mat.albedo);

        brdf = f * d * g / (4.0 * n_dot_v * n_dot_l + 1e-7);
        pdf_brdf = d * n_dot_h / (4.0 * v_dot_h + 1e-7);
    } else {
        return vec3<f32>(0.0); // Dielectric/emissive don't do NEE this way
    }

    let mis_weight = power_heuristic(pdf_light, pdf_brdf);

    return light_mat.emission * brdf * n_dot_l * mis_weight / (pdf_light + 1e-10);
}

// ===== Main Path Tracing =====

fn trace_path(ray_in: Ray) -> vec3<f32> {
    var ray = ray_in;
    var throughput = vec3<f32>(1.0);
    var radiance = vec3<f32>(0.0);

    for (var bounce = 0u; bounce < uniforms.max_bounces; bounce++) {
        let rec = trace_bvh(ray);

        if !rec.hit {
            // Sky (very dark blue-grey)
            radiance += throughput * vec3<f32>(0.01, 0.01, 0.02);
            break;
        }

        let hit_pos = ray.origin + ray.dir * rec.t;
        var normal = get_normal(rec);
        let mat = materials[triangles[rec.tri_idx].material_id];
        let wo = -ray.dir;

        // Ensure normal faces the incoming ray
        if dot(normal, wo) < 0.0 {
            normal = -normal;
        }

        let alpha = max(mat.roughness * mat.roughness, 0.001);

        // --- Emissive ---
        if mat.material_type == 3u {
            if bounce == 0u {
                radiance += throughput * mat.emission;
            } else {
                // MIS: weight BRDF-sampled path hitting the light
                let area = triangle_area(rec.tri_idx);
                let cos_light = abs(dot(normal, wo));
                let pdf_light = (rec.t * rec.t) / (cos_light * area * f32(max(uniforms.num_lights, 1u)));
                let n_dot_l = max(dot(get_normal(rec), -ray.dir), 0.0);
                // Approximate BRDF pdf from previous bounce
                let pdf_brdf_approx = n_dot_l * INV_PI;
                let mis_weight = power_heuristic(pdf_brdf_approx, pdf_light);
                radiance += throughput * mat.emission * mis_weight;
            }
            break;
        }

        // --- NEE (Direct light sampling) ---
        if mat.material_type != 2u { // Not for dielectrics
            radiance += throughput * nee(hit_pos, normal, wo, mat, alpha);
        }

        // --- Sample next bounce ---
        var wi: vec3<f32>;
        var pdf: f32;
        var brdf_value: vec3<f32>;

        if mat.material_type == 0u {
            // Diffuse: cosine-weighted hemisphere sampling
            wi = cosine_sample_hemisphere(normal);
            let n_dot_l = max(dot(normal, wi), 0.0);
            pdf = n_dot_l * INV_PI;
            brdf_value = mat.albedo * INV_PI;

        } else if mat.material_type == 1u {
            // Metal: GGX VNDF importance sampling
            let tbn = build_tangent_basis(normal);
            let wo_local = world_to_local(wo, tbn);
            let h_local = sample_ggx_vndf(wo_local, alpha);
            let h = local_to_world(h_local, tbn);
            wi = reflect(-wo, h);

            let n_dot_l = dot(normal, wi);
            if n_dot_l <= 0.0 {
                break;
            }

            let n_dot_h = max(dot(normal, h), 0.0);
            let n_dot_v = max(dot(normal, wo), 0.001);
            let v_dot_h = max(dot(wo, h), 0.0);

            let d = ggx_d(n_dot_h, alpha);
            let g = ggx_g(n_dot_v, n_dot_l, alpha);
            let f = fresnel_schlick(v_dot_h, mat.albedo);

            brdf_value = f * d * g / (4.0 * n_dot_v * n_dot_l + 1e-7);
            pdf = d * n_dot_h / (4.0 * v_dot_h + 1e-7);

        } else if mat.material_type == 2u {
            // Dielectric: refraction + reflection via Fresnel
            let cos_i = dot(normal, wo);
            var eta = mat.ior;
            var n_fwd = normal;
            var entering = true;

            if cos_i < 0.0 {
                // Inside the medium
                n_fwd = -normal;
                eta = 1.0 / mat.ior;
                entering = false;
            }

            let cos_i_abs = abs(cos_i);
            let fr = fresnel_dielectric(cos_i_abs, eta);

            if rand() < fr {
                // Reflect
                wi = reflect(-wo, n_fwd);
            } else {
                // Refract
                let sin2_t = eta * eta * (1.0 - cos_i_abs * cos_i_abs);
                if sin2_t > 1.0 {
                    wi = reflect(-wo, n_fwd);
                } else {
                    let cos_t = sqrt(1.0 - sin2_t);
                    wi = -wo * eta + n_fwd * (eta * cos_i_abs - cos_t);
                    wi = normalize(wi);
                }
            }

            brdf_value = mat.albedo;
            pdf = 1.0; // Delta distribution, throughput *= albedo directly

        } else {
            break;
        }

        if pdf < 1e-7 {
            break;
        }

        let n_dot_l = abs(dot(normal, wi));
        if mat.material_type == 2u {
            throughput *= brdf_value;
        } else {
            throughput *= brdf_value * n_dot_l / pdf;
        }

        // Russian Roulette (after bounce 3)
        if bounce > 2u {
            let p_continue = min(max(throughput.x, max(throughput.y, throughput.z)), 0.95);
            if rand() > p_continue {
                break;
            }
            throughput /= p_continue;
        }

        // Firefly clamping
        let max_val = max(throughput.x, max(throughput.y, throughput.z));
        if max_val > 50.0 {
            throughput *= 50.0 / max_val;
        }

        let offset = select(normal * EPSILON, wi * EPSILON, mat.material_type == 2u);
        ray = Ray(hit_pos + offset, wi);
    }

    return radiance;
}

// ===== Entry Point =====

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let pixel = global_id.xy;
    if pixel.x >= uniforms.width || pixel.y >= uniforms.height {
        return;
    }

    let idx = pixel.y * uniforms.width + pixel.x;

    init_rng(pixel, uniforms.frame_count);

    // Sub-pixel jitter for anti-aliasing
    let jitter = rand2();
    let uv = (vec2<f32>(pixel) + jitter) / vec2<f32>(f32(uniforms.width), f32(uniforms.height));
    let ndc = uv * 2.0 - 1.0;

    // Aspect-corrected ray direction
    let aspect = f32(uniforms.width) / f32(uniforms.height);
    let ray_dir = normalize(
        uniforms.camera_forward
        + ndc.x * aspect * uniforms.fov_factor * uniforms.camera_right
        - ndc.y * uniforms.fov_factor * uniforms.camera_up
    );

    let ray = Ray(uniforms.camera_pos, ray_dir);
    let color = trace_path(ray);

    // Progressive accumulation
    let prev = accumulation[idx];
    let new_color = prev + vec4<f32>(color, 1.0);
    accumulation[idx] = new_color;
}

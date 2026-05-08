# GPU-Accelerated Path Tracer

A physically-based renderer that solves the rendering equation via Monte Carlo integration, built entirely from scratch with **Rust + wgpu (WebGPU native)** and **WGSL compute shaders**. No OptiX, no Embree — custom BVH, custom shaders, manual GPU memory management.

## Features

- **SAH-based BVH** — Surface Area Heuristic with binned evaluation, built on CPU, traversed on GPU
- **GGX Microfacet BRDF** — Cook-Torrance with VNDF importance sampling for metals
- **Dielectric Materials** — Physically correct Fresnel refraction/reflection for glass
- **Next Event Estimation (NEE)** — Direct light sampling with shadow rays
- **Multiple Importance Sampling (MIS)** — Power heuristic combining BRDF and light sampling
- **Russian Roulette** — Unbiased path termination
- **Progressive Accumulation** — Real-time convergence, camera movement resets accumulation
- **ACES Tonemapping** — Filmic curve with sRGB gamma correction

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Rust |
| GPU API | wgpu 23 (WebGPU native) |
| Shaders | WGSL compute shaders |
| Window | winit 0.30 |
| Math | glam |
| GPU Buffers | bytemuck |

## Scene

Cornell box with:
- Red/green/white diffuse walls
- Area light on ceiling
- Gold metallic sphere (GGX, low roughness)
- Glass sphere (dielectric, IOR 1.5)
- Rough copper box

## Controls

| Key | Action |
|-----|--------|
| Click | Capture mouse |
| WASD | Move camera |
| Mouse | Look around |
| Space / Shift | Move up / down |
| Esc | Release cursor / Quit |

## Build & Run

```bash
# Requires Rust toolchain
cargo run --release
```

Use `--release` for significantly better performance.

## Architecture

```
src/
├── main.rs          # Entry point, winit event loop
├── renderer.rs      # wgpu pipelines, buffer management
├── bvh.rs           # SAH BVH builder (CPU)
├── scene.rs         # Scene geometry and materials
├── camera.rs        # Interactive camera
└── gpu_types.rs     # GPU-aligned struct layouts

shaders/
├── pathtrace.wgsl   # Monte Carlo path tracing compute shader
└── tonemap.wgsl     # ACES tonemapping display shader
```

## GPU Memory Layout

| Buffer | Contents | Access |
|--------|----------|--------|
| `bvh_nodes` | Flattened BVH array | Read-only |
| `triangles` | Vertices + normals | Read-only |
| `materials` | Material parameters | Read-only |
| `accumulation` | HDR color per pixel | Read-write |
| `uniforms` | Camera, frame count | Per-frame |

## Learning Outcomes

- GPU memory hierarchy and coalesced access patterns
- SIMD-style warp divergence minimization in BVH traversal
- Probabilistic sampling theory (importance sampling, MIS)
- Physically correct light transport (rendering equation)
- WebGPU compute shader programming

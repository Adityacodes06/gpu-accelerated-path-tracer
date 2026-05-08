// wgpu renderer: device setup, compute/render pipelines, buffer management, frame loop.

use crate::bvh;
use crate::camera::Camera;
use crate::gpu_types::*;
use crate::scene::Scene;
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;
use wgpu::util::DeviceExt;
use winit::window::Window;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct DisplayUniforms {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,

    // Compute pipeline (path tracing)
    compute_pipeline: wgpu::ComputePipeline,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    scene_bind_group: wgpu::BindGroup,
    output_bind_group: wgpu::BindGroup,
    accumulation_buffer: wgpu::Buffer,

    // Render pipeline (tonemapping display)
    render_pipeline: wgpu::RenderPipeline,
    display_bind_group: wgpu::BindGroup,
    display_uniform_buffer: wgpu::Buffer,

    width: u32,
    height: u32,
    frame_count: u32,
    num_triangles: u32,
    num_lights: u32,
}

impl Renderer {
    pub fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        // --- wgpu device setup ---
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        let surface = instance.create_surface(window).expect("Failed to create surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("Failed to find GPU adapter");

        log::info!("GPU adapter: {:?}", adapter.get_info().name);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("PathTracer Device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("Failed to create device");

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .find(|f| f.is_srgb())
            .copied()
            .unwrap_or(surface_caps.formats[0]);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        // --- Build scene and BVH ---
        let scene = Scene::cornell_box();
        let (bvh_nodes, ordered_tris) = bvh::build_bvh(&scene.triangles);

        let num_triangles = ordered_tris.len() as u32;
        let num_lights = scene.light_indices.len() as u32;

        // --- Create GPU buffers ---
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bvh_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("BVH Nodes"),
            contents: bytemuck::cast_slice(&bvh_nodes),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let tri_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Triangles"),
            contents: bytemuck::cast_slice(&ordered_tris),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let mat_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Materials"),
            contents: bytemuck::cast_slice(&scene.materials),
            usage: wgpu::BufferUsages::STORAGE,
        });

        // Ensure at least one light index to avoid zero-size buffer
        let light_data = if scene.light_indices.is_empty() {
            vec![0u32]
        } else {
            scene.light_indices.clone()
        };
        let light_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Light Indices"),
            contents: bytemuck::cast_slice(&light_data),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let accum_size = (width * height) as u64 * 16; // vec4<f32> per pixel
        let accumulation_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Accumulation"),
            size: accum_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- Compute pipeline ---
        let pt_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("PathTrace Shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/pathtrace.wgsl").into(),
            ),
        });

        // Bind group layouts
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Uniform BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Scene BGL"),
            entries: &[
                storage_entry(0), // bvh
                storage_entry(1), // triangles
                storage_entry(2), // materials
                storage_entry(3), // lights
            ],
        });

        let output_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Output BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Compute Pipeline Layout"),
                bind_group_layouts: &[&uniform_bgl, &scene_bgl, &output_bgl],
                push_constant_ranges: &[],
            });

        let compute_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("PathTrace Pipeline"),
                layout: Some(&compute_pipeline_layout),
                module: &pt_shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        // Bind groups
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Uniform BG"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let scene_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Scene BG"),
            layout: &scene_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: bvh_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tri_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: mat_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: light_buffer.as_entire_binding() },
            ],
        });

        let output_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Output BG"),
            layout: &output_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: accumulation_buffer.as_entire_binding(),
            }],
        });

        // --- Render pipeline (tonemapping display) ---
        let tonemap_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tonemap Shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/tonemap.wgsl").into(),
            ),
        });

        let display_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Display BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let display_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Display Uniforms"),
            contents: bytemuck::cast_slice(&[DisplayUniforms {
                width,
                height,
                _pad0: 0,
                _pad1: 0,
            }]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let display_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Display BG"),
            layout: &display_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: accumulation_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: display_uniform_buffer.as_entire_binding(),
                },
            ],
        });

        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Render Pipeline Layout"),
                bind_group_layouts: &[&display_bgl],
                push_constant_ranges: &[],
            });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Tonemap Pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &tonemap_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &tonemap_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            device,
            queue,
            surface,
            surface_config,
            compute_pipeline,
            uniform_buffer,
            uniform_bind_group,
            scene_bind_group,
            output_bind_group,
            accumulation_buffer,
            render_pipeline,
            display_bind_group,
            display_uniform_buffer,
            width,
            height,
            frame_count: 0,
            num_triangles,
            num_lights,
        }
    }

    pub fn resize(&mut self, new_width: u32, new_height: u32) {
        let w = new_width.max(1);
        let h = new_height.max(1);
        if w == self.width && h == self.height {
            return;
        }
        self.width = w;
        self.height = h;
        self.surface_config.width = w;
        self.surface_config.height = h;
        self.surface.configure(&self.device, &self.surface_config);

        // Recreate accumulation buffer
        let accum_size = (w * h) as u64 * 16;
        self.accumulation_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Accumulation"),
            size: accum_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Rebuild bind groups that reference accumulation
        let output_bgl = self.compute_pipeline.get_bind_group_layout(2);
        self.output_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Output BG"),
            layout: &output_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: self.accumulation_buffer.as_entire_binding(),
            }],
        });

        let display_bgl = self.render_pipeline.get_bind_group_layout(0);
        self.queue.write_buffer(
            &self.display_uniform_buffer,
            0,
            bytemuck::cast_slice(&[DisplayUniforms {
                width: w,
                height: h,
                _pad0: 0,
                _pad1: 0,
            }]),
        );
        self.display_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Display BG"),
            layout: &display_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.accumulation_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.display_uniform_buffer.as_entire_binding(),
                },
            ],
        });

        self.frame_count = 0;
    }

    pub fn reset_accumulation(&mut self) {
        self.frame_count = 0;
    }

    pub fn render(&mut self, camera: &Camera) {
        self.frame_count += 1;

        // Update uniforms
        let uniforms = Uniforms {
            camera_pos: camera.position.to_array(),
            frame_count: self.frame_count,
            camera_forward: camera.forward_dir().to_array(),
            width: self.width,
            camera_right: camera.right_dir().to_array(),
            height: self.height,
            camera_up: camera.up_dir().to_array(),
            max_bounces: 8,
            fov_factor: camera.fov_factor(),
            num_triangles: self.num_triangles,
            num_lights: self.num_lights,
            _pad: 0,
        };
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::cast_slice(&[uniforms]));

        // If accumulation was reset, clear the buffer
        if self.frame_count == 1 {
            let zeros = vec![0u8; (self.width * self.height * 16) as usize];
            self.queue
                .write_buffer(&self.accumulation_buffer, 0, &zeros);
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Frame Encoder"),
            });

        // --- Compute pass: path trace ---
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("PathTrace Pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.compute_pipeline);
            cpass.set_bind_group(0, &self.uniform_bind_group, &[]);
            cpass.set_bind_group(1, &self.scene_bind_group, &[]);
            cpass.set_bind_group(2, &self.output_bind_group, &[]);
            // Dispatch 8x8 workgroups
            let wg_x = (self.width + 7) / 8;
            let wg_y = (self.height + 7) / 8;
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // --- Render pass: tonemap + display ---
        let output = self.surface.get_current_texture();
        match output {
            Ok(frame) => {
                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                {
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("Tonemap Pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    rpass.set_pipeline(&self.render_pipeline);
                    rpass.set_bind_group(0, &self.display_bind_group, &[]);
                    rpass.draw(0..3, 0..1); // Full-screen triangle
                }
                self.queue.submit(std::iter::once(encoder.finish()));
                frame.present();
            }
            Err(wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.surface_config);
            }
            Err(e) => {
                log::error!("Surface error: {:?}", e);
            }
        }
    }

    pub fn sample_count(&self) -> u32 {
        self.frame_count
    }
}

// Helper to create a read-only storage buffer bind group layout entry
fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

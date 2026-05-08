// GPU Path Tracer — Entry point.
// Winit 0.30 event loop with ApplicationHandler.

mod bvh;
mod camera;
mod gpu_types;
mod renderer;
mod scene;

use camera::Camera;
use glam::Vec3;
use renderer::Renderer;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    camera: Camera,
    last_frame: Instant,
    mouse_captured: bool,
}

impl App {
    fn new() -> Self {
        Self {
            window: None,
            renderer: None,
            // Camera positioned to look at the Cornell box
            camera: Camera::new(Vec3::new(2.5, 2.5, 9.0), 0.0, 0.0),
            last_frame: Instant::now(),
            mouse_captured: false,
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attrs = WindowAttributes::default()
            .with_title("GPU Path Tracer — [WASD] Move, [Mouse] Look, [Space/Shift] Up/Down")
            .with_inner_size(PhysicalSize::new(1024u32, 768));

        let window = Arc::new(event_loop.create_window(attrs).expect("Failed to create window"));
        self.renderer = Some(Renderer::new(window.clone()));
        self.window = Some(window);

        log::info!("Window and renderer initialized");
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        if !self.mouse_captured {
            return;
        }
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            self.camera.rotate(dx as f32, dy as f32);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(size.width, size.height);
                    self.camera.aspect = size.width as f32 / size.height as f32;
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(key),
                        state,
                        ..
                    },
                ..
            } => {
                let pressed = state == ElementState::Pressed;
                match key {
                    KeyCode::KeyW => self.camera.forward = pressed,
                    KeyCode::KeyS => self.camera.backward = pressed,
                    KeyCode::KeyA => self.camera.left = pressed,
                    KeyCode::KeyD => self.camera.right = pressed,
                    KeyCode::Space => self.camera.up = pressed,
                    KeyCode::ShiftLeft => self.camera.down = pressed,
                    KeyCode::Escape if pressed => {
                        if self.mouse_captured {
                            self.mouse_captured = false;
                            if let Some(window) = &self.window {
                                let _ = window.set_cursor_grab(winit::window::CursorGrabMode::None);
                                window.set_cursor_visible(true);
                            }
                        } else {
                            event_loop.exit();
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                ..
            } => {
                if !self.mouse_captured {
                    self.mouse_captured = true;
                    if let Some(window) = &self.window {
                        let _ = window
                            .set_cursor_grab(winit::window::CursorGrabMode::Confined)
                            .or_else(|_| {
                                window.set_cursor_grab(winit::window::CursorGrabMode::Locked)
                            });
                        window.set_cursor_visible(false);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32();
                self.last_frame = now;

                // Update camera
                self.camera.update(dt);

                // Reset accumulation if camera moved
                if self.camera.dirty {
                    if let Some(renderer) = &mut self.renderer {
                        renderer.reset_accumulation();
                    }
                    self.camera.dirty = false;
                }

                // Render
                if let Some(renderer) = &mut self.renderer {
                    renderer.render(&self.camera);

                    // Update window title with sample count
                    if let Some(window) = &self.window {
                        let samples = renderer.sample_count();
                        window.set_title(&format!(
                            "GPU Path Tracer — {} spp | [Click] capture mouse, [WASD] move, [Esc] release",
                            samples
                        ));
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    log::info!("Starting GPU Path Tracer");
    log::info!("Controls: Click to capture mouse, WASD to move, Space/Shift for up/down, Esc to release/quit");

    let event_loop = EventLoop::new().expect("Failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::new();
    event_loop.run_app(&mut app).expect("Event loop error");
}

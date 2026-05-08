use glam::Vec3;
use std::f32::consts::FRAC_PI_4;

/// Interactive camera with WASD + mouse look.
pub struct Camera {
    pub position: Vec3,
    pub yaw: f32,   // radians, 0 = -Z
    pub pitch: f32, // radians
    pub fov_y: f32, // vertical FOV in radians
    pub aspect: f32,
    pub move_speed: f32,
    pub look_speed: f32,
    // Track which keys are held
    pub forward: bool,
    pub backward: bool,
    pub left: bool,
    pub right: bool,
    pub up: bool,
    pub down: bool,
    pub dirty: bool, // true if camera moved since last frame
}

impl Camera {
    pub fn new(position: Vec3, yaw: f32, pitch: f32) -> Self {
        Self {
            position,
            yaw,
            pitch,
            fov_y: FRAC_PI_4 * 2.0, // 90 degrees
            aspect: 1.0,
            move_speed: 2.0,
            look_speed: 0.003,
            forward: false,
            backward: false,
            left: false,
            right: false,
            up: false,
            down: false,
            dirty: true,
        }
    }

    pub fn forward_dir(&self) -> Vec3 {
        Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            -self.yaw.cos() * self.pitch.cos(),
        )
        .normalize()
    }

    pub fn right_dir(&self) -> Vec3 {
        self.forward_dir().cross(Vec3::Y).normalize()
    }

    pub fn up_dir(&self) -> Vec3 {
        self.right_dir().cross(self.forward_dir()).normalize()
    }

    /// Returns the FOV factor for ray generation: tan(fov_y / 2)
    pub fn fov_factor(&self) -> f32 {
        (self.fov_y * 0.5).tan()
    }

    pub fn update(&mut self, dt: f32) {
        let fwd = self.forward_dir();
        let right = self.right_dir();
        let speed = self.move_speed * dt;

        let mut moved = false;
        if self.forward {
            self.position += fwd * speed;
            moved = true;
        }
        if self.backward {
            self.position -= fwd * speed;
            moved = true;
        }
        if self.right {
            self.position += right * speed;
            moved = true;
        }
        if self.left {
            self.position -= right * speed;
            moved = true;
        }
        if self.up {
            self.position += Vec3::Y * speed;
            moved = true;
        }
        if self.down {
            self.position -= Vec3::Y * speed;
            moved = true;
        }
        if moved {
            self.dirty = true;
        }
    }

    pub fn rotate(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * self.look_speed;
        self.pitch -= dy * self.look_speed;
        self.pitch = self.pitch.clamp(-1.5, 1.5);
        self.dirty = true;
    }
}

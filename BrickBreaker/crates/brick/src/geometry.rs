//! Field geometry and physics constants, in screen pixels of the 1179 x 2556 iPhone display
//! (y grows downward) and 60 Hz frames. Calibrated against screen recordings with tools/
//! (see README: bounce-plane regression, volley replays).

use serde::{Deserialize, Serialize};

pub const COLS: usize = 7;
/// Grid rows 0..=8. A new row spawns at row 0 and slides to row 1 before the player aims;
/// blocks live in rows 1..=7, and a block pushed into row 8 (the launcher row) ends the game.
pub const ROWS: usize = 9;
pub const LAST_ROW: usize = 7;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Geometry {
    /// Left wall x (ball centre bounces at `left + radius`).
    pub left: f64,
    /// Right wall x.
    pub right: f64,
    /// Horizontal cell pitch.
    pub cell_w: f64,
    /// Vertical cell pitch.
    pub cell_h: f64,
    /// x of the left edge of the block in column 0.
    pub block_x0: f64,
    /// y of the top edge of the block in row 0.
    pub block_y0: f64,
    pub block_w: f64,
    pub block_h: f64,
    /// y of the ceiling (ball centre bounces at `ceiling + radius`).
    pub ceiling: f64,
    /// Effective collision radius (the drawn ball is 48 px across; the engine's contact skin
    /// makes it behave slightly larger).
    pub radius: f64,
    /// Ball centre height at launch and at rest.
    pub launch_y: f64,
    /// A falling ball lands when its centre reaches this height; the next volley launches from
    /// the x where the first ball landed.
    pub floor_y: f64,
    /// Ball speed in px per frame (60 Hz).
    pub speed: f64,
    /// Frames between consecutive launches.
    pub interval: f64,
    /// Smallest allowed launch elevation above horizontal, degrees (both sides).
    pub min_angle_deg: f64,
    /// Volley time cap in frames (a ball circulating forever is treated as stuck).
    pub max_frames: f64,
}

impl Default for Geometry {
    fn default() -> Self {
        let w = 1179.0;
        let cell = w / 7.0;
        Geometry {
            left: 0.0,
            right: w,
            cell_w: cell,
            cell_h: cell,
            block_x0: (cell - 160.0) / 2.0,
            block_y0: 479.5,
            block_w: 160.0,
            block_h: 160.0,
            ceiling: 480.5,
            radius: 24.5,
            launch_y: 1962.3,
            floor_y: 1966.0,
            speed: 35.12,
            interval: 6.0,
            min_angle_deg: 15.0,
            max_frames: 7200.0,
        }
    }
}

impl Geometry {
    #[inline]
    pub fn block_rect(&self, r: usize, c: usize) -> [f64; 4] {
        let x0 = self.block_x0 + c as f64 * self.cell_w;
        let y0 = self.block_y0 + r as f64 * self.cell_h;
        [x0, y0, x0 + self.block_w, y0 + self.block_h]
    }

    /// Launch x is clamped to where a resting ball fits.
    #[inline]
    pub fn clamp_launch_x(&self, x: f64) -> f64 {
        x.clamp(self.left + self.radius, self.right - self.radius)
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        serde_json::from_str(&s).map_err(|e| format!("{path}: {e}"))
    }
}

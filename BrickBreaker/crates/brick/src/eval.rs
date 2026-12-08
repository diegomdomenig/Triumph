//! Heuristic value of the board a volley leaves behind (before the shift and spawn).
//!
//! The score is the number of hits, and every block has to die before it reaches the launcher
//! row, so the long-run score is driven by how long the game lasts. Points from a volley are
//! counted exactly; what the board is worth afterwards is estimated from danger features
//! measured in "turns of future points", scaled by the points a turn is worth at this stage.

use crate::board::Board;
use crate::geometry::{Geometry, COLS, LAST_ROW};
use crate::spawn::hp_for_turn;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Weights {
    /// Per pre-shift row r = 1..=6: weight on (hp in row r) / (next ball count). Row 6 must be
    /// cleared by the very next volley, row 5 within two, and so on.
    pub row_hp: [f64; 6],
    /// Per pre-shift row: weight on the number of blocks.
    pub row_count: [f64; 6],
    /// Weight on columns with no block at all (lanes to the ceiling).
    pub open_cols: f64,
    /// Weight on |launch x - centre| / half-width.
    pub edge: f64,
    /// Weight on total hp / next ball count.
    pub total_hp: f64,
    /// Value of losing the game, in turns of future points (applied as a penalty).
    pub death: f64,
    /// Multiplier on immediate damage (1 = score points at face value).
    pub damage: f64,
}

impl Default for Weights {
    fn default() -> Self {
        Weights {
            row_hp: [0.0, 0.0, 0.05, 0.15, 0.45, 1.6],
            row_count: [0.0, 0.0, 0.0, 0.05, 0.15, 0.6],
            open_cols: -0.15,
            edge: 0.05,
            total_hp: 0.02,
            death: 25.0,
            damage: 1.0,
        }
    }
}

/// Features of a post-volley board. `turn` is the turn just played (ball count = turn).
#[derive(Clone, Debug, Default)]
pub struct Features {
    pub row_hp: [f64; 6],
    pub row_count: [f64; 6],
    pub open_cols: f64,
    pub edge: f64,
    pub total_hp: f64,
    pub dead: bool,
}

pub fn features(g: &Geometry, board: &Board, land_x: f64, next_balls: u32) -> Features {
    let mut f = Features::default();
    f.dead = board.deadly();
    let nb = next_balls.max(1) as f64;
    let mut open = 0;
    for c in 0..COLS {
        if (1..=LAST_ROW).all(|r| board.hp[r][c] == 0) {
            open += 1;
        }
    }
    let mut total = 0.0;
    for r in 1..=6 {
        let mut hp = 0.0;
        let mut cnt = 0.0;
        for c in 0..COLS {
            let h = board.hp[r][c];
            if h > 0 {
                hp += h as f64;
                cnt += 1.0;
            }
        }
        f.row_hp[r - 1] = hp / nb;
        f.row_count[r - 1] = cnt;
        total += hp;
    }
    f.total_hp = total / nb;
    f.open_cols = open as f64;
    let mid = (g.left + g.right) / 2.0;
    f.edge = ((land_x - mid).abs() / (mid - g.left)).min(1.0);
    f
}

/// Points a turn is worth around `turn` (about 3.3 blocks of that turn's hp).
pub fn turn_value(turn: u32) -> f64 {
    3.3 * hp_for_turn(turn + 1) as f64
}

/// Value of a volley outcome: damage plus the (negative) danger of the board it leaves.
pub fn value(w: &Weights, f: &Features, damage: u64, turn: u32) -> f64 {
    let tv = turn_value(turn);
    if f.dead {
        return w.damage * damage as f64 - w.death * tv;
    }
    let mut danger = 0.0;
    for i in 0..6 {
        danger += w.row_hp[i] * f.row_hp[i] + w.row_count[i] * f.row_count[i];
    }
    danger += w.open_cols * f.open_cols + w.edge * f.edge + w.total_hp * f.total_hp;
    w.damage * damage as f64 - danger * tv
}

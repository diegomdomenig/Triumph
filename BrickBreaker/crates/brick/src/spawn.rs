//! New-row model, fitted to recordings (35 rows from 3 games).
//!
//! * Every block in a row has the same hp, which depends only on the turn (same values in
//!   different games): 1 2 3 5 6 8 10 12 13 15 17 19 21 23 25 27 29 32 34 36 38 for turns 1..21,
//!   then (extrapolated) +2 per turn.
//! * A row holds 1..5 blocks (never 6 or 7 observed): 1:2, 2:6, 3:13, 4:8, 5:6 of 35 rows.
//!   Columns look uniform.
//! * The ball count is the turn number (one extra ball per turn, no pickups observed).

use crate::geometry::COLS;
use crate::rng::Rng;

pub const HP_TABLE: [u32; 21] = [1, 2, 3, 5, 6, 8, 10, 12, 13, 15, 17, 19, 21, 23, 25, 27, 29, 32, 34, 36, 38];

/// hp of the row spawned at the start of `turn` (1-based).
pub fn hp_for_turn(turn: u32) -> u32 {
    let t = turn.max(1) as usize;
    if t <= HP_TABLE.len() {
        HP_TABLE[t - 1]
    } else {
        HP_TABLE[HP_TABLE.len() - 1] + 2 * (t - HP_TABLE.len()) as u32
    }
}

/// Weights for 1..=7 blocks in a row.
pub const COUNT_WEIGHTS: [f64; 7] = [2.0, 6.0, 13.0, 8.0, 6.0, 0.0, 0.0];

pub fn random_row(rng: &mut Rng, hp: u32) -> [u32; COLS] {
    let total: f64 = COUNT_WEIGHTS.iter().sum();
    let mut u = rng.f64() * total;
    let mut k = 1;
    for (i, w) in COUNT_WEIGHTS.iter().enumerate() {
        if u < *w {
            k = i + 1;
            break;
        }
        u -= w;
    }
    let mut cols: [usize; COLS] = [0, 1, 2, 3, 4, 5, 6];
    for i in 0..k {
        let j = i + rng.below((COLS - i) as u64) as usize;
        cols.swap(i, j);
    }
    let mut row = [0u32; COLS];
    for &c in &cols[..k] {
        row[c] = hp;
    }
    row
}

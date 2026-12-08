//! Block grid and the between-volley state.

use crate::geometry::{COLS, LAST_ROW, ROWS};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Board {
    /// hp[r][c]; 0 = empty.
    pub hp: [[u32; COLS]; ROWS],
}

impl Board {
    pub fn get(&self, r: usize, c: usize) -> u32 {
        self.hp[r][c]
    }

    pub fn total_hp(&self) -> u64 {
        self.hp.iter().flatten().map(|&h| h as u64).sum()
    }

    pub fn count(&self) -> usize {
        self.hp.iter().flatten().filter(|&&h| h > 0).count()
    }

    /// Lowest occupied row, if any.
    pub fn lowest_row(&self) -> Option<usize> {
        (0..ROWS).rev().find(|&r| self.hp[r].iter().any(|&h| h > 0))
    }

    /// True if any block sits in the last row: it would be pushed into the launcher row by the
    /// next shift, which ends the game.
    pub fn deadly(&self) -> bool {
        self.hp[LAST_ROW].iter().any(|&h| h > 0)
    }

    /// Shift every row down by one (row 8 must be empty) and put `new_row` in row 1.
    pub fn shift_and_spawn(&mut self, new_row: [u32; COLS]) {
        for r in (2..ROWS).rev() {
            self.hp[r] = self.hp[r - 1];
        }
        self.hp[1] = new_row;
        self.hp[0] = [0; COLS];
    }
}

/// A position the player aims from: the board as shown, where the launcher sits, and how many
/// balls will be fired.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Position {
    /// Map "r,c" -> hp, rows 1..=7 as shown on screen.
    pub blocks: std::collections::BTreeMap<String, u32>,
    pub launch_x: f64,
    pub balls: u32,
    /// Turn number; defaults to the ball count (one ball is added per turn).
    #[serde(default)]
    pub turn: Option<u32>,
    #[serde(default)]
    pub score: Option<u64>,
}

impl Position {
    pub fn board(&self) -> Result<Board, String> {
        let mut b = Board::default();
        for (k, &hp) in &self.blocks {
            let mut it = k.split(',');
            let r: usize = it.next().ok_or("bad key")?.trim().parse().map_err(|_| format!("bad key {k}"))?;
            let c: usize = it.next().ok_or("bad key")?.trim().parse().map_err(|_| format!("bad key {k}"))?;
            if r >= ROWS || c >= COLS {
                return Err(format!("cell {k} out of range"));
            }
            b.hp[r][c] = hp;
        }
        Ok(b)
    }
}

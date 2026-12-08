//! Naive 2D-array reference implementation of the rules, used by property tests
//! to cross-check the bitboard engine. Deliberately written without any of the
//! bitboard code paths.

use crate::scoring::ScoreConfig;

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct RefGame {
    pub grid: [[bool; 8]; 8],
    pub streak: u32,
    pub since_clear: u32,
    pub score: u64,
}

/// Cells of a piece as (row, col) offsets, read from its ASCII rows.
pub fn cells_from_rows(rows: &[String]) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    for (r, line) in rows.iter().enumerate() {
        for (c, ch) in line.chars().enumerate() {
            if ch == '#' {
                v.push((r, c));
            }
        }
    }
    v
}

impl RefGame {
    pub fn from_bits(bits: u64) -> RefGame {
        let mut g = RefGame::default();
        for r in 0..8 {
            for c in 0..8 {
                g.grid[r][c] = bits >> (r * 8 + c) & 1 == 1;
            }
        }
        g
    }

    pub fn to_bits(&self) -> u64 {
        let mut b = 0u64;
        for r in 0..8 {
            for c in 0..8 {
                if self.grid[r][c] {
                    b |= 1 << (r * 8 + c);
                }
            }
        }
        b
    }

    pub fn can_place(&self, cells: &[(usize, usize)], row: usize, col: usize) -> bool {
        cells.iter().all(|&(dr, dc)| {
            let (r, c) = (row + dr, col + dc);
            r < 8 && c < 8 && !self.grid[r][c]
        })
    }

    pub fn legal_positions(&self, cells: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        for r in 0..8 {
            for c in 0..8 {
                if self.can_place(cells, r, c) {
                    v.push((r, c));
                }
            }
        }
        v
    }

    /// Place (must be legal), clear lines, score. Returns (lines cleared, points).
    pub fn place(&mut self, cells: &[(usize, usize)], row: usize, col: usize, cfg: &ScoreConfig) -> (u32, u64) {
        assert!(self.can_place(cells, row, col));
        for &(dr, dc) in cells {
            self.grid[row + dr][col + dc] = true;
        }
        let full_rows: Vec<usize> = (0..8).filter(|&r| (0..8).all(|c| self.grid[r][c])).collect();
        let full_cols: Vec<usize> = (0..8).filter(|&c| (0..8).all(|r| self.grid[r][c])).collect();
        for &r in &full_rows {
            for c in 0..8 {
                self.grid[r][c] = false;
            }
        }
        for &c in &full_cols {
            for r in 0..8 {
                self.grid[r][c] = false;
            }
        }
        let lines = (full_rows.len() + full_cols.len()) as u32;
        let mut pts = cells.len() as u64 * cfg.points_per_cell;
        if lines > 0 {
            self.streak += 1;
            self.since_clear = 0;
            let mut mult = 1 + cfg.combo_step * (self.streak as u64 - 1);
            if cfg.max_combo_multiplier > 0 && mult > cfg.max_combo_multiplier {
                mult = cfg.max_combo_multiplier;
            }
            let per = if cfg.multi_line_bonus { lines as u64 } else { 1 };
            pts += cfg.points_per_line * lines as u64 * per * mult;
        } else if self.streak > 0 {
            self.since_clear += 1;
            if self.since_clear >= cfg.combo_reset_after {
                self.streak = 0;
                self.since_clear = 0;
            }
        }
        self.score += pts;
        (lines, pts)
    }
}

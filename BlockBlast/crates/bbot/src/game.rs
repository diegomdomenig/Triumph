//! Game state and rules.

use crate::board::{Board, Cleared};
use crate::piece::{PieceId, PieceSet};
use crate::scoring::{Combo, ScoreConfig};
use std::fmt;

/// A tray of up to 3 pieces still to be placed (`None` = already placed).
pub type Tray = [Option<PieceId>; 3];

/// One placement: tray slot, piece, and the anchor (top-left of the piece's bounding box).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Placement {
    pub slot: u8,
    pub piece: PieceId,
    /// `row * 8 + col` of the top-left corner of the piece's bounding box.
    pub anchor: u8,
}

impl Placement {
    pub fn row(self) -> usize {
        self.anchor as usize / 8
    }
    pub fn col(self) -> usize {
        self.anchor as usize % 8
    }
}

impl fmt::Display for Placement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "slot {} piece #{} at (row {}, col {})", self.slot, self.piece, self.row(), self.col())
    }
}

/// Outcome of applying one placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepResult {
    pub mask: u64,
    pub cleared: Cleared,
    pub points: u64,
    pub combo: Combo,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MoveError {
    EmptySlot,
    WrongPiece,
    OutOfBounds,
    Overlap,
}

impl fmt::Display for MoveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            MoveError::EmptySlot => "tray slot is empty",
            MoveError::WrongPiece => "piece does not match tray slot",
            MoveError::OutOfBounds => "piece does not fit inside the board",
            MoveError::Overlap => "piece overlaps filled cells",
        })
    }
}

impl std::error::Error for MoveError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameState {
    pub board: Board,
    pub combo: Combo,
    pub tray: Tray,
    pub score: u64,
    /// Trays dealt so far.
    pub trays: u64,
    /// Pieces placed so far.
    pub placements: u64,
    pub lines_cleared: u64,
}

impl Default for GameState {
    fn default() -> Self {
        GameState {
            board: Board::EMPTY,
            combo: Combo::default(),
            tray: [None; 3],
            score: 0,
            trays: 0,
            placements: 0,
            lines_cleared: 0,
        }
    }
}

/// Place a piece on a board (no tray bookkeeping): returns the new board and scoring.
#[inline(always)]
pub fn apply_mask(
    board: Board,
    mask: u64,
    cells: u32,
    combo: Combo,
    scoring: &ScoreConfig,
) -> (Board, StepResult) {
    let (b, cleared) = board.place(mask);
    let (points, combo) = scoring.score(cells, cleared.lines(), combo);
    (b, StepResult { mask, cleared, points, combo })
}

impl GameState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn tray_is_empty(&self) -> bool {
        self.tray.iter().all(Option::is_none)
    }

    pub fn deal(&mut self, pieces: [PieceId; 3]) {
        debug_assert!(self.tray_is_empty());
        self.tray = pieces.map(Some);
        self.trays += 1;
    }

    /// Remaining pieces in the tray.
    pub fn remaining(&self) -> Vec<(u8, PieceId)> {
        self.tray
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.map(|p| (i as u8, p)))
            .collect()
    }

    /// Check legality without changing anything; returns the placement mask.
    pub fn check(&self, set: &PieceSet, mv: Placement) -> Result<u64, MoveError> {
        let slot = self.tray.get(mv.slot as usize).ok_or(MoveError::EmptySlot)?;
        let id = slot.ok_or(MoveError::EmptySlot)?;
        if id != mv.piece {
            return Err(MoveError::WrongPiece);
        }
        let piece = set.get(id);
        if mv.anchor >= 64 || piece.anchor_mask & (1u64 << mv.anchor) == 0 {
            return Err(MoveError::OutOfBounds);
        }
        let mask = piece.mask_at(mv.anchor as u32);
        if !self.board.fits(mask) {
            return Err(MoveError::Overlap);
        }
        Ok(mask)
    }

    /// Apply a placement: place, clear lines, score.
    pub fn apply(&mut self, set: &PieceSet, scoring: &ScoreConfig, mv: Placement) -> Result<StepResult, MoveError> {
        let mask = self.check(set, mv)?;
        let (b, r) = apply_mask(self.board, mask, set.get(mv.piece).cells, self.combo, scoring);
        self.board = b;
        self.combo = r.combo;
        self.score += r.points;
        self.placements += 1;
        self.lines_cleared += r.cleared.lines() as u64;
        self.tray[mv.slot as usize] = None;
        Ok(r)
    }

    /// The game is over when no remaining tray piece fits anywhere.
    /// (With an empty tray the game is not over: a new tray is dealt.)
    pub fn is_game_over(&self, set: &PieceSet) -> bool {
        if self.tray_is_empty() {
            return false;
        }
        self.tray
            .iter()
            .flatten()
            .all(|&p| set.get(p).fit_map(self.board.0) == 0)
    }
}

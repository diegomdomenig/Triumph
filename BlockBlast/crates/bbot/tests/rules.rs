//! Rule tests: legality, line clears, placement order, game over, scoring and combos.

use bbot::board::{bit, Board, COL_MASKS, ROW_MASKS};
use bbot::game::{GameState, MoveError, Placement};
use bbot::piece::{PieceId, PieceSet};
use bbot::scoring::{Combo, ScoreConfig};

fn set() -> PieceSet {
    PieceSet::default_set()
}

fn id(set: &PieceSet, name: &str) -> PieceId {
    set.by_name(name).unwrap()
}

fn mv(slot: u8, piece: PieceId, row: usize, col: usize) -> Placement {
    Placement { slot, piece, anchor: (row * 8 + col) as u8 }
}

/// Only the main diagonal is empty.
fn diagonal() -> Board {
    Board(!(0..8).fold(0u64, |a, i| a | bit(i, i)))
}

#[test]
fn legality_bounds_overlap_and_slots() {
    let set = set();
    let sc = ScoreConfig::default();
    let o2 = id(&set, "O2");
    let dot = id(&set, "dot");
    let mut g = GameState::new();
    g.board = Board(bit(4, 4));
    g.deal([o2, dot, o2]);
    assert_eq!(g.check(&set, mv(0, o2, 7, 0)), Err(MoveError::OutOfBounds));
    assert_eq!(g.check(&set, mv(0, o2, 0, 7)), Err(MoveError::OutOfBounds));
    assert_eq!(g.check(&set, mv(0, o2, 3, 3)), Err(MoveError::Overlap));
    assert_eq!(g.check(&set, mv(0, dot, 0, 0)), Err(MoveError::WrongPiece));
    assert!(g.check(&set, mv(0, o2, 3, 5)).is_ok());
    g.apply(&set, &sc, mv(1, dot, 0, 0)).unwrap();
    assert_eq!(g.check(&set, mv(1, dot, 1, 1)), Err(MoveError::EmptySlot));
    assert_eq!(g.board, Board(bit(4, 4) | bit(0, 0)));
}

#[test]
fn row_clear_scores_and_empties_row() {
    let set = set();
    let sc = ScoreConfig::default();
    let i5 = id(&set, "I5h");
    let i3 = id(&set, "I3h");
    let mut g = GameState::new();
    g.deal([i5, i3, i3]);
    let r = g.apply(&set, &sc, mv(0, i5, 7, 0)).unwrap();
    assert_eq!(r.cleared.lines(), 0);
    let r = g.apply(&set, &sc, mv(1, i3, 7, 5)).unwrap();
    assert_eq!(r.cleared.rows, 1 << 7);
    assert_eq!(r.cleared.lines(), 1);
    assert_eq!(g.board, Board::EMPTY);
    assert_eq!(g.score, 5 + 3 + 10);
    assert_eq!(g.combo, Combo { streak: 1, since_clear: 0 });
}

#[test]
fn simultaneous_row_and_column_clear() {
    let set = set();
    let sc = ScoreConfig::default();
    let dot = id(&set, "dot");
    // Row 3 and column 5 full except their shared cell (3,5).
    let board = (ROW_MASKS[3] | COL_MASKS[5]) & !bit(3, 5) | bit(0, 0);
    let mut g = GameState::new();
    g.board = Board(board);
    g.deal([dot, dot, dot]);
    let r = g.apply(&set, &sc, mv(0, dot, 3, 5)).unwrap();
    assert_eq!(r.cleared.rows, 1 << 3);
    assert_eq!(r.cleared.cols, 1 << 5);
    assert_eq!(r.cleared.lines(), 2);
    assert_eq!(g.board, Board(bit(0, 0)));
    // 1 cell + 10 per line x 2 lines x 2 (multi-line bonus)
    assert_eq!(r.points, 1 + 40);
}

#[test]
fn big_multi_line_clear() {
    // An O3 completing three rows and three columns at once: 6 lines.
    let set = set();
    let sc = ScoreConfig::default();
    let o3 = id(&set, "O3");
    let hole = (0..3).fold(0u64, |a, r| a | (0b111 << (r * 8)));
    let lines = ROW_MASKS[0] | ROW_MASKS[1] | ROW_MASKS[2] | COL_MASKS[0] | COL_MASKS[1] | COL_MASKS[2];
    let mut g = GameState::new();
    g.board = Board(lines & !hole);
    assert!(!g.board.has_full_line());
    g.deal([o3, o3, o3]);
    let r = g.apply(&set, &sc, mv(0, o3, 0, 0)).unwrap();
    assert_eq!(r.cleared.lines(), 6);
    assert_eq!(g.board, Board::EMPTY);
    assert_eq!(r.points, 9 + 10 * 6 * 6);
}

#[test]
fn placement_order_matters() {
    // On the diagonal board an I3 fits nowhere; the dot completes row r and column r,
    // after which the I3 fits in the cleared row.
    let set = set();
    let sc = ScoreConfig::default();
    let i3 = id(&set, "I3h");
    let dot = id(&set, "dot");

    let mut g = GameState::new();
    g.board = diagonal();
    g.deal([i3, dot, dot]);
    // I3 first: impossible anywhere.
    for r in 0..8 {
        for c in 0..6 {
            assert!(g.check(&set, mv(0, i3, r, c)).is_err());
        }
    }
    // Dot first, then I3.
    g.apply(&set, &sc, mv(1, dot, 0, 0)).unwrap();
    assert!(g.check(&set, mv(0, i3, 0, 1)).is_ok());
    g.apply(&set, &sc, mv(0, i3, 0, 1)).unwrap();
}

#[test]
fn game_over_detection() {
    let set = set();
    let sc = ScoreConfig::default();
    let o2 = id(&set, "O2");
    let dot = id(&set, "dot");
    let mut g = GameState::new();
    g.board = diagonal();
    assert!(!g.is_game_over(&set), "empty tray is not game over");
    g.deal([o2, o2, o2]);
    assert!(g.is_game_over(&set));

    let o3 = id(&set, "O3");
    let mut g = GameState::new();
    g.board = diagonal();
    g.deal([o3, dot, o3]);
    assert!(!g.is_game_over(&set));
    g.apply(&set, &sc, mv(1, dot, 3, 3)).unwrap();
    // Row 3 and column 3 are now empty (and a 2x2 would fit), but no 3x3 block is free.
    assert!(g.is_game_over(&set));
}

#[test]
fn combo_streak_over_a_sequence() {
    let set = set();
    let sc = ScoreConfig::default();
    let i4 = id(&set, "I4h");
    let dot = id(&set, "dot");
    let mut g = GameState::new();
    g.deal([i4, i4, dot]);
    g.apply(&set, &sc, mv(0, i4, 0, 0)).unwrap(); // no clear, no streak
    assert_eq!(g.combo, Combo::default());
    let r = g.apply(&set, &sc, mv(1, i4, 0, 4)).unwrap(); // clears row 0: streak 1
    assert_eq!(r.points, 4 + 10);
    assert_eq!(g.combo.streak, 1);
    g.apply(&set, &sc, mv(2, dot, 5, 5)).unwrap(); // miss 1
    assert_eq!(g.combo, Combo { streak: 1, since_clear: 1 });
    g.deal([i4, i4, dot]);
    g.apply(&set, &sc, mv(0, i4, 1, 0)).unwrap(); // miss 2
    assert_eq!(g.combo, Combo { streak: 1, since_clear: 2 });
    let r = g.apply(&set, &sc, mv(1, i4, 1, 4)).unwrap(); // clears row 1: streak 2 => x2
    assert_eq!(r.points, 4 + 10 * 2);
    assert_eq!(g.combo, Combo { streak: 2, since_clear: 0 });
    g.apply(&set, &sc, mv(2, dot, 6, 6)).unwrap(); // miss 1
    g.deal([dot, dot, dot]);
    g.apply(&set, &sc, mv(0, dot, 7, 0)).unwrap(); // miss 2
    g.apply(&set, &sc, mv(1, dot, 7, 1)).unwrap(); // miss 3 => reset
    assert_eq!(g.combo, Combo::default());
    assert_eq!(g.score, 4 + 14 + 1 + 4 + 24 + 1 + 1 + 1);
}

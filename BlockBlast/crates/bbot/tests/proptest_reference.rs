//! Property tests: the bitboard engine agrees with the naive 2D-array reference.
#![allow(clippy::needless_range_loop)]

use bbot::board::{clear_lines, clear_lines_simple, Board};
use bbot::game::{GameState, Placement};
use bbot::piece::PieceSet;
use bbot::reference::{cells_from_rows, RefGame};
use bbot::scoring::ScoreConfig;
use proptest::prelude::*;

fn score_configs() -> impl Strategy<Value = ScoreConfig> {
    (0u64..3, 0u64..30, any::<bool>(), 0u64..3, 1u32..5, 0u64..4).prop_map(
        |(ppc, ppl, multi, step, reset, cap)| ScoreConfig {
            points_per_cell: ppc,
            points_per_line: ppl,
            multi_line_bonus: multi,
            combo_step: step,
            combo_reset_after: reset,
            max_combo_multiplier: cap,
        },
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]

    /// Fast line clearing == mask-table version == reference grid version.
    #[test]
    fn clear_lines_agree(b in any::<u64>()) {
        let (fast, cl) = clear_lines(b);
        prop_assert_eq!((fast, cl), clear_lines_simple(b));
        let mut g = RefGame::from_bits(b);
        // Use the reference clear by placing an empty piece is not possible; replicate manually:
        let full_rows: Vec<usize> = (0..8).filter(|&r| (0..8).all(|c| g.grid[r][c])).collect();
        let full_cols: Vec<usize> = (0..8).filter(|&c| (0..8).all(|r| g.grid[r][c])).collect();
        for &r in &full_rows { for c in 0..8 { g.grid[r][c] = false; } }
        for &c in &full_cols { for r in 0..8 { g.grid[r][c] = false; } }
        prop_assert_eq!(fast, g.to_bits());
        prop_assert_eq!(cl.lines() as usize, full_rows.len() + full_cols.len());
    }

    /// Legal positions from the fit map == reference scan, on arbitrary boards.
    #[test]
    fn legal_positions_agree(b in any::<u64>(), density in 0u32..4) {
        let set = PieceSet::default_set();
        // Thin the board out to get a range of densities.
        let mut board = b;
        for k in 0..density { board &= b.rotate_left(7 + 11 * k); }
        let rg = RefGame::from_bits(board);
        for p in &set.pieces {
            let cells = cells_from_rows(&p.to_rows());
            let expect: Vec<(usize, usize)> = rg.legal_positions(&cells);
            let mut fm = p.fit_map(board);
            let mut got = Vec::new();
            while fm != 0 {
                let a = fm.trailing_zeros() as usize;
                fm &= fm - 1;
                got.push((a / 8, a % 8));
            }
            prop_assert_eq!(&got, &expect, "piece {}", p.name);
            // And the precomputed placement list agrees too.
            let from_list: Vec<(usize, usize)> = p.legal_masks(Board(board)).map(|(a, _)| (a as usize / 8, a as usize % 8)).collect();
            prop_assert_eq!(&from_list, &expect);
        }
    }

    /// Random games: every placement gives the same board, lines, points and combo in both engines.
    #[test]
    fn random_games_agree(choices in prop::collection::vec((any::<u16>(), any::<u16>()), 1..300), cfg in score_configs()) {
        let set = PieceSet::default_set();
        let mut g = GameState::new();
        let mut r = RefGame::default();
        for (pc, pos) in choices {
            let pid = (pc as usize % set.len()) as u16;
            let piece = set.get(pid);
            let cells = cells_from_rows(&piece.to_rows());
            let legal = r.legal_positions(&cells);
            // Legality agrees for every anchor.
            for row in 0..8 {
                for col in 0..8 {
                    let ok_ref = r.can_place(&cells, row, col);
                    let ok_bb = piece.mask_at_rc(row, col).is_some_and(|m| g.board.fits(m));
                    prop_assert_eq!(ok_ref, ok_bb);
                }
            }
            if legal.is_empty() {
                continue;
            }
            let (row, col) = legal[pos as usize % legal.len()];
            g.tray = [Some(pid), None, None];
            let res = g.apply(&set, &cfg, Placement { slot: 0, piece: pid, anchor: (row * 8 + col) as u8 }).unwrap();
            let (lines, pts) = r.place(&cells, row, col, &cfg);
            prop_assert_eq!(g.board.0, r.to_bits());
            prop_assert_eq!(res.cleared.lines(), lines);
            prop_assert_eq!(res.points, pts);
            prop_assert_eq!(g.score, r.score);
            prop_assert_eq!(g.combo.streak, r.streak);
            prop_assert_eq!(g.combo.since_clear, r.since_clear);
            prop_assert!(!g.board.has_full_line());
        }
    }
}

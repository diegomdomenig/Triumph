//! Tray feasibility (can all pieces be placed, in some order?) and the exact
//! probability that a random next tray cannot be fully placed.

use crate::board::clear_lines;
use crate::piece::{Piece, PieceSet};

/// Can the two pieces `a` and `b` both be placed on `board` (either order, clears applied)?
#[inline]
fn pair_feasible(board: u64, a: &Piece, b: &Piece) -> bool {
    let fa = a.fit_map(board);
    let fb = b.fit_map(board);
    if fa == 0 && fb == 0 {
        return false;
    }
    // If one piece does not fit now, the other must clear a line first.
    for (first, fm_first, second, second_fits_now) in [(a, fa, b, fb != 0), (b, fb, a, fa != 0)] {
        let mut fm = fm_first;
        while fm != 0 {
            let p = fm.trailing_zeros();
            fm &= fm - 1;
            let placed = board | (first.shape << p);
            let (nb, cl) = clear_lines(placed);
            if !second_fits_now && cl.rows == 0 && cl.cols == 0 {
                continue;
            }
            if second.fit_map(nb) != 0 {
                return true;
            }
        }
    }
    false
}

/// Can all 3 pieces be placed on `board` in some order?
pub fn tray3_feasible(board: u64, t: [&Piece; 3]) -> bool {
    // Try the most constrained piece first: success is usually found on the first branch.
    let fits = [t[0].fit_map(board), t[1].fit_map(board), t[2].fit_map(board)];
    let unfit = fits.iter().filter(|&&f| f == 0).count();
    if unfit == 3 {
        return false;
    }
    let mut order = [0usize, 1, 2];
    order.sort_by_key(|&i| if fits[i] == 0 { u32::MAX } else { fits[i].count_ones() });
    for (oi, &i) in order.iter().enumerate() {
        if fits[i] == 0 {
            continue;
        }
        // Skip an identical piece already tried as the first piece.
        if order[..oi].iter().any(|&j| t[j].shape == t[i].shape) {
            continue;
        }
        let (j, k) = match i {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        // If some other piece does not fit now, this first placement must clear a line,
        // or the pair placement must (handled by pair_feasible).
        let mut fm = fits[i];
        while fm != 0 {
            let p = fm.trailing_zeros();
            fm &= fm - 1;
            let (nb, _) = clear_lines(board | (t[i].shape << p));
            if pair_feasible(nb, t[j], t[k]) {
                return true;
            }
        }
    }
    false
}

/// Exact probability that a tray of 3 pieces drawn independently from `probs`
/// cannot be fully placed on `board`. Enumerates all multisets of 3 pieces.
pub fn dead_tray_probability(board: u64, set: &PieceSet, probs: &[f64]) -> f64 {
    let ids: Vec<usize> = (0..set.len()).filter(|&i| probs[i] > 0.0).collect();
    let mut dead = 0.0;
    for (x, &a) in ids.iter().enumerate() {
        for (y, &b) in ids.iter().enumerate().skip(x) {
            for &c in ids.iter().skip(y) {
                // Multinomial weight of the multiset {a, b, c}.
                let mult = if a == b && b == c {
                    1.0
                } else if a == b || b == c {
                    3.0
                } else {
                    6.0
                };
                let p = mult * probs[a] * probs[b] * probs[c];
                let t = [&set.pieces[a], &set.pieces[b], &set.pieces[c]];
                if !tray3_feasible(board, t) {
                    dead += p;
                }
            }
        }
    }
    dead
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{bit, Board};
    use crate::eval::{EvalWeights, Evaluator};
    use crate::scoring::{Combo, ScoreConfig};
    use crate::search::TraySearch;

    #[test]
    fn agrees_with_full_search() {
        let set = PieceSet::default_set();
        let sc = ScoreConfig::default();
        let ev = Evaluator::new(&set, EvalWeights::basic());
        let mut s = TraySearch::new();
        let mut x = 7u64;
        let n = set.len() as u64;
        for i in 0..3000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut board = x & x.rotate_left(17) | (x.rotate_left(5) & x.rotate_left(41));
            if i % 3 == 0 {
                board |= x.rotate_left(29);
            }
            let board = clear_lines(board).0;
            let t = [(x >> 8) % n, (x >> 20) % n, (x >> 32) % n].map(|v| v as u16);
            let pieces = [(0u8, t[0]), (1, t[1]), (2, t[2])];
            let full = s.search(Board(board), Combo::default(), &pieces, &set, &sc, &ev, 1);
            let feas = tray3_feasible(board, t.map(|id| set.get(id)));
            assert_eq!(feas, !full.top.is_empty(), "board {board:#x} tray {t:?}");
        }
    }

    #[test]
    fn dead_probability_bounds() {
        let set = PieceSet::default_set();
        let probs = set.probs.clone();
        assert_eq!(dead_tray_probability(0, &set, &probs), 0.0);
        // Diagonal board: only the dot fits.
        let diag = !(0..8).fold(0u64, |a, i| a | bit(i, i));
        let p = dead_tray_probability(diag, &set, &probs);
        assert!(p > 0.9 && p < 1.0, "{p}");
        // Probabilities over all multisets sum to 1.
        let ids = set.len();
        let mut total = 0.0;
        for a in 0..ids {
            for b in a..ids {
                for c in b..ids {
                    let m = if a == b && b == c { 1.0 } else if a == b || b == c { 3.0 } else { 6.0 };
                    total += m * probs[a] * probs[b] * probs[c];
                }
            }
        }
        assert!((total - 1.0).abs() < 1e-9);
    }
}

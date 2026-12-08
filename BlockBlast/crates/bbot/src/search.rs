//! Stage 1: exhaustive tray search.
//!
//! Breadth-first over "pieces placed so far". Layer `d` holds every distinct
//! state reachable after `d` placements, deduplicated on
//! `(board, remaining pieces, combo state)`; when two paths reach the same
//! state only the one with more points is kept (the future is identical and
//! the evaluation is increasing in points). Identical pieces in the tray are
//! always placed lowest-slot-first, so duplicate orders are never generated.
//! Final boards are scored with the evaluator; board features are cached per
//! board because many orders/combos lead to the same final board.

use crate::board::{clear_lines, Board};
use crate::eval::Evaluator;
use crate::game::{GameState, Placement};
use crate::piece::{PieceId, PieceSet};
use crate::scoring::{Combo, ScoreConfig};
use rustc_hash::FxHashMap;
use std::collections::hash_map::Entry;

/// A complete (or, if the tray cannot be fully placed, partial) line of play for one tray.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub moves: Vec<Placement>,
    /// Points scored by these moves.
    pub points: u64,
    /// Board after the moves.
    pub board: Board,
    /// Combo state after the moves.
    pub combo: Combo,
    /// Evaluation of the final position (for partial lines: the evaluation of the dead-end position).
    pub value: f32,
    /// True if every piece of the tray is placed.
    pub complete: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SearchStats {
    /// Intermediate states (after dedup) expanded.
    pub nodes: u64,
    /// Final placements generated (before dedup).
    pub leaves: u64,
    /// Distinct final boards evaluated.
    pub evals: u64,
}

#[derive(Clone, Debug, Default)]
pub struct SearchOutput {
    /// Best line, `None` if no piece of the tray can be placed.
    pub best: Option<Line>,
    /// Up to `k` best complete lines with distinct final (board, combo) states, best first.
    pub top: Vec<Line>,
    pub stats: SearchStats,
}

#[derive(Clone, Copy, Debug)]
struct Node {
    board: u64,
    points: u64,
    combo: Combo,
    parent: u32,
    remaining: u8,
    mv: Placement,
}

#[derive(Clone, Copy, Debug)]
struct Cand {
    value: f32,
    board: u64,
    points: u64,
    combo: Combo,
    parent: u32,
    mv: Placement,
}

#[derive(Clone, Copy, Debug)]
struct Partial {
    points: u64,
    placed: usize,
    value: f32,
    depth: usize,
    idx: u32,
}

impl Partial {
    /// Fallback preference: most points, then most pieces placed, then best evaluation.
    fn better_than(&self, o: &Partial) -> bool {
        (self.points, self.placed) > (o.points, o.placed)
            || ((self.points, self.placed) == (o.points, o.placed) && self.value > o.value)
    }
}

const NO_PARENT: u32 = u32::MAX;
const DUMMY_MOVE: Placement = Placement { slot: 0, piece: 0, anchor: 0 };

/// Reusable search state (buffers are kept between calls to avoid allocation).
#[derive(Default)]
pub struct TraySearch {
    layers: Vec<Vec<Node>>,
    index: FxHashMap<(u64, u64), u32>,
    cache: FxHashMap<u64, f32>,
    top: Vec<Cand>,
}

impl TraySearch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Search the remaining tray of a game state.
    pub fn search_state(
        &mut self,
        state: &GameState,
        set: &PieceSet,
        scoring: &ScoreConfig,
        eval: &Evaluator,
        k: usize,
    ) -> SearchOutput {
        let pieces = state.remaining();
        self.search(state.board, state.combo, &pieces, set, scoring, eval, k)
    }

    /// Find the best sequence placing `pieces` (tray slot, piece id) on `board`.
    ///
    /// `k` = number of distinct best complete lines to return in `top` (at least 1).
    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &mut self,
        board: Board,
        combo: Combo,
        pieces: &[(u8, PieceId)],
        set: &PieceSet,
        scoring: &ScoreConfig,
        eval: &Evaluator,
        k: usize,
    ) -> SearchOutput {
        let k = k.max(1);
        let n = pieces.len();
        assert!(n <= 8, "at most 8 pieces per search");
        let mut stats = SearchStats::default();
        self.top.clear();
        self.cache.clear();
        if self.layers.len() < n + 1 {
            self.layers.resize_with(n + 1, Vec::new);
        }
        for l in &mut self.layers {
            l.clear();
        }
        if n == 0 {
            let line = Line {
                moves: vec![],
                points: 0,
                board,
                combo,
                value: eval.value(board.0, 0, combo),
                complete: true,
            };
            return SearchOutput { best: Some(line.clone()), top: vec![line], stats };
        }

        // For slot j: true if an earlier slot holds the same piece (canonical order for duplicates).
        let mut dup_of_earlier = [false; 8];
        for j in 0..n {
            dup_of_earlier[j] = (0..j).any(|i| pieces[i].1 == pieces[j].1);
        }
        let cells: Vec<u32> = pieces.iter().map(|&(_, id)| set.get(id).cells).collect();

        self.layers[0].push(Node {
            board: board.0,
            points: 0,
            combo,
            parent: NO_PARENT,
            remaining: ((1u16 << n) - 1) as u8,
            mv: DUMMY_MOVE,
        });

        let mut partial: Option<Partial> = None;

        for depth in 0..n {
            let last = depth + 1 == n;
            let (lo, hi) = self.layers.split_at_mut(depth + 1);
            let cur = &lo[depth];
            let next = &mut hi[0];
            self.index.clear();
            stats.nodes += cur.len() as u64;

            for (ci, node) in cur.iter().enumerate() {
                let mut has_child = false;
                for j in 0..n {
                    let bitj = 1u8 << j;
                    if node.remaining & bitj == 0 {
                        continue;
                    }
                    // Identical pieces: only place the lowest remaining slot.
                    if dup_of_earlier[j] && (0..j).any(|i| node.remaining & (1 << i) != 0 && pieces[i].1 == pieces[j].1) {
                        continue;
                    }
                    let (slot, pid) = pieces[j];
                    let piece = set.get(pid);
                    let mut fm = piece.fit_map(node.board);
                    if fm == 0 {
                        continue;
                    }
                    has_child = true;
                    let rem = node.remaining & !bitj;
                    while fm != 0 {
                        let a = fm.trailing_zeros();
                        fm &= fm - 1;
                        let (nb, cl) = clear_lines(node.board | (piece.shape << a));
                        let (pts, nc) = scoring.score(cells[j], cl.lines(), node.combo);
                        let npoints = node.points + pts;
                        let mv = Placement { slot, piece: pid, anchor: a as u8 };
                        if last {
                            stats.leaves += 1;
                            let bv = match self.cache.entry(nb) {
                                Entry::Occupied(e) => *e.get(),
                                Entry::Vacant(e) => {
                                    stats.evals += 1;
                                    *e.insert(eval.board_value(nb))
                                }
                            };
                            let value = bv + eval.extra_value(npoints, nc);
                            if self.top.len() < k || value > self.top[self.top.len() - 1].value {
                                insert_top(
                                    &mut self.top,
                                    k,
                                    Cand { value, board: nb, points: npoints, combo: nc, parent: ci as u32, mv },
                                );
                            }
                        } else {
                            let key = (nb, (nc.key() << 8) | rem as u64);
                            match self.index.entry(key) {
                                Entry::Occupied(e) => {
                                    let ex = &mut next[*e.get() as usize];
                                    if npoints > ex.points {
                                        ex.points = npoints;
                                        ex.parent = ci as u32;
                                        ex.mv = mv;
                                    }
                                }
                                Entry::Vacant(e) => {
                                    e.insert(next.len() as u32);
                                    next.push(Node {
                                        board: nb,
                                        points: npoints,
                                        combo: nc,
                                        parent: ci as u32,
                                        remaining: rem,
                                        mv,
                                    });
                                }
                            }
                        }
                    }
                }
                if !has_child && self.top.is_empty() {
                    // Dead end: no remaining piece fits. Candidate for the fallback.
                    let p = Partial {
                        points: node.points,
                        placed: depth,
                        value: eval.value(node.board, node.points, node.combo),
                        depth,
                        idx: ci as u32,
                    };
                    if partial.as_ref().is_none_or(|q| p.better_than(q)) {
                        partial = Some(p);
                    }
                }
            }
        }

        let top: Vec<Line> = self
            .top
            .iter()
            .map(|c| {
                let mut moves = vec![c.mv];
                self.trace(n - 1, c.parent, &mut moves);
                moves.reverse();
                Line {
                    moves,
                    points: c.points,
                    board: Board(c.board),
                    combo: c.combo,
                    value: c.value,
                    complete: true,
                }
            })
            .collect();

        let best = if let Some(b) = top.first() {
            Some(b.clone())
        } else {
            match partial {
                Some(p) if p.depth > 0 => {
                    let node = self.layers[p.depth][p.idx as usize];
                    let mut moves = Vec::new();
                    self.trace(p.depth, p.idx, &mut moves);
                    moves.reverse();
                    Some(Line {
                        moves,
                        points: node.points,
                        board: Board(node.board),
                        combo: node.combo,
                        value: p.value,
                        complete: false,
                    })
                }
                _ => None,
            }
        };
        SearchOutput { best, top, stats }
    }

    /// Push the moves leading to node `idx` of layer `depth` (in reverse order).
    fn trace(&self, depth: usize, mut idx: u32, moves: &mut Vec<Placement>) {
        let mut d = depth;
        while d > 0 {
            let node = &self.layers[d][idx as usize];
            moves.push(node.mv);
            idx = node.parent;
            d -= 1;
        }
    }
}

/// Insert into a best-first list of at most `k` candidates with distinct (board, combo).
#[inline]
fn insert_top(top: &mut Vec<Cand>, k: usize, c: Cand) {
    if let Some(i) = top.iter().position(|t| t.board == c.board && t.combo == c.combo) {
        if c.value <= top[i].value {
            return;
        }
        top.remove(i);
    }
    let pos = top.partition_point(|t| t.value >= c.value);
    if pos >= k {
        return;
    }
    top.insert(pos, c);
    top.truncate(k);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::bit;
    use crate::eval::EvalWeights;

    fn setup() -> (PieceSet, ScoreConfig, Evaluator) {
        let set = PieceSet::default_set();
        let ev = Evaluator::new(&set, EvalWeights::hand());
        (set, ScoreConfig::default(), ev)
    }

    fn id(set: &PieceSet, n: &str) -> PieceId {
        set.by_name(n).unwrap()
    }

    /// Board whose only empty cells are the main diagonal: no line is full and
    /// no piece larger than one cell fits.
    fn diagonal_board() -> Board {
        Board(!(0..8).fold(0u64, |a, i| a | bit(i, i)))
    }

    #[test]
    fn empty_board_full_tray() {
        let (set, sc, ev) = setup();
        let mut s = TraySearch::new();
        let pieces = [(0, id(&set, "O3")), (1, id(&set, "I5h")), (2, id(&set, "dot"))];
        let out = s.search(Board::EMPTY, Combo::default(), &pieces, &set, &sc, &ev, 3);
        let best = out.best.unwrap();
        assert!(best.complete);
        assert_eq!(best.moves.len(), 3);
        assert_eq!(out.top.len(), 3);
        // Replaying the moves reproduces the board and points.
        let mut g = GameState::new();
        g.deal([pieces[0].1, pieces[1].1, pieces[2].1]);
        let mut pts = 0;
        for m in &best.moves {
            pts += g.apply(&set, &sc, *m).unwrap().points;
        }
        assert_eq!(g.board, best.board);
        assert_eq!(pts, best.points);
        assert!(out.top.windows(2).all(|w| w[0].value >= w[1].value));
    }

    #[test]
    fn finds_the_only_working_order() {
        // Only the dot fits at first; it completes row 0 and column 0, after which the I3 fits.
        let (set, sc, ev) = setup();
        let mut s = TraySearch::new();
        let pieces = [(0, id(&set, "I3h")), (1, id(&set, "dot"))];
        let out = s.search(diagonal_board(), Combo::default(), &pieces, &set, &sc, &ev, 1);
        let best = out.best.unwrap();
        assert!(best.complete);
        assert_eq!(best.moves[0].piece, id(&set, "dot"));
        assert_eq!(best.moves[1].piece, id(&set, "I3h"));
    }

    #[test]
    fn duplicate_pieces_are_not_reexpanded() {
        let (set, sc, ev) = setup();
        let mut s = TraySearch::new();
        let d = id(&set, "dot");
        let out = s.search(Board::EMPTY, Combo::default(), &[(0, d), (1, d), (2, d)], &set, &sc, &ev, 1);
        // Layer 1: 64 boards; layer 2: C(64,2) boards; leaves: each layer-2 board x 62 cells.
        assert_eq!(out.stats.nodes, 1 + 64 + 2016);
        assert_eq!(out.stats.leaves, 2016 * 62);
        assert_eq!(out.stats.evals, 41664); // C(64,3) distinct final boards
    }

    #[test]
    fn partial_fallback_when_tray_cannot_be_completed() {
        let (set, sc, ev) = setup();
        let mut s = TraySearch::new();
        // Diagonal board: dot fits (clears a row+col), O3 never fits even after.
        let pieces = [(0, id(&set, "O3")), (1, id(&set, "dot")), (2, id(&set, "O3"))];
        let out = s.search(diagonal_board(), Combo::default(), &pieces, &set, &sc, &ev, 1);
        assert!(out.top.is_empty());
        let best = out.best.unwrap();
        assert!(!best.complete);
        assert_eq!(best.moves.len(), 1);
        assert_eq!(best.points, 1 + 20 * 2); // 1 cell + 2 lines at once (10*2*2)
    }

    #[test]
    fn no_move_at_all() {
        let (set, sc, ev) = setup();
        let mut s = TraySearch::new();
        let o3 = id(&set, "O3");
        let out = s.search(diagonal_board(), Combo::default(), &[(0, o3), (1, o3), (2, o3)], &set, &sc, &ev, 1);
        assert!(out.best.is_none());
    }
}

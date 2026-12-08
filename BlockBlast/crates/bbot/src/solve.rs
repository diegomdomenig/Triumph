//! `solve`: recommend placements for a given board and tray.
//!
//! The input/output types are deliberately independent of how the board was
//! obtained, so a future screen-capture front end only needs to produce a
//! [`Puzzle`] (board bits + piece shapes) and consume a [`SolutionReport`]
//! (absolute cell coordinates of every placement, ready to map to taps/drags).

use crate::board::{render_with_highlight, Board, Cleared};
use crate::bot::BotSpec;
use crate::game::{GameState, Placement};
use crate::piece::{Piece, PieceId, PieceSet};
use crate::scoring::{Combo, ScoreConfig};
use serde::Serialize;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub struct Puzzle {
    pub board: Board,
    /// 1 to 3 pieces, in tray order.
    pub pieces: Vec<PieceId>,
}

fn is_shape_line(l: &str) -> bool {
    !l.is_empty() && l.chars().all(|c| matches!(c, '#' | '.' | ' '))
}

/// Parse a puzzle:
///
/// ```text
/// ........      <- 8 board lines ('.' empty, '#' filled)
/// ..##....
/// ...                (comment lines start with // or ;)
///
/// O3 I5h            <- piece names (any whitespace/comma separated, optional "pieces:" prefix)
///
/// ##                <- and/or ASCII shapes, one per blank-line-separated block
/// #.
/// ```
///
/// Shapes that are not in the set are added to `set` with weight 0.
pub fn parse_puzzle(input: &str, set: &mut PieceSet) -> Result<Puzzle, String> {
    let lines: Vec<&str> = input
        .lines()
        .map(|l| l.trim_end())
        .filter(|l| !l.trim_start().starts_with("//") && !l.trim_start().starts_with(';'))
        .collect();
    let mut i = 0;
    let mut board_lines = Vec::new();
    while i < lines.len() && board_lines.len() < 8 {
        if !lines[i].trim().is_empty() {
            board_lines.push(lines[i].trim());
        }
        i += 1;
    }
    let board = Board::parse(&board_lines.join("\n"))?;
    if board.has_full_line() {
        return Err("board has a full row or column (it would already have been cleared)".into());
    }
    // Remaining lines -> blocks separated by blank lines.
    let mut blocks: Vec<Vec<&str>> = vec![];
    let mut cur: Vec<&str> = vec![];
    for l in &lines[i..] {
        if l.trim().is_empty() {
            if !cur.is_empty() {
                blocks.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(l.trim());
        }
    }
    if !cur.is_empty() {
        blocks.push(cur);
    }
    let mut pieces = Vec::new();
    for block in blocks {
        if block.iter().all(|l| is_shape_line(l)) {
            let rows: Vec<String> = block.iter().map(|l| l.replace(' ', "")).collect();
            let p = Piece::from_rows(&format!("custom{}", pieces.len() + 1), &rows)?;
            pieces.push(set.by_shape(p.shape).unwrap_or_else(|| set.intern(p)));
        } else {
            for line in block {
                let line = line.strip_prefix("pieces:").unwrap_or(line);
                for tok in line.split(|c: char| c.is_whitespace() || c == ',').filter(|t| !t.is_empty()) {
                    let id = set.by_name(tok).ok_or_else(|| format!("unknown piece name {tok:?}"))?;
                    pieces.push(id);
                }
            }
        }
    }
    if pieces.is_empty() || pieces.len() > 3 {
        return Err(format!("expected 1 to 3 pieces, got {}", pieces.len()));
    }
    Ok(Puzzle { board, pieces })
}

#[derive(Clone, Debug)]
pub struct Step {
    pub mv: Placement,
    pub board_before: Board,
    pub mask: u64,
    pub board_after: Board,
    pub cleared: Cleared,
    pub points: u64,
    pub combo: Combo,
}

#[derive(Clone, Debug)]
pub struct Solution {
    pub steps: Vec<Step>,
    /// All pieces placed.
    pub complete: bool,
    pub points: u64,
}

/// Solve a puzzle with the given bot.
pub fn solve_puzzle(
    puzzle: &Puzzle,
    combo: Combo,
    spec: &BotSpec,
    set: Arc<PieceSet>,
    scoring: Arc<ScoreConfig>,
    seed: u64,
) -> Solution {
    let mut state = GameState::new();
    state.board = puzzle.board;
    state.combo = combo;
    for (i, &p) in puzzle.pieces.iter().enumerate() {
        state.tray[i] = Some(p);
    }
    let mut bot = spec.factory(set.clone(), scoring.clone())(seed);
    let plan = if state.is_game_over(&set) { vec![] } else { bot.plan(&state) };
    let mut steps = Vec::new();
    let mut points = 0;
    for mv in plan {
        let before = state.board;
        let r = state.apply(&set, &scoring, mv).expect("bot plays legal moves");
        points += r.points;
        steps.push(Step {
            mv,
            board_before: before,
            mask: r.mask,
            board_after: state.board,
            cleared: r.cleared,
            points: r.points,
            combo: r.combo,
        });
    }
    Solution { complete: state.tray_is_empty(), steps, points }
}

#[derive(Serialize, Debug)]
pub struct StepReport {
    pub piece: String,
    pub tray_slot: u8,
    /// Top-left of the piece's bounding box.
    pub row: usize,
    pub col: usize,
    /// Absolute (row, col) of every cell the piece covers.
    pub cells: Vec<[usize; 2]>,
    pub rows_cleared: Vec<usize>,
    pub cols_cleared: Vec<usize>,
    pub points: u64,
    pub combo_streak: u32,
    /// Board after the step, 8 strings of '.'/'#'.
    pub board_after: Vec<String>,
}

#[derive(Serialize, Debug)]
pub struct SolutionReport {
    pub complete: bool,
    pub game_over: bool,
    pub points: u64,
    pub steps: Vec<StepReport>,
}

impl Solution {
    pub fn to_json(&self, set: &PieceSet) -> SolutionReport {
        SolutionReport {
            complete: self.complete,
            game_over: !self.complete,
            points: self.points,
            steps: self
                .steps
                .iter()
                .map(|s| StepReport {
                    piece: set.get(s.mv.piece).name.clone(),
                    tray_slot: s.mv.slot,
                    row: s.mv.row(),
                    col: s.mv.col(),
                    cells: (0..64).filter(|i| s.mask >> i & 1 == 1).map(|i| [i / 8, i % 8]).collect(),
                    rows_cleared: (0..8).filter(|r| s.cleared.rows >> r & 1 == 1).collect(),
                    cols_cleared: (0..8).filter(|c| s.cleared.cols >> c & 1 == 1).collect(),
                    points: s.points,
                    combo_streak: s.combo.streak,
                    board_after: s.board_after.to_ascii().lines().map(String::from).collect(),
                })
                .collect(),
        }
    }

    /// Human-readable rendering: each step with the piece highlighted as '@', then the board after clearing.
    pub fn render(&self, set: &PieceSet) -> String {
        let mut s = String::new();
        if self.steps.is_empty() {
            s.push_str("No piece can be placed: game over.\n");
            return s;
        }
        for (i, st) in self.steps.iter().enumerate() {
            let p = set.get(st.mv.piece);
            s.push_str(&format!(
                "\nStep {}: place {} (tray slot {}) with its top-left at row {}, col {}  (+{} points",
                i + 1,
                p.name,
                st.mv.slot + 1,
                st.mv.row(),
                st.mv.col(),
                st.points
            ));
            if st.cleared.lines() > 0 {
                s.push_str(&format!(", clears {} line(s), streak {}", st.cleared.lines(), st.combo.streak));
            }
            s.push_str(")\n");
            let placed = render_with_highlight(st.board_before.0 | st.mask, st.mask);
            let after = st.board_after.to_ascii();
            for (a, b) in placed.lines().zip(after.lines()) {
                s.push_str(&format!("  {a}   {}   {b}\n", if st.cleared.lines() > 0 { "->" } else { "  " }));
            }
        }
        s.push_str(&format!(
            "\nTotal: {} points. {}\n",
            self.points,
            if self.complete { "All pieces placed." } else { "Not all pieces can be placed: game over after these moves." }
        ));
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bot::BotKind;
    use crate::eval::EvalWeights;

    #[test]
    fn parse_names_and_shapes() {
        let mut set = PieceSet::default_set();
        let n = set.len();
        let input = "// a comment\n........\n........\n........\n........\n........\n........\n........\n#######.\n\npieces: O3, dot\n\n##\n#.\n\n";
        let p = parse_puzzle(input, &mut set).unwrap();
        assert_eq!(p.pieces, vec![set.by_name("O3").unwrap(), set.by_name("dot").unwrap(), set.by_name("V3c").unwrap()]);
        assert_eq!(set.len(), n);
        // Unknown shape is interned.
        let input2 = "........\n........\n........\n........\n........\n........\n........\n........\n#.#\n###\n";
        let p2 = parse_puzzle(input2, &mut set).unwrap();
        assert_eq!(set.len(), n + 1);
        assert_eq!(set.get(p2.pieces[0]).cells, 5);
        assert!(parse_puzzle("........\n", &mut set).is_err());
    }

    #[test]
    fn solve_clears_row() {
        let mut set = PieceSet::default_set();
        let input = "........\n........\n........\n........\n........\n........\n........\n###.####\n\ndot\n";
        let p = parse_puzzle(input, &mut set).unwrap();
        let spec = BotSpec { kind: BotKind::Search, weights: EvalWeights::hand() };
        let sol = solve_puzzle(&p, Combo::default(), &spec, Arc::new(set.clone()), Arc::new(ScoreConfig::default()), 0);
        assert!(sol.complete);
        assert_eq!(sol.steps.len(), 1);
        assert_eq!((sol.steps[0].mv.row(), sol.steps[0].mv.col()), (7, 3));
        assert_eq!(sol.points, 11);
        let rep = sol.to_json(&set);
        assert_eq!(rep.steps[0].cells, vec![[7, 3]]);
        assert_eq!(rep.steps[0].rows_cleared, vec![7]);
        assert!(sol.render(&set).contains("Step 1"));
    }
}

//! Bots: a greedy baseline and the exhaustive tray search.

use crate::board::clear_lines;
use crate::eval::{EvalWeights, Evaluator};
use crate::game::{GameState, Placement};
use crate::lookahead::{LookaheadBot, LookaheadConfig};
use crate::piece::PieceSet;
use crate::scoring::ScoreConfig;
use crate::search::TraySearch;
use std::sync::Arc;

/// Shared, read-only context for bots.
#[derive(Clone)]
pub struct Context {
    pub set: Arc<PieceSet>,
    pub scoring: Arc<ScoreConfig>,
    pub eval: Arc<Evaluator>,
}

pub trait Bot: Send {
    fn name(&self) -> String;
    /// Moves for the pieces remaining in `state.tray`, in the order to play them.
    /// Returns fewer moves than pieces only if the rest cannot be placed (game over).
    fn plan(&mut self, state: &GameState) -> Vec<Placement>;
}

/// Places one piece at a time: the (piece, position) with the best evaluation
/// right after it is placed. No look at the rest of the tray.
pub struct GreedyBot {
    ctx: Context,
}

impl GreedyBot {
    pub fn new(ctx: Context) -> Self {
        GreedyBot { ctx }
    }
}

impl Bot for GreedyBot {
    fn name(&self) -> String {
        "greedy".into()
    }

    fn plan(&mut self, state: &GameState) -> Vec<Placement> {
        let Context { set, scoring, eval } = &self.ctx;
        let mut s = state.clone();
        let mut points = 0u64;
        let mut moves = Vec::new();
        loop {
            let mut best: Option<(f32, Placement, u64)> = None;
            for (slot, pid) in s.remaining() {
                let piece = set.get(pid);
                let mut fm = piece.fit_map(s.board.0);
                while fm != 0 {
                    let a = fm.trailing_zeros();
                    fm &= fm - 1;
                    let (nb, cl) = clear_lines(s.board.0 | piece.shape << a);
                    let (pts, nc) = scoring.score(piece.cells, cl.lines(), s.combo);
                    let v = eval.value(nb, points + pts, nc);
                    if best.is_none_or(|b| v > b.0) {
                        best = Some((v, Placement { slot, piece: pid, anchor: a as u8 }, pts));
                    }
                }
            }
            match best {
                Some((_, mv, pts)) => {
                    s.apply(set, scoring, mv).expect("greedy move is legal");
                    points += pts;
                    moves.push(mv);
                }
                None => return moves,
            }
        }
    }
}

/// Which bot to build.
#[derive(Clone, Debug)]
pub enum BotKind {
    Greedy,
    Search,
    Lookahead(LookaheadConfig),
}

impl BotKind {
    pub fn name(&self) -> &'static str {
        match self {
            BotKind::Greedy => "greedy",
            BotKind::Search => "search",
            BotKind::Lookahead(_) => "lookahead",
        }
    }
}

/// A bot kind plus evaluation weights: everything needed to build bots.
#[derive(Clone, Debug)]
pub struct BotSpec {
    pub kind: BotKind,
    pub weights: EvalWeights,
}

impl BotSpec {
    /// Returns a function building a fresh bot from a seed (one per game).
    pub fn factory(
        &self,
        set: Arc<PieceSet>,
        scoring: Arc<ScoreConfig>,
    ) -> impl Fn(u64) -> Box<dyn Bot> + Send + Sync {
        let eval = Arc::new(Evaluator::new(&set, self.weights.clone()));
        let ctx = Context { set, scoring, eval };
        let kind = self.kind.clone();
        move |seed| -> Box<dyn Bot> {
            match &kind {
                BotKind::Greedy => Box::new(GreedyBot::new(ctx.clone())),
                BotKind::Search => Box::new(SearchBot::new(ctx.clone())),
                BotKind::Lookahead(cfg) => Box::new(LookaheadBot::new(ctx.clone(), cfg.clone(), seed)),
            }
        }
    }
}

/// Stage 1-3 bot: exhaustive search over the tray, best final position by evaluation.
pub struct SearchBot {
    ctx: Context,
    search: TraySearch,
}

impl SearchBot {
    pub fn new(ctx: Context) -> Self {
        SearchBot { ctx, search: TraySearch::new() }
    }
}

impl Bot for SearchBot {
    fn name(&self) -> String {
        "search".into()
    }

    fn plan(&mut self, state: &GameState) -> Vec<Placement> {
        let out = self
            .search
            .search_state(state, &self.ctx.set, &self.ctx.scoring, &self.ctx.eval, 1);
        out.best.map(|l| l.moves).unwrap_or_default()
    }
}

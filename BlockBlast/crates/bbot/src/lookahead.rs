//! Stage 4: Monte Carlo expectimax lookahead.
//!
//! 1. Run the exhaustive tray search and keep the top K distinct final states.
//! 2. Repeatedly sample a next tray from the bot's generator model and solve it
//!    from every candidate's final state with the same tray (common random
//!    numbers, so candidates are compared on identical futures). A tray that
//!    cannot be fully placed counts as a heavy loss.
//! 3. Pick the candidate maximising `points now + mean(value of next turn)`.
//!
//! Sampling stops after a fixed number of rounds (`samples > 0`, deterministic)
//! or when the per-move time budget is used up. Depth 2 recursively samples a
//! second tray after the best few replies to the first one.

use crate::bot::{Bot, Context};
use crate::feasible::dead_tray_probability;
use crate::game::{GameState, Placement};
use crate::generator::{GeneratorKind, PieceGenerator};
use crate::rng::Rng;
use crate::scoring::Combo;
use crate::search::{Line, TraySearch};
use crate::Board;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How candidates are re-scored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookaheadMode {
    /// Spec version: Monte Carlo expectimax. Sample next trays, solve each with
    /// the tray search, and average the best next-turn value (loss if unplaceable).
    MonteCarlo,
    /// Keep the candidate's own evaluation and subtract `penalty * P(dead next tray)`,
    /// with the probability computed exactly over every possible next tray
    /// (all multisets of 3 pieces under the model distribution) by a fast feasibility search.
    ExactDanger,
    /// Stratified Monte Carlo: `(1 - P_dead) * E[next value | next tray placeable] + P_dead * loss`,
    /// with `P_dead` exact (as in `ExactDanger`) and the conditional expectation
    /// estimated from the sampled trays that turn out to be placeable.
    Hybrid,
}

impl std::str::FromStr for LookaheadMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "mc" | "monte-carlo" => Ok(LookaheadMode::MonteCarlo),
            "exact" | "exact-danger" => Ok(LookaheadMode::ExactDanger),
            "hybrid" => Ok(LookaheadMode::Hybrid),
            _ => Err(format!("unknown lookahead mode {s:?} (mc, exact, hybrid)")),
        }
    }
}

impl std::fmt::Display for LookaheadMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LookaheadMode::MonteCarlo => "mc",
            LookaheadMode::ExactDanger => "exact",
            LookaheadMode::Hybrid => "hybrid",
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LookaheadConfig {
    pub mode: LookaheadMode,
    /// Candidates (best distinct final states of the tray search) to re-score.
    pub top_k: usize,
    /// Fixed number of sampled trays per candidate. 0 = sample until `budget` is used.
    pub samples: usize,
    /// Per-move time budget when `samples == 0`.
    pub budget: Duration,
    /// Minimum sampling rounds in time-budget mode.
    pub min_samples: usize,
    /// Maximum sampling rounds in time-budget mode.
    pub max_samples: usize,
    /// 1 = sample one future tray; 2 = also a second tray after the best `depth2_k` replies.
    pub depth: u8,
    pub depth2_k: usize,
    pub depth2_samples: usize,
    /// Value of a sampled tray that cannot be fully placed, as a multiple of
    /// |value of the empty board| (negative): `loss = -loss_factor * |V(empty)|`.
    pub loss_factor: f32,
    /// Generator the bot assumes for future trays.
    pub model: GeneratorKind,
}

impl Default for LookaheadConfig {
    fn default() -> Self {
        LookaheadConfig {
            mode: LookaheadMode::MonteCarlo,
            top_k: 6,
            samples: 0,
            budget: Duration::from_millis(100),
            min_samples: 2,
            max_samples: 512,
            depth: 1,
            depth2_k: 2,
            depth2_samples: 2,
            loss_factor: 2.0,
            model: GeneratorKind::Weighted,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct LookaheadStats {
    pub moves: u64,
    pub rounds: u64,
    /// Moves where lookahead picked a different line than the plain search.
    pub changed: u64,
}

pub struct LookaheadBot {
    ctx: Context,
    cfg: LookaheadConfig,
    model: Arc<dyn PieceGenerator>,
    search: TraySearch,
    inner: TraySearch,
    rng: Rng,
    loss_value: f32,
    pub stats: LookaheadStats,
}

impl LookaheadBot {
    pub fn new(ctx: Context, cfg: LookaheadConfig, seed: u64) -> Self {
        let model = cfg.model.build(ctx.set.clone());
        let v_empty = ctx.eval.value(0, 0, Combo::default()).abs().max(1.0);
        let loss_value = -cfg.loss_factor * v_empty;
        LookaheadBot {
            ctx,
            cfg,
            model,
            search: TraySearch::new(),
            inner: TraySearch::new(),
            rng: Rng::new(seed),
            loss_value,
            stats: LookaheadStats::default(),
        }
    }

    /// Value of the position after the current tray: expected best result of the next tray
    /// (sampled once with `rng`), recursing for depth 2.
    fn value_after(&mut self, board: Board, combo: Combo, rng: &mut Rng, depth: u8) -> f32 {
        let tray = self.model.sample_tray(board, rng);
        let pieces = [(0u8, tray[0]), (1, tray[1]), (2, tray[2])];
        let Context { set, scoring, eval } = &self.ctx;
        if depth <= 1 {
            let out = self.inner.search(board, combo, &pieces, set, scoring, eval, 1);
            return out.top.first().map_or(self.loss_value, |l| l.value);
        }
        let out = self.inner.search(board, combo, &pieces, set, scoring, eval, self.cfg.depth2_k);
        if out.top.is_empty() {
            return self.loss_value;
        }
        let wp = eval.points_weight();
        let mut best = f32::NEG_INFINITY;
        let n = self.cfg.depth2_samples.max(1);
        let base = rng.next_u64();
        for l in out.top {
            let mut sum = 0f32;
            for s in 0..n {
                let mut r = Rng::new(base ^ (s as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                sum += self.value_after(l.board, l.combo, &mut r, depth - 1);
            }
            best = best.max(wp * l.points as f32 + sum / n as f32);
        }
        best
    }

    /// Exact-danger re-scoring: candidate value minus penalty * P(next tray is dead).
    pub fn choose_exact(&mut self, cands: &[Line]) -> usize {
        let penalty = -self.loss_value;
        let mut best = 0;
        let mut best_v = f32::NEG_INFINITY;
        for (i, c) in cands.iter().enumerate() {
            let probs = self.model.piece_probs(c.board);
            let p_dead = dead_tray_probability(c.board.0, &self.ctx.set, &probs) as f32;
            let v = c.value - penalty * p_dead;
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        best
    }

    /// Re-score candidate lines; returns the index of the best one and the number of rounds.
    pub fn choose(&mut self, cands: &[Line]) -> (usize, usize) {
        if self.cfg.mode == LookaheadMode::ExactDanger {
            return (self.choose_exact(cands), 0);
        }
        let start = Instant::now();
        let hybrid = self.cfg.mode == LookaheadMode::Hybrid;
        let p_dead: Vec<f64> = if hybrid {
            cands
                .iter()
                .map(|c| dead_tray_probability(c.board.0, &self.ctx.set, &self.model.piece_probs(c.board)))
                .collect()
        } else {
            vec![]
        };
        let mut sums = vec![0f64; cands.len()];
        let mut alive = vec![0usize; cands.len()];
        let mut rounds = 0usize;
        loop {
            if self.cfg.samples > 0 {
                if rounds >= self.cfg.samples {
                    break;
                }
            } else if rounds >= self.cfg.max_samples
                || (rounds >= self.cfg.min_samples && start.elapsed() >= self.cfg.budget)
            {
                break;
            }
            let round_seed = self.rng.next_u64();
            for (i, c) in cands.iter().enumerate() {
                let mut r = Rng::new(round_seed);
                let v = self.value_after(c.board, c.combo, &mut r, self.cfg.depth);
                if hybrid && v == self.loss_value {
                    continue; // dead sample: accounted for exactly by p_dead
                }
                sums[i] += v as f64;
                alive[i] += 1;
            }
            rounds += 1;
        }
        let wp = self.ctx.eval.points_weight() as f64;
        let mut best = 0;
        let mut best_v = f64::NEG_INFINITY;
        for (i, c) in cands.iter().enumerate() {
            let v = if hybrid {
                let pd = p_dead[i];
                // No placeable sample seen (rare): fall back to the static evaluation.
                let cond = if alive[i] > 0 { sums[i] / alive[i] as f64 } else { c.value as f64 - wp * c.points as f64 };
                wp * c.points as f64 + (1.0 - pd) * cond + pd * self.loss_value as f64
            } else {
                wp * c.points as f64 + sums[i] / rounds.max(1) as f64
            };
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        (best, rounds)
    }
}

impl Bot for LookaheadBot {
    fn name(&self) -> String {
        "lookahead".into()
    }

    fn plan(&mut self, state: &GameState) -> Vec<Placement> {
        let out = self.search.search_state(
            state,
            &self.ctx.set,
            &self.ctx.scoring,
            &self.ctx.eval,
            self.cfg.top_k,
        );
        self.stats.moves += 1;
        if out.top.len() <= 1 {
            return out.best.map(|l| l.moves).unwrap_or_default();
        }
        let (i, rounds) = self.choose(&out.top);
        self.stats.rounds += rounds as u64;
        if i != 0 {
            self.stats.changed += 1;
        }
        out.top[i].moves.clone()
    }
}

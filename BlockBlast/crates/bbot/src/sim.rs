//! Game loop and parallel simulator.

use crate::bot::Bot;
use crate::game::{GameState, Placement, StepResult};
use crate::generator::PieceGenerator;
use crate::piece::{PieceId, PieceSet};
use crate::rng::{derive_seed, Rng};
use crate::scoring::ScoreConfig;
use rayon::prelude::*;
use std::time::Instant;

/// Stream tags for seed derivation.
pub const TAG_GAME: u64 = 0x6A11;
pub const TAG_GENERATOR: u64 = 0x6E4E;
pub const TAG_BOT: u64 = 0xB07;

/// Per-game seed for game `i` of a run with base seed `seed`.
pub fn game_seed(seed: u64, i: u64) -> u64 {
    derive_seed(seed, TAG_GAME.wrapping_add(i.wrapping_mul(0x1_0000_0001)))
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GameRecord {
    pub seed: u64,
    pub score: u64,
    /// Trays dealt (including the final, unfinished one).
    pub trays: u64,
    /// Pieces placed.
    pub placements: u64,
    pub lines: u64,
    /// The game hit the tray limit instead of ending.
    pub capped: bool,
    /// Time spent inside `Bot::plan`, nanoseconds.
    pub think_ns: u64,
}

/// Hooks for watching a game.
pub trait Observer {
    fn on_deal(&mut self, _state: &GameState, _tray: [PieceId; 3]) {}
    fn on_place(&mut self, _before: &GameState, _after: &GameState, _mv: Placement, _r: &StepResult) {}
    fn on_game_over(&mut self, _state: &GameState) {}
}

pub struct NoObserver;
impl Observer for NoObserver {}

/// Play one game. `max_trays = 0` means no limit.
pub fn play_game(
    set: &PieceSet,
    scoring: &ScoreConfig,
    generator: &dyn PieceGenerator,
    bot: &mut dyn Bot,
    seed: u64,
    max_trays: u64,
    obs: &mut dyn Observer,
) -> GameRecord {
    let mut rng = Rng::new(derive_seed(seed, TAG_GENERATOR));
    let mut state = GameState::new();
    let mut think_ns = 0u64;
    let mut capped = false;
    'game: loop {
        if max_trays > 0 && state.trays >= max_trays {
            capped = true;
            break;
        }
        let tray = generator.sample_tray(state.board, &mut rng);
        state.deal(tray);
        obs.on_deal(&state, tray);
        while !state.tray_is_empty() {
            if state.is_game_over(set) {
                break 'game;
            }
            let t = Instant::now();
            let plan = bot.plan(&state);
            think_ns += t.elapsed().as_nanos() as u64;
            assert!(!plan.is_empty(), "bot returned no move although a piece fits");
            for mv in plan {
                let before = state.clone();
                let r = state
                    .apply(set, scoring, mv)
                    .unwrap_or_else(|e| panic!("bot {} played an illegal move {mv}: {e}", bot.name()));
                obs.on_place(&before, &state, mv, &r);
            }
        }
    }
    obs.on_game_over(&state);
    GameRecord {
        seed,
        score: state.score,
        trays: state.trays,
        placements: state.placements,
        lines: state.lines_cleared,
        capped,
        think_ns,
    }
}

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub games: u64,
    pub seed: u64,
    /// 0 = unlimited.
    pub max_trays: u64,
}

/// Play `cfg.games` games in parallel. `make_bot(game_seed)` builds a fresh bot per game.
pub fn simulate<F>(
    cfg: &SimConfig,
    set: &PieceSet,
    scoring: &ScoreConfig,
    generator: &dyn PieceGenerator,
    make_bot: F,
) -> (Vec<GameRecord>, f64)
where
    F: Fn(u64) -> Box<dyn Bot> + Sync,
{
    let t = Instant::now();
    let records: Vec<GameRecord> = (0..cfg.games)
        .into_par_iter()
        .map(|i| {
            let seed = game_seed(cfg.seed, i);
            let mut bot = make_bot(derive_seed(seed, TAG_BOT));
            play_game(set, scoring, generator, bot.as_mut(), seed, cfg.max_trays, &mut NoObserver)
        })
        .collect();
    (records, t.elapsed().as_secs_f64())
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    pub games: usize,
    pub mean_score: f64,
    pub median_score: f64,
    pub p10_score: f64,
    pub p90_score: f64,
    pub min_score: u64,
    pub max_score: u64,
    /// Standard error of the mean score.
    pub stderr_score: f64,
    pub mean_placements: f64,
    pub median_placements: f64,
    pub mean_trays: f64,
    pub median_trays: f64,
    pub capped: usize,
    pub games_per_sec: f64,
    /// Mean bot thinking time per tray, microseconds.
    pub think_us_per_tray: f64,
    pub wall_secs: f64,
}

/// Percentile by linear interpolation between closest ranks (p in [0, 100]).
pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let r = p / 100.0 * (sorted.len() - 1) as f64;
    let lo = r.floor() as usize;
    let hi = r.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (r - lo as f64)
}

impl Summary {
    pub fn from_records(records: &[GameRecord], wall_secs: f64) -> Summary {
        let n = records.len();
        if n == 0 {
            return Summary::default();
        }
        let mut scores: Vec<f64> = records.iter().map(|r| r.score as f64).collect();
        scores.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut pl: Vec<f64> = records.iter().map(|r| r.placements as f64).collect();
        pl.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut tr: Vec<f64> = records.iter().map(|r| r.trays as f64).collect();
        tr.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = scores.iter().sum::<f64>() / n as f64;
        let var = if n > 1 {
            scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (n - 1) as f64
        } else {
            0.0
        };
        let total_trays: u64 = records.iter().map(|r| r.trays).sum();
        let total_think: u64 = records.iter().map(|r| r.think_ns).sum();
        Summary {
            games: n,
            mean_score: mean,
            median_score: percentile(&scores, 50.0),
            p10_score: percentile(&scores, 10.0),
            p90_score: percentile(&scores, 90.0),
            min_score: scores[0] as u64,
            max_score: scores[n - 1] as u64,
            stderr_score: (var / n as f64).sqrt(),
            mean_placements: pl.iter().sum::<f64>() / n as f64,
            median_placements: percentile(&pl, 50.0),
            mean_trays: tr.iter().sum::<f64>() / n as f64,
            median_trays: percentile(&tr, 50.0),
            capped: records.iter().filter(|r| r.capped).count(),
            games_per_sec: if wall_secs > 0.0 { n as f64 / wall_secs } else { 0.0 },
            think_us_per_tray: if total_trays > 0 { total_think as f64 / total_trays as f64 / 1000.0 } else { 0.0 },
            wall_secs,
        }
    }
}

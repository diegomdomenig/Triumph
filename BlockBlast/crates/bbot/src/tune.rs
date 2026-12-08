//! Stage 3: tune evaluation weights with CMA-ES on simulated games.
//!
//! Every candidate in a generation plays the same N fixed-seed games (common
//! random numbers), all (candidate, game) pairs run in parallel with rayon.
//! Because the best-of-generation fitness is biased upwards by noise, the final
//! choice is made on a separate validation seed set among: the start weights,
//! the final CMA-ES mean, and the best few candidates seen during training.

use crate::bot::{BotKind, BotSpec};
use crate::cmaes::Cmaes;
use crate::eval::{EvalWeights, FEATURE_NAMES, NUM_FEATURES};
use crate::generator::GeneratorKind;
use crate::piece::PieceSet;
use crate::rng::{derive_seed, Rng};
use crate::scoring::ScoreConfig;
use crate::sim::{game_seed, percentile, play_game, GameRecord, NoObserver, TAG_BOT};
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Objective {
    /// Mean final score.
    MeanScore,
    /// Median number of placements survived.
    MedianSurvival,
}

impl Objective {
    pub fn of(&self, recs: &[GameRecord]) -> f64 {
        match self {
            Objective::MeanScore => recs.iter().map(|r| r.score as f64).sum::<f64>() / recs.len().max(1) as f64,
            Objective::MedianSurvival => {
                let mut v: Vec<f64> = recs.iter().map(|r| r.placements as f64).collect();
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                percentile(&v, 50.0)
            }
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Objective::MeanScore => "mean score",
            Objective::MedianSurvival => "median placements survived",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TuneConfig {
    pub games: u64,
    pub seed: u64,
    pub generations: usize,
    /// 0 = CMA-ES default.
    pub population: usize,
    pub sigma: f64,
    pub generator: GeneratorKind,
    pub objective: Objective,
    pub max_trays: u64,
    pub bot: BotKind,
    pub validate_games: u64,
}

#[derive(Clone, Debug)]
pub struct TuneResult {
    pub best: EvalWeights,
    pub best_validation: f64,
    pub start_validation: f64,
    /// Comment written at the top of the weights file.
    pub header: String,
}

/// Typical magnitude of each weight: CMA-ES works in `weight / scale` space.
fn scales() -> [f64; NUM_FEATURES] {
    let mut s = [1.0; NUM_FEATURES];
    for (i, w) in EvalWeights::hand().to_array().iter().enumerate() {
        s[i] = (*w as f64).abs().max(0.5);
    }
    s
}

fn to_weights(x: &[f64]) -> EvalWeights {
    let s = scales();
    let mut a = [0f32; NUM_FEATURES];
    for i in 0..NUM_FEATURES {
        a[i] = (x[i] * s[i]) as f32;
    }
    EvalWeights::from_array(a)
}

fn to_x(w: &EvalWeights) -> Vec<f64> {
    let s = scales();
    w.to_array().iter().enumerate().map(|(i, v)| *v as f64 / s[i]).collect()
}

/// Play `games` games (seeds from `seed`) for each weight vector, all in parallel.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_many(
    cands: &[EvalWeights],
    bot: &BotKind,
    set: &Arc<PieceSet>,
    scoring: &Arc<ScoreConfig>,
    generator: GeneratorKind,
    games: u64,
    seed: u64,
    max_trays: u64,
) -> Vec<Vec<GameRecord>> {
    let gen = generator.build(set.clone());
    let factories: Vec<_> = cands
        .iter()
        .map(|w| BotSpec { kind: bot.clone(), weights: w.clone() }.factory(set.clone(), scoring.clone()))
        .collect();
    let total = cands.len() as u64 * games;
    let flat: Vec<(usize, GameRecord)> = (0..total)
        .into_par_iter()
        .map(|j| {
            let c = (j / games) as usize;
            let g = j % games;
            let s = game_seed(seed, g);
            let mut b = factories[c](derive_seed(s, TAG_BOT));
            (c, play_game(set, scoring, gen.as_ref(), b.as_mut(), s, max_trays, &mut NoObserver))
        })
        .collect();
    let mut out = vec![Vec::with_capacity(games as usize); cands.len()];
    for (c, r) in flat {
        out[c].push(r);
    }
    out
}

pub fn tune(
    cfg: &TuneConfig,
    start: EvalWeights,
    set: Arc<PieceSet>,
    scoring: Arc<ScoreConfig>,
    log: &mut dyn FnMut(String),
) -> TuneResult {
    let t0 = Instant::now();
    let mut es = Cmaes::new(to_x(&start), cfg.sigma, if cfg.population > 0 { Some(cfg.population) } else { None });
    let mut rng = Rng::new(derive_seed(cfg.seed, 0xC3A));
    log(format!(
        "CMA-ES: {} weights, population {}, {} generations, {} games/candidate, objective = {}, generator = {}, bot = {}",
        NUM_FEATURES,
        es.lambda,
        cfg.generations,
        cfg.games,
        cfg.objective.name(),
        cfg.generator,
        cfg.bot.name()
    ));
    // Best candidates by training fitness: (fitness, weights).
    let mut hall: Vec<(f64, EvalWeights)> = Vec::new();
    for g in 0..cfg.generations {
        let xs = es.ask(&mut rng);
        let ws: Vec<EvalWeights> = xs.iter().map(|x| to_weights(x)).collect();
        let recs = evaluate_many(&ws, &cfg.bot, &set, &scoring, cfg.generator, cfg.games, cfg.seed, cfg.max_trays);
        let fit: Vec<f64> = recs.iter().map(|r| cfg.objective.of(r)).collect();
        es.tell(&xs, &fit);
        let (bi, bf) = fit
            .iter()
            .enumerate()
            .fold((0, f64::NEG_INFINITY), |a, (i, &f)| if f > a.1 { (i, f) } else { a });
        let mean_f = fit.iter().sum::<f64>() / fit.len() as f64;
        hall.push((bf, ws[bi].clone()));
        hall.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        hall.truncate(3);
        log(format!(
            "gen {:>3}  best {:>10.1}  pop mean {:>10.1}  sigma {:.3}  [{:.0}s]",
            g + 1,
            bf,
            mean_f,
            es.sigma,
            t0.elapsed().as_secs_f64()
        ));
    }

    // Validation on unseen seeds.
    let mut finalists: Vec<(String, EvalWeights)> = vec![("start".into(), start.clone()), ("cma-mean".into(), to_weights(&es.mean))];
    for (i, (_, w)) in hall.iter().enumerate() {
        finalists.push((format!("hall-of-fame #{}", i + 1), w.clone()));
    }
    let vseed = derive_seed(cfg.seed, 0x7A11D);
    let vgames = cfg.validate_games.max(1);
    let ws: Vec<EvalWeights> = finalists.iter().map(|f| f.1.clone()).collect();
    let recs = evaluate_many(&ws, &cfg.bot, &set, &scoring, cfg.generator, vgames, vseed, cfg.max_trays);
    let vfit: Vec<f64> = recs.iter().map(|r| cfg.objective.of(r)).collect();
    let mut best_i = 0;
    for (i, (name, _)) in finalists.iter().enumerate() {
        log(format!("validation ({} games, unseen seeds): {:<16} {:.1}", vgames, name, vfit[i]));
        if vfit[i] > vfit[best_i] {
            best_i = i;
        }
    }
    let header = format!(
        "Tuned by `bbot tune` (CMA-ES): objective = {}, generator = {}, bot = {}, {} generations x {} candidates x {} games (seed {}).\n\
         Chosen: {} with validation {} = {:.1} on {} unseen games (start weights: {:.1}).\n\
         Features: {}",
        cfg.objective.name(),
        cfg.generator,
        cfg.bot.name(),
        cfg.generations,
        es.lambda,
        cfg.games,
        cfg.seed,
        finalists[best_i].0,
        cfg.objective.name(),
        vfit[best_i],
        vgames,
        vfit[0],
        FEATURE_NAMES.join(", ")
    );
    TuneResult {
        best: finalists[best_i].1.clone(),
        best_validation: vfit[best_i],
        start_validation: vfit[0],
        header,
    }
}

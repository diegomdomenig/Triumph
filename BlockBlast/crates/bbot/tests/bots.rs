//! Bot-level tests: bots play legal, complete games; lookahead is deterministic with fixed samples.

use bbot::bot::{BotKind, BotSpec};
use bbot::eval::EvalWeights;
use bbot::generator::GeneratorKind;
use bbot::lookahead::{LookaheadConfig, LookaheadMode};
use bbot::piece::PieceSet;
use bbot::scoring::ScoreConfig;
use bbot::sim::{play_game, simulate, NoObserver, SimConfig, Summary};
use bbot::tune::{evaluate_many, Objective};
use std::sync::Arc;

fn la(samples: usize) -> BotKind {
    BotKind::Lookahead(LookaheadConfig { top_k: 3, samples, ..LookaheadConfig::default() })
}

fn la_hybrid() -> BotKind {
    BotKind::Lookahead(LookaheadConfig { top_k: 3, samples: 2, mode: LookaheadMode::Hybrid, ..LookaheadConfig::default() })
}

fn la_exact() -> BotKind {
    BotKind::Lookahead(LookaheadConfig { top_k: 3, mode: LookaheadMode::ExactDanger, ..LookaheadConfig::default() })
}

#[test]
fn all_bots_finish_games_on_all_generators() {
    let set = Arc::new(PieceSet::default_set());
    let sc = Arc::new(ScoreConfig::default());
    for gk in [GeneratorKind::Uniform, GeneratorKind::Weighted, GeneratorKind::Adaptive(2.0)] {
        let gen = gk.build(set.clone());
        for kind in [BotKind::Greedy, BotKind::Search, la(2), la_exact(), la_hybrid()] {
            let spec = BotSpec { kind, weights: EvalWeights::hand() };
            let f = spec.factory(set.clone(), sc.clone());
            let mut bot = f(1);
            // play_game panics on any illegal move.
            let r = play_game(&set, &sc, gen.as_ref(), bot.as_mut(), 42, 30, &mut NoObserver);
            assert!(r.placements > 0);
            assert!(r.trays <= 30);
        }
    }
}

#[test]
fn simulation_is_reproducible() {
    let set = Arc::new(PieceSet::default_set());
    let sc = Arc::new(ScoreConfig::default());
    let gen = GeneratorKind::Adaptive(2.0).build(set.clone());
    let cfg = SimConfig { games: 8, seed: 5, max_trays: 40 };
    for kind in [BotKind::Search, la(2), la_exact(), la_hybrid()] {
        let spec = BotSpec { kind, weights: EvalWeights::hand() };
        let f = spec.factory(set.clone(), sc.clone());
        let (a, _) = simulate(&cfg, &set, &sc, gen.as_ref(), |s| f(s));
        let (b, _) = simulate(&cfg, &set, &sc, gen.as_ref(), |s| f(s));
        let strip = |v: &Vec<bbot::sim::GameRecord>| v.iter().map(|r| (r.seed, r.score, r.trays, r.placements)).collect::<Vec<_>>();
        assert_eq!(strip(&a), strip(&b));
        let s = Summary::from_records(&a, 1.0);
        assert_eq!(s.games, 8);
        assert!(s.p10_score <= s.median_score && s.median_score <= s.p90_score);
    }
}

#[test]
fn tuning_evaluation_runs() {
    let set = Arc::new(PieceSet::default_set());
    let sc = Arc::new(ScoreConfig::default());
    let recs = evaluate_many(
        &[EvalWeights::basic(), EvalWeights::hand()],
        &BotKind::Search,
        &set,
        &sc,
        GeneratorKind::Uniform,
        4,
        1,
        20,
    );
    assert_eq!(recs.len(), 2);
    assert!(recs.iter().all(|r| r.len() == 4));
    assert!(Objective::MeanScore.of(&recs[1]) > 0.0);
    assert!(Objective::MedianSurvival.of(&recs[1]) > 0.0);
}

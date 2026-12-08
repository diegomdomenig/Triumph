//! Angle selection.
//!
//! 1. Sweep every angle on a fine grid with deterministic physics; value = damage + heuristic
//!    value of the board left behind (eval.rs).
//! 2. Smooth the sweep over a small window (outcomes are chaotic in the angle, so a lone spike
//!    is not trustworthy) and keep the top candidates, spread apart.
//! 3. Re-evaluate each candidate under noise: execution error on the angle and random
//!    corner-normal perturbations (the real engine's sub-pixel contact behaviour).
//! 4. Optionally (depth 2) replace the heuristic tail by sampling the next row and playing the
//!    best follow-up volley.
//! The angle with the best mean value wins.

use crate::board::Board;
use crate::eval::{features, value, Weights};
use crate::geometry::Geometry;
use crate::physics::{simulate, Outcome, Rects, SimOptions};
use crate::rng::Rng;
use crate::spawn::random_row;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SolverConfig {
    /// Sweep step, degrees.
    pub step_deg: f64,
    /// Half-width of the smoothing window, degrees.
    pub smooth_deg: f64,
    /// Candidates re-evaluated under noise.
    pub top_k: usize,
    /// Minimum spacing between candidates, degrees.
    pub min_sep_deg: f64,
    /// Noisy samples per candidate.
    pub samples: u32,
    /// Std-dev of corner-normal noise, degrees.
    pub corner_noise_deg: f64,
    /// Std-dev of execution error on the launch angle, degrees.
    pub angle_noise_deg: f64,
    /// 1 = heuristic tail, 2 = sample next row and play the best follow-up.
    pub depth: u32,
    /// Depth-2: sweep step for the follow-up volley.
    pub follow_step_deg: f64,
    /// Depth-2: candidates (after the noisy pass) that get the follow-up evaluation.
    pub follow_top: usize,
    pub seed: u64,
    pub weights: Weights,
}

impl Default for SolverConfig {
    fn default() -> Self {
        SolverConfig {
            step_deg: 0.1,
            smooth_deg: 0.2,
            top_k: 10,
            min_sep_deg: 0.6,
            samples: 24,
            corner_noise_deg: 3.0,
            angle_noise_deg: 0.05,
            depth: 1,
            follow_step_deg: 1.0,
            follow_top: 4,
            seed: 1,
            weights: Weights::default(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Candidate {
    pub angle: f64,
    /// Deterministic value / damage at exactly this angle.
    pub det_value: f64,
    pub det_damage: u64,
    /// Smoothed sweep value.
    pub smooth_value: f64,
    /// Mean over noisy samples.
    pub mean_value: f64,
    pub mean_damage: f64,
    /// Share of noisy samples that lose the game.
    pub death_rate: f64,
    pub mean_land_x: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Decision {
    pub angle: f64,
    pub candidates: Vec<Candidate>,
    pub sims: u64,
}

pub struct Solver<'a> {
    pub g: &'a Geometry,
    pub rects: Rects,
    pub cfg: SolverConfig,
}

/// Inputs describing the position to play.
#[derive(Clone, Debug)]
pub struct Situation {
    pub board: Board,
    pub launch_x: f64,
    pub balls: u32,
    /// Turn number (= ball count in the real game); drives hp of future rows.
    pub turn: u32,
}

impl<'a> Solver<'a> {
    pub fn new(g: &'a Geometry, cfg: SolverConfig) -> Self {
        Solver { g, rects: Rects::new(g), cfg }
    }

    fn sim(&self, s: &Situation, angle: f64, noise: Option<&mut Rng>) -> Outcome {
        let opt = SimOptions {
            t_offset: 0.0,
            corner_noise_deg: if noise.is_some() { self.cfg.corner_noise_deg } else { 0.0 },
        };
        simulate(self.g, &self.rects, &s.board, s.launch_x, s.balls, angle, opt, noise, None)
    }

    fn score(&self, s: &Situation, o: &Outcome) -> f64 {
        let f = features(self.g, &o.board, o.land_x, s.balls + 1);
        value(&self.cfg.weights, &f, o.damage, s.turn)
    }

    pub fn angles(&self, step: f64) -> Vec<f64> {
        let lo = self.g.min_angle_deg;
        let hi = 180.0 - self.g.min_angle_deg;
        let n = ((hi - lo) / step).floor() as usize;
        (0..=n).map(|i| lo + i as f64 * step).collect()
    }

    /// Deterministic sweep: (angle, value, damage).
    pub fn sweep(&self, s: &Situation, step: f64) -> Vec<(f64, f64, u64)> {
        self.angles(step)
            .par_iter()
            .map(|&a| {
                let o = self.sim(s, a, None);
                (a, self.score(s, &o), o.damage)
            })
            .collect()
    }

    /// Best deterministic value over a coarse sweep (used for the follow-up volley).
    fn best_followup(&self, s: &Situation, step: f64) -> f64 {
        self.angles(step)
            .iter()
            .map(|&a| {
                let o = self.sim(s, a, None);
                self.score(s, &o)
            })
            .fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn solve(&self, s: &Situation) -> Decision {
        let cfg = &self.cfg;
        let sweep = self.sweep(s, cfg.step_deg);
        let mut sims = sweep.len() as u64;
        // smoothing window
        let w = (cfg.smooth_deg / cfg.step_deg).round() as isize;
        let n = sweep.len() as isize;
        let smooth: Vec<f64> = (0..n)
            .map(|i| {
                let (a, b) = ((i - w).max(0), (i + w).min(n - 1));
                let vals = &sweep[a as usize..=b as usize];
                // mean blended with the minimum: punishes neighbours that die
                let mean = vals.iter().map(|v| v.1).sum::<f64>() / vals.len() as f64;
                let min = vals.iter().map(|v| v.1).fold(f64::INFINITY, f64::min);
                0.75 * mean + 0.25 * min
            })
            .collect();
        let mut order: Vec<usize> = (0..sweep.len()).collect();
        order.sort_by(|&a, &b| smooth[b].total_cmp(&smooth[a]));
        let mut picked: Vec<usize> = Vec::new();
        for i in order {
            if picked.len() >= cfg.top_k {
                break;
            }
            if picked.iter().all(|&j| (sweep[j].0 - sweep[i].0).abs() >= cfg.min_sep_deg) {
                picked.push(i);
            }
        }
        // noisy evaluation
        let mut cands: Vec<Candidate> = picked
            .par_iter()
            .map(|&i| {
                let (a, v, d) = sweep[i];
                let mut rng = Rng::new(cfg.seed ^ (i as u64).wrapping_mul(0x9E3779B97F4A7C15));
                let (mut sv, mut sd, mut dead, mut sl) = (0.0, 0.0, 0.0, 0.0);
                for _ in 0..cfg.samples {
                    let aa = a + rng.normal() * cfg.angle_noise_deg;
                    let o = self.sim(s, aa, Some(&mut rng));
                    sv += self.score(s, &o);
                    sd += o.damage as f64;
                    sl += o.land_x;
                    if o.board.deadly() {
                        dead += 1.0;
                    }
                }
                let m = cfg.samples.max(1) as f64;
                Candidate {
                    angle: a,
                    det_value: v,
                    det_damage: d,
                    smooth_value: smooth[i],
                    mean_value: sv / m,
                    mean_damage: sd / m,
                    death_rate: dead / m,
                    mean_land_x: sl / m,
                }
            })
            .collect();
        sims += picked.len() as u64 * cfg.samples as u64;
        cands.sort_by(|a, b| b.mean_value.total_cmp(&a.mean_value));
        if cfg.depth >= 2 {
            let k = cfg.follow_top.min(cands.len());
            let follow_sims = self.angles(cfg.follow_step_deg).len() as u64;
            let samples = (cfg.samples / 3).max(4);
            let updated: Vec<(f64, f64)> = cands[..k]
                .par_iter()
                .enumerate()
                .map(|(ci, c)| {
                    let mut rng = Rng::new(cfg.seed ^ 0xA5A5 ^ (ci as u64) << 20);
                    let mut total = 0.0;
                    for _ in 0..samples {
                        let aa = c.angle + rng.normal() * cfg.angle_noise_deg;
                        let o = self.sim(s, aa, Some(&mut rng));
                        if o.board.deadly() {
                            total += self.score(s, &o);
                            continue;
                        }
                        let mut b = o.board;
                        let row = random_row(&mut rng, crate::spawn::hp_for_turn(s.turn + 1));
                        b.shift_and_spawn(row);
                        let next = Situation { board: b, launch_x: o.land_x, balls: s.balls + 1, turn: s.turn + 1 };
                        total += cfg.weights.damage * o.damage as f64 + self.best_followup(&next, cfg.follow_step_deg);
                    }
                    (c.angle, total / samples as f64)
                })
                .collect();
            sims += k as u64 * samples as u64 * (1 + follow_sims);
            for (a, v) in updated {
                if let Some(c) = cands.iter_mut().find(|c| c.angle == a) {
                    c.mean_value = v;
                }
            }
            // only the re-evaluated ones compete (their values are on the depth-2 scale)
            cands.truncate(k);
            cands.sort_by(|a, b| b.mean_value.total_cmp(&a.mean_value));
        }
        let angle = cands.first().map(|c| c.angle).unwrap_or(90.0);
        Decision { angle, candidates: cands, sims }
    }
}

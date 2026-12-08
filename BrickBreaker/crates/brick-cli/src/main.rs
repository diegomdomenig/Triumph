use anyhow::{anyhow, Context, Result};
use brick::eval::Weights;
use brick::game::play;
use brick::physics::{simulate, Rects, SimOptions};
use brick::rng::Rng;
use brick::solver::{Situation, Solver, SolverConfig};
use brick::{Board, Geometry, Position};
use clap::{Parser, Subcommand};
use rayon::prelude::*;
use serde::Deserialize;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "brick", about = "BrickBreaker bot: pick the launch angle that maximises expected score")]
struct Cli {
    /// Geometry JSON (defaults to the calibrated values).
    #[arg(long, global = true)]
    geometry: Option<String>,
    /// Evaluation weights JSON (defaults to weights/tuned.json if present, else built-in).
    #[arg(long, global = true)]
    weights: Option<String>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone)]
struct SolveOpts {
    /// 1 = heuristic tail, 2 = also sample the next row and play the best follow-up.
    #[arg(long, default_value_t = 1)]
    depth: u32,
    #[arg(long, default_value_t = 24)]
    samples: u32,
    #[arg(long, default_value_t = 0.1)]
    step: f64,
    #[arg(long, default_value_t = 10)]
    top_k: usize,
    /// Execution error on the angle (degrees, std-dev).
    #[arg(long, default_value_t = 0.05)]
    angle_noise: f64,
    /// Corner-normal noise (degrees, std-dev).
    #[arg(long, default_value_t = 3.0)]
    corner_noise: f64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

#[derive(Subcommand)]
enum Cmd {
    /// Best angle for a position JSON: {"blocks": {"r,c": hp, ...}, "launch_x": px, "balls": n}
    Solve {
        position: String,
        #[command(flatten)]
        opts: SolveOpts,
        /// Print the full decision as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Replay recorded volleys (tools/volleys.py output) and compare outcomes.
    Replay { volleys: Vec<String> },
    /// Play simulated games with the solver.
    Selfplay {
        #[arg(long, default_value_t = 20)]
        games: u32,
        /// Seed for spawns and physics noise of the simulated games.
        #[arg(long, default_value_t = 1)]
        game_seed: u64,
        #[arg(long, default_value_t = 200)]
        max_turns: u32,
        /// Corner noise used by the simulated "real" game.
        #[arg(long, default_value_t = 3.0)]
        physics_noise: f64,
        /// Multiply spawned hp (stress test: separates policies by survival).
        #[arg(long, default_value_t = 1.0)]
        hp_scale: f64,
        #[command(flatten)]
        opts: SolveOpts,
        #[arg(long)]
        verbose: bool,
    },
    /// Time the physics on random positions.
    Bench {
        #[arg(long, default_value_t = 20)]
        balls: u32,
        #[arg(long, default_value_t = 2000)]
        sims: u32,
        #[arg(long, default_value_t = 0.45)]
        density: f64,
    },
}

fn load_geometry(p: &Option<String>) -> Result<Geometry> {
    match p {
        Some(path) => Geometry::load(path).map_err(|e| anyhow!(e)),
        None => Ok(Geometry::default()),
    }
}

fn load_weights(p: &Option<String>) -> Result<Weights> {
    let path = match p {
        Some(p) => Some(p.clone()),
        None => std::path::Path::new("weights/tuned.json").exists().then(|| "weights/tuned.json".to_string()),
    };
    match path {
        Some(path) => {
            let s = std::fs::read_to_string(&path).with_context(|| path.clone())?;
            Ok(serde_json::from_str(&s).with_context(|| path.clone())?)
        }
        None => Ok(Weights::default()),
    }
}

fn config(o: &SolveOpts, w: Weights) -> SolverConfig {
    SolverConfig {
        step_deg: o.step,
        top_k: o.top_k,
        samples: o.samples,
        corner_noise_deg: o.corner_noise,
        angle_noise_deg: o.angle_noise,
        depth: o.depth,
        seed: o.seed,
        weights: w,
        ..SolverConfig::default()
    }
}

#[derive(Deserialize)]
struct RecordedVolley {
    pre_frame: u64,
    blocks: std::collections::BTreeMap<String, u32>,
    launch_x: f64,
    balls: u32,
    score: Option<u64>,
    angle_deg: Option<f64>,
    next: Option<RecordedNext>,
}
#[derive(Deserialize)]
struct RecordedNext {
    blocks: std::collections::BTreeMap<String, u32>,
    launch_x: f64,
    score: Option<u64>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let g = load_geometry(&cli.geometry)?;
    match cli.cmd {
        Cmd::Solve { position, opts, json } => {
            let text = std::fs::read_to_string(&position).with_context(|| position.clone())?;
            let pos: Position = serde_json::from_str(&text).context("position JSON")?;
            let board = pos.board().map_err(|e| anyhow!(e))?;
            let s = Situation { board, launch_x: g.clamp_launch_x(pos.launch_x), balls: pos.balls, turn: pos.turn.unwrap_or(pos.balls) };
            let solver = Solver::new(&g, config(&opts, load_weights(&cli.weights)?));
            let t0 = Instant::now();
            let d = solver.solve(&s);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let (dx, dy) = brick::physics::direction(d.angle);
            if json {
                let out = serde_json::json!({
                    "angle_deg": d.angle,
                    "direction": [dx, dy],
                    "launch": [s.launch_x, g.launch_y],
                    "aim_point": [s.launch_x + dx * 600.0, g.launch_y + dy * 600.0],
                    "candidates": d.candidates,
                    "sims": d.sims,
                    "ms": ms,
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!("angle {:.2} deg  (dir {:.4}, {:.4}; aim from ({:.1}, {:.1}) toward ({:.1}, {:.1}))",
                    d.angle, dx, dy, s.launch_x, g.launch_y, s.launch_x + dx * 600.0, g.launch_y + dy * 600.0);
                println!("{:>8} {:>9} {:>8} {:>9} {:>8} {:>6} {:>7}", "angle", "mean_val", "mean_dmg", "det_val", "det_dmg", "death", "land_x");
                for c in &d.candidates {
                    println!("{:8.2} {:9.1} {:8.1} {:9.1} {:8} {:6.2} {:7.1}", c.angle, c.mean_value, c.mean_damage, c.det_value, c.det_damage, c.death_rate, c.mean_land_x);
                }
                println!("{} sims in {:.0} ms", d.sims, ms);
            }
        }
        Cmd::Replay { volleys } => {
            let rects = Rects::new(&g);
            let (mut n, mut ok, mut dmg_exact) = (0, 0, 0);
            for path in volleys {
                let text = std::fs::read_to_string(&path).with_context(|| path.clone())?;
                let vs: Vec<RecordedVolley> = serde_json::from_str(&text)?;
                for v in vs {
                    let (Some(angle), Some(next)) = (v.angle_deg, v.next.as_ref()) else { continue };
                    let pos = Position { blocks: v.blocks.clone(), launch_x: v.launch_x, balls: v.balls, turn: None, score: v.score };
                    let board = pos.board().map_err(|e| anyhow!(e))?;
                    let o = simulate(&g, &rects, &board, v.launch_x, v.balls, angle, SimOptions::default(), None, None);
                    let next_pos = Position { blocks: next.blocks.clone(), launch_x: next.launch_x, balls: 0, turn: None, score: None };
                    let nb = next_pos.board().map_err(|e| anyhow!(e))?;
                    let mut shifted = Board::default();
                    for r in 1..8 {
                        shifted.hp[r + 1] = o.board.hp[r];
                    }
                    let mut got = nb;
                    got.hp[0] = [0; 7];
                    got.hp[1] = [0; 7];
                    let board_ok = got == shifted;
                    let dscore = match (next.score, v.score) { (Some(a), Some(b)) => a as i64 - b as i64, _ => -1 };
                    n += 1;
                    ok += board_ok as u32;
                    dmg_exact += (o.damage as i64 == dscore) as u32;
                    println!("{} frame {:5} n={:2} angle {:7.3}  board {}  damage {:4} (score +{:4})  land {:7.1} (next {:7.1})",
                        path.rsplit(['/', '\\']).next().unwrap_or(&path), v.pre_frame, v.balls, angle,
                        if board_ok { "ok" } else { "--" }, o.damage, dscore, o.land_x, next.launch_x);
                }
            }
            println!("boards matched {ok}/{n}, damage == score delta {dmg_exact}/{n}");
        }
        Cmd::Selfplay { games, game_seed: seed, max_turns, physics_noise, hp_scale, opts, verbose } => {
            let solver = Solver::new(&g, config(&opts, load_weights(&cli.weights)?));
            let t0 = Instant::now();
            let results: Vec<_> = (0..games)
                .into_par_iter()
                .map(|i| play(&g, &solver, seed.wrapping_mul(1_000_003).wrapping_add(i as u64), max_turns, physics_noise, hp_scale, verbose && games == 1))
                .collect();
            let mut scores: Vec<u64> = results.iter().map(|r| r.score).collect();
            scores.sort();
            let mean = scores.iter().sum::<u64>() as f64 / scores.len() as f64;
            let sd = (scores.iter().map(|&s| (s as f64 - mean).powi(2)).sum::<f64>() / (scores.len().max(2) - 1) as f64).sqrt();
            let turns: f64 = results.iter().map(|r| r.turns as f64).sum::<f64>() / results.len() as f64;
            let capped = results.iter().filter(|r| r.turns >= max_turns).count();
            println!("games {}  mean score {:.0} ± {:.0}  median {}  min {}  max {}  mean turns {:.1}  reached cap {}  ({:.1}s)",
                games, mean, sd / (scores.len() as f64).sqrt(), scores[scores.len() / 2], scores[0], scores[scores.len() - 1], turns, capped,
                t0.elapsed().as_secs_f64());
        }
        Cmd::Bench { balls, sims, density } => {
            let rects = Rects::new(&g);
            let mut rng = Rng::new(7);
            let mut board = Board::default();
            for r in 1..7 {
                for c in 0..7 {
                    if rng.f64() < density {
                        board.hp[r][c] = 1 + rng.below(40) as u32;
                    }
                }
            }
            let t0 = Instant::now();
            let (mut dmg, mut ev, mut worst, mut trunc) = (0, 0, (0.0f64, 0.0f64, 0u64, 0.0f64), 0);
            for i in 0..sims {
                let a = 10.0 + 160.0 * (i as f64 / sims as f64);
                let t1 = Instant::now();
                let o = simulate(&g, &rects, &board, 589.5, balls, a, SimOptions::default(), None, None);
                let us = t1.elapsed().as_secs_f64() * 1e6;
                if us > worst.0 {
                    worst = (us, a, o.events, o.frames);
                }
                dmg += o.damage;
                ev += o.events;
                trunc += o.truncated as u32;
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / sims as f64;
            println!("{sims} volleys of {balls} balls: {us:.1} us/volley, {:.0} events/volley, truncated {trunc} (total damage {dmg})", ev as f64 / sims as f64);
            println!("slowest: {:.0} us at angle {:.2}: {} events, {:.0} frames", worst.0, worst.1, worst.2, worst.3);
        }
    }
    Ok(())
}

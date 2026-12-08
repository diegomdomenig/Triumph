use anyhow::{anyhow, bail, Context as _, Result};
use bbot::board::{render_with_highlight, Board};
use bbot::bot::{BotKind, BotSpec};
use bbot::eval::EvalWeights;
use bbot::game::{GameState, Placement, StepResult};
use bbot::generator::GeneratorKind;
use bbot::lookahead::{LookaheadConfig, LookaheadMode};
use bbot::piece::{Piece, PieceId, PieceSet};
use bbot::scoring::{Combo, ScoreConfig};
use bbot::sim::{play_game, simulate, Observer, SimConfig, Summary};
use bbot::solve::{parse_puzzle, solve_puzzle};
use bbot::tune::{tune, Objective, TuneConfig};
use clap::{Args, Parser, Subcommand};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

#[derive(Parser)]
#[command(name = "bbot", version, about = "Block Blast engine and bot")]
struct Cli {
    /// Piece definitions (default: ./pieces.toml if present, else the built-in set).
    #[arg(long, global = true)]
    pieces: Option<PathBuf>,
    /// Scoring constants (default: ./scoring.toml if present, else built-in defaults).
    #[arg(long, global = true)]
    scoring: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone)]
struct BotArgs {
    /// greedy | search | lookahead
    #[arg(long, default_value = "search")]
    bot: String,
    /// Evaluation weights: auto (weights/tuned.toml if present, else hand), hand, basic, or a TOML path.
    #[arg(long, default_value = "auto")]
    weights: String,
    /// Lookahead: candidate moves re-scored by sampling (top K of the tray search).
    #[arg(long, default_value_t = LookaheadConfig::default().top_k)]
    top_k: usize,
    /// Lookahead: fixed number of sampled trays per candidate (deterministic). 0 = sample until the time budget runs out.
    #[arg(long, default_value_t = 0)]
    samples: usize,
    /// Lookahead: per-move time budget in milliseconds (used when --samples 0).
    #[arg(long, default_value_t = 100)]
    budget_ms: u64,
    /// Lookahead: depth (1 or 2, Monte Carlo mode).
    #[arg(long, default_value_t = 1)]
    depth: u8,
    /// Lookahead mode: mc (Monte Carlo expectimax, as specified), exact (static evaluation
    /// minus penalty x exact probability that the next tray is unplaceable), or hybrid
    /// (Monte Carlo stratified by the exact dead-tray probability).
    #[arg(long, default_value = "mc")]
    mode: String,
    /// Lookahead: value of an unplaceable tray = -loss_factor * |value of the empty board|.
    #[arg(long, default_value_t = LookaheadConfig::default().loss_factor)]
    loss_factor: f32,
    /// Lookahead: generator the bot assumes for future trays (default: weighted, i.e. the piece-file weights).
    #[arg(long, default_value = "weighted")]
    bot_model: String,
}

#[derive(Subcommand)]
enum Cmd {
    /// Play many games and report score statistics.
    Simulate {
        #[arg(long, default_value_t = 1000)]
        games: u64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// uniform | weighted | adaptive | adaptive:<strength>
        #[arg(long, default_value = "uniform")]
        generator: String,
        /// Stop a game after this many trays (0 = never).
        #[arg(long, default_value_t = 0)]
        max_trays: u64,
        /// Write per-game results as CSV.
        #[arg(long)]
        csv: Option<PathBuf>,
        /// Print the summary as JSON.
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        bot: BotArgs,
    },
    /// Recommend placements for a board and tray (from a file or stdin).
    Solve {
        /// Input file (default: stdin). Format: 8 board lines, then pieces (names or ASCII shapes).
        file: Option<PathBuf>,
        /// Current combo streak.
        #[arg(long, default_value_t = 0)]
        streak: u32,
        /// Placements since the last clear in the current streak.
        #[arg(long, default_value_t = 0)]
        since_clear: u32,
        /// Machine-readable output.
        #[arg(long)]
        json: bool,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[command(flatten)]
        bot: BotArgs,
    },
    /// Watch one game in the terminal.
    Play {
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value = "uniform")]
        generator: String,
        /// Delay between placements in milliseconds.
        #[arg(long, default_value_t = 150)]
        delay_ms: u64,
        /// Do not clear the screen between frames.
        #[arg(long)]
        no_clear: bool,
        /// Stop after this many trays (0 = play to the end).
        #[arg(long, default_value_t = 0)]
        max_trays: u64,
        #[command(flatten)]
        bot: BotArgs,
    },
    /// Tune the evaluation weights with CMA-ES (Stage 3).
    Tune {
        /// Games per candidate evaluation (fixed seeds).
        #[arg(long, default_value_t = 200)]
        games: u64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 40)]
        generations: usize,
        /// Population size (0 = CMA-ES default 4 + 3 ln n).
        #[arg(long, default_value_t = 0)]
        population: usize,
        /// Initial step size in normalised weight space.
        #[arg(long, default_value_t = 0.3)]
        sigma: f64,
        #[arg(long, default_value = "uniform")]
        generator: String,
        /// mean-score | median-survival
        #[arg(long, default_value = "mean-score")]
        objective: String,
        /// Tray cap per game during tuning (0 = none).
        #[arg(long, default_value_t = 0)]
        max_trays: u64,
        /// Starting weights: hand, basic, or a TOML path.
        #[arg(long, default_value = "hand")]
        start: String,
        /// Bot used inside the tuning loop: search or greedy.
        #[arg(long, default_value = "search")]
        bot: String,
        /// Where to write the best weights.
        #[arg(long, default_value = "weights/tuned.toml")]
        out: PathBuf,
        /// Games for the final validation on unseen seeds (0 = skip).
        #[arg(long, default_value_t = 1000)]
        validate_games: u64,
    },
}

fn load_pieces(p: &Option<PathBuf>) -> Result<PieceSet> {
    match p {
        Some(path) => PieceSet::load(path).map_err(|e| anyhow!(e)),
        None if Path::new("pieces.toml").exists() => PieceSet::load(Path::new("pieces.toml")).map_err(|e| anyhow!(e)),
        None => Ok(PieceSet::default_set()),
    }
}

fn load_scoring(p: &Option<PathBuf>) -> Result<ScoreConfig> {
    match p {
        Some(path) => ScoreConfig::load(path).map_err(|e| anyhow!(e)),
        None if Path::new("scoring.toml").exists() => ScoreConfig::load(Path::new("scoring.toml")).map_err(|e| anyhow!(e)),
        None => Ok(ScoreConfig::default()),
    }
}

/// Resolve a weights spec to (weights, description).
fn load_weights(spec: &str) -> Result<(EvalWeights, String)> {
    match spec {
        "hand" => Ok((EvalWeights::hand(), "hand".into())),
        "basic" => Ok((EvalWeights::basic(), "basic".into())),
        "auto" => {
            let p = Path::new("weights/tuned.toml");
            if p.exists() {
                Ok((EvalWeights::load(p).map_err(|e| anyhow!(e))?, p.display().to_string()))
            } else {
                Ok((EvalWeights::hand(), "hand".into()))
            }
        }
        path => Ok((EvalWeights::load(Path::new(path)).map_err(|e| anyhow!(e))?, path.to_string())),
    }
}

fn parse_generator(s: &str) -> Result<GeneratorKind> {
    s.parse::<GeneratorKind>().map_err(|e| anyhow!(e))
}

fn bot_spec(a: &BotArgs, set: &Arc<PieceSet>) -> Result<(BotSpec, String)> {
    let kind = match a.bot.as_str() {
        "greedy" => BotKind::Greedy,
        "search" => BotKind::Search,
        "lookahead" => {
            let la = LookaheadConfig {
                mode: a.mode.parse().map_err(|e: String| anyhow!(e))?,
                loss_factor: a.loss_factor,
                top_k: a.top_k,
                samples: a.samples,
                budget: Duration::from_millis(a.budget_ms),
                depth: a.depth,
                model: parse_generator(&a.bot_model)?,
                ..LookaheadConfig::default()
            };
            BotKind::Lookahead(la)
        }
        other => bail!("unknown bot {other:?} (greedy, search, lookahead)"),
    };
    let (w, wdesc) = load_weights(&a.weights)?;
    let desc = match &kind {
        BotKind::Lookahead(la) if la.mode == LookaheadMode::ExactDanger => format!(
            "lookahead(exact, k={}, loss_factor={}, model={}) weights={}",
            la.top_k, la.loss_factor, la.model, wdesc
        ),
        BotKind::Lookahead(la) => format!(
            "lookahead({}, k={}, {}, depth={}, loss_factor={}, model={}) weights={}",
            la.mode,
            la.top_k,
            if la.samples > 0 { format!("samples={}", la.samples) } else { format!("budget={}ms", la.budget.as_millis()) },
            la.depth,
            la.loss_factor,
            la.model,
            wdesc
        ),
        k => format!("{} weights={}", k.name(), wdesc),
    };
    let _ = set;
    Ok((BotSpec { kind, weights: w }, desc))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let set = Arc::new(load_pieces(&cli.pieces)?);
    let scoring = Arc::new(load_scoring(&cli.scoring)?);
    match cli.cmd {
        Cmd::Simulate { games, seed, generator, max_trays, csv, json, bot } => {
            let gk = parse_generator(&generator)?;
            let gen = gk.build(set.clone());
            let (spec, desc) = bot_spec(&bot, &set)?;
            let factory = spec.factory(set.clone(), scoring.clone());
            let cfg = SimConfig { games, seed, max_trays };
            eprintln!("simulating {games} games: bot={desc} generator={gk} seed={seed}");
            let (records, secs) = simulate(&cfg, &set, &scoring, gen.as_ref(), |s| factory(s));
            let sum = Summary::from_records(&records, secs);
            if let Some(path) = csv {
                let mut f = std::fs::File::create(&path).with_context(|| path.display().to_string())?;
                writeln!(f, "seed,score,trays,placements,lines,capped,think_ms")?;
                for r in &records {
                    writeln!(f, "{},{},{},{},{},{},{:.3}", r.seed, r.score, r.trays, r.placements, r.lines, r.capped, r.think_ns as f64 / 1e6)?;
                }
            }
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "bot": desc, "generator": gk.to_string(), "seed": seed, "games": sum.games,
                        "mean_score": sum.mean_score, "stderr_score": sum.stderr_score,
                        "median_score": sum.median_score, "p10_score": sum.p10_score, "p90_score": sum.p90_score,
                        "mean_placements": sum.mean_placements, "median_placements": sum.median_placements,
                        "mean_trays": sum.mean_trays, "median_trays": sum.median_trays,
                        "capped": sum.capped, "games_per_sec": sum.games_per_sec,
                        "think_us_per_tray": sum.think_us_per_tray, "wall_secs": sum.wall_secs,
                    })
                );
            } else {
                print_summary(&sum);
            }
        }
        Cmd::Solve { file, streak, since_clear, json, seed, bot } => {
            let mut input = String::new();
            match &file {
                Some(p) => input = std::fs::read_to_string(p).with_context(|| p.display().to_string())?,
                None => {
                    std::io::stdin().read_to_string(&mut input)?;
                }
            }
            let mut set_local = (*set).clone();
            let puzzle = parse_puzzle(&input, &mut set_local).map_err(|e| anyhow!(e))?;
            let set_local = Arc::new(set_local);
            let (spec, desc) = bot_spec(&bot, &set_local)?;
            let combo = Combo { streak, since_clear: if streak > 0 { since_clear } else { 0 } };
            let sol = solve_puzzle(&puzzle, combo, &spec, set_local.clone(), scoring.clone(), seed);
            if json {
                println!("{}", serde_json::to_string_pretty(&sol.to_json(&set_local)).unwrap());
            } else {
                println!("bot: {desc}");
                println!("Board:\n{}", puzzle.board);
                print!("{}", sol.render(&set_local));
            }
        }
        Cmd::Play { seed, generator, delay_ms, no_clear, max_trays, bot } => {
            let gk = parse_generator(&generator)?;
            let gen = gk.build(set.clone());
            let (spec, desc) = bot_spec(&bot, &set)?;
            let mut b = spec.factory(set.clone(), scoring.clone())(seed);
            let mut obs = TermObserver { set: set.clone(), delay: Duration::from_millis(delay_ms), clear: !no_clear, desc };
            let rec = play_game(&set, &scoring, gen.as_ref(), b.as_mut(), seed, max_trays, &mut obs);
            println!(
                "final score {}  trays {}  placements {}  lines {}{}",
                rec.score,
                rec.trays,
                rec.placements,
                rec.lines,
                if rec.capped { " (stopped at tray limit)" } else { "" }
            );
        }
        Cmd::Tune {
            games,
            seed,
            generations,
            population,
            sigma,
            generator,
            objective,
            max_trays,
            start,
            bot,
            out,
            validate_games,
        } => {
            let gk = parse_generator(&generator)?;
            let objective = match objective.as_str() {
                "mean-score" | "mean" => Objective::MeanScore,
                "median-survival" | "survival" => Objective::MedianSurvival,
                o => bail!("unknown objective {o:?} (mean-score, median-survival)"),
            };
            let bot_kind = match bot.as_str() {
                "search" => BotKind::Search,
                "greedy" => BotKind::Greedy,
                b => bail!("tuning supports --bot search or greedy, not {b:?}"),
            };
            let (start_w, _) = load_weights(&start)?;
            let cfg = TuneConfig {
                games,
                seed,
                generations,
                population,
                sigma,
                generator: gk,
                objective,
                max_trays,
                bot: bot_kind,
                validate_games,
            };
            let res = tune(&cfg, start_w, set.clone(), scoring.clone(), &mut |line| {
                println!("{line}");
                let _ = std::io::stdout().flush();
            });
            if let Some(dir) = out.parent() {
                if !dir.as_os_str().is_empty() {
                    std::fs::create_dir_all(dir)?;
                }
            }
            res.best
                .save(&out, &res.header)
                .map_err(|e| anyhow!(e))?;
            println!("saved best weights to {}", out.display());
        }
    }
    Ok(())
}

fn print_summary(s: &Summary) {
    println!("games            {}", s.games);
    println!("score mean       {:.1}  (± {:.1} s.e.)", s.mean_score, s.stderr_score);
    println!("score median     {:.1}", s.median_score);
    println!("score p10 / p90  {:.1} / {:.1}", s.p10_score, s.p90_score);
    println!("score min / max  {} / {}", s.min_score, s.max_score);
    println!("moves survived   mean {:.1} placements ({:.1} trays), median {:.1} placements ({:.1} trays)", s.mean_placements, s.mean_trays, s.median_placements, s.median_trays);
    if s.capped > 0 {
        println!("capped games     {} (hit --max-trays)", s.capped);
    }
    println!("think time       {:.1} us per tray", s.think_us_per_tray);
    println!("games/sec        {:.2}  ({:.1} s wall)", s.games_per_sec, s.wall_secs);
}

struct TermObserver {
    set: Arc<PieceSet>,
    delay: Duration,
    clear: bool,
    desc: String,
}

impl TermObserver {
    fn frame(&self, header: &str, board: u64, highlight: u64, tray: &[Option<PieceId>; 3]) {
        let mut s = String::new();
        if self.clear {
            s.push_str("\x1b[2J\x1b[H");
        }
        s.push_str(&format!("bbot play  [{}]\n{header}\n\n", self.desc));
        let tray_rows = tray_rows(&self.set, tray);
        let board_rows: Vec<String> = render_with_highlight(board, highlight).lines().map(|l| l.chars().flat_map(|c| [c, ' ']).collect()).collect();
        for (i, row) in board_rows.iter().enumerate() {
            s.push_str(row);
            if let Some(t) = tray_rows.get(i) {
                s.push_str("    ");
                s.push_str(t);
            }
            s.push('\n');
        }
        print!("{s}");
        let _ = std::io::stdout().flush();
    }
}

/// Side-by-side ASCII rendering of the pieces in a tray.
fn tray_rows(set: &PieceSet, tray: &[Option<PieceId>; 3]) -> Vec<String> {
    let blocks: Vec<Vec<String>> = tray
        .iter()
        .map(|p| match p {
            Some(id) => set.get(*id).to_rows(),
            None => vec![],
        })
        .collect();
    let width = |b: &Vec<String>| b.iter().map(|r| r.len()).max().unwrap_or(1).max(1);
    let h = blocks.iter().map(|b| b.len()).max().unwrap_or(0);
    let mut out = vec!["tray:".to_string()];
    for r in 0..h {
        let mut line = String::new();
        for b in &blocks {
            let w = width(b);
            let row = b.get(r).cloned().unwrap_or_default();
            line.push_str(&format!("{:<w$}   ", row.replace('.', " "), w = w));
        }
        out.push(line);
    }
    out
}

impl Observer for TermObserver {
    fn on_deal(&mut self, state: &GameState, _tray: [PieceId; 3]) {
        self.frame(&format!("tray {}   score {}   streak {}", state.trays, state.score, state.combo.streak), state.board.0, 0, &state.tray);
        std::thread::sleep(self.delay);
    }
    fn on_place(&mut self, before: &GameState, after: &GameState, mv: Placement, r: &StepResult) {
        let name = &self.set.get(mv.piece).name;
        // Show the piece on the pre-clear board, then the result.
        self.frame(
            &format!("tray {}   place {name} at row {} col {}   (+{} pts{})", before.trays, mv.row(), mv.col(), r.points, if r.cleared.lines() > 0 { format!(", {} lines", r.cleared.lines()) } else { String::new() }),
            before.board.0 | r.mask,
            r.mask,
            &after.tray,
        );
        std::thread::sleep(self.delay);
        if r.cleared.lines() > 0 {
            self.frame(&format!("tray {}   score {}   streak {}  (cleared {} lines)", after.trays, after.score, after.combo.streak, r.cleared.lines()), after.board.0, 0, &after.tray);
            std::thread::sleep(self.delay);
        }
    }
    fn on_game_over(&mut self, state: &GameState) {
        self.frame(&format!("GAME OVER after {} trays   score {}", state.trays, state.score), state.board.0, 0, &state.tray);
        let _ = Board::EMPTY;
        let _: Option<&Piece> = None;
    }
}

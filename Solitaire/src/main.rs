use klondike_bot::bot::{Config, Mode, STACK, decide, stock_cost};
use klondike_bot::card::UNKNOWN;
use klondike_bot::position::{PositionJson, decision_json, parse_position, to_json};
use klondike_bot::rng::Rng;
use klondike_bot::solver::{Outcome, Solver};
use klondike_bot::state::State;
use serde_json::json;
use std::collections::HashMap;
use std::io::Read;
use std::time::Instant;

const USAGE: &str = "\
Klondike draw-3 bot (maximises win probability)

USAGE:
  solitaire best-move <position.json | ->   [--time-ms N] [--threads N] [--candidates N] [--any-stock]
  solitaire serve                           [--port 8080] [--time-ms N] [--threads N]
  solitaire deal                            [--seed N]
  solitaire selfplay                        [--games N] [--seed N] [--time-ms N] [--threads N] [--verbose]
  solitaire bench-solve                     [--games N] [--seed N] [--nodes N]

POSITION JSON:
  {\"foundation\": [\"3H\",\"AS\"],
   \"tableau\": [{\"hidden\": 0, \"up\": [\"KS\",\"QH\"]}, {\"hidden\": [\"??\",\"5D\"], \"up\": [\"9C\"]}, ... 7 columns],
   \"waste\": [\"8C\",\"2D\",\"KH\"],   (bottom -> top)
   \"stock\": [\"4S\",\"JD\", ...],     (the order cards come out of the stock)
   \"time_ms\": 1000}
";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print!("{USAGE}");
        return;
    }
    let cmd = args[0].clone();
    let (pos, flags) = parse_flags(&args[1..]);
    let result = std::thread::Builder::new()
        .stack_size(STACK)
        .spawn(move || run(&cmd, &pos, &flags))
        .unwrap()
        .join()
        .unwrap();
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn parse_flags(args: &[String]) -> (Vec<String>, HashMap<String, String>) {
    let mut pos = Vec::new();
    let mut flags = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        if let Some(name) = args[i].strip_prefix("--") {
            if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                flags.insert(name.to_string(), args[i + 1].clone());
                i += 2;
            } else {
                flags.insert(name.to_string(), "true".to_string());
                i += 1;
            }
        } else {
            pos.push(args[i].clone());
            i += 1;
        }
    }
    (pos, flags)
}

fn flag<T: std::str::FromStr>(flags: &HashMap<String, String>, name: &str, default: T) -> Result<T, String> {
    match flags.get(name) {
        Some(v) => v.parse().map_err(|_| format!("bad value for --{name}: {v}")),
        None => Ok(default),
    }
}

fn config_from(flags: &HashMap<String, String>) -> Result<Config, String> {
    let mut cfg = Config::default();
    cfg.time_ms = flag(flags, "time-ms", cfg.time_ms)?;
    cfg.threads = flag(flags, "threads", cfg.threads)?;
    cfg.exact_max_unknown = flag(flags, "exact-max", cfg.exact_max_unknown)?;
    cfg.sample_node_limit = flag(flags, "sample-nodes", cfg.sample_node_limit)?;
    cfg.two_stage = flag(flags, "two-stage", cfg.two_stage)?;
    cfg.max_lines = flag(flags, "max-lines", cfg.max_lines)?;
    cfg.cheap_stock = !flags.contains_key("any-stock");
    Ok(cfg)
}

fn run(cmd: &str, pos: &[String], flags: &HashMap<String, String>) -> Result<(), String> {
    match cmd {
        "best-move" => {
            let path = pos.first().ok_or("missing position file (use - for stdin)")?;
            let text = if path == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s).map_err(|e| e.to_string())?;
                s
            } else {
                std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?
            };
            let cfg = config_from(flags)?;
            let n_cand = flag(flags, "candidates", 8usize)?;
            let out = handle_request(&text, &cfg, n_cand);
            println!("{}", serde_json::to_string_pretty(&out).unwrap());
            Ok(())
        }
        "serve" => serve(flag(flags, "port", 8080u16)?, config_from(flags)?),
        "deal" => {
            let seed = flag(flags, "seed", 1u64)?;
            let s = hide(&random_deal(seed));
            println!("{}", serde_json::to_string_pretty(&to_json(&s)).unwrap());
            Ok(())
        }
        "selfplay" => selfplay(flags),
        "bench-solve" => bench_solve(flags),
        _ => Err(format!("unknown command '{cmd}'\n\n{USAGE}")),
    }
}

fn handle_request(body: &str, base: &Config, n_cand: usize) -> serde_json::Value {
    let pj: PositionJson = match serde_json::from_str(body) {
        Ok(p) => p,
        Err(e) => return json!({"status": "error", "error": format!("invalid JSON: {e}")}),
    };
    let s = match parse_position(&pj) {
        Ok(s) => s,
        Err(e) => return json!({"status": "error", "error": e}),
    };
    let mut cfg = base.clone();
    if let Some(t) = pj.time_ms {
        cfg.time_ms = t.clamp(10, 120_000);
    }
    if let Some(seed) = pj.seed {
        cfg.seed = seed;
    }
    let d = decide(&s, &cfg);
    decision_json(&s, &d, n_cand)
}

fn serve(port: u16, cfg: Config) -> Result<(), String> {
    let addr = format!("127.0.0.1:{port}");
    let server = tiny_http::Server::http(&addr).map_err(|e| e.to_string())?;
    eprintln!("listening on http://{addr}  (POST /best-move with a position JSON; GET /health)");
    let cors = tiny_http::Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap();
    let cors_h = tiny_http::Header::from_bytes(&b"Access-Control-Allow-Headers"[..], &b"Content-Type"[..]).unwrap();
    let ctype = tiny_http::Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
    for mut req in server.incoming_requests() {
        let method = req.method().clone();
        let url = req.url().to_string();
        let (code, body) = match (method, url.as_str()) {
            (tiny_http::Method::Options, _) => (204, String::new()),
            (tiny_http::Method::Get, "/health") => (200, json!({"status": "ok"}).to_string()),
            (tiny_http::Method::Post, "/best-move") => {
                let mut body = String::new();
                if req.as_reader().read_to_string(&mut body).is_err() {
                    (400, json!({"status": "error", "error": "could not read body"}).to_string())
                } else {
                    let t = Instant::now();
                    let out = handle_request(&body, &cfg, 8);
                    let code = if out["status"] == "ok" { 200 } else { 400 };
                    eprintln!(
                        "POST /best-move -> {} mode={} p={} ({:.0} ms)",
                        code,
                        out["mode"],
                        out["win_probability"],
                        t.elapsed().as_secs_f64() * 1000.0
                    );
                    (code, serde_json::to_string_pretty(&out).unwrap())
                }
            }
            _ => (404, json!({"status": "error", "error": "not found; use POST /best-move"}).to_string()),
        };
        let resp = tiny_http::Response::from_string(body)
            .with_status_code(code)
            .with_header(cors.clone())
            .with_header(cors_h.clone())
            .with_header(ctype.clone());
        let _ = req.respond(resp);
    }
    Ok(())
}

fn random_deal(seed: u64) -> State {
    let mut perm = [0u8; 52];
    for (i, p) in perm.iter_mut().enumerate() {
        *p = i as u8;
    }
    Rng::new(seed).shuffle(&mut perm);
    State::deal(&perm)
}

/// The player's view of a fresh deal: face-down cards unknown, stock known.
fn hide(s: &State) -> State {
    let mut v = s.clone();
    for p in v.piles.iter_mut() {
        for j in 0..p.nh as usize {
            p.hidden[j] = UNKNOWN;
        }
    }
    v
}

fn selfplay(flags: &HashMap<String, String>) -> Result<(), String> {
    let games = flag(flags, "games", 20u64)?;
    let seed0 = flag(flags, "seed", 1u64)?;
    let verbose = flags.contains_key("verbose");
    let cfg = config_from(flags)?;
    let mut wins = 0;
    let mut decisions = 0u64;
    let mut total_ms = 0.0;
    let mut max_ms: f64 = 0.0;
    let mut thoughtful_wins = 0;
    let mut thoughtful_known = 0;
    let mut modes: HashMap<&'static str, u64> = HashMap::new();
    let (mut redeals, mut clicks) = (0u64, 0u64);
    let t0 = Instant::now();
    for g in 0..games {
        let seed = seed0 + g;
        let real = random_deal(seed);
        let mut info = hide(&real);
        let mut real_s = real.clone();
        let mut won = false;
        for _ in 0..200 {
            let d = decide(&info, &cfg);
            decisions += 1;
            *modes.entry(d.mode.as_str()).or_default() += 1;
            if d.notes.iter().any(|n| n.starts_with("exact search did not finish")) {
                *modes.entry("exact_timeout").or_default() += 1;
            }
            total_ms += d.elapsed_ms;
            max_ms = max_ms.max(d.elapsed_ms);
            if verbose {
                eprintln!(
                    "  game {seed}: mode={} p={:.3} [{:.3},{:.3}] n={} cands={} unknown={} {:.0}ms line={}",
                    d.mode.as_str(),
                    d.win_prob,
                    d.win_prob_low,
                    d.win_prob_high,
                    d.samples,
                    d.candidates.len(),
                    d.unknown_cards,
                    d.elapsed_ms,
                    d.line.len()
                );
                if d.samples == 0 || d.elapsed_ms > cfg.time_ms as f64 * 1.2 {
                    for n in &d.notes {
                        eprintln!("      note: {n}");
                    }
                }
            }
            if d.mode == Mode::Won {
                won = true;
                break;
            }
            if d.line.is_empty() {
                if verbose {
                    eprintln!("final position: {}", serde_json::to_string(&to_json(&info)).unwrap());
                }
                break;
            }
            let (r, c) = stock_cost(&info, &d.line);
            redeals += r as u64;
            clicks += c as u64;
            for &m in &d.line {
                real_s.apply(m);
                if let Some(f) = info.apply(m) {
                    if f.card == UNKNOWN {
                        let c = real_s.piles[f.pile as usize].up[0];
                        let p = &mut info.piles[f.pile as usize];
                        for j in 0..p.nu as usize {
                            if p.up[j] == UNKNOWN {
                                p.up[j] = c;
                            }
                        }
                    }
                }
            }
            if real_s.is_won() || real_s.is_trivially_won() {
                won = true;
                break;
            }
        }
        if won {
            wins += 1;
        }
        // Reference: is the deal winnable with full knowledge?
        let mut solver = Solver::new();
        let th = if flags.contains_key("no-reference") { Outcome::Unknown } else { solver.solve(&real, 2_000_000, None) };
        if th != Outcome::Unknown {
            thoughtful_known += 1;
            if th == Outcome::Win {
                thoughtful_wins += 1;
            }
        }
        let played = g + 1;
        let p = wins as f64 / played as f64;
        eprintln!(
            "game {seed}: {}  (thoughtful: {:?})   running win rate {}/{} = {:.1}% ± {:.1}%",
            if won { "WON " } else { "lost" },
            th,
            wins,
            played,
            100.0 * p,
            196.0 * (p * (1.0 - p) / played as f64).sqrt()
        );
    }
    println!(
        "{}",
        json!({
            "games": games,
            "wins": wins,
            "win_rate": wins as f64 / games as f64,
            "thoughtful_winnable": thoughtful_wins,
            "thoughtful_resolved": thoughtful_known,
            "decisions": decisions,
            "modes": modes,
            "avg_decision_ms": total_ms / decisions.max(1) as f64,
            "max_decision_ms": max_ms,
            "redeals_per_game": redeals as f64 / games as f64,
            "clicks_per_game": clicks as f64 / games as f64,
            "total_s": t0.elapsed().as_secs_f64(),
        })
    );
    Ok(())
}

fn bench_solve(flags: &HashMap<String, String>) -> Result<(), String> {
    let games = flag(flags, "games", 200u64)?;
    let seed0 = flag(flags, "seed", 1u64)?;
    let nodes = flag(flags, "nodes", 5_000_000u64)?;
    let (mut w, mut l, mut u) = (0, 0, 0);
    let mut times = Vec::new();
    for g in 0..games {
        let s = random_deal(seed0 + g);
        let mut solver = Solver::new();
        let t = Instant::now();
        let r = solver.solve(&s, nodes, None);
        times.push(t.elapsed().as_secs_f64() * 1000.0);
        match r {
            Outcome::Win => w += 1,
            Outcome::Lose => l += 1,
            Outcome::Unknown => u += 1,
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| times[((times.len() - 1) as f64 * f) as usize];
    println!(
        "{}",
        json!({"games": games, "win": w, "lose": l, "unresolved": u,
               "win_rate_of_resolved": w as f64 / (w + l).max(1) as f64,
               "median_ms": q(0.5), "p90_ms": q(0.9), "max_ms": q(1.0)})
    );
    Ok(())
}

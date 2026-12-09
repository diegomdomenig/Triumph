//! Top-level decision making: picks the move sequence that maximises the probability of
//! winning, given a position where the stock and all face-up cards are known and some or
//! all face-down tableau cards are unknown.
//!
//! * No unknown cards: perfect-information solve (exact).
//! * Few unknown cards (`exact_max_unknown`): exact expectimax over all arrangements.
//! * Otherwise: sampling. Arrangements of the unknown cards are drawn uniformly at random;
//!   every candidate macro move is scored on the same samples by solving the resulting
//!   position with full knowledge ("hindsight optimisation"). Clearly inferior candidates are
//!   dropped as evidence accumulates. These estimates are optimistic (the solver sees
//!   under the face-down cards after the next flip), so they are an upper-bound-like estimate.

use crate::card::Card;
use crate::closure::{Macro, enumerate};
use crate::exact;
use crate::rng::Rng;
use crate::solver::{Outcome, Solver, finish_line};
use crate::state::{Move, State};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub const STACK: usize = 64 << 20;
/// Rough solver speed per thread, used to size node limits to the time budget.
const NODES_PER_MS: f64 = 1500.0;
const MIN_SAMPLE_NODES: u64 = 2000;

#[derive(Clone, Debug)]
pub struct Config {
    /// Time budget for one decision.
    pub time_ms: u64,
    pub threads: usize,
    pub seed: u64,
    /// Use the exact expectimax when at most this many cards are unknown.
    pub exact_max_unknown: usize,
    /// Fraction of the budget the exact search may use before falling back to sampling.
    pub exact_time_fraction: f64,
    /// Try the exact search only if (#lines x #arrangements) <= this x time budget in ms.
    pub exact_work_per_ms: f64,
    /// Node limit for one perfect-information solve while sampling.
    pub sample_node_limit: u64,
    /// Node limit for one perfect-information solve in the exact search.
    pub exact_node_limit: u64,
    /// Limit on positions explored when enumerating lines to the next flip (sampling mode).
    /// Breadth-first, so the shortest lines are always found.
    pub closure_limit: usize,
    /// The same limit for the exact search (which needs complete enumerations).
    pub exact_closure_limit: usize,
    /// Spend some time estimating the win probability even when the move is forced.
    pub estimate_forced: bool,
    /// Max number of full lines compared (per stage).
    pub max_lines: usize,
    /// Choose the first move first, then the line (true), or compare lines directly (false).
    pub two_stage: bool,
    /// Among lines about as good as the best, prefer the one with the fewest redeals and stock
    /// clicks (see `stock_cost`).
    pub cheap_stock: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            time_ms: 1000,
            threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4),
            seed: 0x5011_7A12E,
            exact_max_unknown: 6,
            exact_time_fraction: 0.6,
            exact_work_per_ms: 8.0,
            sample_node_limit: 100_000,
            exact_node_limit: 3_000_000,
            closure_limit: 20_000,
            exact_closure_limit: 200_000,
            estimate_forced: true,
            max_lines: 40,
            two_stage: false,
            cheap_stock: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Already won.
    Won,
    /// All cards known; a winning line was found.
    Solved,
    /// The game cannot be won from here (proven).
    Lost,
    /// Exact optimum over all arrangements of unknown cards.
    Exact,
    /// Estimated by sampling.
    Sampled,
    /// All cards known but the solver ran out of time.
    Undetermined,
}

impl Mode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Mode::Won => "won",
            Mode::Solved => "solved",
            Mode::Lost => "lost",
            Mode::Exact => "exact",
            Mode::Sampled => "sampled",
            Mode::Undetermined => "undetermined",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub path: Vec<Move>,
    pub reveal_pile: u8,
    /// Estimated (or exact) win probability.
    pub value: f64,
    /// Bounds from unresolved samples (counting them as losses / as wins).
    pub low: f64,
    pub high: f64,
    pub samples: u32,
    pub exact: bool,
    /// Clairvoyant upper bound (exact mode only).
    pub upper_bound: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Decision {
    pub mode: Mode,
    /// Moves to play now: the whole line up to the next unknown flip (or to the win).
    pub line: Vec<Move>,
    /// Tentative continuation up to (and including) the move that turns over an unknown card.
    pub plan: Vec<Move>,
    pub reveal_pile: Option<u8>,
    pub win_prob: f64,
    pub win_prob_low: f64,
    pub win_prob_high: f64,
    pub std_error: Option<f64>,
    pub samples: u32,
    pub unknown_cards: usize,
    /// Best first.
    pub candidates: Vec<Candidate>,
    pub closure_states: usize,
    pub closure_truncated: bool,
    pub elapsed_ms: f64,
    pub notes: Vec<String>,
}

impl Decision {
    fn simple(mode: Mode, p: f64, unknown: usize) -> Decision {
        Decision {
            mode,
            line: Vec::new(),
            plan: Vec::new(),
            reveal_pile: None,
            win_prob: p,
            win_prob_low: p,
            win_prob_high: p,
            std_error: None,
            samples: 0,
            unknown_cards: unknown,
            candidates: Vec::new(),
            closure_states: 0,
            closure_truncated: false,
            elapsed_ms: 0.0,
            notes: Vec::new(),
        }
    }
}

/// Decide what to play. Runs on its own large-stack thread.
pub fn decide(root: &State, cfg: &Config) -> Decision {
    let root = root.clone();
    let cfg = cfg.clone();
    std::thread::Builder::new()
        .stack_size(STACK)
        .spawn(move || {
            let start = Instant::now();
            let mut d = decide_inner(&root, &cfg, start);
            d.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            d
        })
        .expect("spawn")
        .join()
        .expect("decision thread panicked")
}

fn decide_inner(root: &State, cfg: &Config, start: Instant) -> Decision {
    let budget = Duration::from_millis(cfg.time_ms.max(1));
    let deadline = start + budget;
    if root.is_won() {
        return Decision::simple(Mode::Won, 1.0, 0);
    }
    let mut root = root.clone();
    let unk = root.unknown_cards();
    debug_assert_eq!(unk.len(), root.n_unknown());
    if unk.len() <= 1 {
        if unk.len() == 1 {
            root = root.instantiate(&unk);
        }
        return perfect_info(&root, deadline);
    }

    let mut cl = enumerate(&root, cfg.closure_limit);
    if cl.macros.is_empty() && cl.truncated {
        // Make sure "no flip is reachable" is not an artefact of the limit.
        cl = crate::closure::enumerate_until(&root, cfg.exact_closure_limit, Some(deadline));
    }
    let t_enum = start.elapsed();
    let n_raw = cl.macros.len();
    cl.macros = crate::closure::prune_dominated_until(&root, std::mem::take(&mut cl.macros), Some(deadline));
    let t_prune = start.elapsed() - t_enum;
    let mut notes = vec![format!(
        "{} candidate lines ({} before removing dominated ones); enumeration {:.0} ms, pruning {:.0} ms",
        cl.macros.len(),
        n_raw,
        t_enum.as_secs_f64() * 1000.0,
        t_prune.as_secs_f64() * 1000.0
    )];
    if cl.truncated {
        notes.push(format!(
            "move enumeration hit its limit of {} positions; only the shorter lines were considered",
            cl.explored
        ));
    }
    if cl.macros.is_empty() {
        let mut d = Decision::simple(Mode::Lost, 0.0, unk.len());
        d.closure_states = cl.explored;
        if cl.truncated {
            d.mode = Mode::Undetermined;
            d.win_prob = f64::NAN;
            d.notes.push("no line to a face-down card found within the enumeration limit".into());
        } else {
            d.notes.push("no face-down card can ever be turned over: the game cannot be won".into());
        }
        return d;
    }
    let single_line = cl.macros.len() == 1;

    // Exact search costs at least one full-knowledge solve per (line, arrangement) pair at the
    // root; only try it when that fits the budget.
    let arrangements: f64 = (1..=unk.len()).map(|k| k as f64).product();
    let exact_work = arrangements * cl.macros.len() as f64;
    let exact_fits = exact_work <= cfg.exact_work_per_ms * cfg.time_ms as f64;
    if unk.len() <= cfg.exact_max_unknown && !cl.truncated && !single_line && exact_fits {
        let exact_deadline = start + budget.mul_f64(cfg.exact_time_fraction);
        if let Some(res) = exact::solve_root(&root, &unk, &cl.macros, cfg, exact_deadline) {
            return exact_decision(&root, cfg.cheap_stock, &cl.macros, res, unk.len(), cl.explored, notes);
        }
        notes.push(format!(
            "exact search did not finish within its time share ({:.0} ms); used sampling instead",
            start.elapsed().as_secs_f64() * 1000.0
        ));
    }

    let groups = first_move_groups(&cl.macros);
    let mut d = if groups.len() == 1 && groups[0].1.len() == 1 {
        // Only one undominated line: nothing to choose.
        let m = &cl.macros[groups[0].1[0]];
        let cands = vec![Cand { state: m.state.clone(), plan: m.path.clone(), reveal_pile: m.pile }];
        if cfg.estimate_forced {
            let mut d = hop(&root, &unk, &cands, cfg, start + budget.mul_f64(0.3));
            d.notes.push("only one useful line; the probability is a quick estimate".into());
            d
        } else {
            let mut d = Decision::simple(Mode::Sampled, f64::NAN, unk.len());
            d.line = m.path.clone();
            d.plan = m.path.clone();
            d.reveal_pile = Some(m.pile);
            d.notes.push("only one useful line; win probability not estimated".into());
            d
        }
    } else if !cfg.two_stage {
        // One stage: compare full lines to the next flip, taking the shortest few lines of
        // every first-move group.
        let per_group = (cfg.max_lines / groups.len()).max(2);
        let mut cands: Vec<Cand> = Vec::new();
        for (_, idx) in &groups {
            for &i in idx.iter().take(per_group) {
                let m = &cl.macros[i];
                cands.push(Cand { state: m.state.clone(), plan: m.path.clone(), reveal_pile: m.pile });
            }
        }
        let n_lines: usize = groups.iter().map(|(_, v)| v.len()).sum();
        let mut d = hop(&root, &unk, &cands, cfg, deadline);
        d.notes.push(format!(
            "compared {} lines (the shortest of {} lines, {} first moves)",
            cands.len(),
            n_lines,
            groups.len()
        ));
        d
    } else {
        // Stage 1: choose the first move (scored by the position right after it).
        let first_choice = if groups.len() == 1 {
            0
        } else {
            let cands: Vec<Cand> = groups
                .iter()
                .map(|(f, idx)| {
                    let mut st = root.clone();
                    st.apply(*f);
                    let m = &cl.macros[idx[0]];
                    Cand { state: st, plan: m.path.clone(), reveal_pile: m.pile }
                })
                .collect();
            let now = Instant::now();
            let stage1_end = now + deadline.saturating_duration_since(now).mul_f64(0.5);
            let d1 = hop(&root, &unk, &cands, cfg, stage1_end);
            let first = d1.line[0];
            groups.iter().position(|(f, _)| *f == first).unwrap()
        };
        // Stage 2: choose the whole line to the next flip among lines starting with it.
        let idx = &groups[first_choice].1;
        let cands: Vec<Cand> = idx
            .iter()
            .take(cfg.max_lines)
            .map(|&i| {
                let m = &cl.macros[i];
                Cand { state: m.state.clone(), plan: m.path.clone(), reveal_pile: m.pile }
            })
            .collect();
        let mut d = hop(&root, &unk, &cands, cfg, deadline);
        if idx.len() > cfg.max_lines {
            d.notes.push(format!(
                "compared the {} shortest of {} lines starting with the chosen move",
                cfg.max_lines,
                idx.len()
            ));
        }
        d.notes.push(format!("{} candidate first moves", groups.len()));
        d
    };
    d.closure_states = cl.explored;
    d.closure_truncated = cl.truncated;
    d.notes.extend(notes);
    d
}

fn perfect_info(root: &State, deadline: Instant) -> Decision {
    let mut solver = Solver::new();
    let (out, mut line) = solver.winning_line(root, u64::MAX, Some(deadline));
    match out {
        Outcome::Win => {
            let mut s = root.clone();
            for &m in &line {
                s.apply(m);
            }
            line.extend(finish_line(&s));
            let mut d = Decision::simple(Mode::Solved, 1.0, 0);
            d.plan = line.clone();
            d.line = line;
            d
        }
        Outcome::Lose => {
            let mut d = Decision::simple(Mode::Lost, 0.0, 0);
            d.notes.push("all cards are known and no winning line exists".into());
            d
        }
        Outcome::Unknown => {
            let mut d = Decision::simple(Mode::Undetermined, 0.5, 0);
            d.win_prob_low = 0.0;
            d.win_prob_high = 1.0;
            d.notes.push("all cards are known but the solver did not finish in time; suggesting a heuristic move".into());
            let mut ml = crate::state::MoveList::new();
            root.gen_moves(&mut ml);
            if let Some(&m) = ml.as_slice().first() {
                d.line = vec![m];
                d.plan = vec![m];
            }
            d
        }
    }
}

fn exact_decision(
    root: &State,
    cheap_stock: bool,
    macros: &[Macro],
    res: exact::ExactResult,
    unknown: usize,
    explored: usize,
    notes: Vec<String>,
) -> Decision {
    let mut cands: Vec<Candidate> = macros
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let v = res.vals[i];
            Candidate {
                path: m.path.clone(),
                reveal_pile: m.pile,
                value: v.unwrap_or(res.ubs[i].min(res.value)),
                low: v.unwrap_or(0.0),
                high: v.unwrap_or(res.ubs[i].min(res.value)),
                samples: 0,
                exact: v.is_some(),
                upper_bound: Some(res.ubs[i]),
            }
        })
        .collect();
    let best = res.best.unwrap_or(0);
    let best_c = cands[best].clone();
    cands.remove(best);
    cands.sort_by(|a, b| b.value.partial_cmp(&a.value).unwrap().then(a.path.len().cmp(&b.path.len())));
    cands.insert(0, best_c);
    // Lines proven exactly as good as the best (pruned ones are only known to be no better).
    let exact_cands: Vec<Candidate> = cands.iter().filter(|c| c.exact || c.value >= res.value).cloned().collect();
    let pick = if cheap_stock { cheapest_near_best(root, &exact_cands, 1e-9) } else { 0 };
    let pick = cands.iter().position(|c| c.path == exact_cands[pick].path).unwrap_or(0);
    let best_c = cands.remove(pick);
    cands.insert(0, best_c.clone());
    let mut d = Decision::simple(Mode::Exact, res.value, unknown);
    d.line = best_c.path.clone();
    d.plan = best_c.path.clone();
    d.reveal_pile = Some(best_c.reveal_pile);
    d.candidates = cands;
    d.closure_states = explored;
    d.notes = notes;
    d.notes.push(format!("exact search visited {} information states", res.info_nodes));
    d
}

/// Stock cost of a line: (redeals, stock clicks). The engine treats any reachable stock card as
/// playable, so lines that cycle the whole stock score the same as lines that don't. On a real
/// table every click takes time and a redeal can cost points, so equally good lines are ranked
/// by this.
pub fn stock_cost(root: &State, path: &[Move]) -> (u32, u32) {
    let mut s = root.clone();
    let (mut redeals, mut clicks) = (0, 0);
    for &m in path {
        if let Move::DeckToFound { idx } | Move::DeckToPile { idx, .. } = m {
            let mut q = s.ptr;
            for _ in 0..s.clicks_to(idx).unwrap_or(0) {
                if q == s.dlen {
                    redeals += 1;
                    q = 0;
                } else {
                    q = (q + crate::state::DRAW).min(s.dlen);
                }
                clicks += 1;
            }
        }
        s.apply(m);
    }
    (redeals, clicks)
}

/// Index of the cheapest candidate (by `stock_cost`) among those within `margin` of the best.
fn cheapest_near_best(root: &State, cands: &[Candidate], margin: f64) -> usize {
    let top = cands[0].value;
    (0..cands.len())
        .filter(|&i| cands[i].value >= top - margin)
        .min_by_key(|&i| (stock_cost(root, &cands[i].path), i))
        .unwrap_or(0)
}

#[derive(Clone, Default)]
struct Stat {
    wins: u32,
    unresolved: u32,
    n: u32,
    active: bool,
}

impl Stat {
    fn value(&self) -> f64 {
        if self.n == 0 { 0.0 } else { (self.wins as f64 + 0.5 * self.unresolved as f64) / self.n as f64 }
    }
}

struct Shared {
    stats: Vec<Stat>,
    samples: u32,
    root_lost: u32,
}

/// A candidate first move, with the shortest line from it to the next unknown flip.
struct Cand {
    state: State,
    plan: Vec<Move>,
    reveal_pile: u8,
}

/// Group the (undominated) macros by their first move; each group's macro indices are
/// sorted shortest first (then preferring to flip a column with more face-down cards).
/// Moves that start no undominated line to a flip are not candidates: they can always wait
/// until after the next flip.
fn first_move_groups(macros: &[Macro]) -> Vec<(Move, Vec<usize>)> {
    let mut groups: Vec<(Move, Vec<usize>)> = Vec::new();
    for (i, m) in macros.iter().enumerate() {
        match groups.iter_mut().find(|(f, _)| *f == m.path[0]) {
            Some((_, v)) => v.push(i),
            None => groups.push((m.path[0], vec![i])),
        }
    }
    for (_, v) in groups.iter_mut() {
        v.sort_by_key(|&i| (macros[i].path.len(), std::cmp::Reverse(macros[i].state.piles[macros[i].pile as usize].nh)));
    }
    groups
}

fn hop(root: &State, unk: &[Card], macros: &[Cand], cfg: &Config, deadline: Instant) -> Decision {
    let nm = macros.len();
    let shared = Mutex::new(Shared {
        stats: vec![Stat { active: true, ..Default::default() }; nm],
        samples: 0,
        root_lost: 0,
    });
    let counter = AtomicU64::new(0);
    let threads = cfg.threads.max(1);

    std::thread::scope(|sc| {
        for _ in 0..threads {
            let shared = &shared;
            let counter = &counter;
            std::thread::Builder::new()
                .stack_size(STACK)
                .spawn_scoped(sc, move || hop_worker(root, unk, macros, cfg, deadline, shared, counter))
                .expect("spawn");
        }
    });

    let sh = shared.into_inner().unwrap();
    let max_n = sh.stats.iter().map(|s| s.n).max().unwrap_or(0);
    // Rank: active candidates first, then by value, then prefer revealing a column with more
    // face-down cards beneath, then shorter lines.
    let mut order: Vec<usize> = (0..nm).collect();
    order.sort_by(|&a, &b| {
        let (sa, sb) = (&sh.stats[a], &sh.stats[b]);
        let fa = sa.active && sa.n * 2 >= max_n;
        let fb = sb.active && sb.n * 2 >= max_n;
        fb.cmp(&fa)
            .then(sb.value().partial_cmp(&sa.value()).unwrap())
            .then(sb.wins.cmp(&sa.wins))
            .then(
                macros[a].plan.len().cmp(&macros[b].plan.len()),
            )
    });
    let cands: Vec<Candidate> = order
        .iter()
        .map(|&i| {
            let s = &sh.stats[i];
            let n = s.n.max(1) as f64;
            Candidate {
                path: macros[i].plan.clone(),
                reveal_pile: macros[i].reveal_pile,
                value: s.value(),
                low: s.wins as f64 / n,
                high: (s.wins + s.unresolved) as f64 / n,
                samples: s.n,
                exact: false,
                upper_bound: None,
            }
        })
        .collect();
    let mut cands = cands;
    // Among candidates within a standard error of the best (and sampled about as often),
    // prefer the one that cycles the stock least.
    let se = (cands[0].value * (1.0 - cands[0].value) / cands[0].samples.max(1) as f64).sqrt();
    let full: Vec<Candidate> = cands.iter().take_while(|c| c.samples * 2 >= max_n).cloned().collect();
    if cfg.cheap_stock && !full.is_empty() {
        let pick = cheapest_near_best(root, &full, se.max(0.005));
        let c = cands.remove(pick);
        cands.insert(0, c);
    }
    let best = cands[0].clone();
    let mut d = Decision::simple(Mode::Sampled, best.value, unk.len());
    d.line = best.path.clone();
    d.plan = best.path.clone();
    d.reveal_pile = Some(best.reveal_pile);
    d.win_prob_low = best.low;
    d.win_prob_high = best.high;
    d.samples = best.samples;
    if best.samples > 0 {
        let p = best.value;
        d.std_error = Some((p * (1.0 - p) / best.samples as f64).sqrt());
    }
    if sh.samples == 0 {
        d.notes.push("no sample finished in time; the choice is heuristic".into());
    }
    d.notes.push(format!(
        "{} samples ({} of them unwinnable even with full knowledge)",
        sh.samples, sh.root_lost
    ));
    d.candidates = cands;
    d
}

fn hop_worker(
    root: &State,
    unk: &[Card],
    macros: &[Cand],
    cfg: &Config,
    deadline: Instant,
    shared: &Mutex<Shared>,
    counter: &AtomicU64,
) {
    let mut solver = Solver::with_cap(1_000_000);
    let mut world = unk.to_vec();
    let mut results: Vec<(usize, Outcome)> = Vec::with_capacity(macros.len());
    loop {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let n_active = {
            let g = shared.lock().unwrap();
            g.stats.iter().filter(|s| s.active).count()
        };
        // Spread the remaining time so that a sample (one solve per active candidate plus
        // the root) takes at most about a third of it.
        let remaining_ms = deadline.saturating_duration_since(now).as_secs_f64() * 1000.0;
        let limit = ((remaining_ms * NODES_PER_MS / 3.0) / (n_active + 1) as f64)
            .clamp(MIN_SAMPLE_NODES as f64, cfg.sample_node_limit as f64) as u64;
        let i = counter.fetch_add(1, Ordering::Relaxed);
        let mut rng = Rng::new(cfg.seed ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A);
        world.copy_from_slice(unk);
        rng.shuffle(&mut world);
        let root_out = solver.solve(&root.instantiate(&world), limit, Some(deadline));
        if root_out == Outcome::Unknown && Instant::now() >= deadline {
            break;
        }
        let active: Vec<usize> = {
            let g = shared.lock().unwrap();
            (0..macros.len()).filter(|&m| g.stats[m].active).collect()
        };
        results.clear();
        let mut aborted = false;
        for &m in &active {
            let o = if root_out == Outcome::Lose {
                Outcome::Lose
            } else {
                solver.solve(&macros[m].state.instantiate(&world), limit, Some(deadline))
            };
            if o == Outcome::Unknown && Instant::now() >= deadline {
                aborted = true;
                break;
            }
            results.push((m, o));
        }
        if aborted {
            break;
        }
        let mut g = shared.lock().unwrap();
        g.samples += 1;
        if root_out == Outcome::Lose {
            g.root_lost += 1;
        }
        for &(m, o) in &results {
            let s = &mut g.stats[m];
            s.n += 1;
            match o {
                Outcome::Win => s.wins += 1,
                Outcome::Unknown => s.unresolved += 1,
                Outcome::Lose => {}
            }
        }
        eliminate(&mut g.stats);
    }
}

/// Drop candidates that are clearly worse than the current leader.
fn eliminate(stats: &mut [Stat]) {
    let Some(best) = (0..stats.len())
        .filter(|&i| stats[i].active && stats[i].n > 0)
        .max_by(|&a, &b| stats[a].value().partial_cmp(&stats[b].value()).unwrap())
    else {
        return;
    };
    let vb = stats[best].value();
    let nb = stats[best].n as f64;
    if nb < 24.0 {
        return;
    }
    for i in 0..stats.len() {
        if i == best || !stats[i].active || stats[i].n < 16 {
            continue;
        }
        let vi = stats[i].value();
        let ni = stats[i].n as f64;
        let se = (vb * (1.0 - vb) / nb + vi * (1.0 - vi) / ni).sqrt() + 1.0 / ni;
        if vb - vi > 3.0 * se {
            stats[i].active = false;
        }
    }
}

//! Exact optimisation for positions with few unknown face-down cards.
//!
//! The game is an expectimax tree: at a decision node we choose a macro move (a deterministic
//! move sequence ending with the flip of an unknown card); at the chance node that follows,
//! the flipped card is uniformly distributed over the still-unknown cards. With `u` unknown
//! cards there are `u!` equally likely worlds. For every macro we first compute its
//! clairvoyant upper bound (the fraction of worlds in which the position after it can be won
//! with full knowledge), which lets us prune macros and stop as soon as a macro's true value
//! reaches its bound. Values of information states are cached.

use crate::bot::{Config, STACK};
use crate::card::{Card, UNKNOWN};
use crate::closure::{Macro, enumerate_until, prune_dominated_until};
use crate::solver::{IdMap, Outcome, Solver};
use crate::state::State;
use std::time::Instant;

const EPS: f64 = 1e-12;

pub struct ExactResult {
    pub value: f64,
    pub best: Option<usize>,
    /// Clairvoyant upper bound per macro.
    pub ubs: Vec<f64>,
    /// Exact value per macro (None if pruned: its value is at most the best value).
    pub vals: Vec<Option<f64>>,
    pub info_nodes: usize,
}

pub struct Abort;

struct Ctx {
    solvers: Vec<Solver>,
    memo: IdMap<f64>,
    deadline: Instant,
    node_limit: u64,
    closure_limit: usize,
    info_nodes: usize,
}

pub fn solve_root(
    root: &State,
    unk: &[Card],
    macros: &[Macro],
    cfg: &Config,
    deadline: Instant,
) -> Option<ExactResult> {
    let threads = cfg.threads.max(1);
    let mut ctx = Ctx {
        solvers: (0..threads).map(|_| Solver::with_cap(2_000_000)).collect(),
        memo: IdMap::default(),
        deadline,
        node_limit: cfg.exact_node_limit,
        closure_limit: cfg.exact_closure_limit,
        info_nodes: 0,
    };
    let _ = root;
    match ctx.node(unk, macros) {
        Ok((value, best, ubs, vals)) => Some(ExactResult { value, best, ubs, vals, info_nodes: ctx.info_nodes }),
        Err(Abort) => None,
    }
}

/// Exact value of an information state (no deadline handling beyond aborting).
pub fn exact_value(s: &State, cfg: &Config, deadline: Instant) -> Option<f64> {
    let threads = cfg.threads.max(1);
    let mut ctx = Ctx {
        solvers: (0..threads).map(|_| Solver::with_cap(2_000_000)).collect(),
        memo: IdMap::default(),
        deadline,
        node_limit: cfg.exact_node_limit,
        closure_limit: cfg.exact_closure_limit,
        info_nodes: 0,
    };
    let unk = s.unknown_cards();
    ctx.value(s, &unk).ok()
}

pub fn permutations(items: &[Card]) -> Vec<Vec<Card>> {
    let mut out = Vec::new();
    let mut a = items.to_vec();
    let n = a.len();
    let mut c = vec![0usize; n];
    out.push(a.clone());
    let mut i = 0;
    while i < n {
        if c[i] < i {
            if i % 2 == 0 {
                a.swap(0, i);
            } else {
                a.swap(c[i], i);
            }
            out.push(a.clone());
            c[i] += 1;
            i = 0;
        } else {
            c[i] = 0;
            i += 1;
        }
    }
    out
}

/// Set the (unique) unknown face-up card on `pile` to `card`.
pub fn reveal_as(s: &State, pile: u8, card: Card) -> State {
    let mut c = s.clone();
    let p = &mut c.piles[pile as usize];
    for j in 0..p.nu as usize {
        if p.up[j] == UNKNOWN {
            p.up[j] = card;
        }
    }
    c
}

impl Ctx {
    fn value(&mut self, s: &State, unk: &[Card]) -> Result<f64, Abort> {
        if unk.len() <= 1 {
            let c = s.instantiate(unk);
            return match self.solvers[0].solve(&c, self.node_limit, Some(self.deadline)) {
                Outcome::Win => Ok(1.0),
                Outcome::Lose => Ok(0.0),
                Outcome::Unknown => Err(Abort),
            };
        }
        let h = s.hash();
        if let Some(&v) = self.memo.get(&h) {
            return Ok(v);
        }
        if Instant::now() >= self.deadline {
            return Err(Abort);
        }
        let cl = enumerate_until(s, self.closure_limit, Some(self.deadline));
        if cl.truncated {
            return Err(Abort);
        }
        let macros = prune_dominated_until(s, cl.macros, Some(self.deadline));
        if Instant::now() >= self.deadline {
            return Err(Abort);
        }
        let (v, _, _, _) = self.node(unk, &macros)?;
        self.memo.insert(h, v);
        Ok(v)
    }

    #[allow(clippy::type_complexity)]
    fn node(
        &mut self,
        unk: &[Card],
        macros: &[Macro],
    ) -> Result<(f64, Option<usize>, Vec<f64>, Vec<Option<f64>>), Abort> {
        self.info_nodes += 1;
        let nm = macros.len();
        if nm == 0 {
            return Ok((0.0, None, Vec::new(), Vec::new()));
        }
        let u = unk.len();
        let worlds = permutations(unk);
        let g = worlds.len() / u; // worlds per revealed card
        let wins = self.ub_table(unk, macros, &worlds)?;
        let ubs: Vec<f64> = wins.iter().map(|w| w.iter().sum::<u32>() as f64 / worlds.len() as f64).collect();
        let mut order: Vec<usize> = (0..nm).collect();
        order.sort_by(|&a, &b| ubs[b].partial_cmp(&ubs[a]).unwrap());

        let mut best = -1.0f64;
        let mut besti = None;
        let mut vals = vec![None; nm];
        for &i in &order {
            if ubs[i] <= best + EPS {
                break;
            }
            let mut val = 0.0;
            let mut rem = ubs[i];
            let mut pruned = false;
            let mut cards: Vec<usize> = (0..u).collect();
            cards.sort_by_key(|&ci| std::cmp::Reverse(wins[i][ci]));
            for ci in cards {
                let wc = wins[i][ci];
                let ubc = wc as f64 / g as f64;
                rem -= ubc / u as f64;
                if wc == 0 {
                    continue;
                }
                let rest: Vec<Card> = unk.iter().enumerate().filter(|&(k, _)| k != ci).map(|(_, &c)| c).collect();
                let vc = if rest.len() <= 1 {
                    // Only one world left: the clairvoyant value is the value.
                    ubc
                } else {
                    let child = reveal_as(&macros[i].state, macros[i].pile, unk[ci]);
                    self.value(&child, &rest)?
                };
                val += vc / u as f64;
                if val + rem <= best + EPS {
                    pruned = true;
                    break;
                }
            }
            if !pruned {
                vals[i] = Some(val);
                if val > best {
                    best = val;
                    besti = Some(i);
                }
            }
        }
        Ok((best.max(0.0), besti, ubs, vals))
    }

    /// wins[m][ci] = number of worlds where the card revealed by macro m is unk[ci] and the
    /// resulting position is winnable with full knowledge.
    fn ub_table(&mut self, unk: &[Card], macros: &[Macro], worlds: &[Vec<Card>]) -> Result<Vec<Vec<u32>>, Abort> {
        let u = unk.len();
        let slots: Vec<usize> = macros
            .iter()
            .map(|m| m.state.unknown_up_slot(m.pile).expect("macro without unknown flip"))
            .collect();
        let card_index = |c: Card| unk.iter().position(|&x| x == c).unwrap();
        let work = macros.len() * worlds.len();
        let threads = if work >= 64 { self.solvers.len() } else { 1 };
        let node_limit = self.node_limit;
        let deadline = self.deadline;

        let run = |solver: &mut Solver, t: usize| -> Result<Vec<Vec<u32>>, Abort> {
            let mut wins = vec![vec![0u32; u]; macros.len()];
            for (wi, w) in worlds.iter().enumerate() {
                if wi % threads != t {
                    continue;
                }
                for (mi, m) in macros.iter().enumerate() {
                    let c = m.state.instantiate(w);
                    match solver.solve(&c, node_limit, Some(deadline)) {
                        Outcome::Win => wins[mi][card_index(w[slots[mi]])] += 1,
                        Outcome::Lose => {}
                        Outcome::Unknown => return Err(Abort),
                    }
                }
            }
            Ok(wins)
        };

        if threads == 1 {
            return run(&mut self.solvers[0], 0);
        }
        let results: Vec<Result<Vec<Vec<u32>>, Abort>> = std::thread::scope(|sc| {
            let handles: Vec<_> = self
                .solvers
                .iter_mut()
                .take(threads)
                .enumerate()
                .map(|(t, solver)| {
                    let run = &run;
                    std::thread::Builder::new()
                        .stack_size(STACK)
                        .spawn_scoped(sc, move || run(solver, t))
                        .expect("spawn")
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("worker panicked")).collect()
        });
        let mut total = vec![vec![0u32; u]; macros.len()];
        for r in results {
            let w = r?;
            for (a, b) in total.iter_mut().zip(w) {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
            }
        }
        Ok(total)
    }
}

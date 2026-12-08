use klondike_bot::bot::Config;
use klondike_bot::card::{Card, UNKNOWN};
use klondike_bot::closure::{enumerate, prune_dominated};
use klondike_bot::exact::{exact_value, reveal_as};
use klondike_bot::rng::Rng;
use klondike_bot::solver::{Outcome, Solver};
use klondike_bot::state::State;
use std::time::{Duration, Instant};

fn deal(seed: u64) -> State {
    let mut perm = [0u8; 52];
    for (i, p) in perm.iter_mut().enumerate() {
        *p = i as u8;
    }
    Rng::new(seed).shuffle(&mut perm);
    State::deal(&perm)
}

fn big_stack<F: FnOnce() + Send + 'static>(f: F) {
    std::thread::Builder::new().stack_size(256 << 20).spawn(f).unwrap().join().unwrap();
}

/// A mid-game position: play part of a winning line of a winnable deal, then hide `u`
/// of the remaining face-down cards. Returns None if not enough face-down cards remain.
fn midgame(seed: u64, frac: f64, u: usize) -> Option<State> {
    let s = deal(seed);
    let mut solver = Solver::new();
    let (out, line) = solver.winning_line(&s, 2_000_000, None);
    if out != Outcome::Win {
        return None;
    }
    let mut cur = s.clone();
    for &m in &line[..(line.len() as f64 * frac) as usize] {
        cur.apply(m);
    }
    let mut slots: Vec<(usize, usize)> = Vec::new();
    for (p, pile) in cur.piles.iter().enumerate() {
        for j in 0..pile.nh as usize {
            slots.push((p, j));
        }
    }
    if slots.len() < u {
        return None;
    }
    let mut rng = Rng::new(seed ^ 77);
    rng.shuffle(&mut slots);
    for &(p, j) in &slots[..u] {
        cur.piles[p].hidden[j] = UNKNOWN;
    }
    Some(cur)
}

/// Plain expectimax over all macros (no dominance pruning, no bounds).
/// None if some enumeration is too large for a brute-force check.
fn brute(s: &State, solver: &mut Solver) -> Option<f64> {
    let unk = s.unknown_cards();
    if unk.len() <= 1 {
        let c = s.instantiate(&unk);
        return Some(match solver.solve(&c, u64::MAX, None) {
            Outcome::Win => 1.0,
            Outcome::Lose => 0.0,
            Outcome::Unknown => panic!("unresolved"),
        });
    }
    let cl = enumerate(s, 50_000);
    if cl.truncated || cl.macros.len() > 200 {
        return None;
    }
    let mut best: f64 = 0.0;
    for m in &cl.macros {
        let mut v = 0.0;
        for &c in &unk {
            v += brute(&reveal_as(&m.state, m.pile, c), solver)?;
        }
        best = best.max(v / unk.len() as f64);
    }
    Some(best)
}

#[test]
fn exact_matches_brute_force() {
    big_stack(|| {
        let mut checked = 0;
        for seed in 0..400u64 {
            let frac = [0.35, 0.5, 0.6][seed as usize % 3];
            let u = [3, 3, 4][seed as usize % 3];
            let Some(s) = midgame(seed, frac, u) else { continue };
            let cl = enumerate(&s, 1_000_000);
            if cl.macros.len() > 60 {
                continue; // keep brute force cheap
            }
            let mut solver = Solver::new();
            let Some(b) = brute(&s, &mut solver) else { continue };
            let cfg = Config { threads: 4, ..Config::default() };
            let e = exact_value(&s, &cfg, Instant::now() + Duration::from_secs(60)).expect("exact finished");
            assert!((b - e).abs() < 1e-9, "seed {seed}: brute {b} exact {e}");
            println!("seed {seed}: u={u} value {b:.4} ok");
            checked += 1;
            if checked >= 8 {
                break;
            }
        }
        assert!(checked >= 3, "too few test positions ({checked})");
    });
}

#[test]
fn dominance_pruning_keeps_value() {
    // Max over pruned macros of the clairvoyant value equals max over all macros.
    big_stack(|| {
        let mut checked = 0;
        for seed in 100..140u64 {
            let Some(s) = midgame(seed, 0.3, 4) else { continue };
            let unk: Vec<Card> = s.unknown_cards();
            let cl = enumerate(&s, 1_000_000);
            if cl.macros.len() > 400 {
                continue;
            }
            let pruned = prune_dominated(&s, cl.macros.clone());
            assert!(!pruned.is_empty() || cl.macros.is_empty());
            let mut world = unk.clone();
            Rng::new(seed).shuffle(&mut world);
            let mut solver = Solver::new();
            let mut v = |ms: &[klondike_bot::closure::Macro]| {
                ms.iter().any(|m| solver.solve(&m.state.instantiate(&world), u64::MAX, None) == Outcome::Win)
            };
            assert_eq!(v(&cl.macros), v(&pruned), "seed {seed}");
            checked += 1;
        }
        assert!(checked >= 5);
    });
}

#[test]
fn shared_cache_agrees_with_fresh_solver() {
    // The cross-query cache (lost SCCs / won states) must never change an answer.
    big_stack(|| {
        let mut shared = Solver::new();
        for seed in 200..260u64 {
            let s = deal(seed);
            let mut fresh = Solver::new();
            let a = shared.solve(&s, 300_000, None);
            let b = fresh.solve(&s, 300_000, None);
            if a != Outcome::Unknown && b != Outcome::Unknown {
                assert_eq!(a, b, "seed {seed}");
            }
            // Also successor positions, which share many states with the root.
            let mut ml = klondike_bot::state::MoveList::new();
            s.gen_moves(&mut ml);
            for &m in ml.as_slice() {
                let mut c = s.clone();
                c.apply(m);
                let a = shared.solve(&c, 300_000, None);
                let b = Solver::new().solve(&c, 300_000, None);
                if a != Outcome::Unknown && b != Outcome::Unknown {
                    assert_eq!(a, b, "seed {seed} move {m:?}");
                }
            }
        }
    });
}

#[test]
fn winning_lines_are_legal_and_win() {
    big_stack(|| {
        for seed in 300..330u64 {
            let s = deal(seed);
            let mut solver = Solver::new();
            let (out, line) = solver.winning_line(&s, 1_000_000, None);
            if out != Outcome::Win {
                continue;
            }
            let mut cur = s.clone();
            let mut ml = klondike_bot::state::MoveList::new();
            for &m in &line {
                cur.gen_moves(&mut ml);
                assert!(ml.as_slice().contains(&m), "seed {seed}: illegal move {m:?}");
                cur.apply(m);
            }
            assert!(cur.is_trivially_won());
            for &m in &klondike_bot::solver::finish_line(&cur) {
                cur.apply(m);
            }
            assert!(cur.is_won());
        }
    });
}


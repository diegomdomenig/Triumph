//! Information structure of the game: the only source of new information is turning over
//! an unknown face-down card. Every other move is deterministic and fully known (the stock
//! is known). So a decision is really "which unknown card to turn over, and in what
//! position". This module enumerates, by breadth-first search over moves that do not turn
//! over an unknown card, every distinct position reachable at the moment of the next unknown
//! flip ("macro moves"), together with the shortest move sequence that gets there.

use crate::card::UNKNOWN;
use crate::solver::IdSet;
use crate::state::{Move, MoveList, State};

#[derive(Clone, Debug)]
pub struct Macro {
    /// Moves to play, the last one turns over an unknown card.
    pub path: Vec<Move>,
    /// Position right after the flip; the flipped card is `UNKNOWN` (face-up on `pile`).
    pub state: State,
    pub pile: u8,
}

pub struct Closure {
    pub macros: Vec<Macro>,
    pub explored: usize,
    /// True if the state limit was hit (the macro list may be incomplete).
    pub truncated: bool,
}

pub fn enumerate(root: &State, max_states: usize) -> Closure {
    enumerate_until(root, max_states, None)
}

/// Like `enumerate`, but also stops (with `truncated = true`) at the deadline.
pub fn enumerate_until(root: &State, max_states: usize, deadline: Option<std::time::Instant>) -> Closure {
    let mut nodes: Vec<(State, u32, Move)> = vec![(root.clone(), u32::MAX, Move::PileToFound { pile: 0 })];
    let mut visited = IdSet::default();
    visited.insert(root.hash());
    let mut macro_seen = IdSet::default();
    let mut macros = Vec::new();
    let mut truncated = false;
    let mut ml = MoveList::new();
    let mut i = 0;
    while i < nodes.len() {
        if i % 512 == 511 {
            if let Some(d) = deadline {
                if std::time::Instant::now() >= d {
                    truncated = true;
                    break;
                }
            }
        }
        let s = nodes[i].0.clone();
        s.gen_moves(&mut ml);
        for &m in ml.as_slice() {
            let mut c = s.clone();
            match c.apply(m) {
                Some(f) if f.card == UNKNOWN => {
                    if macro_seen.insert(c.hash()) {
                        let mut path = path_to(&nodes, i);
                        path.push(m);
                        macros.push(Macro { path, state: c, pile: f.pile });
                    }
                }
                _ => {
                    if nodes.len() < max_states {
                        if visited.insert(c.hash()) {
                            nodes.push((c, i as u32, m));
                        }
                    } else if !visited.contains(&c.hash()) {
                        truncated = true;
                    }
                }
            }
        }
        i += 1;
    }
    Closure { macros, explored: nodes.len(), truncated }
}

fn path_to(nodes: &[(State, u32, Move)], mut i: usize) -> Vec<Move> {
    let mut path = Vec::new();
    while nodes[i].1 != u32::MAX {
        path.push(nodes[i].2);
        i = nodes[i].1 as usize;
    }
    path.reverse();
    path
}

/// A move described by card identity, so it can be replayed after other moves were removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardMove {
    ToFound(crate::card::Card),
    /// Card (and everything on it) to column.
    ToPile(crate::card::Card, u8),
}

pub fn card_move(s: &State, m: Move) -> CardMove {
    use crate::card::make;
    match m {
        Move::DeckToFound { idx } => CardMove::ToFound(s.deck[idx as usize]),
        Move::DeckToPile { idx, pile } => CardMove::ToPile(s.deck[idx as usize], pile),
        Move::PileToFound { pile } => CardMove::ToFound(s.piles[pile as usize].top().unwrap()),
        Move::PileToPile { from, to, n } => {
            let p = &s.piles[from as usize];
            CardMove::ToPile(p.up[(p.nu - n) as usize], to)
        }
        Move::FoundToPile { suit, pile } => CardMove::ToPile(make(s.found[suit as usize] - 1, suit), pile),
    }
}

/// Convert a card move into a legal `Move` in `s`, if it is legal there.
pub fn resolve(s: &State, cm: CardMove) -> Option<Move> {
    use crate::card::*;
    let (c, dest) = match cm {
        CardMove::ToFound(c) => (c, None),
        CardMove::ToPile(c, p) => (c, Some(p)),
    };
    if let Some(d) = dest {
        let dp = &s.piles[d as usize];
        let ok = match dp.top() {
            Some(t) => t != UNKNOWN && stacks_on(c, t),
            None => dp.nh == 0 && rank(c) == KING,
        };
        if !ok {
            return None;
        }
    } else if !s.can_found(c) {
        return None;
    }
    // Locate the card.
    for (p, pile) in s.piles.iter().enumerate() {
        if let Some(k) = pile.up().iter().position(|&x| x == c) {
            let n = pile.nu - k as u8;
            return match dest {
                None => (n == 1).then_some(Move::PileToFound { pile: p as u8 }),
                Some(d) => (d as usize != p).then_some(Move::PileToPile { from: p as u8, to: d, n }),
            };
        }
    }
    if let Some(i) = s.deck[..s.dlen as usize].iter().position(|&x| x == c) {
        s.clicks_to(i as u8)?;
        return Some(match dest {
            None => Move::DeckToFound { idx: i as u8 },
            Some(d) => Move::DeckToPile { idx: i as u8, pile: d },
        });
    }
    let su = suit(c);
    if dest.is_some() && s.found[su as usize] == rank(c) + 1 && rank(c) > 0 {
        return Some(Move::FoundToPile { suit: su, pile: dest.unwrap() });
    }
    None
}

/// Remove macros that are dominated because one of their moves could be postponed until
/// after the flip: the shorter line reaches the same flip and then, having seen the card,
/// can still play the postponed move and reach the same position. Seeing a card earlier never
/// hurts, so the shorter line is at least as good.
///
/// The shorter line must itself be one of the candidates, so the shortest line of every
/// domination chain is always kept and the result is never empty when the input is not.
pub fn prune_dominated(root: &State, macros: Vec<Macro>) -> Vec<Macro> {
    prune_dominated_until(root, macros, None)
}

/// Like `prune_dominated`; past the deadline the remaining macros are kept unchecked.
pub fn prune_dominated_until(root: &State, macros: Vec<Macro>, deadline: Option<std::time::Instant>) -> Vec<Macro> {
    let present: IdSet = macros.iter().map(|m| m.state.hash()).collect();
    let mut keep = Vec::with_capacity(macros.len());
    let mut late = false;
    'outer: for (mi, m) in macros.into_iter().enumerate() {
        let k = m.path.len();
        if !late && mi % 256 == 255 {
            late = deadline.is_some_and(|d| std::time::Instant::now() >= d);
        }
        if late || k <= 1 {
            keep.push(m);
            continue;
        }
        // Card-level description of the path.
        let mut s = root.clone();
        let mut cms = Vec::with_capacity(k);
        for &mv in &m.path {
            cms.push(card_move(&s, mv));
            s.apply(mv);
        }
        let target = m.state.hash();
        for skip in 0..k - 1 {
            let mut s = root.clone();
            let mut ok = true;
            let mut flipped_unknown = false;
            for (j, &cm) in cms.iter().enumerate() {
                if j == skip {
                    continue;
                }
                match resolve(&s, cm) {
                    Some(mv) => {
                        let f = s.apply(mv);
                        let is_unknown_flip = matches!(f, Some(f) if f.card == UNKNOWN);
                        if is_unknown_flip != (j == k - 1) {
                            ok = false;
                            break;
                        }
                        flipped_unknown |= is_unknown_flip;
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || !flipped_unknown || !present.contains(&s.hash()) {
                continue;
            }
            if let Some(mv) = resolve(&s, cms[skip]) {
                let mut t = s.clone();
                t.apply(mv);
                if t.hash() == target {
                    continue 'outer; // dominated
                }
            }
        }
        keep.push(m);
    }
    keep
}

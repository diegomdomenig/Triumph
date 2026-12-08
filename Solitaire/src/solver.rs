//! Perfect-information solver ("thoughtful" Klondike: every card known).
//!
//! Depth-first search for a reachable win, with Tarjan's SCC bookkeeping so that results
//! can be cached soundly *across queries*: when a strongly connected component of the state
//! graph is completed without finding a win, every state in it is proven lost; states on a
//! found winning path are proven won. Unfinished states are dropped from the cache after an
//! aborted or winning query. The cache key is a full concrete-state hash, so one solver can
//! serve many different starting positions and determinizations.

use crate::state::{Move, MoveList, State};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

#[derive(Default)]
pub struct IdHasher(u64);
impl Hasher for IdHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(8) ^ b as u64;
        }
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = n;
    }
}
pub type IdMap<V> = HashMap<u64, V, BuildHasherDefault<IdHasher>>;
pub type IdSet = std::collections::HashSet<u64, BuildHasherDefault<IdHasher>>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    Win,
    Lose,
    /// Node limit, depth limit or deadline hit.
    Unknown,
}

#[derive(Clone, Copy)]
enum Entry {
    Open(u32),
    Lost,
    Win(u32),
}

enum R {
    Win,
    NotWin(u32),
    Abort,
}

const MAX_DEPTH: u32 = 20_000;
/// Default: clear the cache when it grows beyond this many entries.
const MEMO_CAP: usize = 4_000_000;

pub struct Solver {
    memo: IdMap<Entry>,
    tstack: Vec<u64>,
    counter: u32,
    win_counter: u32,
    nodes: u64,
    node_limit: u64,
    deadline: Option<Instant>,
    memo_cap: usize,
    pub total_nodes: u64,
    /// Diagnostics: abstract keys (foundation + stock + face-down counts) of expanded states.
    pub diag: Option<IdSet>,
}

impl Default for Solver {
    fn default() -> Self {
        Self::new()
    }
}

impl Solver {
    pub fn new() -> Self {
        Solver {
            memo: IdMap::default(),
            tstack: Vec::new(),
            counter: 0,
            win_counter: 0,
            nodes: 0,
            node_limit: u64::MAX,
            deadline: None,
            memo_cap: MEMO_CAP,
            total_nodes: 0,
            diag: None,
        }
    }

    pub fn with_cap(memo_cap: usize) -> Self {
        let mut s = Self::new();
        s.memo_cap = memo_cap;
        s
    }

    pub fn clear(&mut self) {
        self.memo.clear();
        self.tstack.clear();
        self.counter = 0;
    }

    pub fn memo_len(&self) -> usize {
        self.memo.len()
    }

    /// Is a win reachable from `s` (all cards in `s` must be known)?
    pub fn solve(&mut self, s: &State, node_limit: u64, deadline: Option<Instant>) -> Outcome {
        if self.memo.len() > self.memo_cap {
            self.clear();
        }
        if self.counter > u32::MAX / 2 {
            self.clear();
        }
        self.nodes = 0;
        self.node_limit = node_limit;
        self.deadline = deadline;
        let r = self.search(s, 0);
        self.total_nodes += self.nodes;
        // Anything still open is unresolved: forget it.
        for h in self.tstack.drain(..) {
            if let Some(Entry::Open(_)) = self.memo.get(&h) {
                self.memo.remove(&h);
            }
        }
        match r {
            R::Win => Outcome::Win,
            R::NotWin(_) => Outcome::Lose,
            R::Abort => Outcome::Unknown,
        }
    }

    fn search(&mut self, s: &State, depth: u32) -> R {
        if s.is_trivially_won() {
            return R::Win;
        }
        let h = s.hash();
        match self.memo.get(&h) {
            Some(Entry::Win(_)) => return R::Win,
            Some(Entry::Lost) => return R::NotWin(u32::MAX),
            Some(Entry::Open(i)) => return R::NotWin(*i),
            None => {}
        }
        self.nodes += 1;
        if self.nodes > self.node_limit || depth > MAX_DEPTH {
            return R::Abort;
        }
        if self.nodes & 1023 == 0 {
            if let Some(d) = self.deadline {
                if Instant::now() >= d {
                    return R::Abort;
                }
            }
        }
        if let Some(d) = self.diag.as_mut() {
            d.insert(s.abstract_key());
        }
        let idx = self.counter;
        self.counter += 1;
        self.memo.insert(h, Entry::Open(idx));
        self.tstack.push(h);
        let mut low = idx;

        let mut ml = MoveList::new();
        s.gen_moves(&mut ml);
        for &m in ml.as_slice() {
            let mut c = s.clone();
            c.apply(m);
            match self.search(&c, depth + 1) {
                R::Win => {
                    self.memo.insert(h, Entry::Win(self.win_counter));
                    self.win_counter += 1;
                    return R::Win;
                }
                R::NotWin(l) => low = low.min(l),
                R::Abort => return R::Abort,
            }
        }
        if low == idx {
            // Root of a completed SCC with no win anywhere below: all of it is lost.
            while let Some(x) = self.tstack.pop() {
                self.memo.insert(x, Entry::Lost);
                if x == h {
                    break;
                }
            }
            R::NotWin(u32::MAX)
        } else {
            R::NotWin(low)
        }
    }

    /// A winning move sequence from `s` (ending in a trivially won position), if one exists.
    pub fn winning_line(
        &mut self,
        s: &State,
        node_limit: u64,
        deadline: Option<Instant>,
    ) -> (Outcome, Vec<Move>) {
        let out = self.solve(s, node_limit, deadline);
        if out != Outcome::Win {
            return (out, Vec::new());
        }
        let mut line = Vec::new();
        let mut cur = s.clone();
        let mut t = match self.memo.get(&cur.hash()) {
            Some(Entry::Win(t)) => *t,
            _ => u32::MAX, // trivially won root
        };
        let mut ml = MoveList::new();
        while !cur.is_trivially_won() {
            cur.gen_moves(&mut ml);
            let mut next = None;
            for &m in ml.as_slice() {
                let mut c = cur.clone();
                c.apply(m);
                if c.is_trivially_won() {
                    next = Some((m, c, 0));
                    break;
                }
                if let Some(Entry::Win(t2)) = self.memo.get(&c.hash()) {
                    if *t2 < t {
                        next = Some((m, c, *t2));
                        break;
                    }
                }
            }
            let (m, c, t2) = next.expect("winning line reconstruction failed");
            line.push(m);
            cur = c;
            t = t2;
        }
        (Outcome::Win, line)
    }
}

/// Moves that finish a trivially won position (no face-down cards, empty stock).
pub fn finish_line(s: &State) -> Vec<Move> {
    let mut cur = s.clone();
    let mut line = Vec::new();
    while !cur.is_won() {
        let mut found = None;
        for p in 0..cur.piles.len() {
            if let Some(c) = cur.piles[p].top() {
                if cur.can_found(c) {
                    found = Some(Move::PileToFound { pile: p as u8 });
                    break;
                }
            }
        }
        match found {
            Some(m) => {
                cur.apply(m);
                line.push(m);
            }
            None => break,
        }
    }
    line
}

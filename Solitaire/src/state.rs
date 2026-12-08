//! Game state, move generation and hashing for Klondike draw-3 with unlimited redeals.
//!
//! Stock model: `deck` holds waste (bottom..top) followed by stock (in draw order) as one
//! list; `ptr` = number of cards currently in the waste, so the playable waste card is
//! `deck[ptr - 1]`. Drawing moves `ptr` to `min(ptr + 3, len)`; clicking an empty stock
//! redeals (`ptr = 0`). Instead of generating individual draw clicks, the move generator
//! offers every deck card that can be brought to the top of the waste by clicking only
//! (`DeckTo*` moves). After playing `deck[i]` the waste holds `i` cards.

use crate::card::*;
use std::sync::OnceLock;

pub const N_PILES: usize = 7;
pub const MAX_HIDDEN: usize = 6;
pub const MAX_UP: usize = 13;
pub const MAX_DECK: usize = 24;
pub const DRAW: u8 = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Move {
    /// Bring deck card `idx` to the waste top (by clicking) and put it on its foundation.
    DeckToFound { idx: u8 },
    /// Bring deck card `idx` to the waste top and put it on pile `pile`.
    DeckToPile { idx: u8, pile: u8 },
    PileToFound { pile: u8 },
    /// Move the top `n` face-up cards of `from` onto `to`.
    PileToPile { from: u8, to: u8, n: u8 },
    FoundToPile { suit: u8, pile: u8 },
}

pub const MOVE_CAP: usize = 192;

pub struct MoveList {
    moves: [Move; MOVE_CAP],
    len: usize,
}

impl MoveList {
    pub fn new() -> Self {
        MoveList { moves: [Move::PileToFound { pile: 0 }; MOVE_CAP], len: 0 }
    }
    #[inline(always)]
    fn push(&mut self, m: Move) {
        debug_assert!(self.len < MOVE_CAP);
        if self.len < MOVE_CAP {
            self.moves[self.len] = m;
            self.len += 1;
        }
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Pile {
    /// Face-down cards, bottom to top. May contain `UNKNOWN`.
    pub hidden: [Card; MAX_HIDDEN],
    pub nh: u8,
    /// Face-up cards, bottom to top (a valid alternating descending run).
    pub up: [Card; MAX_UP],
    pub nu: u8,
}

impl Pile {
    pub const EMPTY: Pile = Pile { hidden: [0; MAX_HIDDEN], nh: 0, up: [0; MAX_UP], nu: 0 };

    #[inline(always)]
    pub fn top(&self) -> Option<Card> {
        if self.nu > 0 { Some(self.up[self.nu as usize - 1]) } else { None }
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.nu == 0 && self.nh == 0
    }
    pub fn hidden(&self) -> &[Card] {
        &self.hidden[..self.nh as usize]
    }
    pub fn up(&self) -> &[Card] {
        &self.up[..self.nu as usize]
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct State {
    /// Number of cards on each suit's foundation.
    pub found: [u8; 4],
    pub piles: [Pile; N_PILES],
    pub deck: [Card; MAX_DECK],
    pub dlen: u8,
    pub ptr: u8,
}

/// What a move did to hidden cards.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Flip {
    pub pile: u8,
    pub card: Card,
}

struct Zobrist {
    hid: [[u64; MAX_HIDDEN]; 53],
    up: [[u64; MAX_UP]; 53],
    found: [[u64; 14]; 4],
    deck: [u64; 52],
    ptr: [u64; MAX_DECK + 1],
}

fn splitmix(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline(always)]
fn mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn zobrist() -> &'static Zobrist {
    static Z: OnceLock<Box<Zobrist>> = OnceLock::new();
    Z.get_or_init(|| {
        let mut seed = 0x5EED_1234_ABCD_0001u64;
        let mut z = Box::new(Zobrist {
            hid: [[0; MAX_HIDDEN]; 53],
            up: [[0; MAX_UP]; 53],
            found: [[0; 14]; 4],
            deck: [0; 52],
            ptr: [0; MAX_DECK + 1],
        });
        for row in z.hid.iter_mut() {
            for v in row.iter_mut() {
                *v = splitmix(&mut seed);
            }
        }
        for row in z.up.iter_mut() {
            for v in row.iter_mut() {
                *v = splitmix(&mut seed);
            }
        }
        for row in z.found.iter_mut() {
            for v in row.iter_mut() {
                *v = splitmix(&mut seed);
            }
        }
        for v in z.deck.iter_mut() {
            *v = splitmix(&mut seed);
        }
        for v in z.ptr.iter_mut() {
            *v = splitmix(&mut seed);
        }
        z
    })
}

const NO_PILE: u8 = u8::MAX;

impl State {
    pub fn empty() -> State {
        State { found: [0; 4], piles: [Pile::EMPTY; N_PILES], deck: [0; MAX_DECK], dlen: 0, ptr: 0 }
    }

    /// Standard deal from a 52-card permutation: pile i gets i face-down cards and one
    /// face-up card; the remaining 24 cards form the stock in draw order.
    pub fn deal(perm: &[Card; 52]) -> State {
        let mut s = State::empty();
        let mut k = 0;
        for p in 0..N_PILES {
            for _ in 0..p {
                s.piles[p].hidden[s.piles[p].nh as usize] = perm[k];
                s.piles[p].nh += 1;
                k += 1;
            }
            s.piles[p].up[0] = perm[k];
            s.piles[p].nu = 1;
            k += 1;
        }
        for i in 0..24 {
            s.deck[i] = perm[k];
            k += 1;
        }
        s.dlen = 24;
        s.ptr = 0;
        s
    }

    #[inline(always)]
    pub fn in_foundation(&self, c: Card) -> bool {
        rank(c) < self.found[suit(c) as usize]
    }

    #[inline(always)]
    pub fn can_found(&self, c: Card) -> bool {
        c != UNKNOWN && self.found[suit(c) as usize] == rank(c)
    }

    pub fn is_won(&self) -> bool {
        self.found.iter().all(|&f| f == 13)
    }

    /// No face-down cards and an empty stock: the game is certainly won (the lowest
    /// remaining card is always a pile top and is always the next foundation card).
    #[inline]
    pub fn is_trivially_won(&self) -> bool {
        self.dlen == 0 && self.piles.iter().all(|p| p.nh == 0)
    }

    pub fn n_unknown(&self) -> usize {
        self.piles
            .iter()
            .map(|p| {
                p.hidden().iter().filter(|&&c| c == UNKNOWN).count()
                    + p.up().iter().filter(|&&c| c == UNKNOWN).count()
            })
            .sum()
    }

    /// Moving `c` to its foundation can never hurt: no card that could still need `c` as
    /// a tableau host exists outside the foundations (aces can never return to the tableau).
    #[inline]
    pub fn is_safe_to_found(&self, c: Card) -> bool {
        let r = rank(c);
        if r <= 1 {
            return true;
        }
        let s = suit(c) as usize;
        let (o1, o2) = if color(c) == 0 { (2, 3) } else { (0, 1) };
        self.found[o1] >= r && self.found[o2] >= r && self.found[s ^ 1] + 1 >= r
    }

    /// Could a card from the foundation (rank r, colour col) ever host something useful?
    /// True if some card that could be built below it is still outside the foundations.
    fn found_card_useful(&self, c: Card) -> bool {
        let r = rank(c);
        let col = color(c);
        for rr in (0..r).rev() {
            let need_col = if (r - rr) % 2 == 0 { col } else { col ^ 1 };
            let suits = if need_col == 0 { [0u8, 1] } else { [2u8, 3] };
            for s in suits {
                if self.found[s as usize] <= rr {
                    return true;
                }
            }
        }
        false
    }

    /// Can card `c` be moved (as the base of a run, from the deck, or off the foundation)
    /// onto a suitable host right now? `deck_mask` = deck cards reachable by clicking.
    fn movable_now(&self, c: Card, deck_mask: u64) -> bool {
        if deck_mask & (1u64 << c) != 0 {
            return true;
        }
        let s = suit(c) as usize;
        if self.found[s] == rank(c) + 1 {
            return rank(c) > 0;
        }
        if self.in_foundation(c) {
            return false;
        }
        self.piles.iter().any(|p| p.up().contains(&c))
    }

    /// Is there a king that could move into an empty column right now (and is not already
    /// the bottom card of a column with nothing hidden beneath it)? Emptying a column for a
    /// king that only becomes available later can be postponed until then.
    fn king_wants_column(&self, deck_mask: u64) -> bool {
        for s in 0..4u8 {
            let k = make(KING, s);
            if deck_mask & (1u64 << k) != 0 {
                return true;
            }
            if self.found[s as usize] == 13 && self.found_card_useful(k) && !self.is_safe_to_found(k) {
                return true;
            }
        }
        self.piles.iter().any(|p| {
            p.up().iter().enumerate().any(|(j, &c)| c != UNKNOWN && rank(c) == KING && (j > 0 || p.nh > 0))
        })
    }

    /// Normalised waste pointer: positions with the same set of click-reachable cards are equal.
    #[inline(always)]
    pub fn norm_ptr(&self) -> u8 {
        if self.ptr % DRAW == 0 || self.ptr == self.dlen { 0 } else { self.ptr }
    }

    /// Indices of deck cards that can be made the waste top using clicks only.
    #[inline]
    pub fn deck_reachable(&self, out: &mut [u8; MAX_DECK]) -> usize {
        let len = self.dlen;
        if len == 0 {
            return 0;
        }
        let mut seen: u32 = 0;
        let mut q = self.ptr;
        loop {
            if seen & (1 << q) != 0 {
                break;
            }
            seen |= 1 << q;
            q = if q == len { 0 } else { (q + DRAW).min(len) };
        }
        let mut n = 0;
        for q in 1..=len {
            if seen & (1 << q) != 0 {
                out[n] = q - 1;
                n += 1;
            }
        }
        n
    }

    /// Number of stock clicks needed so that `deck[idx]` is the waste top.
    pub fn clicks_to(&self, idx: u8) -> Option<u32> {
        let len = self.dlen;
        let target = idx + 1;
        let mut q = self.ptr;
        for clicks in 0..64 {
            if q == target {
                return Some(clicks);
            }
            q = if q == len { 0 } else { (q + DRAW).min(len) };
        }
        None
    }

    /// Generate moves in a search-friendly order. If a provably safe foundation move from
    /// the tableau exists, it is the only move generated (dominance).
    pub fn gen_moves(&self, out: &mut MoveList) {
        out.clear();
        // Safe tableau -> foundation move dominates everything.
        for p in 0..N_PILES {
            if let Some(c) = self.piles[p].top() {
                if self.can_found(c) && self.is_safe_to_found(c) {
                    out.push(Move::PileToFound { pile: p as u8 });
                    return;
                }
            }
        }

        let mut top_pile = [NO_PILE; 53];
        let mut first_empty = NO_PILE;
        for p in 0..N_PILES {
            let pile = &self.piles[p];
            if let Some(c) = pile.top() {
                top_pile[c as usize] = p as u8;
            } else if pile.nh == 0 && first_empty == NO_PILE {
                first_empty = p as u8;
            }
        }
        top_pile[UNKNOWN as usize] = NO_PILE;

        // Tableau -> foundation.
        for p in 0..N_PILES {
            if let Some(c) = self.piles[p].top() {
                if self.can_found(c) {
                    out.push(Move::PileToFound { pile: p as u8 });
                }
            }
        }

        // Deck -> foundation.
        let mut reach = [0u8; MAX_DECK];
        let nr = self.deck_reachable(&mut reach);
        let mut deck_mask = 0u64;
        for &idx in &reach[..nr] {
            deck_mask |= 1u64 << self.deck[idx as usize];
        }
        for &idx in &reach[..nr] {
            if self.can_found(self.deck[idx as usize]) {
                out.push(Move::DeckToFound { idx });
            }
        }

        // Whole-run moves that reveal a face-down card, piles with more hidden cards first.
        let mut order: [u8; N_PILES] = [0, 1, 2, 3, 4, 5, 6];
        order.sort_by_key(|&p| std::cmp::Reverse(self.piles[p as usize].nh));
        for &p in &order {
            let pile = &self.piles[p as usize];
            if pile.nh == 0 || pile.nu == 0 {
                continue;
            }
            let b = pile.up[0];
            if b == UNKNOWN {
                continue;
            }
            self.push_run_targets(out, p, 0, b, &top_pile, first_empty);
        }

        // Deck -> tableau.
        for &idx in &reach[..nr] {
            let c = self.deck[idx as usize];
            for h in hosts(c) {
                if h != UNKNOWN {
                    let tp = top_pile[h as usize];
                    if tp != NO_PILE {
                        out.push(Move::DeckToPile { idx, pile: tp });
                    }
                }
            }
            if rank(c) == KING && first_empty != NO_PILE {
                out.push(Move::DeckToPile { idx, pile: first_empty });
            }
        }

        // Remaining tableau -> tableau moves (partial runs, or emptying a column).
        let mut king_wants_column: Option<bool> = None;
        for p in 0..N_PILES as u8 {
            let pile = &self.piles[p as usize];
            for k in 0..pile.nu {
                if k == 0 && pile.nh > 0 {
                    continue; // already generated
                }
                let b = pile.up[k as usize];
                if b == UNKNOWN {
                    continue;
                }
                if k == 0 {
                    // Emptying a column only helps if some king could still use it.
                    let want = *king_wants_column.get_or_insert_with(|| self.king_wants_column(deck_mask));
                    if !want {
                        continue;
                    }
                } else {
                    // Splitting a run only helps to free the uncovered card `x` for its
                    // foundation, or to let the twin of `b` (same rank/colour) sit on `x`.
                    let x = pile.up[k as usize - 1];
                    let t = twin(b);
                    let twin_available = self.movable_now(t, deck_mask);
                    if !self.can_found(x) && !twin_available {
                        continue;
                    }
                }
                self.push_run_targets(out, p, k, b, &top_pile, first_empty);
            }
        }

        // Foundation -> tableau (never aces).
        for s in 0..4u8 {
            let f = self.found[s as usize];
            if f < 2 {
                continue;
            }
            let c = make(f - 1, s);
            // A card that is provably safe on the foundation never needs to come back.
            if self.is_safe_to_found(c) || !self.found_card_useful(c) {
                continue;
            }
            for h in hosts(c) {
                let tp = top_pile[h as usize];
                if tp != NO_PILE {
                    out.push(Move::FoundToPile { suit: s, pile: tp });
                }
            }
            if rank(c) == KING && first_empty != NO_PILE {
                out.push(Move::FoundToPile { suit: s, pile: first_empty });
            }
        }
    }

    #[inline]
    fn push_run_targets(
        &self,
        out: &mut MoveList,
        from: u8,
        k: u8,
        base: Card,
        top_pile: &[u8; 53],
        first_empty: u8,
    ) {
        let pile = &self.piles[from as usize];
        let n = pile.nu - k;
        for h in hosts(base) {
            let tp = top_pile[h as usize];
            if tp != NO_PILE && tp != from {
                out.push(Move::PileToPile { from, to: tp, n });
            }
        }
        // A king run to an empty column, unless it is already a whole column by itself.
        if rank(base) == KING && first_empty != NO_PILE && (k > 0 || pile.nh > 0) {
            out.push(Move::PileToPile { from, to: first_empty, n });
        }
    }

    #[inline]
    fn remove_deck(&mut self, idx: u8) -> Card {
        let i = idx as usize;
        let len = self.dlen as usize;
        let c = self.deck[i];
        self.deck.copy_within(i + 1..len, i);
        self.dlen -= 1;
        self.ptr = idx;
        c
    }

    #[inline]
    fn push_up(&mut self, p: u8, c: Card) {
        let pile = &mut self.piles[p as usize];
        pile.up[pile.nu as usize] = c;
        pile.nu += 1;
    }

    #[inline]
    fn flip(&mut self, p: u8) -> Option<Flip> {
        let pile = &mut self.piles[p as usize];
        if pile.nu == 0 && pile.nh > 0 {
            pile.nh -= 1;
            let c = pile.hidden[pile.nh as usize];
            pile.up[0] = c;
            pile.nu = 1;
            Some(Flip { pile: p, card: c })
        } else {
            None
        }
    }

    /// Apply a (legal) move. Returns the flipped card if a face-down card was turned over.
    pub fn apply(&mut self, m: Move) -> Option<Flip> {
        match m {
            Move::DeckToFound { idx } => {
                let c = self.remove_deck(idx);
                self.found[suit(c) as usize] += 1;
                None
            }
            Move::DeckToPile { idx, pile } => {
                let c = self.remove_deck(idx);
                self.push_up(pile, c);
                None
            }
            Move::PileToFound { pile } => {
                let p = &mut self.piles[pile as usize];
                p.nu -= 1;
                let c = p.up[p.nu as usize];
                self.found[suit(c) as usize] += 1;
                self.flip(pile)
            }
            Move::PileToPile { from, to, n } => {
                let (src, dst) = two_piles(&mut self.piles, from as usize, to as usize);
                let start = (src.nu - n) as usize;
                let n = n as usize;
                dst.up[dst.nu as usize..dst.nu as usize + n].copy_from_slice(&src.up[start..start + n]);
                dst.nu += n as u8;
                src.nu -= n as u8;
                self.flip(from)
            }
            Move::FoundToPile { suit: s, pile } => {
                self.found[s as usize] -= 1;
                let c = make(self.found[s as usize], s);
                self.push_up(pile, c);
                None
            }
        }
    }

    /// Diagnostic key ignoring the tableau's face-up arrangement.
    pub fn abstract_key(&self) -> u64 {
        let mut h = 0u64;
        for f in self.found {
            h = h * 16 + f as u64;
        }
        let mut hc: Vec<u8> = self.piles.iter().map(|p| p.nh).collect();
        hc.sort();
        for x in hc {
            h = h * 8 + x as u64;
        }
        let mut m = 0u64;
        for &c in &self.deck[..self.dlen as usize] {
            m |= 1 << c;
        }
        mix(h) ^ mix(m) ^ (self.norm_ptr() as u64).wrapping_mul(0x9E37_79B9)
    }

    /// Hash that is invariant under permutations of the tableau columns.
    pub fn hash(&self) -> u64 {
        let z = zobrist();
        let mut h = 0u64;
        for s in 0..4 {
            h ^= z.found[s][self.found[s] as usize];
        }
        let mut ps = 0u64;
        for pile in &self.piles {
            let mut ph = 0x1234_5678u64;
            for j in 0..pile.nh as usize {
                ph ^= z.hid[pile.hidden[j] as usize][j];
            }
            for j in 0..pile.nu as usize {
                ph ^= z.up[pile.up[j] as usize][j];
            }
            ps = ps.wrapping_add(mix(ph));
        }
        h ^= ps;
        for i in 0..self.dlen as usize {
            h ^= z.deck[self.deck[i] as usize];
        }
        h ^= z.ptr[self.norm_ptr() as usize];
        h
    }

    /// Replace every UNKNOWN (in canonical slot order: piles left to right, face-down
    /// bottom to top, then face-up) with the next card of `world`.
    pub fn instantiate(&self, world: &[Card]) -> State {
        let mut s = self.clone();
        let mut k = 0;
        for pile in s.piles.iter_mut() {
            for j in 0..pile.nh as usize {
                if pile.hidden[j] == UNKNOWN {
                    pile.hidden[j] = world[k];
                    k += 1;
                }
            }
            for j in 0..pile.nu as usize {
                if pile.up[j] == UNKNOWN {
                    pile.up[j] = world[k];
                    k += 1;
                }
            }
        }
        debug_assert_eq!(k, world.len());
        s
    }

    /// Index (in canonical unknown-slot order) of the unknown face-up card on `pile`.
    pub fn unknown_up_slot(&self, pile: u8) -> Option<usize> {
        let mut k = 0;
        for (p, pl) in self.piles.iter().enumerate() {
            k += pl.hidden().iter().filter(|&&c| c == UNKNOWN).count();
            for &c in pl.up() {
                if c == UNKNOWN {
                    if p == pile as usize {
                        return Some(k);
                    }
                    k += 1;
                }
            }
        }
        None
    }

    /// Cards that are not visible anywhere and not known face-down cards.
    pub fn unknown_cards(&self) -> Vec<Card> {
        let mut seen = [false; 52];
        for s in 0..4u8 {
            for r in 0..self.found[s as usize] {
                seen[make(r, s) as usize] = true;
            }
        }
        for pile in &self.piles {
            for &c in pile.hidden().iter().chain(pile.up()) {
                if c != UNKNOWN {
                    seen[c as usize] = true;
                }
            }
        }
        for &c in &self.deck[..self.dlen as usize] {
            seen[c as usize] = true;
        }
        (0..52u8).filter(|&c| !seen[c as usize]).collect()
    }

    pub fn foundation_total(&self) -> u32 {
        self.found.iter().map(|&f| f as u32).sum()
    }

    pub fn hidden_total(&self) -> u32 {
        self.piles.iter().map(|p| p.nh as u32).sum()
    }
}

#[inline(always)]
fn hosts(c: Card) -> [Card; 2] {
    let r = rank(c);
    if c == UNKNOWN || r >= KING {
        return [UNKNOWN, UNKNOWN];
    }
    if color(c) == 0 { [make(r + 1, 2), make(r + 1, 3)] } else { [make(r + 1, 0), make(r + 1, 1)] }
}

fn two_piles(piles: &mut [Pile; N_PILES], a: usize, b: usize) -> (&mut Pile, &mut Pile) {
    assert!(a != b);
    if a < b {
        let (l, r) = piles.split_at_mut(b);
        (&mut l[a], &mut r[0])
    } else {
        let (l, r) = piles.split_at_mut(a);
        (&mut r[0], &mut l[b])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reachability_draw3() {
        let mut s = State::empty();
        for i in 0..7 {
            s.deck[i] = i as u8;
        }
        s.dlen = 7;
        s.ptr = 0;
        let mut out = [0u8; MAX_DECK];
        let n = s.deck_reachable(&mut out);
        // pointers 3, 6, 7 -> indices 2, 5, 6
        assert_eq!(&out[..n], &[2, 5, 6]);
        s.ptr = 1;
        let n = s.deck_reachable(&mut out);
        // 1, 4, 7, 0, 3, 6 -> indices 0, 2, 3, 5, 6
        assert_eq!(&out[..n], &[0, 2, 3, 5, 6]);
        // 1 -> 4 -> 7 -> (redeal) 0 -> 3 -> 6
        assert_eq!(s.clicks_to(5), Some(5));
    }

    #[test]
    fn symmetric_hash() {
        let mut perm = [0u8; 52];
        for i in 0..52 {
            perm[i] = i as u8;
        }
        let s = State::deal(&perm);
        let mut t = s.clone();
        t.piles.swap(2, 5);
        assert_eq!(s.hash(), t.hash());
        let mut u = s.clone();
        u.ptr = 1;
        assert_ne!(s.hash(), u.hash());
    }
}

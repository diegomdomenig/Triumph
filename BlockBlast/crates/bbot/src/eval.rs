//! Evaluation function: a weighted sum of board features.

use crate::board::{neighbours, COL0, COL7};
use crate::piece::PieceSet;
use crate::scoring::Combo;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Number of features (= number of weights).
pub const NUM_FEATURES: usize = 15;

/// Feature names, in the order of [`EvalWeights::to_array`].
pub const FEATURE_NAMES: [&str; NUM_FEATURES] = [
    "points",
    "empty_cells",
    "fit_any",
    "fit_critical",
    "fit_positions",
    "tray_dead",
    "regions",
    "isolated1",
    "isolated2",
    "roughness",
    "near_lines1",
    "near_lines2",
    "combo_active",
    "combo_streak",
    "combo_since_clear",
];

/// Weights of the evaluation features. The value of a position is
/// `sum(weight_i * feature_i)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EvalWeights {
    /// Points gained this turn (clamped to >= 0 so the search's dominance pruning stays exact).
    pub points: f32,
    /// Number of empty cells.
    pub empty_cells: f32,
    /// Probability that a random piece (weighted by generation probability) fits somewhere.
    pub fit_any: f32,
    /// Same, restricted to (and normalised over) the critical pieces (3x3, 1x5, 5-cell L, ...).
    pub fit_critical: f32,
    /// `sum(prob * ln(1 + number of positions))` over all pieces.
    pub fit_positions: f32,
    /// `1 - fit_any^3`: chance that a random tray holds a piece that cannot be placed now.
    pub tray_dead: f32,
    /// Number of connected empty regions.
    pub regions: f32,
    /// Empty cells with no empty neighbour.
    pub isolated1: f32,
    /// Empty regions of exactly 2 cells.
    pub isolated2: f32,
    /// Filled/empty transitions between horizontally and vertically adjacent cells.
    pub roughness: f32,
    /// Rows + columns with exactly one empty cell.
    pub near_lines1: f32,
    /// Rows + columns with exactly two empty cells.
    pub near_lines2: f32,
    /// 1 while a combo streak is alive.
    pub combo_active: f32,
    /// `ln(1 + streak)`.
    pub combo_streak: f32,
    /// Placements without a clear in the current streak (risk of losing it).
    pub combo_since_clear: f32,
}

impl Default for EvalWeights {
    fn default() -> Self {
        Self::hand()
    }
}

impl EvalWeights {
    /// Stage 1 baseline: points and empty cells only.
    pub fn basic() -> Self {
        let mut w = Self::zero();
        w.points = 1.0;
        w.empty_cells = 10.0;
        w
    }

    pub fn zero() -> Self {
        Self::from_array([0.0; NUM_FEATURES])
    }

    /// Stage 2 hand-set weights (before tuning).
    pub fn hand() -> Self {
        EvalWeights {
            points: 0.5,
            empty_cells: 3.0,
            fit_any: 60.0,
            fit_critical: 60.0,
            fit_positions: 10.0,
            tray_dead: -60.0,
            regions: -8.0,
            isolated1: -15.0,
            isolated2: -8.0,
            roughness: -2.0,
            near_lines1: 2.0,
            near_lines2: 1.0,
            combo_active: 5.0,
            combo_streak: 3.0,
            combo_since_clear: -3.0,
        }
    }

    pub fn to_array(&self) -> [f32; NUM_FEATURES] {
        [
            self.points,
            self.empty_cells,
            self.fit_any,
            self.fit_critical,
            self.fit_positions,
            self.tray_dead,
            self.regions,
            self.isolated1,
            self.isolated2,
            self.roughness,
            self.near_lines1,
            self.near_lines2,
            self.combo_active,
            self.combo_streak,
            self.combo_since_clear,
        ]
    }

    pub fn from_array(a: [f32; NUM_FEATURES]) -> Self {
        EvalWeights {
            points: a[0],
            empty_cells: a[1],
            fit_any: a[2],
            fit_critical: a[3],
            fit_positions: a[4],
            tray_dead: a[5],
            regions: a[6],
            isolated1: a[7],
            isolated2: a[8],
            roughness: a[9],
            near_lines1: a[10],
            near_lines2: a[11],
            combo_active: a[12],
            combo_streak: a[13],
            combo_since_clear: a[14],
        }
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        toml::from_str(&s).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn to_toml(&self) -> String {
        toml::to_string_pretty(self).expect("weights serialise")
    }

    pub fn save(&self, path: &Path, header: &str) -> Result<(), String> {
        let mut s = String::new();
        for line in header.lines() {
            s.push_str("# ");
            s.push_str(line);
            s.push('\n');
        }
        s.push_str(&self.to_toml());
        std::fs::write(path, s).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Per-piece data for the fit-potential features, laid out flat for speed.
///
/// A piece is decomposed into its rows; each row is a column pattern (bitmask
/// of the columns it covers, relative to the piece's left edge). The fit map of
/// a pattern, `AND_c (empty >> c)`, is computed once per board for every
/// distinct pattern in the set, and a piece's fit map is the AND of its rows'
/// pattern maps shifted up by the row offset.
#[derive(Clone, Debug)]
struct FitPiece {
    height: u8,
    anchor_mask: u64,
    /// Up to `MAX_ROWS` rows: index into the pattern-map table and shift (8 * row).
    /// Unused rows point at the all-ones entry (index 0) with shift 0.
    pat: [u8; MAX_ROWS],
    shift: [u8; MAX_ROWS],
    prob: f32,
    crit_prob: f32,
}

#[derive(Clone, Debug)]
pub struct Evaluator {
    pub weights: EvalWeights,
    w: [f32; NUM_FEATURES],
    fit: Vec<FitPiece>,
    /// Distinct row patterns (column bitmasks); entry 0 is the empty pattern (map = all ones).
    patterns: Vec<u8>,
    /// `fit[groups[h].0..groups[h].1]` are the pieces of height h.
    groups: [(usize, usize); MAX_ROWS + 1],
    /// Fallback when the set has more than `MAX_PATTERNS` row patterns or a piece
    /// taller than `MAX_ROWS`: per-piece cell offsets.
    offsets: Option<Vec<Vec<u8>>>,
    ln1p: [f32; 65],
    need_fit: bool,
    need_regions: bool,
    need_iso: bool,
    need_near: bool,
}

#[derive(Default)]
struct FitAcc {
    any: f32,
    crit: f32,
    pos: f32,
}

impl FitAcc {
    #[inline(always)]
    fn add(&mut self, p: &FitPiece, m: u64, ln1p: &[f32; 65]) {
        let fits = (m != 0) as u32 as f32;
        self.any += p.prob * fits;
        self.crit += p.crit_prob * fits;
        self.pos += p.prob * ln1p[m.count_ones() as usize];
    }
}

/// Distinct row patterns handled by the fast fit path (the default set has 8).
const MAX_PATTERNS: usize = 32;
/// Tallest piece handled by the fast fit path.
const MAX_ROWS: usize = 5;

// Indices of features in the feature vector.
const F_POINTS: usize = 0;
const F_EMPTY: usize = 1;
const F_FIT_ANY: usize = 2;
const F_FIT_CRIT: usize = 3;
const F_FIT_POS: usize = 4;
const F_TRAY_DEAD: usize = 5;
const F_REGIONS: usize = 6;
const F_ISO1: usize = 7;
const F_ISO2: usize = 8;
const F_ROUGH: usize = 9;
const F_NEAR1: usize = 10;
const F_NEAR2: usize = 11;
const F_COMBO_ACTIVE: usize = 12;
const F_COMBO_STREAK: usize = 13;
const F_COMBO_SINCE: usize = 14;

impl Evaluator {
    pub fn new(set: &PieceSet, mut weights: EvalWeights) -> Evaluator {
        weights.points = weights.points.max(0.0);
        let w = weights.to_array();
        let crit_total: f64 = set
            .pieces
            .iter()
            .zip(&set.probs)
            .filter(|(p, _)| p.critical)
            .map(|(_, &q)| q)
            .sum();
        let mut patterns: Vec<u8> = vec![0];
        let mut fit = Vec::new();
        let mut too_tall = false;
        for (p, &q) in set.pieces.iter().zip(&set.probs) {
            if q <= 0.0 {
                continue;
            }
            let mut pat = [0u8; MAX_ROWS];
            let mut shift = [0u8; MAX_ROWS];
            too_tall |= p.height as usize > MAX_ROWS;
            for r in 0..(p.height as usize).min(MAX_ROWS) {
                let row = ((p.shape >> (8 * r)) & 0xFF) as u8;
                let pi = match patterns.iter().position(|&x| x == row) {
                    Some(i) => i,
                    None => {
                        patterns.push(row);
                        patterns.len() - 1
                    }
                };
                pat[r] = pi.min(255) as u8;
                shift[r] = (8 * r) as u8;
            }
            fit.push(FitPiece {
                height: p.height,
                anchor_mask: p.anchor_mask,
                pat,
                shift,
                prob: q as f32,
                crit_prob: if p.critical && crit_total > 0.0 { (q / crit_total) as f32 } else { 0.0 },
            });
        }
        // Group by height so the fast path can use a fixed-length, unrolled row loop.
        fit.sort_by_key(|p| p.height);
        let mut groups = [(0usize, 0usize); MAX_ROWS + 1];
        for h in 1..=MAX_ROWS {
            let a = fit.partition_point(|p| (p.height as usize) < h);
            let b = fit.partition_point(|p| (p.height as usize) <= h);
            groups[h] = (a, b);
        }
        let offsets = if patterns.len() > MAX_PATTERNS || too_tall {
            let mut v: Vec<(u8, Vec<u8>)> = set
                .pieces
                .iter()
                .zip(&set.probs)
                .filter(|(_, &q)| q > 0.0)
                .map(|(p, _)| (p.height, p.offsets.clone()))
                .collect();
            v.sort_by_key(|x| x.0); // same order as `fit`
            Some(v.into_iter().map(|x| x.1).collect())
        } else {
            None
        };
        let mut ln1p = [0f32; 65];
        for (i, v) in ln1p.iter_mut().enumerate() {
            *v = (1.0 + i as f32).ln();
        }
        let nz = |i: usize| w[i] != 0.0;
        Evaluator {
            need_fit: nz(F_FIT_ANY) || nz(F_FIT_CRIT) || nz(F_FIT_POS) || nz(F_TRAY_DEAD),
            need_regions: nz(F_REGIONS),
            need_iso: nz(F_ISO1) || nz(F_ISO2),
            need_near: nz(F_NEAR1) || nz(F_NEAR2),
            weights,
            w,
            fit,
            patterns,
            groups,
            offsets,
            ln1p,
        }
    }

    /// Weight on the points feature (>= 0).
    #[inline(always)]
    pub fn points_weight(&self) -> f32 {
        self.w[F_POINTS]
    }

    /// All features of a position. `points` is the points gained this turn.
    pub fn features(&self, board: u64, points: u64, combo: Combo) -> [f32; NUM_FEATURES] {
        let mut f = [0f32; NUM_FEATURES];
        self.board_features_into(board, &mut f, true);
        self.extra_features_into(points, combo, &mut f);
        f
    }

    #[inline(always)]
    fn extra_features_into(&self, points: u64, combo: Combo, f: &mut [f32; NUM_FEATURES]) {
        f[F_POINTS] = points as f32;
        if combo.streak > 0 {
            f[F_COMBO_ACTIVE] = 1.0;
            f[F_COMBO_STREAK] = (1.0 + combo.streak as f32).ln();
            f[F_COMBO_SINCE] = combo.since_clear as f32;
        }
    }

    #[inline(always)]
    fn board_features_into(&self, board: u64, f: &mut [f32; NUM_FEATURES], all: bool) {
        let empty = !board;
        f[F_EMPTY] = empty.count_ones() as f32;

        if all || self.need_fit {
            // Fit map of every distinct row pattern (entry 0: empty pattern = all ones).
            let mut pm = [u64::MAX; MAX_PATTERNS];
            if self.offsets.is_none() {
                for (slot, &pat) in pm.iter_mut().zip(self.patterns.iter()).skip(1) {
                    let mut m = u64::MAX;
                    let mut bits = pat;
                    while bits != 0 {
                        m &= empty >> bits.trailing_zeros();
                        bits &= bits - 1;
                    }
                    *slot = m;
                }
            }
            let mut acc = FitAcc::default();
            match &self.offsets {
                None => {
                    self.fit_group::<1>(&pm, &mut acc);
                    self.fit_group::<2>(&pm, &mut acc);
                    self.fit_group::<3>(&pm, &mut acc);
                    self.fit_group::<4>(&pm, &mut acc);
                    self.fit_group::<5>(&pm, &mut acc);
                }
                Some(offs) => {
                    for (p, o) in self.fit.iter().zip(offs) {
                        let mut m = p.anchor_mask;
                        for &o in o {
                            m &= empty >> o;
                        }
                        acc.add(p, m, &self.ln1p);
                    }
                }
            }
            let FitAcc { any, crit, pos } = acc;
            f[F_FIT_ANY] = any;
            f[F_FIT_CRIT] = crit;
            f[F_FIT_POS] = pos;
            f[F_TRAY_DEAD] = 1.0 - any * any * any;
        }

        if all || self.need_regions {
            f[F_REGIONS] = count_regions(empty) as f32;
        }

        if all || self.need_iso {
            // Directional "neighbour is empty" maps.
            let l = (empty << 1) & !COL0; // bit set at x if x-1 (left) is empty
            let r = (empty >> 1) & !COL7;
            let u = empty << 8;
            let d = empty >> 8;
            let any_n = l | r | u | d;
            let ones = l ^ r ^ u ^ d;
            let twos = (l & r) | (l & u) | (l & d) | (r & u) | (r & d) | (u & d);
            let iso1 = empty & !any_n;
            let deg1 = empty & ones & !twos;
            let in_pairs = deg1 & neighbours(deg1);
            f[F_ISO1] = iso1.count_ones() as f32;
            f[F_ISO2] = (in_pairs.count_ones() / 2) as f32;
        }

        let h = (board ^ (board >> 1)) & !COL7;
        let v = (board ^ (board >> 8)) & (u64::MAX >> 8);
        f[F_ROUGH] = (h.count_ones() + v.count_ones()) as f32;

        if all || self.need_near {
            let (n1r, n2r) = near_counts(empty);
            let (n1c, n2c) = near_counts(transpose(empty));
            f[F_NEAR1] = (n1r + n1c) as f32;
            f[F_NEAR2] = (n2r + n2c) as f32;
        }
    }

    /// Fit maps of all pieces of height `H` (row loop fully unrolled).
    #[inline(always)]
    fn fit_group<const H: usize>(&self, pm: &[u64; MAX_PATTERNS], acc: &mut FitAcc) {
        let (a, b) = self.groups[H];
        for p in &self.fit[a..b] {
            let mut m = p.anchor_mask;
            for r in 0..H {
                m &= pm[p.pat[r] as usize % MAX_PATTERNS] >> p.shift[r];
            }
            acc.add(p, m, &self.ln1p);
        }
    }

    /// Value of the board-only features (everything except points and combo).
    #[inline]
    pub fn board_value(&self, board: u64) -> f32 {
        let mut f = [0f32; NUM_FEATURES];
        self.board_features_into(board, &mut f, false);
        let mut v = 0f32;
        for i in F_EMPTY..=F_NEAR2 {
            v += self.w[i] * f[i];
        }
        v
    }

    /// Value of the points and combo features.
    #[inline(always)]
    pub fn extra_value(&self, points: u64, combo: Combo) -> f32 {
        let mut v = self.w[F_POINTS] * points as f32;
        if combo.streak > 0 {
            v += self.w[F_COMBO_ACTIVE]
                + self.w[F_COMBO_STREAK] * (1.0 + combo.streak as f32).ln()
                + self.w[F_COMBO_SINCE] * combo.since_clear as f32;
        }
        v
    }

    /// Full evaluation.
    #[inline]
    pub fn value(&self, board: u64, points: u64, combo: Combo) -> f32 {
        self.board_value(board) + self.extra_value(points, combo)
    }
}

/// Transpose the 8x8 bit matrix: bit (r, c) <-> bit (c, r).
#[inline(always)]
pub fn transpose(mut x: u64) -> u64 {
    let t = 0x0F0F_0F0F_0000_0000 & (x ^ (x << 28));
    x ^= t ^ (t >> 28);
    let t = 0x3333_0000_3333_0000 & (x ^ (x << 14));
    x ^= t ^ (t >> 14);
    let t = 0x5500_5500_5500_5500 & (x ^ (x << 7));
    x ^= t ^ (t >> 7);
    x
}

/// Number of rows of `x` with exactly one / exactly two set bits (SWAR byte popcount).
#[inline(always)]
fn near_counts(x: u64) -> (u32, u32) {
    const H: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    let mut c = x - ((x >> 1) & 0x5555_5555_5555_5555);
    c = (c & 0x3333_3333_3333_3333) + ((c >> 2) & 0x3333_3333_3333_3333);
    c = (c + (c >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    // High bit of each byte set iff the byte is zero (exact, no borrows).
    let zero = |v: u64| !(((v & H) + H) | v | H);
    let one = zero(c ^ 0x0101_0101_0101_0101);
    let two = zero(c ^ 0x0202_0202_0202_0202);
    (one.count_ones(), two.count_ones())
}

/// Number of 4-connected components of the set `cells` (flood fill by repeated dilation).
pub fn count_regions(cells: u64) -> u32 {
    let mut rem = cells;
    let mut n = 0;
    while rem != 0 {
        let mut comp = rem & rem.wrapping_neg(); // lowest set bit
        loop {
            let next = (comp | neighbours(comp)) & rem;
            if next == comp {
                break;
            }
            comp = next;
        }
        rem &= !comp;
        n += 1;
    }
    n
}

/// Sizes of the 4-connected components of `cells`.
pub fn region_sizes(cells: u64) -> Vec<u32> {
    let mut rem = cells;
    let mut out = Vec::new();
    while rem != 0 {
        let mut comp = rem & rem.wrapping_neg(); // lowest set bit
        loop {
            let next = (comp | neighbours(comp)) & rem;
            if next == comp {
                break;
            }
            comp = next;
        }
        rem &= !comp;
        out.push(comp.count_ones());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{bit, Board, ROW_MASKS};

    fn eval() -> Evaluator {
        Evaluator::new(&PieceSet::default_set(), EvalWeights::hand())
    }

    #[test]
    fn array_roundtrip() {
        let w = EvalWeights::hand();
        assert_eq!(EvalWeights::from_array(w.to_array()), w);
        let s = w.to_toml();
        let back: EvalWeights = toml::from_str(&s).unwrap();
        assert_eq!(back, w);
    }

    #[test]
    fn empty_board_features() {
        let e = eval();
        let f = e.features(0, 0, Combo::default());
        assert_eq!(f[F_EMPTY], 64.0);
        assert!((f[F_FIT_ANY] - 1.0).abs() < 1e-5);
        assert!((f[F_FIT_CRIT] - 1.0).abs() < 1e-5);
        assert!(f[F_TRAY_DEAD].abs() < 1e-5);
        assert_eq!(f[F_REGIONS], 1.0);
        assert_eq!(f[F_ISO1], 0.0);
        assert_eq!(f[F_ROUGH], 0.0);
        assert_eq!(f[F_NEAR1], 0.0);
    }

    #[test]
    fn isolated_cells_and_pairs() {
        // Everything filled except: (0,0) alone, (3,3)-(3,4) pair, and a 3-cell L in a corner.
        let empty = bit(0, 0) | bit(3, 3) | bit(3, 4) | bit(7, 7) | bit(7, 6) | bit(6, 7);
        let board = !empty;
        let e = eval();
        let f = e.features(board, 0, Combo::default());
        assert_eq!(f[F_ISO1], 1.0);
        assert_eq!(f[F_ISO2], 1.0);
        assert_eq!(f[F_REGIONS], 3.0);
        assert_eq!(region_sizes(empty).iter().sum::<u32>(), 6);
        // one empty cell: rows 0,6 and cols 0,3,4,6; two: rows 3,7 and col 7
        assert_eq!(f[F_NEAR1], 6.0);
        assert_eq!(f[F_NEAR2], 3.0);
    }

    #[test]
    fn board_value_matches_features() {
        let e = eval();
        let w = e.weights.to_array();
        let mut x = 99u64;
        for _ in 0..500 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            let b = x & x.rotate_left(29);
            let c = Combo { streak: (x % 4) as u32, since_clear: if x.is_multiple_of(4) { 0 } else { ((x >> 8) % 3) as u32 } };
            let f = e.features(b, x % 50, c);
            let dot: f32 = f.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
            let v = e.value(b, x % 50, c);
            assert!((dot - v).abs() < 1e-2 * (1.0 + v.abs()), "{dot} vs {v}");
        }
        let _ = Board::EMPTY;
    }

    #[test]
    fn fit_critical_drops_when_big_pieces_blocked() {
        let e = eval();
        // Fill every third row partially so no 3x3 fits but small pieces do.
        let board = ROW_MASKS[2] & !bit(2, 0) | ROW_MASKS[5] & !bit(5, 0);
        let f = e.features(board, 0, Combo::default());
        assert!(f[F_FIT_CRIT] < 0.9);
        assert!(f[F_FIT_ANY] > f[F_FIT_CRIT]);
    }
}

#[cfg(test)]
mod bit_tests {
    use super::*;

    #[test]
    fn transpose_and_near_counts() {
        let mut x = 0x1234_5678_9ABC_DEF1u64;
        for _ in 0..1000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let t = transpose(x);
            for r in 0..8 {
                for c in 0..8 {
                    assert_eq!(x >> (r * 8 + c) & 1, t >> (c * 8 + r) & 1);
                }
                let _ = r;
            }
            let (n1, n2) = near_counts(x);
            let rows: Vec<u32> = (0..8).map(|r| (x >> (8 * r) & 0xFF).count_ones()).collect();
            assert_eq!(n1, rows.iter().filter(|&&c| c == 1).count() as u32);
            assert_eq!(n2, rows.iter().filter(|&&c| c == 2).count() as u32);
        }
        assert_eq!(near_counts(0), (0, 0));
        assert_eq!(near_counts(u64::MAX), (0, 0));
        assert_eq!(near_counts(0x0102_0300_0000_0080), (3, 1));
    }
}

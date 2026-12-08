//! Piece generators. The real game's generator is not public, so the bot is
//! evaluated against several. Generators are stateless distributions; the
//! caller owns the (seeded) RNG, which makes every game reproducible and lets
//! the lookahead bot reuse the same random stream for different candidates.

use crate::board::Board;
use crate::piece::{PieceId, PieceSet};
use crate::rng::Rng;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

pub trait PieceGenerator: Send + Sync {
    fn name(&self) -> String;
    /// Draw a tray of 3 pieces for the given board.
    fn sample_tray(&self, board: Board, rng: &mut Rng) -> [PieceId; 3];
    /// Per-slot piece probabilities on this board (all generators here draw the
    /// 3 slots independently from this distribution). Sums to 1.
    fn piece_probs(&self, board: Board) -> Vec<f64>;
}

fn normalise(v: Vec<f64>) -> Vec<f64> {
    let t: f64 = v.iter().sum();
    v.into_iter().map(|x| x / t).collect()
}

/// Every piece equally likely, independently for each slot.
pub struct Uniform {
    n: u64,
}

impl Uniform {
    pub fn new(set: &PieceSet) -> Self {
        Uniform { n: set.len() as u64 }
    }
}

impl PieceGenerator for Uniform {
    fn name(&self) -> String {
        "uniform".into()
    }
    fn sample_tray(&self, _board: Board, rng: &mut Rng) -> [PieceId; 3] {
        [0; 3].map(|_| rng.below(self.n) as PieceId)
    }
    fn piece_probs(&self, _board: Board) -> Vec<f64> {
        vec![1.0 / self.n as f64; self.n as usize]
    }
}

/// Pieces drawn independently with the weights from the piece file.
pub struct Weighted {
    cdf: Vec<f64>,
}

impl Weighted {
    pub fn new(set: &PieceSet) -> Self {
        let mut acc = 0.0;
        let cdf = set
            .pieces
            .iter()
            .map(|p| {
                acc += p.weight;
                acc
            })
            .collect();
        Weighted { cdf }
    }
}

impl PieceGenerator for Weighted {
    fn name(&self) -> String {
        "weighted".into()
    }
    fn sample_tray(&self, _board: Board, rng: &mut Rng) -> [PieceId; 3] {
        [0; 3].map(|_| rng.pick_cdf(&self.cdf) as PieceId)
    }
    fn piece_probs(&self, _board: Board) -> Vec<f64> {
        let mut prev = 0.0;
        normalise(
            self.cdf
                .iter()
                .map(|&c| {
                    let w = c - prev;
                    prev = c;
                    w
                })
                .collect(),
        )
    }
}

/// Board-aware generator biased towards pieces that fit poorly.
///
/// For each piece, `badness = 1 - fits(board) / fits(empty board)` (1 = cannot be
/// placed at all). Its weight is `base_weight * exp(strength * badness)`.
/// `strength = 0` reduces to `Weighted`; a negative strength gives a *friendly*
/// generator that favours pieces with many free positions.
pub struct Adaptive {
    set: Arc<PieceSet>,
    pub strength: f64,
}

impl Adaptive {
    pub const DEFAULT_STRENGTH: f64 = 2.0;

    pub fn new(set: Arc<PieceSet>, strength: f64) -> Self {
        Adaptive { set, strength }
    }

    /// Per-piece weights on this board.
    pub fn weights(&self, board: Board) -> Vec<f64> {
        self.set
            .pieces
            .iter()
            .map(|p| {
                let total = p.placements.len() as f64;
                let fits = p.count_fits(board.0) as f64;
                let badness = 1.0 - fits / total;
                p.weight * (self.strength * badness).exp()
            })
            .collect()
    }
}

impl PieceGenerator for Adaptive {
    fn name(&self) -> String {
        format!("adaptive(strength={})", self.strength)
    }
    fn sample_tray(&self, board: Board, rng: &mut Rng) -> [PieceId; 3] {
        let mut acc = 0.0;
        let cdf: Vec<f64> = self
            .weights(board)
            .into_iter()
            .map(|w| {
                acc += w;
                acc
            })
            .collect();
        [0; 3].map(|_| rng.pick_cdf(&cdf) as PieceId)
    }
    fn piece_probs(&self, board: Board) -> Vec<f64> {
        normalise(self.weights(board))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GeneratorKind {
    Uniform,
    Weighted,
    Adaptive(f64),
}

impl GeneratorKind {
    pub fn build(self, set: Arc<PieceSet>) -> Arc<dyn PieceGenerator> {
        match self {
            GeneratorKind::Uniform => Arc::new(Uniform::new(&set)),
            GeneratorKind::Weighted => Arc::new(Weighted::new(&set)),
            GeneratorKind::Adaptive(s) => Arc::new(Adaptive::new(set, s)),
        }
    }
}

impl fmt::Display for GeneratorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GeneratorKind::Uniform => f.write_str("uniform"),
            GeneratorKind::Weighted => f.write_str("weighted"),
            GeneratorKind::Adaptive(s) if *s == Adaptive::DEFAULT_STRENGTH => f.write_str("adaptive"),
            GeneratorKind::Adaptive(s) => write!(f, "adaptive:{s}"),
        }
    }
}

impl FromStr for GeneratorKind {
    type Err = String;
    /// `uniform`, `weighted`, `adaptive` or `adaptive:<strength>`.
    fn from_str(s: &str) -> Result<Self, String> {
        let s = s.trim().to_ascii_lowercase();
        match s.as_str() {
            "uniform" => Ok(GeneratorKind::Uniform),
            "weighted" => Ok(GeneratorKind::Weighted),
            "adaptive" => Ok(GeneratorKind::Adaptive(Adaptive::DEFAULT_STRENGTH)),
            _ => {
                if let Some(v) = s.strip_prefix("adaptive:") {
                    v.parse::<f64>()
                        .map(GeneratorKind::Adaptive)
                        .map_err(|e| format!("bad adaptive strength: {e}"))
                } else {
                    Err(format!("unknown generator {s:?} (uniform, weighted, adaptive[:strength])"))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::ROW_MASKS;

    #[test]
    fn reproducible_and_in_range() {
        let set = Arc::new(PieceSet::default_set());
        for kind in [GeneratorKind::Uniform, GeneratorKind::Weighted, GeneratorKind::Adaptive(2.0)] {
            let g = kind.build(set.clone());
            let mut a = Rng::new(9);
            let mut b = Rng::new(9);
            for _ in 0..200 {
                let t = g.sample_tray(Board(ROW_MASKS[0] >> 1), &mut a);
                assert_eq!(t, g.sample_tray(Board(ROW_MASKS[0] >> 1), &mut b));
                assert!(t.iter().all(|&p| (p as usize) < set.len()));
            }
        }
    }

    #[test]
    fn weighted_respects_zero_weight() {
        let toml = r###"
            [[piece]]
            name = "a"
            shape = ["#"]
            weight = 0
            [[piece]]
            name = "b"
            shape = ["##"]
            weight = 2
        "###;
        let set = PieceSet::from_toml_str(toml).unwrap();
        let g = Weighted::new(&set);
        let mut r = Rng::new(1);
        for _ in 0..1000 {
            assert_eq!(g.sample_tray(Board::EMPTY, &mut r), [1, 1, 1]);
        }
    }

    #[test]
    fn adaptive_prefers_blocked_pieces() {
        let set = Arc::new(PieceSet::default_set());
        let g = Adaptive::new(set.clone(), 3.0);
        // Checkerboard-ish board: big pieces cannot fit anywhere.
        let board = Board(0xAA55_AA55_AA55_AA55 & !0xFF);
        let w = g.weights(board);
        let o3 = set.by_name("O3").unwrap() as usize;
        let dot = set.by_name("dot").unwrap() as usize;
        assert!(w[o3] > 5.0 * w[dot]);
        // Empty board: no bias.
        let w = g.weights(Board::EMPTY);
        assert!((w[o3] - w[dot]).abs() < 1e-9);
    }

    #[test]
    fn parse_kinds() {
        assert_eq!("uniform".parse::<GeneratorKind>().unwrap(), GeneratorKind::Uniform);
        assert_eq!("adaptive:-1.5".parse::<GeneratorKind>().unwrap(), GeneratorKind::Adaptive(-1.5));
        assert!("nope".parse::<GeneratorKind>().is_err());
    }
}

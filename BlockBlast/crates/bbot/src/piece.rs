//! Fixed polyominoes and the piece set loaded from the data file.

use crate::board::{bit, Board};
use serde::Deserialize;
use std::path::Path;

/// Index of a piece in a [`PieceSet`].
pub type PieceId = u16;

/// The piece file shipped with the repository, embedded as a fallback.
pub const DEFAULT_PIECES_TOML: &str = include_str!("../../../pieces.toml");

#[derive(Clone, Debug)]
pub struct Piece {
    pub name: String,
    /// Relative generation weight from the data file.
    pub weight: f64,
    /// Number of cells.
    pub cells: u32,
    pub height: u8,
    pub width: u8,
    /// Shape anchored at the top-left corner (bit 0 = row 0, col 0 of its bounding box).
    pub shape: u64,
    /// Bit offsets (`dr * 8 + dc`) of every cell relative to the anchor.
    pub offsets: Vec<u8>,
    /// Anchors (top-left of the bounding box) at which the piece lies inside the board.
    pub anchor_mask: u64,
    /// Every legal-position mask on an empty board, in anchor order.
    pub placements: Vec<u64>,
    /// Anchor index of each entry of `placements`.
    pub anchors: Vec<u8>,
    /// Weighted heavily by the evaluation's fit-potential feature.
    pub critical: bool,
}

impl Piece {
    /// Build a piece from ASCII rows (`#` filled, `.` empty). Empty border rows/cols are trimmed.
    pub fn from_rows<S: AsRef<str>>(name: &str, rows: &[S]) -> Result<Piece, String> {
        let mut cells: Vec<(usize, usize)> = Vec::new();
        for (r, row) in rows.iter().enumerate() {
            for (c, ch) in row.as_ref().trim().chars().enumerate() {
                match ch {
                    '#' | 'x' | 'X' | 'o' | 'O' | '1' => cells.push((r, c)),
                    '.' | ' ' | '0' | '_' | '-' => {}
                    other => return Err(format!("piece {name}: invalid character {other:?}")),
                }
            }
        }
        if cells.is_empty() {
            return Err(format!("piece {name}: shape has no cells"));
        }
        let r0 = cells.iter().map(|p| p.0).min().unwrap();
        let c0 = cells.iter().map(|p| p.1).min().unwrap();
        let height = cells.iter().map(|p| p.0).max().unwrap() - r0 + 1;
        let width = cells.iter().map(|p| p.1).max().unwrap() - c0 + 1;
        if height > 8 || width > 8 {
            return Err(format!("piece {name}: {height}x{width} does not fit on an 8x8 board"));
        }
        let mut shape = 0u64;
        let mut offsets = Vec::with_capacity(cells.len());
        for &(r, c) in &cells {
            shape |= bit(r - r0, c - c0);
            offsets.push(((r - r0) * 8 + (c - c0)) as u8);
        }
        let mut anchor_mask = 0u64;
        let mut placements = Vec::new();
        let mut anchors = Vec::new();
        for r in 0..=(8 - height) {
            for c in 0..=(8 - width) {
                let a = r * 8 + c;
                anchor_mask |= 1u64 << a;
                placements.push(shape << a);
                anchors.push(a as u8);
            }
        }
        let n = cells.len() as u32;
        Ok(Piece {
            name: name.to_string(),
            weight: 1.0,
            cells: n,
            height: height as u8,
            width: width as u8,
            shape,
            offsets,
            anchor_mask,
            placements,
            anchors,
            critical: n >= 5,
        })
    }

    /// Bitmap of every anchor where the piece fits on `board`.
    ///
    /// Bit `a` of `!board >> off` tells whether cell `a + off` is empty, so
    /// AND-ing one shifted copy per cell gives all legal anchors at once. The
    /// anchor mask keeps the piece inside the board (which also guarantees the
    /// shifted bits never wrap into the next row).
    #[inline(always)]
    pub fn fit_map(&self, board: u64) -> u64 {
        let empty = !board;
        let mut m = self.anchor_mask;
        for &o in &self.offsets {
            m &= empty >> o;
        }
        m
    }

    /// Number of legal positions on `board`.
    #[inline(always)]
    pub fn count_fits(&self, board: u64) -> u32 {
        self.fit_map(board).count_ones()
    }

    /// Placement mask for the piece anchored at `anchor` (= row * 8 + col of the top-left of its bounding box).
    #[inline(always)]
    pub fn mask_at(&self, anchor: u32) -> u64 {
        self.shape << anchor
    }

    /// Mask for the piece with its bounding box's top-left at (row, col), if inside the board.
    pub fn mask_at_rc(&self, row: usize, col: usize) -> Option<u64> {
        if row + self.height as usize > 8 || col + self.width as usize > 8 {
            return None;
        }
        Some(self.mask_at((row * 8 + col) as u32))
    }

    /// Reference legality check: scan the precomputed placement list.
    pub fn legal_masks(&self, board: Board) -> impl Iterator<Item = (u8, u64)> + '_ {
        self.anchors
            .iter()
            .zip(self.placements.iter())
            .filter(move |(_, &m)| board.fits(m))
            .map(|(&a, &m)| (a, m))
    }

    /// ASCII rows of the piece.
    pub fn to_rows(&self) -> Vec<String> {
        (0..self.height as usize)
            .map(|r| {
                (0..self.width as usize)
                    .map(|c| if self.shape & bit(r, c) != 0 { '#' } else { '.' })
                    .collect()
            })
            .collect()
    }
}

#[derive(Deserialize)]
struct PieceFile {
    piece: Vec<PieceEntry>,
}

#[derive(Deserialize)]
struct PieceEntry {
    name: String,
    shape: Vec<String>,
    weight: Option<f64>,
    critical: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct PieceSet {
    pub pieces: Vec<Piece>,
    /// Normalised generation probabilities (from the weights).
    pub probs: Vec<f64>,
}

impl PieceSet {
    pub fn from_toml_str(s: &str) -> Result<PieceSet, String> {
        let file: PieceFile = toml::from_str(s).map_err(|e| format!("piece file: {e}"))?;
        let mut pieces = Vec::with_capacity(file.piece.len());
        for e in file.piece {
            let mut p = Piece::from_rows(&e.name, &e.shape)?;
            if let Some(w) = e.weight {
                if !(w >= 0.0 && w.is_finite()) {
                    return Err(format!("piece {}: weight must be a finite number >= 0", e.name));
                }
                p.weight = w;
            }
            if let Some(c) = e.critical {
                p.critical = c;
            }
            pieces.push(p);
        }
        PieceSet::new(pieces)
    }

    pub fn new(pieces: Vec<Piece>) -> Result<PieceSet, String> {
        if pieces.is_empty() {
            return Err("piece set is empty".into());
        }
        if pieces.len() > PieceId::MAX as usize {
            return Err("too many pieces".into());
        }
        for (i, p) in pieces.iter().enumerate() {
            if pieces[..i].iter().any(|q| q.name == p.name) {
                return Err(format!("duplicate piece name {}", p.name));
            }
        }
        let total: f64 = pieces.iter().map(|p| p.weight).sum();
        if total <= 0.0 {
            return Err("piece weights sum to zero".into());
        }
        let probs = pieces.iter().map(|p| p.weight / total).collect();
        Ok(PieceSet { pieces, probs })
    }

    pub fn load(path: &Path) -> Result<PieceSet, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_toml_str(&s)
    }

    /// The set shipped in `pieces.toml` (embedded at compile time).
    pub fn default_set() -> PieceSet {
        Self::from_toml_str(DEFAULT_PIECES_TOML).expect("embedded pieces.toml is valid")
    }

    #[inline(always)]
    pub fn get(&self, id: PieceId) -> &Piece {
        &self.pieces[id as usize]
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    pub fn by_name(&self, name: &str) -> Option<PieceId> {
        self.pieces
            .iter()
            .position(|p| p.name.eq_ignore_ascii_case(name))
            .map(|i| i as PieceId)
    }

    /// Find a piece with exactly this shape (anchored at the origin).
    pub fn by_shape(&self, shape: u64) -> Option<PieceId> {
        self.pieces.iter().position(|p| p.shape == shape).map(|i| i as PieceId)
    }

    /// Add a piece (weight 0, so it is never generated) if no piece has its shape; return its id.
    pub fn intern(&mut self, mut piece: Piece) -> PieceId {
        if let Some(id) = self.by_shape(piece.shape) {
            return id;
        }
        piece.weight = 0.0;
        let mut name = piece.name.clone();
        while self.by_name(&name).is_some() {
            name.push('\'');
        }
        piece.name = name;
        self.pieces.push(piece);
        self.probs.push(0.0);
        (self.pieces.len() - 1) as PieceId
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_set_loads() {
        let set = PieceSet::default_set();
        assert_eq!(set.len(), 37);
        let total: f64 = set.probs.iter().sum();
        assert!((total - 1.0).abs() < 1e-9);
        // distinct shapes
        for (i, p) in set.pieces.iter().enumerate() {
            assert!(set.pieces[..i].iter().all(|q| q.shape != p.shape), "duplicate shape {}", p.name);
        }
        let o3 = set.get(set.by_name("O3").unwrap());
        assert_eq!(o3.cells, 9);
        assert_eq!(o3.placements.len(), 36);
        assert!(o3.critical);
        let i5 = set.get(set.by_name("I5h").unwrap());
        assert_eq!(i5.placements.len(), 32);
        assert!(!set.get(set.by_name("O2").unwrap()).critical);
    }

    #[test]
    fn trims_and_parses() {
        let p = Piece::from_rows("t", &["....", ".#..", "###."]).unwrap();
        assert_eq!((p.height, p.width, p.cells), (2, 3, 4));
        assert_eq!(p.to_rows(), vec![".#.", "###"]);
        assert!(Piece::from_rows("bad", &["...."]).is_err());
        assert!(Piece::from_rows("big", &["#########"]).is_err());
    }

    #[test]
    fn fit_map_matches_placement_list() {
        let set = PieceSet::default_set();
        let mut x = 12345u64;
        for _ in 0..2000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let board = x & x.rotate_left(23); // ~25% density
            for p in &set.pieces {
                let mut expect = 0u64;
                for (a, _) in p.legal_masks(Board(board)) {
                    expect |= 1 << a;
                }
                assert_eq!(p.fit_map(board), expect, "{} on {board:#x}", p.name);
            }
        }
    }

    #[test]
    fn legality() {
        let set = PieceSet::default_set();
        let o2 = set.get(set.by_name("O2").unwrap());
        assert_eq!(o2.mask_at_rc(7, 0), None);
        assert_eq!(o2.mask_at_rc(6, 6), Some(bit(6, 6) | bit(6, 7) | bit(7, 6) | bit(7, 7)));
        let board = Board(bit(3, 3));
        assert!(!board.fits(o2.mask_at_rc(2, 2).unwrap()));
        assert!(!board.fits(o2.mask_at_rc(3, 3).unwrap()));
        assert!(board.fits(o2.mask_at_rc(3, 4).unwrap()));
        assert_eq!(o2.count_fits(board.0), 49 - 4);
    }
}

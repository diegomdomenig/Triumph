//! 8x8 bitboard. Bit index = row * 8 + col, row 0 is the top row, col 0 the left column.

use std::fmt;

pub const SIZE: usize = 8;

/// Column 0 of every row.
pub const COL0: u64 = 0x0101_0101_0101_0101;
/// Column 7 of every row.
pub const COL7: u64 = COL0 << 7;
/// Row 0.
pub const ROW0: u64 = 0xFF;

/// The 8 row masks.
pub const ROW_MASKS: [u64; 8] = {
    let mut m = [0u64; 8];
    let mut r = 0;
    while r < 8 {
        m[r] = ROW0 << (8 * r);
        r += 1;
    }
    m
};

/// The 8 column masks.
pub const COL_MASKS: [u64; 8] = {
    let mut m = [0u64; 8];
    let mut c = 0;
    while c < 8 {
        m[c] = COL0 << c;
        c += 1;
    }
    m
};

#[inline(always)]
pub const fn bit(row: usize, col: usize) -> u64 {
    1u64 << (row * 8 + col)
}

/// Result of clearing full lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Cleared {
    /// One bit per full row (bit r = row r).
    pub rows: u8,
    /// One bit per full column (bit c = column c).
    pub cols: u8,
}

impl Cleared {
    #[inline(always)]
    pub fn lines(self) -> u32 {
        self.rows.count_ones() + self.cols.count_ones()
    }
}

/// Clear every full row and column simultaneously.
///
/// Returns the board after clearing and the cleared lines. Uses a fold-and-mask
/// trick instead of looping over the 16 line masks: `x & (x >> 1)`, `>> 2`,
/// `>> 4` leaves a bit at column 0 of each full row; the same with 8/16/32
/// leaves a bit in row 0 of each full column. Multiplying by `0xFF` / `COL0`
/// spreads those bits back over the whole line (no carries can occur).
#[inline(always)]
pub fn clear_lines(b: u64) -> (u64, Cleared) {
    let mut x = b & (b >> 1);
    x &= x >> 2;
    x &= x >> 4;
    let rows = x & COL0;
    let mut y = b & (b >> 8);
    y &= y >> 16;
    y &= y >> 32;
    let cols = y & ROW0;
    if (rows | cols) == 0 {
        return (b, Cleared::default());
    }
    let clear = rows.wrapping_mul(ROW0) | cols.wrapping_mul(COL0);
    // Compress the row bits (at 0, 8, ..., 56) into one byte.
    let row_byte = (rows.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
    (
        b & !clear,
        Cleared {
            rows: row_byte,
            cols: cols as u8,
        },
    )
}

/// Straightforward reference version of [`clear_lines`] using the row/column mask tables.
pub fn clear_lines_simple(b: u64) -> (u64, Cleared) {
    let mut clear = 0u64;
    let mut cl = Cleared::default();
    for i in 0..8 {
        if b & ROW_MASKS[i] == ROW_MASKS[i] {
            clear |= ROW_MASKS[i];
            cl.rows |= 1 << i;
        }
        if b & COL_MASKS[i] == COL_MASKS[i] {
            clear |= COL_MASKS[i];
            cl.cols |= 1 << i;
        }
    }
    (b & !clear, cl)
}

/// 4-neighbourhood of a set of cells (not including the cells themselves).
#[inline(always)]
pub fn neighbours(x: u64) -> u64 {
    ((x << 1) & !COL0) | ((x >> 1) & !COL7) | (x << 8) | (x >> 8)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Board(pub u64);

impl Board {
    pub const EMPTY: Board = Board(0);

    #[inline(always)]
    pub fn bits(self) -> u64 {
        self.0
    }

    #[inline(always)]
    pub fn get(self, row: usize, col: usize) -> bool {
        self.0 & bit(row, col) != 0
    }

    pub fn set(&mut self, row: usize, col: usize, v: bool) {
        if v {
            self.0 |= bit(row, col);
        } else {
            self.0 &= !bit(row, col);
        }
    }

    #[inline(always)]
    pub fn filled(self) -> u32 {
        self.0.count_ones()
    }

    #[inline(always)]
    pub fn empty_cells(self) -> u32 {
        64 - self.0.count_ones()
    }

    /// A placement mask is legal iff it does not overlap filled cells.
    #[inline(always)]
    pub fn fits(self, mask: u64) -> bool {
        self.0 & mask == 0
    }

    /// Place a (legal) mask and clear full lines.
    #[inline(always)]
    pub fn place(self, mask: u64) -> (Board, Cleared) {
        debug_assert!(self.fits(mask));
        let (b, c) = clear_lines(self.0 | mask);
        (Board(b), c)
    }

    /// True if the board contains a full line (never the case between moves).
    pub fn has_full_line(self) -> bool {
        clear_lines(self.0).1.lines() > 0
    }

    /// Parse 8 lines of `.` (empty) and `#` (filled). Also accepts `x`, `X`,
    /// `o`, `O`, `1` as filled and `0`, `_`, `-` as empty. Blank lines and
    /// whitespace inside lines are ignored.
    pub fn parse(s: &str) -> Result<Board, String> {
        let rows: Vec<&str> = s
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect();
        if rows.len() != 8 {
            return Err(format!("expected 8 board rows, got {}", rows.len()));
        }
        let mut b = Board::EMPTY;
        for (r, line) in rows.iter().enumerate() {
            let cells: Vec<char> = line.chars().filter(|c| !c.is_whitespace()).collect();
            if cells.len() != 8 {
                return Err(format!("board row {} has {} cells, expected 8", r + 1, cells.len()));
            }
            for (c, ch) in cells.iter().enumerate() {
                match ch {
                    '#' | 'x' | 'X' | 'o' | 'O' | '1' => b.set(r, c, true),
                    '.' | '0' | '_' | '-' => {}
                    other => return Err(format!("invalid board character {other:?} in row {}", r + 1)),
                }
            }
        }
        Ok(b)
    }

    /// Render as 8 lines of `.`/`#`.
    pub fn to_ascii(self) -> String {
        render_with_highlight(self.0, 0)
    }
}

/// Render a board, drawing cells in `highlight` as `@` (e.g. the piece just placed).
pub fn render_with_highlight(board: u64, highlight: u64) -> String {
    let mut s = String::with_capacity(72);
    for r in 0..8 {
        for c in 0..8 {
            let b = bit(r, c);
            s.push(if highlight & b != 0 {
                '@'
            } else if board & b != 0 {
                '#'
            } else {
                '.'
            });
        }
        s.push('\n');
    }
    s
}

impl fmt::Debug for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Board(0x{:016x})", self.0)?;
        f.write_str(&self.to_ascii())
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_ascii())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks() {
        assert_eq!(ROW_MASKS.iter().fold(0, |a, m| a | m), u64::MAX);
        assert_eq!(COL_MASKS.iter().fold(0, |a, m| a | m), u64::MAX);
        assert_eq!(ROW_MASKS[2], 0xFF << 16);
        assert_eq!(COL_MASKS[7], COL7);
    }

    #[test]
    fn clear_single_row_and_col() {
        let (b, c) = clear_lines(ROW_MASKS[3] | bit(0, 0));
        assert_eq!(b, bit(0, 0));
        assert_eq!(c.rows, 1 << 3);
        assert_eq!(c.cols, 0);
        let (b, c) = clear_lines(COL_MASKS[5] | bit(2, 2));
        assert_eq!(b, bit(2, 2));
        assert_eq!(c.cols, 1 << 5);
        assert_eq!(c.lines(), 1);
    }

    #[test]
    fn clear_row_and_col_simultaneously() {
        // Row 2 and column 6 full; the shared cell (2,6) is cleared once.
        let board = ROW_MASKS[2] | COL_MASKS[6] | bit(7, 0);
        let (b, c) = clear_lines(board);
        assert_eq!(b, bit(7, 0));
        assert_eq!(c.lines(), 2);
        assert_eq!(c.rows, 1 << 2);
        assert_eq!(c.cols, 1 << 6);
        // 8 + 8 - 1 = 15 distinct cells removed.
        assert_eq!(board.count_ones() - b.count_ones(), 15);
    }

    #[test]
    fn clear_full_board() {
        let (b, c) = clear_lines(u64::MAX);
        assert_eq!(b, 0);
        assert_eq!(c.rows, 0xFF);
        assert_eq!(c.cols, 0xFF);
        assert_eq!(c.lines(), 16);
    }

    #[test]
    fn fast_and_simple_agree_on_samples() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..100_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let b = x | (x.rotate_left(17) & x.rotate_left(31)) | ROW_MASKS[(x % 8) as usize];
            assert_eq!(clear_lines(b), clear_lines_simple(b), "board {b:#x}");
        }
    }

    #[test]
    fn parse_roundtrip() {
        let s = "#.......\n.#......\n........\n........\n........\n........\n........\n.......#\n";
        let b = Board::parse(s).unwrap();
        assert_eq!(b.0, bit(0, 0) | bit(1, 1) | bit(7, 7));
        assert_eq!(b.to_ascii(), s);
        assert!(Board::parse("........").is_err());
    }

    #[test]
    fn neighbour_edges() {
        assert_eq!(neighbours(bit(0, 7)), bit(0, 6) | bit(1, 7));
        assert_eq!(neighbours(bit(3, 0)), bit(3, 1) | bit(2, 0) | bit(4, 0));
    }
}

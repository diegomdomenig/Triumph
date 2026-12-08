//! Card encoding: `rank * 4 + suit`, rank 0 = Ace .. 12 = King,
//! suit 0 = Hearts, 1 = Diamonds (red), 2 = Clubs, 3 = Spades (black).
//! `UNKNOWN` marks a face-down card whose identity is not known.

pub type Card = u8;

pub const N_CARDS: usize = 52;
pub const UNKNOWN: Card = 52;
pub const KING: u8 = 12;

pub const SUIT_CHARS: [char; 4] = ['H', 'D', 'C', 'S'];
const RANK_STRS: [&str; 13] = [
    "A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K",
];

#[inline(always)]
pub fn rank(c: Card) -> u8 {
    c >> 2
}

#[inline(always)]
pub fn suit(c: Card) -> u8 {
    c & 3
}

/// 0 = red, 1 = black.
#[inline(always)]
pub fn color(c: Card) -> u8 {
    (c & 3) >> 1
}

#[inline(always)]
pub fn make(rank: u8, suit: u8) -> Card {
    rank * 4 + suit
}

/// The other card of the same rank and colour.
#[inline(always)]
pub fn twin(c: Card) -> Card {
    c ^ 1
}

/// Can `lower` be placed on `upper` in the tableau?
#[inline(always)]
pub fn stacks_on(lower: Card, upper: Card) -> bool {
    rank(upper) == rank(lower) + 1 && color(upper) != color(lower)
}

pub fn card_name(c: Card) -> String {
    if c == UNKNOWN {
        return "??".to_string();
    }
    format!("{}{}", RANK_STRS[rank(c) as usize], SUIT_CHARS[suit(c) as usize])
}

/// Parses e.g. "AH", "10d", "TD", "qs", "??" (unknown).
pub fn parse_card(s: &str) -> Result<Card, String> {
    let t = s.trim().to_ascii_uppercase();
    if t == "??" || t == "?" || t == "X" || t == "XX" {
        return Ok(UNKNOWN);
    }
    if t.len() < 2 {
        return Err(format!("bad card '{s}'"));
    }
    let (r, su) = t.split_at(t.len() - 1);
    let suit = match su {
        "H" => 0,
        "D" => 1,
        "C" => 2,
        "S" => 3,
        _ => return Err(format!("bad suit in card '{s}' (use H, D, C, S)")),
    };
    let rank = match r {
        "A" | "1" => 0,
        "2" => 1,
        "3" => 2,
        "4" => 3,
        "5" => 4,
        "6" => 5,
        "7" => 6,
        "8" => 7,
        "9" => 8,
        "10" | "T" => 9,
        "J" => 10,
        "Q" => 11,
        "K" => 12,
        _ => return Err(format!("bad rank in card '{s}'")),
    };
    Ok(make(rank, suit))
}

pub fn suit_from_char(s: &str) -> Result<u8, String> {
    match s.trim().to_ascii_uppercase().as_str() {
        "H" => Ok(0),
        "D" => Ok(1),
        "C" => Ok(2),
        "S" => Ok(3),
        _ => Err(format!("bad suit '{s}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        for c in 0..52u8 {
            assert_eq!(parse_card(&card_name(c)).unwrap(), c);
        }
        assert_eq!(parse_card("TD").unwrap(), make(9, 1));
        assert_eq!(parse_card("??").unwrap(), UNKNOWN);
    }

    #[test]
    fn stacking() {
        let nine_h = parse_card("9H").unwrap();
        let ten_s = parse_card("10S").unwrap();
        let ten_d = parse_card("10D").unwrap();
        assert!(stacks_on(nine_h, ten_s));
        assert!(!stacks_on(nine_h, ten_d));
        assert_eq!(twin(ten_s), parse_card("10C").unwrap());
    }
}

//! JSON position format and human-readable move descriptions.
//!
//! ```json
//! {
//!   "foundation": ["3H", "AS"],            // top card of each non-empty foundation
//!   "tableau": [                            // exactly 7 columns, left to right
//!     {"hidden": 0, "up": ["KS", "QH"]},
//!     {"hidden": ["??", "5D"], "up": ["9C"]} // face-down cards bottom to top; "??" = unknown
//!   ],
//!   "waste": ["8C", "2D", "KH"],            // bottom to top (last = playable card)
//!   "stock": ["4S", "JD", "..."],           // face-down stock, in the order cards come out
//!   "time_ms": 1000                         // optional
//! }
//! ```
//! `hidden` may be a number (that many unknown cards) or a list of cards / "??".
//! `up` lists the face-up cards bottom to top (last = the card you can move).

use crate::bot::{Candidate, Decision};
use crate::card::*;
use crate::state::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Deserialize, Serialize, Debug, Clone)]
#[serde(untagged)]
pub enum HiddenSpec {
    Count(u8),
    Cards(Vec<String>),
}

impl Default for HiddenSpec {
    fn default() -> Self {
        HiddenSpec::Count(0)
    }
}

#[derive(Deserialize, Serialize, Debug, Clone, Default)]
pub struct PileJson {
    #[serde(default)]
    pub hidden: HiddenSpec,
    #[serde(default)]
    pub up: Vec<String>,
}

#[derive(Deserialize, Serialize, Debug, Clone, Default)]
pub struct PositionJson {
    #[serde(default)]
    pub foundation: Vec<String>,
    pub tableau: Vec<PileJson>,
    #[serde(default)]
    pub waste: Vec<String>,
    #[serde(default)]
    pub stock: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

pub fn parse_position(p: &PositionJson) -> Result<State, String> {
    let mut s = State::empty();
    let mut seen = [false; 52];
    let mark = |c: Card, seen: &mut [bool; 52]| -> Result<(), String> {
        if c == UNKNOWN {
            return Ok(());
        }
        if seen[c as usize] {
            return Err(format!("card {} appears more than once", card_name(c)));
        }
        seen[c as usize] = true;
        Ok(())
    };

    for f in &p.foundation {
        let c = parse_card(f)?;
        if c == UNKNOWN {
            return Err("foundation cards must be known".into());
        }
        let su = suit(c) as usize;
        if s.found[su] != 0 {
            return Err(format!("two foundation entries for suit {}", SUIT_CHARS[su]));
        }
        s.found[su] = rank(c) + 1;
        for r in 0..=rank(c) {
            mark(make(r, su as u8), &mut seen)?;
        }
    }

    if p.tableau.len() != N_PILES {
        return Err(format!("tableau must have exactly 7 columns, got {}", p.tableau.len()));
    }
    for (i, pj) in p.tableau.iter().enumerate() {
        let pile = &mut s.piles[i];
        let hidden: Vec<Card> = match &pj.hidden {
            HiddenSpec::Count(n) => vec![UNKNOWN; *n as usize],
            HiddenSpec::Cards(v) => v.iter().map(|x| parse_card(x)).collect::<Result<_, _>>()?,
        };
        if hidden.len() > MAX_HIDDEN {
            return Err(format!("column {} has more than {MAX_HIDDEN} face-down cards", i + 1));
        }
        let up: Vec<Card> = pj.up.iter().map(|x| parse_card(x)).collect::<Result<_, _>>()?;
        if up.contains(&UNKNOWN) {
            return Err(format!("column {}: face-up cards must be known", i + 1));
        }
        if up.len() > MAX_UP {
            return Err(format!("column {} has too many face-up cards", i + 1));
        }
        for w in up.windows(2) {
            if !stacks_on(w[1], w[0]) {
                return Err(format!(
                    "column {}: {} cannot sit on {} (face-up cards must alternate colour and descend)",
                    i + 1,
                    card_name(w[1]),
                    card_name(w[0])
                ));
            }
        }
        if up.is_empty() && !hidden.is_empty() {
            return Err(format!("column {} has face-down cards but no face-up card", i + 1));
        }
        for &c in hidden.iter().chain(up.iter()) {
            mark(c, &mut seen)?;
        }
        pile.nh = hidden.len() as u8;
        pile.hidden[..hidden.len()].copy_from_slice(&hidden);
        pile.nu = up.len() as u8;
        pile.up[..up.len()].copy_from_slice(&up);
    }

    let mut deck: Vec<Card> = Vec::new();
    for x in p.waste.iter().chain(p.stock.iter()) {
        let c = parse_card(x)?;
        if c == UNKNOWN {
            return Err("waste and stock cards must all be known (cycle through the stock once first)".into());
        }
        mark(c, &mut seen)?;
        deck.push(c);
    }
    if deck.len() > MAX_DECK {
        return Err("more than 24 cards in stock + waste".into());
    }
    s.deck[..deck.len()].copy_from_slice(&deck);
    s.dlen = deck.len() as u8;
    s.ptr = p.waste.len() as u8;

    let known = seen.iter().filter(|&&b| b).count();
    let slots = s.n_unknown();
    if known + slots != 52 {
        let missing: Vec<String> = (0..52u8).filter(|&c| !seen[c as usize]).map(card_name).collect();
        return Err(format!(
            "card count mismatch: {known} known cards + {slots} unknown face-down cards != 52 (unaccounted: {})",
            missing.join(" ")
        ));
    }
    Ok(s)
}

/// Inverse of `parse_position` (for generating example positions).
pub fn to_json(s: &State) -> PositionJson {
    let foundation = (0..4u8)
        .filter(|&su| s.found[su as usize] > 0)
        .map(|su| card_name(make(s.found[su as usize] - 1, su)))
        .collect();
    let tableau = s
        .piles
        .iter()
        .map(|p| {
            let hidden = if p.hidden().iter().all(|&c| c == UNKNOWN) {
                HiddenSpec::Count(p.nh)
            } else {
                HiddenSpec::Cards(p.hidden().iter().map(|&c| card_name(c)).collect())
            };
            PileJson { hidden, up: p.up().iter().map(|&c| card_name(c)).collect() }
        })
        .collect();
    let deck = &s.deck[..s.dlen as usize];
    PositionJson {
        foundation,
        tableau,
        waste: deck[..s.ptr as usize].iter().map(|&c| card_name(c)).collect(),
        stock: deck[s.ptr as usize..].iter().map(|&c| card_name(c)).collect(),
        time_ms: None,
        seed: None,
    }
}

fn plural(n: u32, w: &str) -> String {
    if n == 1 { format!("1 {w}") } else { format!("{n} {w}s") }
}

/// Expand internal moves into user actions (stock clicks + card moves).
pub fn describe_line(start: &State, line: &[Move]) -> Vec<Value> {
    let mut s = start.clone();
    let mut out = Vec::new();
    for &m in line {
        let mut action = match m {
            Move::DeckToFound { idx } | Move::DeckToPile { idx, .. } => {
                let clicks = s.clicks_to(idx).unwrap_or(0);
                let c = s.deck[idx as usize];
                if clicks > 0 {
                    // Does the click sequence pass through a redeal?
                    let mut q = s.ptr;
                    let mut redeals = 0;
                    for _ in 0..clicks {
                        if q == s.dlen {
                            redeals += 1;
                            q = 0;
                        } else {
                            q = (q + DRAW).min(s.dlen);
                        }
                    }
                    let extra = if redeals > 0 { " (turning the waste back over when the stock runs out)" } else { "" };
                    out.push(json!({
                        "type": "draw",
                        "times": clicks,
                        "text": format!("Click the stock {}{} until {} is on top of the waste", plural(clicks, "time"), extra, card_name(c)),
                    }));
                }
                let to = match m {
                    Move::DeckToPile { pile, .. } => format!("column {}", pile + 1),
                    _ => "foundation".to_string(),
                };
                json!({
                    "type": "move", "card": card_name(c), "from": "waste", "to": to,
                    "text": format!("Move {} from the waste to the {}", card_name(c), to),
                })
            }
            Move::PileToFound { pile } => {
                let c = s.piles[pile as usize].top().unwrap();
                json!({
                    "type": "move", "card": card_name(c), "from": format!("column {}", pile + 1), "to": "foundation",
                    "text": format!("Move {} from column {} to the foundation", card_name(c), pile + 1),
                })
            }
            Move::PileToPile { from, to, n } => {
                let p = &s.piles[from as usize];
                let cards: Vec<String> = p.up()[(p.nu - n) as usize..].iter().map(|&c| card_name(c)).collect();
                let text = if n == 1 {
                    format!("Move {} from column {} to column {}", cards[0], from + 1, to + 1)
                } else {
                    format!("Move {} (with the {} cards on it) from column {} to column {}", cards[0], n - 1, from + 1, to + 1)
                };
                json!({
                    "type": "move", "card": cards[0], "cards": cards,
                    "from": format!("column {}", from + 1), "to": format!("column {}", to + 1), "text": text,
                })
            }
            Move::FoundToPile { suit: su, pile } => {
                let c = make(s.found[su as usize] - 1, su);
                json!({
                    "type": "move", "card": card_name(c), "from": "foundation", "to": format!("column {}", pile + 1),
                    "text": format!("Move {} from the foundation back to column {}", card_name(c), pile + 1),
                })
            }
        };
        if let Some(f) = s.apply(m) {
            let obj = action.as_object_mut().unwrap();
            if f.card == UNKNOWN {
                obj.insert("flips".into(), json!({"column": f.pile + 1, "card": "??"}));
                let t = obj["text"].as_str().unwrap().to_string();
                obj.insert("text".into(), json!(format!("{t}, turning over the face-down card in column {}", f.pile + 1)));
            } else {
                obj.insert("flips".into(), json!({"column": f.pile + 1, "card": card_name(f.card)}));
                let t = obj["text"].as_str().unwrap().to_string();
                obj.insert("text".into(), json!(format!("{t}, turning over {} in column {}", card_name(f.card), f.pile + 1)));
            }
        }
        out.push(action);
    }
    out
}

fn candidate_json(root: &State, c: &Candidate) -> Value {
    let actions = describe_line(root, &c.path);
    json!({
        "win_probability": if c.value.is_nan() { Value::Null } else { json!(round4(c.value)) },
        "range": [round4(c.low), round4(c.high)],
        "exact": c.exact,
        "upper_bound": c.upper_bound.map(round4),
        "samples": c.samples,
        "flips_column": c.reveal_pile + 1,
        "moves": c.path.len(),
        "first_action": actions.first().cloned(),
    })
}

fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

pub fn decision_json(root: &State, d: &Decision, max_candidates: usize) -> Value {
    let actions = describe_line(root, &d.line);
    let after = match (d.mode.as_str(), d.reveal_pile) {
        (_, Some(p)) => format!("Play the whole line; it turns over the face-down card in column {}. Then ask again with that card filled in.", p + 1),
        ("solved", _) => "This line wins the game.".to_string(),
        _ => String::new(),
    };
    let num = |x: f64| if x.is_nan() { Value::Null } else { json!(round4(x)) };
    json!({
        "status": "ok",
        "mode": d.mode.as_str(),
        "win_probability": num(d.win_prob),
        "win_probability_range": [round4(d.win_prob_low), round4(d.win_prob_high)],
        "std_error": d.std_error.map(round4),
        "samples": d.samples,
        "unknown_cards": d.unknown_cards,
        "next_action": actions.first().cloned(),
        "line": actions,
        "after_line": after,
        "candidates": d.candidates.iter().take(max_candidates).map(|c| candidate_json(root, c)).collect::<Vec<_>>(),
        "candidates_total": d.candidates.len(),
        "positions_explored": d.closure_states,
        "elapsed_ms": (d.elapsed_ms * 10.0).round() / 10.0,
        "notes": d.notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_deal_roundtrip() {
        let mut perm = [0u8; 52];
        for i in 0..52 {
            perm[i] = i as u8;
        }
        crate::rng::Rng::new(3).shuffle(&mut perm);
        let s = State::deal(&perm);
        let j = to_json(&s);
        let t = parse_position(&j).unwrap();
        assert_eq!(s, t);
    }

    #[test]
    fn rejects_bad_counts() {
        let j: PositionJson = serde_json::from_str(r#"{"tableau":[{},{},{},{},{},{},{}]}"#).unwrap();
        assert!(parse_position(&j).is_err());
    }
}

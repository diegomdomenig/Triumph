//! Configurable scoring rules (the real game's formula is not public).

use serde::{Deserialize, Serialize};
use std::path::Path;

/// Scoring constants. Defaults:
/// * 1 point per cell placed;
/// * `points_per_line * L * L` for `L` lines cleared at once (10 per line x number of lines);
/// * the line score is multiplied by the combo multiplier `1 + combo_step * (streak - 1)`,
///   where `streak` counts consecutive clearing placements (a gap of fewer than
///   `combo_reset_after` non-clearing placements keeps the streak alive).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ScoreConfig {
    pub points_per_cell: u64,
    pub points_per_line: u64,
    /// If true, the line score is multiplied by the number of lines cleared at once.
    pub multi_line_bonus: bool,
    /// Multiplier increment per streak step (0 disables combos).
    pub combo_step: u64,
    /// The streak resets after this many consecutive placements without a clear.
    pub combo_reset_after: u32,
    /// Cap on the combo multiplier (0 = no cap).
    pub max_combo_multiplier: u64,
}

impl Default for ScoreConfig {
    fn default() -> Self {
        ScoreConfig {
            points_per_cell: 1,
            points_per_line: 10,
            multi_line_bonus: true,
            combo_step: 1,
            combo_reset_after: 3,
            max_combo_multiplier: 0,
        }
    }
}

/// Combo state carried between placements (and across trays).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Combo {
    /// Number of clearing placements in the current streak (0 = no streak).
    pub streak: u32,
    /// Placements without a clear since the last clear (always 0 when `streak == 0`).
    pub since_clear: u32,
}

impl Combo {
    /// Pack into a u64 for hashing.
    #[inline(always)]
    pub fn key(self) -> u64 {
        ((self.streak as u64) << 8) | self.since_clear as u64
    }
}

impl ScoreConfig {
    pub fn load(path: &Path) -> Result<ScoreConfig, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        toml::from_str(&s).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Combo multiplier for a streak (streak >= 1).
    #[inline(always)]
    pub fn multiplier(&self, streak: u32) -> u64 {
        let m = 1 + self.combo_step * (streak.max(1) as u64 - 1);
        if self.max_combo_multiplier > 0 {
            m.min(self.max_combo_multiplier)
        } else {
            m
        }
    }

    /// Points for placing a piece of `cells` cells that clears `lines` lines, and the new combo state.
    #[inline(always)]
    pub fn score(&self, cells: u32, lines: u32, combo: Combo) -> (u64, Combo) {
        let mut pts = cells as u64 * self.points_per_cell;
        if lines > 0 {
            let streak = combo.streak + 1;
            let l = lines as u64;
            let base = self.points_per_line * l * if self.multi_line_bonus { l } else { 1 };
            pts += base * self.multiplier(streak);
            (pts, Combo { streak, since_clear: 0 })
        } else if combo.streak > 0 {
            let since = combo.since_clear + 1;
            if since >= self.combo_reset_after {
                (pts, Combo::default())
            } else {
                (pts, Combo { streak: combo.streak, since_clear: since })
            }
        } else {
            (pts, Combo::default())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_scoring() {
        let s = ScoreConfig::default();
        let c0 = Combo::default();
        assert_eq!(s.score(4, 0, c0), (4, c0));
        // one line: 3 cells + 10
        let (p, c1) = s.score(3, 1, c0);
        assert_eq!(p, 13);
        assert_eq!(c1, Combo { streak: 1, since_clear: 0 });
        // two lines at once in streak 2: 2 cells + 10*2*2 * 2
        let (p, c2) = s.score(2, 2, c1);
        assert_eq!(p, 2 + 40 * 2);
        assert_eq!(c2.streak, 2);
    }

    #[test]
    fn combo_survives_short_gaps_and_resets() {
        let s = ScoreConfig::default(); // reset after 3
        let (_, c) = s.score(1, 1, Combo::default());
        let (_, c) = s.score(1, 1, c); // streak 2
        let (_, c) = s.score(1, 0, c);
        assert_eq!(c, Combo { streak: 2, since_clear: 1 });
        let (_, c) = s.score(1, 0, c);
        assert_eq!(c, Combo { streak: 2, since_clear: 2 });
        // A clear now continues the streak at x3.
        let (p, c3) = s.score(1, 1, c);
        assert_eq!(p, 1 + 10 * 3);
        assert_eq!(c3.streak, 3);
        // Third consecutive miss resets.
        let (_, c) = s.score(1, 0, c);
        assert_eq!(c, Combo::default());
        let (p, c) = s.score(1, 1, c);
        assert_eq!(p, 11);
        assert_eq!(c.streak, 1);
    }

    #[test]
    fn caps_and_options() {
        let s = ScoreConfig {
            multi_line_bonus: false,
            max_combo_multiplier: 2,
            ..Default::default()
        };
        let c = Combo { streak: 9, since_clear: 0 };
        assert_eq!(s.score(0, 3, c).0, 10 * 3 * 2);
        let s = ScoreConfig { combo_step: 0, ..Default::default() };
        assert_eq!(s.score(0, 1, c).0, 10);
    }

    #[test]
    fn toml_partial() {
        let s: ScoreConfig = toml::from_str("points_per_line = 20").unwrap();
        assert_eq!(s.points_per_line, 20);
        assert_eq!(s.points_per_cell, 1);
    }
}

//! Self-play: a model of the full game (spawn model + physics with corner noise) for
//! benchmarking and tuning the solver.

use crate::board::Board;
use crate::geometry::Geometry;
use crate::physics::{simulate, Rects, SimOptions};
use crate::rng::Rng;
use crate::solver::{Situation, Solver};
use crate::spawn::{hp_for_turn, random_row};
use serde::Serialize;

#[derive(Clone, Debug)]
pub struct GameState {
    pub board: Board,
    pub launch_x: f64,
    /// Current turn; the player fires `turn` balls.
    pub turn: u32,
    pub score: u64,
}

impl GameState {
    pub fn new(g: &Geometry, rng: &mut Rng) -> Self {
        let mut board = Board::default();
        board.shift_and_spawn(random_row(rng, hp_for_turn(1)));
        GameState { board, launch_x: (g.left + g.right) / 2.0, turn: 1, score: 0 }
    }

    pub fn situation(&self) -> Situation {
        Situation { board: self.board, launch_x: self.launch_x, balls: self.turn, turn: self.turn }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct GameResult {
    pub score: u64,
    pub turns: u32,
    pub truncated_volleys: u32,
}

/// Play one game with the solver; physics noise and spawns come from `seed`.
/// `hp_scale` multiplies spawned hp (a harder game, for stress-testing policies).
pub fn play(g: &Geometry, solver: &Solver, seed: u64, max_turns: u32, physics_noise_deg: f64, hp_scale: f64, verbose: bool) -> GameResult {
    let mut rng = Rng::new(seed);
    let mut spawn_rng = rng.split();
    let mut phys_rng = rng.split();
    let rects = Rects::new(g);
    let mut st = GameState::new(g, &mut spawn_rng);
    let mut truncated = 0;
    loop {
        let d = solver.solve(&st.situation());
        let opt = SimOptions { t_offset: 0.0, corner_noise_deg: physics_noise_deg };
        let o = simulate(g, &rects, &st.board, st.launch_x, st.turn, d.angle, opt, Some(&mut phys_rng), None);
        if o.truncated {
            truncated += 1;
        }
        st.score += o.damage;
        if verbose {
            eprintln!(
                "turn {:3} balls {:3} angle {:7.2} damage {:5} score {:7} blocks {:2}",
                st.turn, st.turn, d.angle, o.damage, st.score, o.board.count()
            );
        }
        if o.board.deadly() || st.turn >= max_turns {
            return GameResult { score: st.score, turns: st.turn, truncated_volleys: truncated };
        }
        st.board = o.board;
        let hp = ((hp_for_turn(st.turn + 1) as f64 * hp_scale).round() as u32).max(1);
        st.board.shift_and_spawn(random_row(&mut spawn_rng, hp));
        st.launch_x = o.land_x;
        st.turn += 1;
    }
}

//! Block Blast engine and bot.
//!
//! * [`board`]: u64 bitboard, line clearing.
//! * [`piece`]: fixed polyominoes loaded from a TOML data file.
//! * [`scoring`], [`game`]: rules and game state.
//! * [`generator`]: seeded piece generators (uniform, weighted, adaptive).
//! * [`eval`]: evaluation function (weighted features).
//! * [`search`]: exhaustive tray search (Stage 1).
//! * [`lookahead`]: Monte Carlo expectimax over future trays (Stage 4).
//! * [`bot`], [`sim`]: bots and the parallel simulator.
//! * [`cmaes`], [`tune`]: weight tuning (Stage 3).
//! * [`solve`]: one-shot solver for a given board and tray.

#![allow(clippy::needless_range_loop)]

pub mod board;
pub mod bot;
pub mod cmaes;
pub mod eval;
pub mod feasible;
pub mod game;
pub mod generator;
pub mod lookahead;
pub mod piece;
pub mod reference;
pub mod rng;
pub mod scoring;
pub mod search;
pub mod sim;
pub mod solve;
pub mod tune;

pub use board::Board;
pub use bot::{Bot, BotKind, BotSpec, Context, GreedyBot, SearchBot};
pub use eval::{EvalWeights, Evaluator};
pub use game::{GameState, Placement};
pub use generator::{GeneratorKind, PieceGenerator};
pub use piece::{Piece, PieceId, PieceSet};
pub use scoring::{Combo, ScoreConfig};
pub use search::{Line, SearchOutput, TraySearch};

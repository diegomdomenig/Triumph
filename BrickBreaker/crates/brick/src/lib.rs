//! BrickBreaker bot: physics engine calibrated to the real game, spawn model, and an angle
//! solver that maximises expected score.

pub mod board;
pub mod eval;
pub mod game;
pub mod geometry;
pub mod physics;
pub mod rng;
pub mod solver;
pub mod spawn;

pub use board::{Board, Position};
pub use geometry::Geometry;

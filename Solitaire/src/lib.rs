//! Klondike solitaire bot: draw 3, unlimited redeals, maximising the probability of winning
//! when the stock is known and face-down tableau cards may be partly unknown.

pub mod bot;
pub mod card;
pub mod closure;
pub mod exact;
pub mod position;
pub mod rng;
pub mod solver;
pub mod state;

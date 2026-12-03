//! Gatekeeper Pix traffic simulator: a seeded world of customers, payees and
//! fraudsters that produces labeled Pix transactions.

pub mod behavior;
pub mod export;
pub mod generator;
pub mod gui;
pub mod live;
pub mod mix;
pub mod model;
pub mod scenarios;
pub mod stats;
pub mod world;

/// Seeded RNG used everywhere: same seed, same output.
pub type SimRng = rand_chacha::ChaCha8Rng;

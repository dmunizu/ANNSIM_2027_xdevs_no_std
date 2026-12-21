#![no_std]
#![forbid(unsafe_code)]
//! DEVS models for the ANNSIM 2027 uBLOOM demonstration.
//!
//! The models themselves are backend-agnostic, and the binary crate that runs the simulation picks the
//! backend.

pub mod alert;
pub mod forecast;
pub mod system;
pub mod transmission_delay;
pub mod units;

pub use system::ForecastSystem;
pub use transmission_delay::TransmissionDelay;

/// Number of forecast horizons produced by the model. Alert events carry an
/// index in `0..OUT_DIM`.
pub use ubloom_model::OUT_DIM;

/// Number of input features in one model window.
pub use ubloom_model::FEATURES;

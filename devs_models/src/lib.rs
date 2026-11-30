#![no_std]
#![forbid(unsafe_code)]
//! DEVS models for the ANNSIM 2027 uBLOOM demonstration.
//!
//! The models themselves are backend-agnostic, and the binary crate that runs the simulation picks the
//! backend.

pub mod alert;
pub mod forecast;
pub mod system;
pub mod units;

pub use system::ForecastSystem;

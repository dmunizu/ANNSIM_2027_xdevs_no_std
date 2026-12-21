#![forbid(unsafe_code)]
//! Hosted DEVS models and applications for the ANNSIM 2027 uBLOOM demonstration
//! that require `std`.
//!
//! These components are shared by hosted tools and can use the standard library
//! and external crates unavailable on embedded targets.

pub mod synthetic;
pub mod system;
pub mod viewer;

pub use synthetic::{GeneratorConfig, Scenario, SyntheticWindowGenerator, decode_window};
pub use system::HostSystem;
#[cfg(feature = "top")]
pub use system::{HostSystemOutputEnum, HostSystemReceiver, HostSystemSender};

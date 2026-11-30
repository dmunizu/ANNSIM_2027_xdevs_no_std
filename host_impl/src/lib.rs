//! Hosted uBLOOM DEVS demo.
//!
//! The portable `devs-models` crate supplies the forecaster, unit converter and
//! alert model. This crate adds the synthetic window generator, the final
//! hosted coupled model, and the MQTT transport used by the host binary.

pub mod mqtt;
pub mod synthetic;
pub mod system;

pub use synthetic::{GeneratorConfig, Scenario, SyntheticWindowGenerator};
pub use system::{HostSystem, HostSystemOutputEnum, HostSystemReceiver, HostSystemSender};

pub const TOPIC_ROOT: &str = "annsim_2027_xdevs";
pub const TOPIC_FORECASTS: &str = "annsim_2027_xdevs/forecasts";
pub const TOPIC_ALERTS: &str = "annsim_2027_xdevs/alerts";
pub const TOPIC_THRESHOLD: &str = "annsim_2027_xdevs/threshold";

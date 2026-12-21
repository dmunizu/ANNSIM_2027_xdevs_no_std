//! Hosted uBLOOM DEVS demo.
//!
//! The `std_sim` crate supplies the synthetic window generator and the hosted
//! coupled model. This crate adds the MQTT transport used by the host binary.

pub mod mqtt;

pub use std_sim::{HostSystem, HostSystemOutputEnum, HostSystemReceiver, HostSystemSender};

pub const TOPIC_ROOT: &str = "annsim_2027_xdevs";
pub const TOPIC_FORECASTS: &str = "annsim_2027_xdevs/forecasts";
pub const TOPIC_ALERTS: &str = "annsim_2027_xdevs/alerts";
pub const TOPIC_THRESHOLD: &str = "annsim_2027_xdevs/threshold";

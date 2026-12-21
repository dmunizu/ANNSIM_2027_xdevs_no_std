//! Hosted coupled DEVS model: synthetic generator plus the shared forecast system.

use devs_models::ForecastSystem;
use devs_models::system::ForecastOutput;
use xdevs::prelude::*;

use crate::{GeneratorConfig, SyntheticWindowGenerator};

/// Coupled model executed by the hosted runner and standalone simulation.
#[xdevs::coupled]
pub struct HostSystem {
    generator: SyntheticWindowGenerator,
    forecast_system: ForecastSystem,
}

impl HostSystem {
    /// The alert threshold starts at `f32::MAX`; it is set through the threshold input.
    pub fn new(config: GeneratorConfig) -> Self {
        Self::build(
            SyntheticWindowGenerator::new(config),
            ForecastSystem::new(f32::MAX),
        )
    }
}

#[cfg_attr(
    feature = "top",
    xdevs::rt_engine(in_channel_size = 2, out_channel_size = 5)
)]
impl Component for HostSystem {
    type Kind = CoupledKind;
    type Input = Port<f32, 1>;
    type Output = ForecastOutput;
}

impl Coupled for HostSystem {
    fn eic(from: &Self::Input, to: &mut ComponentsInput<Self>) {
        couple(from, &mut to.forecast_system.threshold).unwrap();
    }

    fn ic(from: &ComponentsOutput<Self>, to: &mut ComponentsInput<Self>) {
        couple(&from.generator, &mut to.forecast_system.window).unwrap();
    }

    fn eoc(from: &ComponentsOutput<Self>, to: &mut Self::Output) {
        couple(&from.forecast_system.forecast, &mut to.forecast).unwrap();
        couple(&from.forecast_system.alerts, &mut to.alerts).unwrap();
    }
}

//! Coupled DEVS model that wires the `Forecaster` atomic model to the unit
//! converter and the `ThresholdAlert` atomic model.

use crate::{alert::*, forecast::*, units::*};
use ubloom_model::OUT_DIM;
use xdevs::prelude::*;

/// Mean of the phycocyanin training series, in µg/L.
const PHYCOCYANIN_MEAN_UG_L: f32 = 4.92706;
/// Standard deviation of the phycocyanin training series, in µg/L.
const PHYCOCYANIN_STD_UG_L: f32 = 3.25677;

#[derive(xdevs::Bag)]
pub struct ForecastInput {
    /// A complete feature window for the forecaster.
    window: Port<Window, 1>,
    /// A new alert threshold, in the target physical unit.
    threshold: Port<f32, 1>,
}

#[derive(xdevs::Bag)]
pub struct ForecastOutput {
    forecast: Port<Physical, 1>,
    alerts: [Port<bool, 1>; OUT_DIM],
}

#[xdevs::coupled]
pub struct ForecastSystem {
    forecaster: Forecaster,
    units: SigmaToUnits,
    alert: ThresholdAlert,
}

impl ForecastSystem {
    /// `threshold`, `mean` and `std` are all in the target physical unit.
    pub fn new(threshold: f32) -> Self {
        Self::build(
            Forecaster::new(),
            SigmaToUnits::new(PHYCOCYANIN_MEAN_UG_L, PHYCOCYANIN_STD_UG_L),
            ThresholdAlert::new(threshold),
        )
    }
}

// RtEngine attributes change depending on the target.
#[cfg_attr(
    feature = "embassy",
    xdevs::rt_engine(in_channel_size = 2, out_channel_size = 5, max_out_subs = 2)
)]
#[cfg_attr(
    all(feature = "tokio", not(feature = "embassy")),
    xdevs::rt_engine(in_channel_size = 2, out_channel_size = 5)
)]
impl Component for ForecastSystem {
    type Kind = CoupledKind;
    type Input = ForecastInput;
    type Output = ForecastOutput;
}

impl Coupled for ForecastSystem {
    fn eic(from: &Self::Input, to: &mut ComponentsInput<Self>) {
        couple(&from.window, &mut to.forecaster).unwrap();
        couple(&from.threshold, &mut to.alert.threshold).unwrap();
    }
    fn ic(from: &ComponentsOutput<Self>, to: &mut ComponentsInput<Self>) {
        couple(&from.forecaster, &mut to.units).unwrap();
        couple(&from.units, &mut to.alert.forecast).unwrap();
    }
    fn eoc(from: &ComponentsOutput<Self>, to: &mut Self::Output) {
        couple(&from.units, &mut to.forecast).unwrap();
        couple(&from.alert, &mut to.alerts).unwrap();
    }
}

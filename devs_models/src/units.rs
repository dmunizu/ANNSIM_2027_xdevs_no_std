//! Standard-score to physical-unit conversion.
//!
//! The LSTM predicts values in standard deviations of the training series.
//! This atomic DEVS model maps each horizon to physical units using the mean
//! and standard deviation supplied when it is created. The unit itself
//! (µg/L, °C, ...) is whatever unit those parameters are expressed in; no unit
//! is hard-coded here.
//!
//! This is the inverse of the training standardization only:
//! `x = mean + sigma * std`. `XMIN`/`XMAX` belong to the input register's
//! min-max encoding and are not part of the model output, so they do not
//! appear here.

use crate::forecast::Forecast;
use ubloom_model::OUT_DIM;
use xdevs::{Duration, prelude::*};

/// One physical value per horizon, in the unit defined by the model parameters.
pub type Physical = [f32; OUT_DIM];

/// Converts one standard score to the target physical unit.
#[inline]
pub fn standard_to_physical(mean: f32, std: f32, sigma: f32) -> f32 {
    mean + sigma * std
}

/// Converts standard-score forecasts to physical units.
///
/// `mean` and `std` are the training statistics of the forecast series, in the
/// target unit. Passive until the first forecast arrives; each forecast
/// produces one physical-value vector.
pub struct SigmaToUnits {
    mean: f32,
    std: f32,
    values: Physical,
    sigma: Duration,
}

impl SigmaToUnits {
    /// `mean` and `std` are in the target unit, e.g. µg/L for phycocyanin.
    pub fn new(mean: f32, std: f32) -> Self {
        Self {
            mean,
            std,
            values: [0.0; OUT_DIM],
            sigma: Duration::MAX,
        }
    }
}

impl Component for SigmaToUnits {
    type Kind = AtomicKind;
    type Input = Port<Forecast, 1>;
    type Output = Port<Physical, 1>;
}

impl Atomic for SigmaToUnits {
    fn delta_int(&mut self) {
        self.sigma = Duration::MAX;
    }

    fn lambda(&self, output: &mut Self::Output) {
        output.add_value(self.values).unwrap();
    }

    fn ta(&self) -> Duration {
        self.sigma
    }

    fn delta_ext(&mut self, elapsed: Duration, input: &Self::Input) {
        self.sigma -= elapsed;
        if let Some(&forecast) = input.last() {
            for (value, sigma) in self.values.iter_mut().zip(forecast.iter()) {
                *value = standard_to_physical(self.mean, self.std, *sigma);
            }
            self.sigma = Duration::ZERO;
        }
    }
}

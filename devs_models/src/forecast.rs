//! LSTM-based bloom forecaster.
//!
//! One event in, one forecast out. The input port carries a complete feature
//! window: 30 four-day blocks (120 days) x 3 sensors (month, temperature and
//! phycocyanin). The model answers with four forecast horizons, spaced 4 days
//! apart (16, 20, 24, 28 days) in standard deviations of the training series.

use ubloom_model::{FEATURES, OUT_DIM, predict};
use xdevs::{Duration, prelude::*};

/// Applies the LSTM to each window it receives.
///
/// Passive until the first window arrives. Each window produces one forecast.
pub struct Forecaster {
    /// One forecast value for every 4-day horizon, in standard deviations of
    /// the phycocyanin training series.
    forecast: [f32; OUT_DIM],
    sigma: Duration,
}

impl Forecaster {
    pub fn new() -> Self {
        Self {
            forecast: [0.0; OUT_DIM],
            sigma: Duration::MAX,
        }
    }
}

impl Default for Forecaster {
    fn default() -> Self {
        Self::new()
    }
}

impl Component for Forecaster {
    type Kind = AtomicKind;
    type Input = Port<[i8; FEATURES], 1>;
    type Output = Port<[f32; OUT_DIM], 1>;
}

impl Atomic for Forecaster {
    fn delta_int(&mut self) {
        self.sigma = Duration::MAX;
    }

    fn lambda(&self, output: &mut Self::Output) {
        output.add_value(self.forecast).unwrap();
    }

    fn ta(&self) -> Duration {
        self.sigma
    }

    fn delta_ext(&mut self, elapsed: Duration, input: &Self::Input) {
        self.sigma -= elapsed;
        if let Some(&window) = input.last() {
            self.forecast = predict(&window);
            self.sigma = Duration::ZERO;
        }
    }
}

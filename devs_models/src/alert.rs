//! Bloom alert model.
//!
//! The alert model is a simple atomic DEVS model that reports when a forecast
//! horizon crosses its threshold. It receives physical values and threshold
//! updates, compares every horizon against the current threshold, and emits
//! `true` on the transition into alert and `false` on the transition out of it.
//! A horizon that stays on the same side of the threshold produces no output.

use crate::units::Physical;
use ubloom_model::OUT_DIM;
use xdevs::{Duration, prelude::*};

/// Input ports of the alert model.
#[derive(xdevs::Bag)]
pub struct ThresholdAlertInput {
    /// The converted forecast values.
    pub forecast: Port<Physical, 1>,
    /// A new threshold, in the same unit as the forecast values.
    pub threshold: Port<f32, 1>,
}

/// Reports threshold crossings of the forecast horizons.
pub struct ThresholdAlert {
    /// Outputs queued for the next `lambda`.
    alerts: [Option<bool>; OUT_DIM],
    /// Level of every horizon as of the last processed forecast.
    level: [bool; OUT_DIM],
    /// Last forecast, retained so a threshold change can re-evaluate it.
    last_forecast: Option<Physical>,
    threshold: f32,
    sigma: Duration,
}

impl ThresholdAlert {
    /// `threshold` is in the same unit as the physical forecast values and is
    /// the same for all horizons.
    pub fn new(threshold: f32) -> Self {
        Self {
            alerts: [None; OUT_DIM],
            level: [false; OUT_DIM],
            last_forecast: None,
            threshold,
            sigma: Duration::MAX,
        }
    }

    /// Compares every horizon against the current threshold and queues any
    /// level changes for the next `lambda`.
    fn update_levels(&mut self, forecast: &Physical) {
        for ((&value, level), alert) in forecast
            .iter()
            .zip(self.level.iter_mut())
            .zip(self.alerts.iter_mut())
        {
            let raised = value > self.threshold;
            if raised != *level {
                *level = raised;
                *alert = Some(raised);
                self.sigma = Duration::ZERO; // send alert on the next `lambda`
            }
        }
    }
}

impl Component for ThresholdAlert {
    type Kind = AtomicKind;
    type Input = ThresholdAlertInput;
    type Output = [Port<bool, 1>; OUT_DIM];
}

impl Atomic for ThresholdAlert {
    fn delta_int(&mut self) {
        self.alerts = [None; OUT_DIM];
        self.sigma = Duration::MAX;
    }

    fn lambda(&self, output: &mut Self::Output) {
        for (&alert, output) in self.alerts.iter().zip(output.iter_mut()) {
            if let Some(alert) = alert {
                output.add_value(alert).unwrap();
            }
        }
    }

    fn ta(&self) -> Duration {
        self.sigma
    }

    fn delta_ext(&mut self, _: Duration, input: &Self::Input) {
        self.sigma = Duration::MAX;

        let threshold_changed = if let Some(&threshold) = input.threshold.last() {
            self.threshold = threshold;
            true
        } else {
            false
        };

        let forecast = if let Some(&forecast) = input.forecast.last() {
            self.last_forecast = Some(forecast);
            Some(forecast)
        } else {
            self.last_forecast
        };

        if (threshold_changed || input.forecast.last().is_some())
            && let Some(forecast) = forecast
        {
            self.update_levels(&forecast);
        }
    }
}

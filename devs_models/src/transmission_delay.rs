//! Generic atomic DEVS model that delays a bag of events before forwarding it.

use xdevs::{Duration, prelude::*};

/// Atomic model that delays any bag of events before forwarding it.
pub struct TransmissionDelay<B: Bag> {
    delay: Duration,
    pending: B,
    sigma: Duration,
}

impl<B: Bag> TransmissionDelay<B> {
    pub fn new(delay: Duration) -> Self {
        Self {
            delay,
            pending: B::build(),
            sigma: Duration::MAX,
        }
    }
}

impl<B: Bag> Component for TransmissionDelay<B> {
    type Kind = AtomicKind;
    type Input = B;
    type Output = B;
}

impl<B: Bag> Atomic for TransmissionDelay<B> {
    fn delta_int(&mut self) {
        self.pending.clear();
        self.sigma = Duration::MAX;
    }

    fn lambda(&self, output: &mut Self::Output) {
        if !self.pending.is_empty() {
            output
                .add_values(self.pending.get_values())
                .unwrap_or_else(|_| panic!("delay output bag full"));
        }
    }

    fn ta(&self) -> Duration {
        self.sigma
    }

    fn delta_ext(&mut self, _: Duration, input: &Self::Input) {
        self.sigma = Duration::MAX;
        if !input.is_empty() {
            self.pending
                .add_values(input.get_values())
                .unwrap_or_else(|_| panic!("delay pending bag full"));
            self.sigma = self.delay;
        }
    }
}

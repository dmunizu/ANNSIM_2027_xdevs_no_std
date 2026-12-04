//! Synthetic uBLOOM input windows for the hosted demo.
//!
//! This is a hosted-only DEVS generator. It intentionally uses `std` and the
//! `rand` crate, because it exists to exercise the portable models without the
//! Python sender; it is not part of the embedded model library.

use rand::{RngExt, SeedableRng, rngs::StdRng};
use xdevs::{Duration, prelude::*};

use devs_models::FEATURES;

const BLOCK_DAYS: u32 = 4;
const WINDOW_BLOCKS: usize = 30;
const WINDOW_LEN: usize = WINDOW_BLOCKS * 3;

const TIMELINE_YEAR: i32 = 2010;
const TIMELINE_START: u32 = 0; // day offset from 2010-01-01

const TEMP_BY_MONTH: [f64; 12] = [
    5.0, 4.0, 6.0, 10.0, 15.0, 19.0, 22.0, 23.0, 20.0, 16.0, 11.0, 7.0,
];
const PHYCO_BY_MONTH: [f64; 12] = [
    6.0, 6.0, 5.0, 5.0, 4.5, 5.0, 6.0, 10.0, 16.0, 12.0, 5.0, 6.5,
];
const TEMP_MIN: f64 = 5.0;
const TEMP_MAX: f64 = 25.0;
const PHYCO_MIN: f64 = 0.1;
const PHYCO_MAX: f64 = 30.0;

// Normalisation and input quantisation of the trained uBLOOM model.
const MEAN: [f64; 3] = [6.52718, 15.07513, 4.92706];
const STD: [f64; 3] = [3.20832, 5.36938, 3.25677];
const MODEL_SCALE: f64 = 0.05307948961853981;
const MODEL_ZP: i32 = -92;

/// Starting season for the synthetic timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scenario {
    Spring,
    SummerBloom,
    Autumn,
    Winter,
    Year,
}

impl Scenario {
    pub const ALL: [Scenario; 5] = [
        Scenario::Spring,
        Scenario::SummerBloom,
        Scenario::Autumn,
        Scenario::Winter,
        Scenario::Year,
    ];

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "spring" => Some(Self::Spring),
            "summer_bloom" => Some(Self::SummerBloom),
            "autumn" => Some(Self::Autumn),
            "winter" => Some(Self::Winter),
            "year" => Some(Self::Year),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Spring => "spring",
            Self::SummerBloom => "summer_bloom",
            Self::Autumn => "autumn",
            Self::Winter => "winter",
            Self::Year => "year",
        }
    }

    const fn start_month(self) -> u32 {
        match self {
            Self::Spring => 3,
            Self::SummerBloom => 5,
            Self::Autumn => 9,
            Self::Winter => 1,
            Self::Year => 1,
        }
    }
}

/// Configuration for the hosted synthetic generator.
#[derive(Clone, Copy, Debug)]
pub struct GeneratorConfig {
    pub seed: u64,
    pub scenario: Scenario,
    pub step_days: u32,
    /// Number of windows to emit. `None` means run forever.
    pub windows: Option<usize>,
    /// Model-time spacing between windows. Zero emits them back-to-back.
    pub period: Duration,
}

impl Default for GeneratorConfig {
    fn default() -> Self {
        Self {
            seed: 7,
            scenario: Scenario::SummerBloom,
            step_days: 28,
            windows: Some(12),
            period: Duration::from_millis(1000),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Block {
    month: u32,
    temp: f64,
    phyco: f64,
}

/// Stateful seasonal timeline. Blocks are cached so successive windows are O(1).
struct SyntheticTimeline {
    rng: StdRng,
    temp_walk: f64,
    phyco_walk: f64,
    blocks: Vec<Block>,
}

impl SyntheticTimeline {
    fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            temp_walk: 0.0,
            phyco_walk: 0.0,
            blocks: Vec::new(),
        }
    }

    fn ensure(&mut self, count: usize) {
        while self.blocks.len() < count {
            let index = self.blocks.len();
            let day = TIMELINE_START + (index as u32) * BLOCK_DAYS;
            let (month, day_of_year) = date_for_day(day);
            let position = (day_of_year as f64 - 15.0) / 30.44;

            self.temp_walk = 0.9 * self.temp_walk + self.gauss(0.45);
            let temp =
                (interp_month(&TEMP_BY_MONTH, position) + self.temp_walk).clamp(TEMP_MIN, TEMP_MAX);

            self.phyco_walk = 0.85 * self.phyco_walk + self.gauss(0.35);
            let phyco = (interp_month(&PHYCO_BY_MONTH, position) + self.phyco_walk)
                .clamp(PHYCO_MIN, PHYCO_MAX);

            self.blocks.push(Block { month, temp, phyco });
        }
    }

    fn window(&mut self, start_block: usize) -> [Block; WINDOW_BLOCKS] {
        self.ensure(start_block + WINDOW_BLOCKS);
        let mut window = [Block {
            month: 1,
            temp: 0.0,
            phyco: 0.0,
        }; WINDOW_BLOCKS];
        window.copy_from_slice(&self.blocks[start_block..start_block + WINDOW_BLOCKS]);
        window
    }

    /// Standard normal sample using Box-Muller.
    fn gauss(&mut self, sigma: f64) -> f64 {
        let u1 = self.rng.random::<f64>().max(f64::MIN_POSITIVE);
        let u2 = self.rng.random::<f64>();
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos() * sigma
    }
}

/// Atomic DEVS model that emits precomputed windows on its own schedule.
pub struct SyntheticWindowGenerator {
    timeline: SyntheticTimeline,
    config: GeneratorConfig,
    start_block: usize,
    step_blocks: usize,
    remaining: Option<usize>,
    current: [i8; FEATURES],
    sigma: Duration,
}

impl SyntheticWindowGenerator {
    pub fn new(config: GeneratorConfig) -> Self {
        let step_blocks = step_blocks(config.step_days);
        let start_block = start_block_for(config.scenario);
        let mut timeline = SyntheticTimeline::new(config.seed);
        let current = if config.windows == Some(0) {
            [0; WINDOW_LEN]
        } else {
            encode_window(&timeline.window(start_block))
        };
        let sigma = if config.windows == Some(0) {
            Duration::MAX
        } else {
            Duration::ZERO
        };

        Self {
            timeline,
            config,
            start_block,
            step_blocks,
            remaining: config.windows,
            current,
            sigma,
        }
    }
}

impl Component for SyntheticWindowGenerator {
    type Kind = AtomicKind;
    type Input = ();
    type Output = Port<[i8; FEATURES], 1>;
}

impl Atomic for SyntheticWindowGenerator {
    fn delta_int(&mut self) {
        if let Some(remaining) = self.remaining {
            if remaining == 0 {
                self.sigma = Duration::MAX;
                return;
            }
            self.remaining = Some(remaining - 1);
            if remaining == 1 {
                self.sigma = Duration::MAX;
                return;
            }
        }

        self.start_block += self.step_blocks;
        self.current = encode_window(&self.timeline.window(self.start_block));
        self.sigma = self.config.period;
    }

    fn delta_ext(&mut self, _: Duration, _: &Self::Input) {
        self.sigma = Duration::MAX;
    }

    fn lambda(&self, output: &mut Self::Output) {
        output.add_value(self.current).unwrap();
    }

    fn ta(&self) -> Duration {
        self.sigma
    }
}

fn step_blocks(step_days: u32) -> usize {
    (python_round(step_days as f64 / BLOCK_DAYS as f64) as usize).max(1)
}

fn start_block_for(scenario: Scenario) -> usize {
    let days = days_before_month(TIMELINE_YEAR, scenario.start_month());
    days.div_ceil(BLOCK_DAYS) as usize
}

fn date_for_day(mut day: u32) -> (u32, u32) {
    let mut year = TIMELINE_YEAR;
    loop {
        let days = if is_leap(year) { 366 } else { 365 };
        if day < days {
            break;
        }
        day -= days;
        year += 1;
    }

    let day_of_year = day + 1;
    let mut month = 1;
    loop {
        let days = days_in_month(year, month);
        if day < days {
            break;
        }
        day -= days;
        month += 1;
    }

    (month, day_of_year)
}

fn days_before_month(year: i32, month: u32) -> u32 {
    (1..month).map(|month| days_in_month(year, month)).sum()
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap(year) => 29,
        2 => 28,
        _ => 0,
    }
}

fn is_leap(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn interp_month(table: &[f64; 12], month_position: f64) -> f64 {
    let position = month_position.rem_euclid(12.0);
    let index = position as usize;
    let fraction = position - index as f64;
    table[index] * (1.0 - fraction) + table[(index + 1) % 12] * fraction
}

fn encode_window(blocks: &[Block; WINDOW_BLOCKS]) -> [i8; FEATURES] {
    let mut window = [0i8; WINDOW_LEN];
    for (timestep, block) in blocks.iter().enumerate() {
        let values = [block.month as f64, block.temp, block.phyco];
        for (sensor, value) in values.iter().enumerate() {
            let z = (*value - MEAN[sensor]) / STD[sensor];
            let code = python_round(z / MODEL_SCALE) as i32 + MODEL_ZP;
            window[timestep * 3 + sensor] = code.clamp(-128, 127) as i8;
        }
    }
    window
}

/// Python's `round`: ties go to the nearest even integer.
fn python_round(value: f64) -> f64 {
    let floor = value.floor();
    let remainder = value - floor;
    if remainder < 0.5 {
        floor
    } else if remainder > 0.5 {
        floor + 1.0
    } else if (floor as i64) % 2 == 0 {
        floor
    } else {
        floor + 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_produces_the_same_window() {
        let mut first = SyntheticTimeline::new(7);
        let mut second = SyntheticTimeline::new(7);
        assert_eq!(first.window(30), second.window(30));
    }

    #[test]
    fn different_seeds_produce_different_windows() {
        let mut first = SyntheticTimeline::new(7);
        let mut second = SyntheticTimeline::new(8);
        assert_ne!(first.window(30), second.window(30));
    }

    #[test]
    fn encoded_codes_stay_in_int8_range() {
        let mut timeline = SyntheticTimeline::new(7);
        for start in [0, 30, 60, 120] {
            let window = encode_window(&timeline.window(start));
            assert!(
                window
                    .iter()
                    .all(|&value| (-128..=127).contains(&(value as i16)))
            );
        }
    }
}

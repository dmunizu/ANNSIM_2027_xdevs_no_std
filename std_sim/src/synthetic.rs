//! Synthetic uBLOOM input windows for hosted simulations.
//!
//! This is a hosted-only DEVS generator.

use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use time::{Date, Month};
use xdevs::{Duration, prelude::*};

use devs_models::FEATURES;

const BLOCK_DAYS: u32 = 4;
pub const SENSORS: usize = 3;
pub const WINDOW_BLOCKS: usize = FEATURES / SENSORS;
const TIMELINE_YEAR: i32 = 2010;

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
        Self::ALL
            .into_iter()
            .find(|scenario| scenario.as_str() == value)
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

    const fn start_month(self) -> Month {
        match self {
            Self::Spring => Month::March,
            Self::SummerBloom => Month::May,
            Self::Autumn => Month::September,
            Self::Winter | Self::Year => Month::January,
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
            seed: rand::random(),
            scenario: Scenario::Year,
            step_days: 28,
            windows: None,
            period: Duration::from_millis(2000),
        }
    }
}

#[derive(Clone, Copy, Debug)]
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

    /// Extend the cached timeline until it contains at least `count` blocks.
    fn ensure(&mut self, count: usize) {
        let start = timeline_start();
        while self.blocks.len() < count {
            let index = self.blocks.len();
            let date = start + time::Duration::days(index as i64 * BLOCK_DAYS as i64);
            let month = date.month() as u32;
            let day_of_year = date.ordinal() as u32;
            let position = (day_of_year as f64 - 15.0) / 30.44;

            let temp_noise: f64 = StandardNormal.sample(&mut self.rng);
            self.temp_walk = 0.9 * self.temp_walk + temp_noise * 0.45;
            let temp =
                (interp_month(&TEMP_BY_MONTH, position) + self.temp_walk).clamp(TEMP_MIN, TEMP_MAX);

            let phyco_noise: f64 = StandardNormal.sample(&mut self.rng);
            self.phyco_walk = 0.85 * self.phyco_walk + phyco_noise * 0.35;
            let phyco = (interp_month(&PHYCO_BY_MONTH, position) + self.phyco_walk)
                .clamp(PHYCO_MIN, PHYCO_MAX);

            self.blocks.push(Block { month, temp, phyco });
        }
    }

    /// Return the `WINDOW_BLOCKS` consecutive blocks starting at `start_block`,
    /// extending the timeline as needed.
    fn window(&mut self, start_block: usize) -> [Block; WINDOW_BLOCKS] {
        self.ensure(start_block + WINDOW_BLOCKS);
        self.blocks[start_block..start_block + WINDOW_BLOCKS]
            .try_into()
            .expect("window slice has WINDOW_BLOCKS elements")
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
        let step_blocks = ((config.step_days as f64 / BLOCK_DAYS as f64).round() as usize).max(1);
        let start_block = start_block_for(config.scenario);
        let mut timeline = SyntheticTimeline::new(config.seed);
        let empty = config.windows == Some(0);
        let current = if empty {
            [0; FEATURES]
        } else {
            encode_window(&timeline.window(start_block))
        };
        let sigma = if empty { Duration::MAX } else { Duration::ZERO };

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
            if remaining <= 1 {
                self.remaining = Some(0);
                self.sigma = Duration::MAX;
                return;
            }
            self.remaining = Some(remaining - 1);
        }

        self.start_block += self.step_blocks;
        self.current = encode_window(&self.timeline.window(self.start_block));
        self.sigma = self.config.period;
    }

    fn lambda(&self, output: &mut Self::Output) {
        output.add_value(self.current).unwrap();
    }

    fn ta(&self) -> Duration {
        self.sigma
    }

    fn delta_ext(&mut self, _: Duration, _: &Self::Input) {
        self.sigma = Duration::MAX;
    }
}

#[inline]
fn timeline_start() -> Date {
    Date::from_calendar_date(TIMELINE_YEAR, Month::January, 1).expect("valid timeline start")
}

#[inline]
fn start_block_for(scenario: Scenario) -> usize {
    let first = Date::from_calendar_date(TIMELINE_YEAR, scenario.start_month(), 1)
        .expect("valid scenario start month");
    let days = (first - timeline_start()).whole_days() as u32;
    days.div_ceil(BLOCK_DAYS) as usize
}

#[inline]
fn interp_month(table: &[f64; 12], month_position: f64) -> f64 {
    let position = month_position.rem_euclid(12.0);
    let index = position as usize;
    let fraction = position - index as f64;
    table[index] * (1.0 - fraction) + table[(index + 1) % 12] * fraction
}

/// Decodes the quantized model codes of a window back to physical values.
///
/// Returns `[timestep][sensor]` where the sensors are month, temperature
/// (degrees Celsius) and phycocyanin (ug/L).
pub fn decode_window(window: &[i8; FEATURES]) -> [[f64; SENSORS]; WINDOW_BLOCKS] {
    let mut decoded = [[0.0; SENSORS]; WINDOW_BLOCKS];
    for (timestep, codes) in window.as_chunks::<SENSORS>().0.iter().enumerate() {
        for (sensor, &code) in codes.iter().enumerate() {
            let z = (f64::from(code) - f64::from(MODEL_ZP)) * MODEL_SCALE;
            decoded[timestep][sensor] = z * STD[sensor] + MEAN[sensor];
        }
    }
    decoded
}

#[inline]
fn encode_window(blocks: &[Block; WINDOW_BLOCKS]) -> [i8; FEATURES] {
    let mut window = [0i8; FEATURES];
    for (timestep, block) in blocks.iter().enumerate() {
        let values = [block.month as f64, block.temp, block.phyco];
        for (sensor, value) in values.into_iter().enumerate() {
            let z = (value - MEAN[sensor]) / STD[sensor];
            let code = (z / MODEL_SCALE).round() as i32 + MODEL_ZP;
            window[timestep * SENSORS + sensor] = code.clamp(-128, 127) as i8;
        }
    }
    window
}

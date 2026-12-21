//! Standalone full DEVS simulation with the viewer wired directly to the
//! simulation output (no MQTT).

use std::process::ExitCode;

use devs_models::TransmissionDelay;
use devs_models::system::ForecastOutput;
use std_sim::viewer::{Terminal, TerminalKey, ThresholdInput, ViewerApp};
use std_sim::{GeneratorConfig, HostSystem, Scenario};
use xdevs::{Duration, RtConfig, export::Clock, prelude::*};

#[xdevs::coupled]
struct SimulationSystem {
    host: HostSystem,
    transmission_delay: TransmissionDelay<ForecastOutput>,
}

impl SimulationSystem {
    fn new(config: GeneratorConfig, delay: Duration) -> Self {
        Self::build(
            HostSystem::new(config),
            TransmissionDelay::<ForecastOutput>::new(delay),
        )
    }
}

#[xdevs::rt_engine(in_channel_size = 2, out_channel_size = 5)]
impl Component for SimulationSystem {
    type Kind = CoupledKind;
    type Input = Port<f32, 1>;
    type Output = ForecastOutput;
}

impl Coupled for SimulationSystem {
    fn eic(from: &Self::Input, to: &mut ComponentsInput<Self>) {
        couple(from, &mut to.host).unwrap();
    }

    fn ic(from: &ComponentsOutput<Self>, to: &mut ComponentsInput<Self>) {
        couple(&from.host, &mut to.transmission_delay)
            .unwrap_or_else(|_| panic!("cannot couple HostSystem output to delay model"));
    }

    fn eoc(from: &ComponentsOutput<Self>, to: &mut Self::Output) {
        couple(&from.transmission_delay, to)
            .unwrap_or_else(|_| panic!("cannot couple delay output to simulation output"));
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(1)
        }
    }
}

struct Args {
    generator: GeneratorConfig,
    delay: Duration,
}

fn parse_args() -> Args {
    let mut generator = GeneratorConfig::default();
    let mut delay = Duration::ZERO;
    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--scenario" => {
                let scenario = value(&mut args, "--scenario");
                generator.scenario = Scenario::parse(&scenario).unwrap_or_else(|| {
                    eprintln!(
                        "unknown scenario {scenario:?}; use one of: spring, summer_bloom, autumn, winter, year"
                    );
                    std::process::exit(2);
                });
            }
            "--seed" => {
                generator.seed = value(&mut args, "--seed").parse().unwrap_or_else(|_| {
                    eprintln!("invalid --seed");
                    std::process::exit(2);
                })
            }
            "--step-days" => {
                generator.step_days = value(&mut args, "--step-days").parse().unwrap_or_else(|_| {
                    eprintln!("invalid --step-days");
                    std::process::exit(2);
                })
            }
            "--windows" => {
                let windows: usize = value(&mut args, "--windows").parse().unwrap_or_else(|_| {
                    eprintln!("invalid --windows");
                    std::process::exit(2);
                });
                generator.windows = (windows != 0).then_some(windows);
            }
            "--period-ms" => {
                let period: u64 = value(&mut args, "--period-ms").parse().unwrap_or_else(|_| {
                    eprintln!("invalid --period-ms");
                    std::process::exit(2);
                });
                generator.period = Duration::from_millis(period);
            }
            "--delay-ms" => {
                let delay_ms: u64 = value(&mut args, "--delay-ms").parse().unwrap_or_else(|_| {
                    eprintln!("invalid --delay-ms");
                    std::process::exit(2);
                });
                delay = Duration::from_millis(delay_ms);
            }
            "--help" | "-h" => {
                println!(
                    "usage: std_sim [options]

Generator:
  --scenario NAME         spring, summer_bloom, autumn, winter, year
                          (default: year)
  --seed N                timeline seed (default: random)
  --step-days N           days between windows (default: 28)
  --windows N             windows to emit, 0 = unbounded (default: unbounded)
  --period-ms N           model-time spacing between windows (default: 2000)
  --delay-ms N            transmission delay to the viewer (default: 0)

In the viewer, press t to set the alert threshold and q to quit."
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    if generator.step_days == 0 {
        eprintln!("--step-days must be positive");
        std::process::exit(2);
    }
    if generator.windows.is_none() && generator.period == Duration::ZERO {
        eprintln!("unbounded --windows 0 needs a nonzero --period-ms");
        std::process::exit(2);
    }

    Args { generator, delay }
}

fn value(args: &mut impl Iterator<Item = String>, name: &str) -> String {
    args.next().unwrap_or_else(|| {
        eprintln!("{name} needs a value");
        std::process::exit(2);
    })
}

async fn run() -> Result<(), String> {
    let args = parse_args();
    if !Terminal::is_interactive() {
        return Err("std_sim requires an interactive terminal".to_owned());
    }

    let mut app = ViewerApp::new("synthetic generator -> ForecastSystem");
    let mut engine = SimulationSystem::new(args.generator, args.delay).into_rt_engine();
    let threshold_sender = engine.sender();
    let mut output_receiver = engine
        .receiver()
        .expect("simulation output channel subscriber slot");

    let mut terminal = Terminal::enter().map_err(|error| format!("terminal error: {error}"))?;
    terminal
        .draw_panel(&app.render_panel())
        .map_err(|error| format!("terminal error: {error}"))?;

    let simulation = engine.simulate_rt(Duration::MAX, RtConfig::<Clock>::default());
    tokio::pin!(simulation);

    loop {
        let mut redraw = false;
        let mut poll_keys = false;

        tokio::select! {
            _ = simulation.as_mut() => break,
            output = output_receiver.recv() => {
                match output {
                    Ok(SimulationSystemOutputEnum::Forecast(values)) => {
                        app.on_forecast_values(values);
                        redraw = true;
                    }
                    Ok(SimulationSystemOutputEnum::Alerts((horizon, active))) => {
                        app.on_alert_state(horizon, active);
                        redraw = true;
                    }
                    Err(_) => break,
                }
            }
            _ = tokio::time::sleep(std::time::Duration::from_millis(50)) => {
                poll_keys = true;
            }
        }

        if redraw {
            terminal
                .draw_panel(&app.render_panel())
                .map_err(|error| format!("terminal error: {error}"))?;
        }

        if poll_keys {
            match terminal
                .read_key(std::time::Duration::ZERO)
                .map_err(|error| format!("terminal error: {error}"))?
            {
                Some(TerminalKey::Quit) => break,
                Some(TerminalKey::Threshold) => {
                    let input = terminal
                        .prompt_line("New threshold in ug/L (blank to cancel): ")
                        .map_err(|error| format!("terminal error: {error}"))?;
                    match input {
                        None => app.set_threshold_cancelled(),
                        Some(text) => match app.submit_threshold_input(&text) {
                            ThresholdInput::Cancelled | ThresholdInput::Invalid => {}
                            ThresholdInput::Value(value) => {
                                let sent = threshold_sender.send(value as f32).await.is_ok();
                                app.threshold_result(value, sent);
                            }
                        },
                    }
                    terminal
                        .draw_panel(&app.render_panel())
                        .map_err(|error| format!("terminal error: {error}"))?;
                }
                None => {}
            }
        }
    }

    drop(terminal);
    println!();
    Ok(())
}

//! Run the hosted uBLOOM DEVS demo.
//!
//! The host subscribes to the same threshold topic
//! as the ESP32 and publishes the same forecast/alert payloads.

use host_impl::{HostSystem, mqtt, mqtt::MqttConfig};
use std_sim::{GeneratorConfig, Scenario};
use tokio::sync::{oneshot, watch};

struct Args {
    mqtt: MqttConfig,
    generator: GeneratorConfig,
}

fn parse_args() -> Args {
    let mut mqtt = MqttConfig {
        host: std::env::var("MQTT_HOST").unwrap_or_else(|_| "localhost".to_owned()),
        port: std::env::var("MQTT_PORT")
            .ok()
            .and_then(|port| port.parse().ok())
            .unwrap_or(1883),
        client_id: format!("host-ubloom-{}", std::process::id()),
    };
    let mut generator = GeneratorConfig::default();
    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--host" => mqtt.host = value(&mut args, "--host"),
            "--port" => {
                mqtt.port = value(&mut args, "--port").parse().unwrap_or_else(|_| {
                    eprintln!("invalid --port");
                    std::process::exit(2);
                })
            }
            "--client-id" => mqtt.client_id = value(&mut args, "--client-id"),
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
                generator.period = xdevs::Duration::from_millis(period);
            }
            "--help" | "-h" => {
                println!(
                    "usage: host_impl [options]\n\
                     \n\
                     MQTT:\n\
                       --host HOST             broker host (default: $MQTT_HOST or localhost)\n\
                       --port PORT             broker port (default: $MQTT_PORT or 1883)\n\
                       --client-id ID          MQTT client id (default: host-ubloom-<pid>)\n\
                     \n\
                     Generator:\n\
                       --scenario NAME         spring, summer_bloom, autumn, winter, year\n\
                                               (default: year)\n\
                       --seed N                timeline seed (default: random)\n\
                       --step-days N           days between windows (default: 28)\n\
                       --windows N             windows to emit, 0 = unbounded (default: unbounded)\n\
                       --period-ms N           model-time spacing between windows (default: 2000)\n\
                     \n\
                     The alert threshold is not a CLI parameter. It arrives on\n\
                     annsim_2027_xdevs/threshold and starts at f32::MAX."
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
    if generator.windows.is_none() && generator.period == xdevs::Duration::ZERO {
        eprintln!("unbounded --windows 0 needs a nonzero --period-ms");
        std::process::exit(2);
    }

    Args { mqtt, generator }
}

fn value(args: &mut impl Iterator<Item = String>, name: &str) -> String {
    args.next().unwrap_or_else(|| {
        eprintln!("{name} needs a value");
        std::process::exit(2);
    })
}

#[tokio::main]
async fn main() {
    let args = parse_args();

    let system = HostSystem::new(args.generator);
    let mut engine = system.into_rt_engine();
    let threshold_sender = engine.sender();
    let output_receiver = engine
        .receiver()
        .expect("host output channel subscriber slot");

    let (client, eventloop) = mqtt::client(&args.mqtt);
    let (connected_tx, mut connected_rx) = watch::channel(false);
    let (shutdown_tx, shutdown_rx) = oneshot::channel();

    tokio::spawn(mqtt::incoming(
        client.clone(),
        eventloop,
        threshold_sender,
        connected_tx,
    ));
    tokio::spawn(mqtt::outgoing(
        client,
        output_receiver,
        args.generator.windows,
        shutdown_tx,
    ));

    println!(
        "host uBLOOM: broker {}:{}, client {}, scenario {}, step {} d, windows {}",
        args.mqtt.host,
        args.mqtt.port,
        args.mqtt.client_id,
        args.generator.scenario.as_str(),
        args.generator.step_days,
        match args.generator.windows {
            Some(windows) => windows.to_string(),
            None => "unbounded".to_owned(),
        }
    );
    println!("waiting for MQTT connection and threshold topic...");

    if connected_rx.wait_for(|connected| *connected).await.is_err() {
        eprintln!("MQTT connection task stopped");
        return;
    }

    println!("starting hosted DEVS simulation");
    tokio::select! {
        _ = engine.simulate_rt(
            xdevs::Duration::MAX,
            xdevs::RtConfig::<xdevs::export::Clock>::default(),
        ) => {}
        _ = shutdown_rx => {}
    }
    println!("host runner finished");
}

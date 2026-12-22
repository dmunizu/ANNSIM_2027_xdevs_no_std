//! MQTT transport for the uBLOOM forecast viewer.
//!
//! The viewer and threshold configuration application lives in
//! `std_sim::viewer`. This binary connects to MQTT, subscribes to the forecast
//! and alert topics, feeds incoming payloads into [`ViewerSession`], and publishes
//! threshold updates requested by the application.

use std::io;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::Parser;
use rumqttc::{Client, Connection, Event, MqttOptions, Packet, QoS, RecvTimeoutError};
use std_sim::viewer::{ViewerAction, ViewerSession, threshold_payload};

const TOPIC_FORECASTS: &str = "annsim_2027_xdevs/forecasts";
const TOPIC_ALERTS: &str = "annsim_2027_xdevs/alerts";
const TOPIC_THRESHOLD: &str = "annsim_2027_xdevs/threshold";
const MQTT_PORT: u16 = 1883;

#[derive(Parser, Debug)]
#[command(about = "Show the four forecasts and the alert state as the board publishes them")]
struct Args {
    /// broker address, i.e. the BROKER in esp_impl/src/bin/main.rs
    /// (default: $MQTT_HOST or localhost)
    #[arg(long)]
    host: Option<String>,

    /// broker port
    #[arg(long, default_value_t = MQTT_PORT)]
    port: u16,

    /// MQTT client id; unique per process so two viewers do not fight
    /// (default: ubloom-viewer-<pid>)
    #[arg(long, visible_alias = "client_id")]
    client_id: Option<String>,
}

fn main() -> ExitCode {
    let args = Args::parse();
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(1)
        }
    }
}

fn mqtt_options(client_id: String, host: &str, port: u16) -> MqttOptions {
    let mut options = MqttOptions::new(client_id, host, port);
    options.set_keep_alive(Duration::from_secs(30));
    options.set_clean_session(true);
    options
}

fn run(args: Args) -> Result<(), String> {
    if !ViewerSession::is_interactive() {
        return Err("viewer requires an interactive terminal".to_owned());
    }

    let host = args
        .host
        .or_else(|| std::env::var("MQTT_HOST").ok())
        .unwrap_or_else(|| "localhost".to_owned());
    let port = args.port;
    let broker = format!("mqtt://{host}:{port}");

    let client_id = args
        .client_id
        .unwrap_or_else(|| format!("ubloom-viewer-{}", std::process::id()));
    let options = mqtt_options(client_id, &host, port);
    let (client, mut connection) = Client::new(options, 32);

    wait_for_connack(&mut connection, Duration::from_secs(10))
        .map_err(|reason| format!("cannot reach the broker at {host}:{port} ({reason})."))?;
    subscribe(&client)?;

    run_interactive(&broker, &client, &mut connection)
}

fn terminal_error(error: io::Error) -> String {
    format!("terminal error: {error}")
}

fn wait_for_connack(connection: &mut Connection, timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    loop {
        if Instant::now() >= deadline {
            return Err("connection timed out".to_owned());
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        match connection.recv_timeout(remaining.min(Duration::from_millis(100))) {
            Ok(Ok(Event::Incoming(Packet::ConnAck(_)))) => return Ok(()),
            Ok(Ok(_)) => {}
            Ok(Err(error)) => return Err(error.to_string()),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                return Err("connection closed".to_owned());
            }
        }
    }
}

fn subscribe(client: &Client) -> Result<(), String> {
    client
        .subscribe(TOPIC_FORECASTS, QoS::AtMostOnce)
        .map_err(|error| format!("cannot subscribe to forecasts: {error}"))?;
    client
        .subscribe(TOPIC_ALERTS, QoS::AtMostOnce)
        .map_err(|error| format!("cannot subscribe to alerts: {error}"))?;
    Ok(())
}

enum EventError {
    Mqtt(String),
    Terminal(io::Error),
}

fn process_event(
    event: Event,
    client: &Client,
    session: &mut ViewerSession,
) -> Result<(), EventError> {
    match event {
        Event::Incoming(Packet::ConnAck(_)) => {
            subscribe(client).map_err(EventError::Mqtt)?;
            Ok(())
        }
        Event::Incoming(Packet::Publish(publish)) => {
            let payload = String::from_utf8_lossy(&publish.payload);
            if publish.topic == TOPIC_FORECASTS {
                session
                    .on_forecast_payload(&payload)
                    .map_err(EventError::Terminal)?;
            } else if publish.topic == TOPIC_ALERTS {
                session
                    .on_alert_payload(&payload)
                    .map_err(EventError::Terminal)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn run_interactive(
    source: &str,
    client: &Client,
    connection: &mut Connection,
) -> Result<(), String> {
    let mut session = ViewerSession::open(source).map_err(terminal_error)?;

    loop {
        match connection.recv_timeout(Duration::from_millis(50)) {
            Ok(Ok(event)) => match process_event(event, client, &mut session) {
                Ok(()) => {}
                Err(EventError::Mqtt(error)) => eprintln!("mqtt: {error}"),
                Err(EventError::Terminal(error)) => return Err(terminal_error(error)),
            },
            Ok(Err(error)) => {
                eprintln!("mqtt: {error}");
                std::thread::sleep(Duration::from_millis(500));
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }

        match session.poll_key().map_err(terminal_error)? {
            Some(ViewerAction::Quit) => break,
            Some(ViewerAction::SetThreshold(value)) => {
                let payload = threshold_payload(value);
                let published = client
                    .publish(TOPIC_THRESHOLD, QoS::AtMostOnce, true, payload)
                    .is_ok();
                session
                    .threshold_result(value, published)
                    .map_err(terminal_error)?;
            }
            None => {}
        }
    }

    drop(session);
    let _ = client.disconnect();
    println!();
    Ok(())
}

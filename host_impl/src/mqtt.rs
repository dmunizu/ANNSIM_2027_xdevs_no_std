//! MQTT transport for the hosted implementation.
//!
//! The topics and payloads are identical to the ESP32 firmware, so the viewer
//! cannot tell which device is publishing.

use std::time::Duration;

use rumqttc::{AsyncClient, Event, EventLoop, MqttOptions, Packet, QoS};
use tokio::sync::{oneshot, watch};

use std_sim::{HostSystemOutputEnum, HostSystemReceiver, HostSystemSender};

use crate::{TOPIC_ALERTS, TOPIC_FORECASTS, TOPIC_THRESHOLD};

/// Where and how to reach the broker.
#[derive(Clone, Debug)]
pub struct MqttConfig {
    pub host: String,
    pub port: u16,
    pub client_id: String,
}

/// Build the client and its event loop. The event loop must be polled.
pub fn client(config: &MqttConfig) -> (AsyncClient, EventLoop) {
    let mut options = MqttOptions::new(&config.client_id, &config.host, config.port);
    options.set_keep_alive(Duration::from_secs(30));
    options.set_clean_session(true);
    AsyncClient::new(options, 32)
}

/// Poll the connection, subscribe to the threshold topic, and inject updates.
pub async fn incoming(
    client: AsyncClient,
    mut eventloop: EventLoop,
    threshold_sender: HostSystemSender,
    connected: watch::Sender<bool>,
) {
    loop {
        match eventloop.poll().await {
            Ok(Event::Incoming(Packet::ConnAck(_))) => {
                if let Err(error) = client.subscribe(TOPIC_THRESHOLD, QoS::AtMostOnce).await {
                    eprintln!("mqtt subscribe: {error}");
                    continue;
                }
                println!("mqtt connected; subscribed to {TOPIC_THRESHOLD}");
                let _ = connected.send(true);
            }
            Ok(Event::Incoming(Packet::Publish(publish))) => {
                if publish.topic != TOPIC_THRESHOLD {
                    continue;
                }
                let Some(threshold) = parse_threshold(&publish.payload) else {
                    eprintln!(
                        "ignored malformed threshold {:?}",
                        String::from_utf8_lossy(&publish.payload)
                    );
                    continue;
                };
                println!("threshold <- {threshold} ug/L");
                let _ = threshold_sender.send(threshold).await;
            }
            Ok(_) => {}
            Err(error) => {
                eprintln!("mqtt: {error}");
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
    }
}

/// Publish forecast and alert outputs. Stops after `expected` forecasts plus a
/// short drain for trailing alert messages.
pub async fn outgoing(
    client: AsyncClient,
    mut receiver: HostSystemReceiver,
    expected: Option<usize>,
    shutdown: oneshot::Sender<()>,
) {
    const DRAIN: Duration = Duration::from_millis(500);

    let mut forecasts = 0;
    let mut published = 0;
    let mut drain_at = None;

    loop {
        let event = if let Some(deadline) = drain_at {
            match tokio::time::timeout_at(deadline, receiver.recv()).await {
                Ok(event) => event,
                Err(_) => {
                    let _ = shutdown.send(());
                    return;
                }
            }
        } else {
            receiver.recv().await
        };

        match event {
            Ok(HostSystemOutputEnum::Forecast(values)) => {
                let payload = format!("{},{},{},{}", values[0], values[1], values[2], values[3]);
                println!("[{published}] forecast -> {payload}");
                if let Err(error) = client
                    .publish(TOPIC_FORECASTS, QoS::AtMostOnce, false, payload)
                    .await
                {
                    eprintln!("mqtt publish forecasts: {error}");
                }
                published += 1;
                forecasts += 1;
                if expected == Some(forecasts) {
                    drain_at = Some(tokio::time::Instant::now() + DRAIN);
                }
            }
            Ok(HostSystemOutputEnum::Alerts((horizon, active))) => {
                let payload = format!("{horizon},{active}");
                println!("[{published}] alert -> {payload}");
                if let Err(error) = client
                    .publish(TOPIC_ALERTS, QoS::AtMostOnce, false, payload)
                    .await
                {
                    eprintln!("mqtt publish alerts: {error}");
                }
                published += 1;
            }
            Err(_) => {}
        }
    }
}

fn parse_threshold(payload: &[u8]) -> Option<f32> {
    let text = core::str::from_utf8(payload).ok()?.trim();
    let threshold: f32 = text.parse().ok()?;
    (threshold.is_finite() && threshold >= 0.0).then_some(threshold)
}

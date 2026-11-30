#![no_std]
#![no_main]
#![deny(
    clippy::mem_forget,
    reason = "mem::forget is generally not safe to do with esp_hal types, especially those \
    holding buffers for the duration of a data transfer."
)]
#![deny(clippy::large_stack_frames)]

use core::{fmt::Write as _, mem::size_of, num::NonZero};

use devs_models::ForecastSystem;
use devs_models::forecast::Window;
use devs_models::system::{
    ForecastSystemInputEnum, ForecastSystemOutputEnum, ForecastSystemReceiver, ForecastSystemSender,
};
use embassy_executor::Spawner;
use embassy_futures::select::{Either3, select3};
use embassy_net::{
    IpAddress, IpEndpoint, Ipv4Address, Ipv4Cidr, Runner, Stack, StaticConfigV4, tcp::TcpSocket,
};
use embassy_time::{Duration, Timer};
use esp_hal::{
    clock::CpuClock,
    gpio::{Level, Output, OutputConfig},
    rng::Rng,
    timer::timg::TimerGroup,
    uart::Uart,
};
use esp_radio::wifi::{Config as WifiConfig, Interface, WifiController, sta::StationConfig};
use rust_mqtt::{
    Bytes,
    buffer::BumpBuffer,
    client::{
        Client,
        event::Event,
        options::{ConnectOptions, PublicationOptions, SubscriptionOptions, TopicReference},
    },
    config::KeepAlive,
    types::{MqttString, TopicFilter, TopicName},
};
use static_cell::StaticCell;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

extern crate alloc;

// This creates a default app-descriptor required by the esp-idf bootloader.
// For more information see: <https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/app_image_format.html#application-description>
esp_bootloader_esp_idf::esp_app_desc!();

const SSID: &str = "my-ssid";
const PASSWORD: &str = "my-password";
/// Static IPv4 configuration for this board: address/prefix, gateway, and DNS servers.
const STATIC_NET_CONFIG: StaticConfigV4 = StaticConfigV4 {
    address: Ipv4Cidr::new(Ipv4Address::new(192, 168, 1, 50), 24),
    gateway: Some(Ipv4Address::new(192, 168, 1, 1)),
    dns_servers: heapless::Vec::new(),
};
const BROKER: IpEndpoint = IpEndpoint::new(IpAddress::v4(192, 168, 1, 10), 1883);
const CLIENT_ID: &str = "esp32";
/// Published MQTT topics.
const TOPIC_FORECASTS: &str = "annsim_2027_xdevs/forecasts";
const TOPIC_ALERTS: &str = "annsim_2027_xdevs/alerts";
/// Alert threshold, in µg/L. The board subscribes to this topic.
const TOPIC_THRESHOLD: &str = "annsim_2027_xdevs/threshold";
/// Initial alert threshold in µg/L; runtime updates arrive on `TOPIC_THRESHOLD`.
const ALERT_THRESHOLD_UG_L: f32 = f32::MAX; // no alert until the first threshold update arrives
/// Number of forecast horizons; alert events carry an index in `0..N_HORIZONS`.
const N_HORIZONS: usize = 4;
// Keepalive offered in CONNECT; the broker disconnects after 1.5x this without traffic.
const KEEP_ALIVE_SECS: u16 = 60;
// PINGREQ interval, comfortably below the keepalive the broker enforces.
const PING_INTERVAL: Duration = Duration::from_secs(20);
// The socket closes after this long without inbound data, so it must stay above
// PING_INTERVAL: the broker only sends PINGRESP in response to our PINGREQ.
const SOCKET_TIMEOUT: Duration = Duration::from_secs(90);
/// Upper bound for a formatted payload.
const PAYLOAD_LEN: usize = 64;
/// One window on the wire: one int8 per feature.
const WINDOW_LEN: usize = size_of::<Window>();
/// COBS removes every zero byte, so a zero can delimit frames unambiguously
/// even though any int8 may appear in the payload.
const FRAME_END: u8 = 0x00;
/// Longest COBS encoding of a window: one code byte per 254 data bytes.
const FRAME_MAX: usize = WINDOW_LEN + WINDOW_LEN.div_ceil(254);

static NET_RESOURCES: StaticCell<embassy_net::StackResources<3>> = StaticCell::new();

#[embassy_executor::task]
async fn net_task(mut runner: Runner<'static, Interface>) {
    runner.run().await
}

#[embassy_executor::task]
async fn wifi_task(mut controller: WifiController<'static>) {
    loop {
        if controller.connect_async().await.is_ok() {
            controller.wait_for_disconnect_async().await.ok();
        } else {
            Timer::after(Duration::from_secs(1)).await;
        }
    }
}

/// Publishes forecasts and alerts, and applies threshold updates from the broker.
///
/// The MQTT session is owned by this task: on any transport or protocol error the
/// connection is dropped and re-established once the stack has a config again.
#[allow(
    clippy::large_stack_frames,
    reason = "the MQTT session plus its socket and encoder buffers live for the connection"
)]
#[embassy_executor::task]
async fn mqtt_task(
    stack: Stack<'static>,
    mut receiver: ForecastSystemReceiver,
    input: ForecastSystemSender,
) {
    let mut socket_rx = [0u8; 256];
    let mut socket_tx = [0u8; 256];

    loop {
        stack.wait_link_up().await;
        stack.wait_config_up().await;

        // A client owns its socket and session, so both are rebuilt per connection attempt.
        let mut mqtt_storage = [0u8; 256];
        let mut mqtt_buffer = BumpBuffer::new(&mut mqtt_storage);
        // Const generics: subscribe slots, receive maximum, send maximum, subscription ids,
        // user properties, incoming topic aliases, and outgoing topic aliases.
        let mut client = Client::<'_, '_, _, _, 1, 1, 1, 1, 1, 0, 0>::new(&mut mqtt_buffer);

        let mut socket = TcpSocket::new(stack, &mut socket_rx, &mut socket_tx);
        socket.set_timeout(Some(SOCKET_TIMEOUT));
        if socket.connect(BROKER).await.is_err() {
            Timer::after(Duration::from_secs(1)).await;
            continue;
        }

        let connect_options = ConnectOptions::new()
            .clean_start()
            .keep_alive(KeepAlive::Seconds(
                NonZero::new(KEEP_ALIVE_SECS).expect("non-zero keep alive"),
            ));
        let client_id = MqttString::from_str(CLIENT_ID).expect("valid client id");
        if client
            .connect(socket, &connect_options, Some(client_id))
            .await
            .is_err()
        {
            Timer::after(Duration::from_secs(1)).await;
            continue;
        }

        let threshold_filter =
            TopicFilter::new(MqttString::from_str(TOPIC_THRESHOLD).expect("valid threshold topic"))
                .expect("valid threshold topic filter");
        if client
            .subscribe(threshold_filter.as_borrowed(), &SubscriptionOptions::new())
            .await
            .is_err()
        {
            Timer::after(Duration::from_secs(1)).await;
            continue;
        }

        let forecasts_topic =
            TopicName::new(MqttString::from_str(TOPIC_FORECASTS).expect("valid topic"))
                .expect("valid topic name");
        let alerts_topic = TopicName::new(MqttString::from_str(TOPIC_ALERTS).expect("valid topic"))
            .expect("valid topic name");

        loop {
            match select3(
                receiver.recv(),
                client.poll_header(),
                Timer::after(PING_INTERVAL),
            )
            .await
            {
                // Lagged means the model outran the subscriber, the newest forecast follows.
                Either3::First(Err(_lagged)) => {}
                Either3::First(Ok(event)) => {
                    let mut payload = heapless::String::<PAYLOAD_LEN>::new();
                    let mut fits = true;
                    let target = match event {
                        ForecastSystemOutputEnum::Forecast(forecast) => {
                            for (index, value) in forecast.iter().enumerate() {
                                if index > 0 {
                                    fits &= payload.push(',').is_ok();
                                }
                                fits &= write!(payload, "{value}").is_ok();
                            }
                            TopicReference::Name(forecasts_topic.as_borrowed())
                        }
                        ForecastSystemOutputEnum::Alerts((horizon, alert)) => {
                            fits &= write!(payload, "{horizon},{alert}").is_ok();
                            TopicReference::Name(alerts_topic.as_borrowed())
                        }
                    };
                    if !fits {
                        continue;
                    }

                    // Reclaim the bump space held by the last inbound packet.
                    unsafe { client.buffer_mut().reset() };
                    let publication = PublicationOptions::new(target);
                    if client
                        .publish(&publication, Bytes::from(payload.as_bytes()))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                Either3::Second(Ok(header)) => {
                    let mut threshold = None;
                    match client.poll_body(header).await {
                        Ok(Event::Publish(publish)) => {
                            threshold = parse_threshold(publish.message.as_bytes());
                        }
                        Ok(Event::Suback(_)) => {}
                        Ok(Event::Pingresp) => {}
                        Ok(_) => {}
                        Err(_) => break,
                    }
                    // The publish body borrows the client buffer; release it first.
                    unsafe { client.buffer_mut().reset() };
                    if let Some(threshold) = threshold {
                        let _ = input
                            .send(ForecastSystemInputEnum::Threshold(threshold))
                            .await;
                    }
                }
                Either3::Second(Err(_)) => break,
                // Nothing to publish: keep the session alive with a PINGREQ.
                Either3::Third(()) => {
                    if client.ping().await.is_err() {
                        break;
                    }
                }
            }

            // If the link or config goes down, drop the session and wait for a new connection.
            if !stack.is_link_up() || !stack.is_config_up() {
                break;
            }
        }
    }
}

/// Parses a threshold payload such as `10.5`.
fn parse_threshold(payload: &[u8]) -> Option<f32> {
    let text = core::str::from_utf8(payload).ok()?.trim();
    let threshold: f32 = text.parse().ok()?;
    (threshold.is_finite() && threshold >= 0.0).then_some(threshold)
}

/// Drives the alert LED on GPIO15.
///
/// Alert events are edge-triggered per horizon, so this task keeps the aggregate
/// state and lights the LED while any horizon is in alert.
#[embassy_executor::task]
async fn led_task(mut receiver: ForecastSystemReceiver, mut led: Output<'static>) {
    let mut alerts = [false; N_HORIZONS];

    loop {
        match receiver.recv().await {
            Ok(ForecastSystemOutputEnum::Alerts((horizon, active))) => {
                if let Some(slot) = alerts.get_mut(horizon) {
                    *slot = active;
                }
                let any_alert = alerts.iter().any(|&alert| alert);
                led.set_level(if any_alert { Level::High } else { Level::Low });
            }
            Ok(ForecastSystemOutputEnum::Forecast(_)) => {}
            Err(_) => continue,
        }
    }
}

/// Decodes a COBS frame in place, returning the decoded length.
fn cobs_decode(frame: &mut [u8]) -> Option<usize> {
    let (mut read, mut write) = (0, 0);
    while read < frame.len() {
        let code = frame[read] as usize;
        read += 1;
        let end = read + code.checked_sub(1)?;
        if end > frame.len() {
            return None;
        }
        frame.copy_within(read..end, write);
        write += code - 1;
        read = end;
        if code < 0xFF && read < frame.len() {
            frame[write] = 0;
            write += 1;
        }
    }
    Some(write)
}

/// Reads one `FRAME_END`-terminated frame. `None` means the frame was too long
/// or the read failed.
async fn read_frame(uart: &mut Uart<'static, esp_hal::Async>, frame: &mut [u8]) -> Option<usize> {
    let (mut len, mut overrun) = (0, false);
    let mut byte = [0u8; 1];
    loop {
        uart.read_exact_async(&mut byte).await.ok()?;
        if byte[0] == FRAME_END {
            return (!overrun).then_some(len);
        }
        if len < frame.len() {
            frame[len] = byte[0];
            len += 1;
        } else {
            overrun = true;
        }
    }
}

/// Feeds windows received over UART into the DEVS engine's input channel.
#[embassy_executor::task]
async fn uart_task(mut uart: Uart<'static, esp_hal::Async>, input: ForecastSystemSender) {
    let mut frame = [0u8; FRAME_MAX];
    loop {
        let Some(len) = read_frame(&mut uart, &mut frame).await else {
            continue;
        };
        if cobs_decode(&mut frame[..len]) != Some(WINDOW_LEN) {
            continue;
        }

        let window: Window = core::array::from_fn(|i| frame[i] as i8);

        // Blocks while the engine still holds the previous window (bounded channel).
        let _ = input.send(ForecastSystemInputEnum::Window(window)).await;
    }
}

#[allow(
    clippy::large_stack_frames,
    reason = "it's not unusual to allocate larger buffers etc. in main"
)]
#[esp_rtos::main]
async fn main(spawner: Spawner) -> ! {
    // Initialize the ESP32 peripherals
    let config = esp_hal::Config::default().with_cpu_clock(CpuClock::max());
    let peripherals = esp_hal::init(config);
    esp_alloc::heap_allocator!(#[esp_hal::ram(reclaimed)] size: 65536);
    let timg0 = TimerGroup::new(peripherals.TIMG0);
    esp_rtos::start(timg0.timer0, peripherals.FROM_CPU_INTR0);

    // Wi-Fi setup
    let mut wifi_controller =
        esp_radio::wifi::WifiController::new(peripherals.WIFI, Default::default())
            .expect("Failed to initialize Wi-Fi controller");
    wifi_controller
        .set_config(&WifiConfig::Station(
            StationConfig::default()
                .with_ssid(SSID.try_into().expect("bad SSID"))
                .with_authentication(esp_radio::wifi::AuthenticationMethodConfig::Wpa2Personal(
                    PASSWORD.try_into().expect("bad password"),
                )),
        ))
        .expect("Failed to apply Wi-Fi config");

    let rng = Rng::new();
    let seed = (rng.random() as u64) << 32 | rng.random() as u64;

    // The station interface is a singleton: it can be created once and then owned by the stack.
    let (stack, runner) = embassy_net::new(
        Interface::station(),
        embassy_net::Config::ipv4_static(STATIC_NET_CONFIG),
        NET_RESOURCES.init(embassy_net::StackResources::new()),
        seed,
    );

    // UART setup for receiving the window to feed the DEVS simulation.
    let uart = Uart::new(peripherals.UART0, Default::default())
        .expect("UART init failed")
        .with_rx(peripherals.GPIO17)
        .into_async();

    // Alert LED: on while any horizon is in alert.
    let led = Output::new(peripherals.GPIO15, Level::Low, OutputConfig::default());

    // DEVS model setup
    let forecast_system = ForecastSystem::new(ALERT_THRESHOLD_UG_L);
    let mut rt_engine = forecast_system.into_rt_engine();
    let sim_config = xdevs::RtConfig::<xdevs::export::Clock>::default();

    // Take both channel ends before the engine runs: `simulate_rt` borrows it mutably.
    let uart_input = rt_engine.sender();
    let mqtt_input = rt_engine.sender();
    let receiver = rt_engine
        .receiver()
        .expect("output channel subscriber slot");
    let led_receiver = rt_engine
        .receiver()
        .expect("LED output channel subscriber slot");

    // Spawn the network, Wi-Fi, MQTT, UART and LED tasks. The DEVS simulation runs in the main task.
    spawner.spawn(net_task(runner).expect("failed to spawn network task"));
    spawner.spawn(wifi_task(wifi_controller).expect("failed to spawn Wi-Fi task"));
    spawner.spawn(mqtt_task(stack, receiver, mqtt_input).expect("failed to spawn MQTT task"));
    spawner.spawn(uart_task(uart, uart_input).expect("failed to spawn UART task"));
    spawner.spawn(led_task(led_receiver, led).expect("failed to spawn LED task"));

    // Run the DEVS simulation.
    rt_engine
        .simulate_rt(xdevs::Duration::MAX, sim_config)
        .await;

    loop {
        Timer::after(Duration::from_secs(1)).await;
    }
}

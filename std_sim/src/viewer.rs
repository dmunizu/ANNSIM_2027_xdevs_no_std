//! Terminal viewer and threshold configuration application.
//!
//! This module contains the viewer application itself: payload parsing, state
//! updates, panel rendering, threshold input validation and the shared
//! interactive session. MQTT transport is supplied by the `mqtt_viewer` binary
//! and the standalone simulation supplies updates directly.

use std::io::{self, IsTerminal, Write};
use std::time::Duration;

use crossterm::{
    cursor, event,
    event::{Event, KeyCode, KeyEventKind, KeyModifiers},
    queue,
    terminal::{self, ClearType},
};
use time::OffsetDateTime;

pub const HORIZONS: [&str; 4] = ["16 days", "20 days", "24 days", "28 days"];

fn now_local() -> OffsetDateTime {
    OffsetDateTime::now_local().unwrap_or_else(|_| OffsetDateTime::now_utc())
}

fn clock(at: Option<OffsetDateTime>) -> String {
    match at {
        None => "--:--:--".to_owned(),
        Some(time) => format!(
            "{:02}:{:02}:{:02}",
            time.hour(),
            time.minute(),
            time.second()
        ),
    }
}

fn alert_word(state: Option<bool>) -> &'static str {
    if state == Some(true) { "ALERT" } else { "--" }
}

/// Result of submitting text from the interactive threshold prompt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ThresholdInput {
    Cancelled,
    Invalid,
    Value(f64),
}

/// Parse a forecast payload such as `"11.3,10.9,9.7,8.3"`.
pub fn parse_forecast(payload: &str) -> Option<[f64; 4]> {
    let parts: Vec<&str> = payload.trim().split(',').collect();
    if parts.len() != HORIZONS.len() {
        return None;
    }

    let mut values = [0.0; 4];
    for (slot, part) in values.iter_mut().zip(parts) {
        *slot = part.trim().parse().ok()?;
    }
    Some(values)
}

/// Parse an alert payload such as `"1,true"`.
pub fn parse_alert(payload: &str) -> Option<(usize, bool)> {
    let parts: Vec<&str> = payload.trim().split(',').collect();
    if parts.len() != 2 {
        return None;
    }
    let horizon: usize = parts[0].trim().parse().ok()?;
    if horizon >= HORIZONS.len() {
        return None;
    }
    match parts[1].trim().to_ascii_lowercase().as_str() {
        "true" => Some((horizon, true)),
        "false" => Some((horizon, false)),
        _ => None,
    }
}

/// Format a threshold value for publication.
pub fn threshold_payload(value: f64) -> String {
    format!("{value}")
}

/// Viewer application state and behavior.
#[derive(Debug, Clone)]
pub struct ViewerApp {
    source: String,
    forecast: Option<[f64; 4]>,
    forecast_at: Option<OffsetDateTime>,
    alerts: [Option<bool>; 4],
    alert_at: [Option<OffsetDateTime>; 4],
    forecasts_seen: usize,
    alerts_seen: usize,
    bad_messages: usize,
    notice: String,
}

impl ViewerApp {
    pub fn new(source: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            forecast: None,
            forecast_at: None,
            alerts: [None; 4],
            alert_at: [None; 4],
            forecasts_seen: 0,
            alerts_seen: 0,
            bad_messages: 0,
            notice: String::new(),
        }
    }

    fn apply_forecast(&mut self, values: [f64; 4]) {
        self.forecast = Some(values);
        self.forecast_at = Some(now_local());
        self.forecasts_seen += 1;
    }

    fn apply_alert(&mut self, horizon: usize, raised: bool) {
        self.alerts[horizon] = Some(raised);
        self.alert_at[horizon] = Some(now_local());
        self.alerts_seen += 1;
    }

    /// Apply forecast values directly from a simulation.
    pub fn on_forecast_values(&mut self, values: [f32; 4]) {
        self.apply_forecast(values.map(f64::from));
    }

    /// Apply an alert state directly from a simulation.
    pub fn on_alert_state(&mut self, horizon: usize, raised: bool) {
        self.apply_alert(horizon, raised);
    }

    /// Apply a forecast payload. Returns whether the message was accepted.
    pub fn on_forecast_payload(&mut self, payload: &str) -> bool {
        let Some(values) = parse_forecast(payload) else {
            self.bad_messages += 1;
            return false;
        };
        self.apply_forecast(values);
        true
    }

    /// Apply an alert payload. Returns whether the message was accepted.
    pub fn on_alert_payload(&mut self, payload: &str) -> bool {
        let Some((horizon, raised)) = parse_alert(payload) else {
            self.bad_messages += 1;
            return false;
        };
        self.apply_alert(horizon, raised);
        true
    }

    /// Submit text from the interactive threshold prompt.
    pub fn submit_threshold_input(&mut self, text: &str) -> ThresholdInput {
        let text = text.trim();
        if text.is_empty() {
            return ThresholdInput::Cancelled;
        }
        match text.parse::<f64>() {
            Ok(value) if value.is_finite() && value >= 0.0 => ThresholdInput::Value(value),
            _ => {
                self.notice = format!("invalid threshold {text:?}");
                ThresholdInput::Invalid
            }
        }
    }

    pub fn set_threshold_cancelled(&mut self) {
        self.notice = "threshold input cancelled".to_owned();
    }

    pub fn threshold_result(&mut self, value: f64, updated: bool) {
        self.notice = if updated {
            format!("threshold set to {} ug/L", threshold_payload(value))
        } else {
            "threshold update failed".to_owned()
        };
    }

    /// Render the live panel as lines.
    pub fn render_panel(&self) -> Vec<String> {
        let mut lines = vec![
            "ANNSIM 2027 - uBLOOM forecast monitor".to_owned(),
            format!("source {}", self.source),
            String::new(),
            "  horizon     forecast (ug/L)   alert    since".to_owned(),
            "  ---------   ---------------   -----    --------".to_owned(),
        ];

        for (index, name) in HORIZONS.iter().enumerate() {
            let value = match self.forecast {
                Some(forecast) => format!("{:.1}", forecast[index]),
                None => "--".to_owned(),
            };
            lines.push(format!(
                "  {name:<9}   {value:>13}   {:<5}    {}",
                alert_word(self.alerts[index]),
                clock(self.alert_at[index])
            ));
        }

        lines.push(String::new());
        lines.push(format!(
            "  forecasts {:<5} alerts {:<4} bad {:<3} last {}",
            self.forecasts_seen,
            self.alerts_seen,
            self.bad_messages,
            clock(self.forecast_at)
        ));
        lines.push(if self.notice.is_empty() {
            String::new()
        } else {
            format!("  {}", self.notice)
        });
        lines.push("  ctrl-c to stop   t: set threshold   q: quit".to_owned());
        lines
    }
}

/// Key actions handled by the interactive viewer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalKey {
    Threshold,
    Quit,
}

/// Cross-platform interactive terminal helper built on crossterm.
pub struct Terminal {
    raw: bool,
}

impl Terminal {
    /// Whether stdin and stdout are attached to a terminal.
    pub fn is_interactive() -> bool {
        io::stdout().is_terminal() && io::stdin().is_terminal()
    }

    pub fn enter() -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        Ok(Self { raw: true })
    }

    pub fn pause(&mut self) -> io::Result<()> {
        if self.raw {
            terminal::disable_raw_mode()?;
            self.raw = false;
        }
        Ok(())
    }

    pub fn resume(&mut self) -> io::Result<()> {
        if !self.raw {
            terminal::enable_raw_mode()?;
            self.raw = true;
        }
        Ok(())
    }

    /// Clear the screen and draw the panel.
    pub fn draw_panel(&mut self, lines: &[String]) -> io::Result<()> {
        let mut stdout = io::stdout();
        queue!(
            stdout,
            terminal::Clear(ClearType::All),
            cursor::MoveTo(0, 0)
        )?;
        for line in lines {
            write!(stdout, "{line}\r\n")?;
        }
        stdout.flush()
    }

    /// Read one action key, waiting up to `timeout`.
    pub fn read_key(&mut self, timeout: Duration) -> io::Result<Option<TerminalKey>> {
        if !event::poll(timeout)? {
            return Ok(None);
        }

        loop {
            if let Event::Key(key) = event::read()?
                && key.kind != KeyEventKind::Release
            {
                if key.modifiers.contains(KeyModifiers::CONTROL) {
                    if matches!(key.code, KeyCode::Char('c' | 'C')) {
                        return Ok(Some(TerminalKey::Quit));
                    }
                } else {
                    match key.code {
                        KeyCode::Char('t' | 'T') => return Ok(Some(TerminalKey::Threshold)),
                        KeyCode::Char('q' | 'Q') => return Ok(Some(TerminalKey::Quit)),
                        _ => {}
                    }
                }
            }
            if !event::poll(Duration::ZERO)? {
                return Ok(None);
            }
        }
    }

    /// Pause single-key mode, prompt for a line of input, then resume.
    pub fn prompt_line(&mut self, prompt: &str) -> io::Result<Option<String>> {
        self.pause()?;
        let result = (|| -> io::Result<Option<String>> {
            let mut stdout = io::stdout();
            writeln!(stdout)?;
            write!(stdout, "{prompt}")?;
            stdout.flush()?;
            let mut text = String::new();
            let read = io::stdin().read_line(&mut text)?;
            if read == 0 {
                Ok(None)
            } else {
                Ok(Some(text.trim().to_owned()))
            }
        })();
        let resumed = self.resume();
        match (result, resumed) {
            (Err(error), _) | (_, Err(error)) => Err(error),
            (Ok(value), Ok(())) => Ok(value),
        }
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        if self.raw {
            let _ = terminal::disable_raw_mode();
        }
    }
}

/// Action requested by the interactive session that needs the transport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ViewerAction {
    Quit,
    SetThreshold(f64),
}

/// Owns the viewer state and terminal, including the interactive threshold flow.
///
/// Transports feed updates into the session and handle [`ViewerAction`] values
/// returned by [`ViewerSession::poll_key`]. Sending a threshold and reporting
/// its outcome stays with the transport.
pub struct ViewerSession {
    app: ViewerApp,
    terminal: Terminal,
}

impl ViewerSession {
    /// Whether stdin and stdout are attached to a terminal.
    pub fn is_interactive() -> bool {
        Terminal::is_interactive()
    }

    /// Enter the terminal and draw the initial panel.
    pub fn open(source: impl Into<String>) -> io::Result<Self> {
        let app = ViewerApp::new(source);
        let mut terminal = Terminal::enter()?;
        terminal.draw_panel(&app.render_panel())?;
        Ok(Self { app, terminal })
    }

    fn draw(&mut self) -> io::Result<()> {
        self.terminal.draw_panel(&self.app.render_panel())
    }

    /// Apply forecast values directly from a simulation and redraw.
    pub fn on_forecast_values(&mut self, values: [f32; 4]) -> io::Result<()> {
        self.app.on_forecast_values(values);
        self.draw()
    }

    /// Apply an alert state directly from a simulation and redraw.
    pub fn on_alert_state(&mut self, horizon: usize, raised: bool) -> io::Result<()> {
        self.app.on_alert_state(horizon, raised);
        self.draw()
    }

    /// Apply a forecast payload and redraw, including rejected payloads so the
    /// bad-message count is shown immediately.
    pub fn on_forecast_payload(&mut self, payload: &str) -> io::Result<bool> {
        let accepted = self.app.on_forecast_payload(payload);
        self.draw()?;
        Ok(accepted)
    }

    /// Apply an alert payload and redraw, including rejected payloads so the
    /// bad-message count is shown immediately.
    pub fn on_alert_payload(&mut self, payload: &str) -> io::Result<bool> {
        let accepted = self.app.on_alert_payload(payload);
        self.draw()?;
        Ok(accepted)
    }

    /// Poll for a key and handle any viewer-local input.
    ///
    /// Invalid or cancelled threshold input is redrawn here. A valid threshold
    /// is returned to the caller; after sending it, call
    /// [`ViewerSession::threshold_result`] to report the outcome and redraw.
    pub fn poll_key(&mut self) -> io::Result<Option<ViewerAction>> {
        match self.terminal.read_key(Duration::ZERO)? {
            None => Ok(None),
            Some(TerminalKey::Quit) => Ok(Some(ViewerAction::Quit)),
            Some(TerminalKey::Threshold) => {
                let input = self
                    .terminal
                    .prompt_line("New threshold in ug/L (blank to cancel): ")?;
                let value = match input {
                    None => {
                        self.app.set_threshold_cancelled();
                        None
                    }
                    Some(text) => match self.app.submit_threshold_input(&text) {
                        ThresholdInput::Cancelled | ThresholdInput::Invalid => None,
                        ThresholdInput::Value(value) => Some(value),
                    },
                };
                match value {
                    Some(value) => Ok(Some(ViewerAction::SetThreshold(value))),
                    None => {
                        self.draw()?;
                        Ok(None)
                    }
                }
            }
        }
    }

    /// Report whether a requested threshold update was delivered and redraw.
    pub fn threshold_result(&mut self, value: f64, updated: bool) -> io::Result<()> {
        self.app.threshold_result(value, updated);
        self.draw()
    }
}

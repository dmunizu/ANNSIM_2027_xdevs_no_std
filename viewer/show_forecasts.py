#!/usr/bin/env python3
"""Live view of the forecasts and alerts published by the demo board.

Subscribes to the two topics the firmware publishes to (see
``esp_impl/src/bin/main.rs``):

    annsim_2027_xdevs/forecasts   "11.3,10.9,9.7,8.3"  -- 4 floats, one per horizon
    annsim_2027_xdevs/alerts      "1,true"               -- horizon index, entering/leaving

It can also publish a new alert threshold to ``annsim_2027_xdevs/threshold``,
which the board subscribes to. In the live panel, press ``t`` to type a new
threshold and ``q`` to quit. Use ``--set-threshold`` for a one-shot publish.

Forecasts are phycocyanin in micrograms per litre (µg/L). The board performs
the unit conversion before publishing, so this viewer displays the values as
received.

The alerts topic is edge-triggered: the board only publishes when a horizon
*enters* or *leaves* the alert, so a horizon stays "unknown" until its first
message.

Cross-platform (Windows, Linux, macOS). Needs only ``paho-mqtt``:

    pip install paho-mqtt
    python3 show_forecasts.py  # add --host <broker-ip> if the broker is remote
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time

TOPIC_ROOT = "annsim_2027_xdevs"
TOPIC_THRESHOLD = f"{TOPIC_ROOT}/threshold"
HORIZONS = ("16 days", "20 days", "24 days", "28 days")


def enable_ansi_on_windows() -> None:
    """Turn on virtual-terminal processing so ANSI redraws work in cmd.exe."""
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL
    except Exception:
        pass  # fall back to plain line output


class KeyReader:
    """Read single keypresses without waiting for Enter.

    Uses cbreak mode on POSIX and ``msvcrt`` on Windows. The previous terminal
    settings are restored when the context manager exits.
    """

    def __init__(self) -> None:
        self.windows = os.name == "nt"
        if self.windows:
            import msvcrt

            self.msvcrt = msvcrt
        else:
            import select
            import termios
            import tty

            self.select = select
            self.termios = termios
            self.tty = tty
            self.fd = sys.stdin.fileno()
            self.saved = None

    def __enter__(self):
        if not self.windows:
            self.saved = self.termios.tcgetattr(self.fd)
            self.tty.setcbreak(self.fd)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.pause()

    def pause(self) -> None:
        """Restore normal line input, e.g. while asking for a value."""
        if not self.windows and self.saved is not None:
            self.termios.tcsetattr(self.fd, self.termios.TCSADRAIN, self.saved)

    def resume(self) -> None:
        """Return to single-key mode after a prompt."""
        if not self.windows and self.saved is not None:
            self.tty.setcbreak(self.fd)

    def get_key(self, timeout: float) -> str | None:
        """Return one keypress, or None if the timeout expires."""
        if self.windows:
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if self.msvcrt.kbhit():
                    return self.msvcrt.getwch()
                time.sleep(0.05)
            return None

        ready, _, _ = self.select.select([sys.stdin], [], [], timeout)
        if not ready:
            return None
        char = os.read(self.fd, 1)
        if char == b"":
            raise EOFError
        return char.decode(errors="ignore")


class State:
    """Last forecast and last alert state, as received."""

    def __init__(self) -> None:
        self.forecast: list[float] | None = None
        self.forecast_at: float | None = None
        self.alerts: list[bool | None] = [None] * len(HORIZONS)
        self.alert_at: list[float | None] = [None] * len(HORIZONS)
        self.forecasts_seen = 0
        self.alerts_seen = 0
        self.bad_messages = 0
        self.event = ""
        self.notice = ""


def parse_forecast(payload: str) -> list[float] | None:
    """``"11.3,10.9,9.7,8.3"`` -> the four values, or None if malformed."""
    parts = payload.strip().split(",")
    if len(parts) != len(HORIZONS):
        return None
    try:
        return [float(p) for p in parts]
    except ValueError:
        return None


def parse_alert(payload: str) -> tuple[int, bool] | None:
    """``"1,true"`` -> ``(1, True)``, or None if malformed."""
    parts = payload.strip().split(",")
    if len(parts) != 2:
        return None
    try:
        horizon = int(parts[0])
    except ValueError:
        return None
    flag = parts[1].strip().lower()
    if flag not in ("true", "false"):
        return None
    if not 0 <= horizon < len(HORIZONS):
        return None
    return horizon, flag == "true"


def clock(at: float | None) -> str:
    return "--:--:--" if at is None else time.strftime("%H:%M:%S", time.localtime(at))


def alert_word(state: bool | None) -> str:
    if state is None:
        return "--"
    return "ALERT" if state else "--"


def render(state: State, broker: str) -> list[str]:
    """The whole panel as a list of lines, so it can be rendered without a TTY."""
    lines = [
        "ANNSIM 2027 - uBLOOM forecast monitor",
        f"broker {broker}   topics {TOPIC_ROOT}/forecasts  {TOPIC_ROOT}/alerts",
        "",
        "  horizon     forecast (ug/L)   alert    since",
        "  ---------   ---------------   -----    --------",
    ]
    for i, name in enumerate(HORIZONS):
        if state.forecast is not None:
            value = f"{state.forecast[i]:.1f}"
        else:
            value = "--"
        lines.append(
            f"  {name:<9}   {value:>13}   {alert_word(state.alerts[i]):<5}"
            f"    {clock(state.alert_at[i])}"
        )
    lines += [
        "",
        f"  forecasts {state.forecasts_seen:<5} alerts {state.alerts_seen:<4}"
        f" bad {state.bad_messages:<3} last {clock(state.forecast_at)}",
        f"  {state.notice}" if state.notice else "",
        "  ctrl-c to stop   t: set threshold   q: quit",
    ]
    return lines


def show(lines: list[str], clear: bool) -> None:
    if clear:
        sys.stdout.write("\x1b[2J\x1b[H")  # clear screen, cursor home
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()


def build_client(mqtt, client_id: str):
    """Work with both paho-mqtt 1.x and 2.x."""
    if hasattr(mqtt, "CallbackAPIVersion"):
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    return mqtt.Client(client_id=client_id)


def publish_threshold(args: argparse.Namespace) -> int:
    """Publish a retained threshold update and exit."""
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        raise SystemExit("this viewer needs paho-mqtt:  pip install paho-mqtt") from None

    value = args.set_threshold
    if not math.isfinite(value) or value < 0:
        raise SystemExit("--set-threshold needs a finite, non-negative number")

    client = build_client(mqtt, f"{args.client_id}-threshold")
    try:
        client.connect(args.host, args.port, keepalive=30)
    except OSError as exc:
        raise SystemExit(
            f"cannot publish the threshold at {args.host}:{args.port} ({exc}).\n"
            f"The board subscribes to {TOPIC_THRESHOLD} on its MQTT connection."
        ) from None

    client.loop_start()
    try:
        info = client.publish(TOPIC_THRESHOLD, payload=f"{value:g}", qos=0, retain=True)
        info.wait_for_publish(timeout=10)
        if not info.is_published():
            raise SystemExit("broker did not accept the threshold publish")
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"cannot publish the threshold: {exc}") from None
    finally:
        client.loop_stop()
        client.disconnect()

    print(f"threshold set to {value:g} ug/L on {TOPIC_THRESHOLD} (retained)")
    return 0


def rc_ok(reason_code) -> bool:
    if hasattr(reason_code, "is_failure"):
        return not reason_code.is_failure
    return reason_code == 0


def run(args: argparse.Namespace) -> int:
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        raise SystemExit("this viewer needs paho-mqtt:  pip install paho-mqtt") from None

    if args.set_threshold is not None:
        return publish_threshold(args)

    state = State()
    broker = f"mqtt://{args.host}:{args.port}"
    forecasts_topic = f"{TOPIC_ROOT}/forecasts"
    alerts_topic = f"{TOPIC_ROOT}/alerts"
    interactive = sys.stdout.isatty() and sys.stdin.isatty() and not args.plain
    if interactive:
        enable_ansi_on_windows()

    output_lock = threading.Lock()
    prompting = threading.Event()

    def redraw() -> None:
        if prompting.is_set():
            return
        with output_lock:
            if interactive:
                show(render(state, broker), clear=True)
            else:
                # Not a terminal (logged to a file, piped): one line per event.
                print(f"{time.strftime('%H:%M:%S')}  {state.event}", flush=True)

    def report_rejected(payload: str, kind: str) -> None:
        """Count a malformed message; show it only when there is no panel."""
        state.bad_messages += 1
        state.event = f"ignored malformed {kind} {payload!r}"
        if not interactive:
            redraw()

    def on_connect(client, userdata, flags, reason_code, properties=None):
        if not rc_ok(reason_code):
            print(f"connection refused: {reason_code}", file=sys.stderr)
            return
        if args.verbose:
            print(f"connected to {broker}", file=sys.stderr)
        client.subscribe([(forecasts_topic, 0), (alerts_topic, 0)])

    def on_message(client, userdata, message):
        topic = message.topic
        payload = message.payload.decode("utf-8", "replace")
        if args.verbose:
            print(f"{topic} <- {payload!r}", file=sys.stderr)
        if topic.endswith("/forecasts"):
            values = parse_forecast(payload)
            if values is None:
                report_rejected(payload, "forecast")
                return
            state.forecast = values
            state.forecast_at = time.time()
            state.forecasts_seen += 1
            state.event = ("forecast " + "  ".join(
                f"{name.split()[0]}d={v:.1f}ug/L" for name, v in zip(HORIZONS, values)))
        elif topic.endswith("/alerts"):
            alert = parse_alert(payload)
            if alert is None:
                report_rejected(payload, "alert")
                return
            horizon, raised = alert
            state.alerts[horizon] = raised
            state.alert_at[horizon] = time.time()
            state.alerts_seen += 1
            state.event = f"ALERT {HORIZONS[horizon]} {'ON' if raised else 'off'}"
        else:
            return
        redraw()

    client = build_client(mqtt, args.client_id)
    client.on_connect = on_connect
    client.on_message = on_message
    try:
        client.connect(args.host, args.port, keepalive=30)
    except OSError as exc:
        raise SystemExit(
            f"cannot reach the broker at {args.host}:{args.port} ({exc}).\n"
            f"The board publishes to the address in the BROKER constant in "
            f"esp_impl/src/bin/main.rs. Run the broker there, or pass --host."
        ) from None

    state.event = f"waiting for messages on {TOPIC_ROOT}/... (ctrl-c to stop)"
    if not interactive:
        redraw()
        try:
            client.loop_forever(retry_first_connection=False)
        except KeyboardInterrupt:
            pass
        finally:
            client.disconnect()
        print()
        return 0

    def set_threshold_interactive(keys: KeyReader) -> None:
        prompting.set()
        keys.pause()
        try:
            with output_lock:
                print()
                text = input("New threshold in ug/L (blank to cancel): ").strip()
        except EOFError:
            state.notice = "threshold input cancelled"
            return
        finally:
            keys.resume()
            prompting.clear()

        if not text:
            redraw()
            return

        try:
            value = float(text)
        except ValueError:
            state.notice = f"invalid threshold {text!r}"
            redraw()
            return

        if not math.isfinite(value) or value < 0:
            state.notice = f"invalid threshold {text!r}"
            redraw()
            return

        try:
            info = client.publish(
                TOPIC_THRESHOLD, payload=f"{value:g}", qos=0, retain=True
            )
            info.wait_for_publish(timeout=5)
            published = info.is_published()
        except (OSError, RuntimeError, ValueError):
            published = False

        if published:
            state.notice = f"threshold set to {value:g} ug/L"
        else:
            state.notice = "threshold publish failed"
        redraw()

    state.event = "waiting for messages on annsim_2027_xdevs/... (t: threshold, q: quit)"
    redraw()
    client.loop_start()
    try:
        with KeyReader() as keys:
            while True:
                try:
                    key = keys.get_key(0.25)
                except EOFError:
                    break
                if key is None:
                    continue
                if key in ("t", "T"):
                    set_threshold_interactive(keys)
                elif key in ("q", "Q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        client.loop_stop()
        client.disconnect()
    print()
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show the four forecasts and the alert state as the board publishes them."
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("MQTT_HOST", "localhost"),
        help="broker address, i.e. the BROKER in esp_impl/src/bin/main.rs "
        "(default: $MQTT_HOST or localhost)",
    )
    parser.add_argument("--port", type=int, default=int(os.environ.get("MQTT_PORT", 1883)))
    parser.add_argument(
        "--client-id",
        default=f"ubloom-viewer-{os.getpid()}",
        help="MQTT client id; unique per process so two viewers do not fight "
        "(default: ubloom-viewer-<pid>)",
    )
    parser.add_argument("--verbose", action="store_true", help="log every raw message")
    parser.add_argument(
        "--plain", action="store_true", help="one line per update, no screen clearing"
    )
    parser.add_argument(
        "--set-threshold",
        type=float,
        metavar="UG_L",
        help="publish a new alert threshold in µg/L to the board and exit",
    )
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(run(parse_args()))

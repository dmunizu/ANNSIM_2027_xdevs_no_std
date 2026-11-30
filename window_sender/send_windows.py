#!/usr/bin/env python3
"""Send synthetic LSTM input windows to the ESP32-C6 over UART.

Each window is 30 timesteps x 3 sensors (month, temperature, phycocyanin),
flattened as ``timestep * 3 + sensor``, COBS encoded and terminated with a
0x00 byte, the framing ``uart_task`` expects.

The demo is fully synthetic. A continuous seasonal timeline is generated at
4-day resolution from a seed; each window is a 120-day slice of that timeline.
No field dataset is read or required.

The model input tensor expects z-scores quantised as
``q = round(z / scale) + zero_point``. ``encode_window`` applies that transform.

``--seed`` seeds the whole timeline. ``--windows`` advances the start date,
not the seed, so consecutive windows overlap and the seasons progress.

Requires ``pyserial`` for real sending -- ``pip install -r requirements.txt``.
``--dry-run`` needs only the standard library.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from datetime import date, timedelta

TIMESTEPS = 30
SENSORS = 3
WINDOW_LEN = TIMESTEPS * SENSORS
FRAME_END = 0x00

BLOCK_DAYS = 4
WINDOW_DAYS = TIMESTEPS * BLOCK_DAYS
TIMELINE_START = date(2010, 1, 1)
DEFAULT_SEED = 7
DEFAULT_STEP_DAYS = 28
BAUD = 115_200

SENSOR_NAMES = ("month", "temperature", "phycocyanin")
MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
SENSOR_UNITS = ("", " C", " ug/L")

# USB bridges the ESP32-C6 shows up as.
KNOWN_VIDS = {
    0x303A: "Espressif",
    0x10C4: "Silicon Labs CP210x",
    0x1A86: "WCH CH34x",
    0x0403: "FTDI",
}

# Normalisation and input quantisation of the trained uBLOOM model (the one
# reimplemented in lstm_model/), not values derived from the synthetic timeline.
MEAN = (6.52718, 15.07513, 4.92706)
STD = (3.20832, 5.36938, 3.25677)
MODEL_SCALE, MODEL_ZP = 0.05307948961853981, -92

# Generic seasonal baselines at mid-month. They are rounded, broad values, not
# a statistical fit to measured data.
TEMP_BY_MONTH = (5.0, 4.0, 6.0, 10.0, 15.0, 19.0,
                 22.0, 23.0, 20.0, 16.0, 11.0, 7.0)
PHYCO_BY_MONTH = (6.0, 6.0, 5.0, 5.0, 4.5, 5.0,
                  6.0, 10.0, 16.0, 12.0, 5.0, 6.5)
TEMP_MIN, TEMP_MAX = 5.0, 25.0
PHYCO_MIN, PHYCO_MAX = 0.1, 30.0

# Starting points for the continuous timeline. The seasons still advance from
# whichever month is selected.
SCENARIO_START_MONTH = {
    "spring": 3,
    "summer_bloom": 5,
    "autumn": 8,
    "winter": 1,
    "year": 1,
}


def cobs_encode(data: bytes) -> bytes:
    """Encode so that the result contains no 0x00 byte."""
    out = bytearray(b"\x00")
    code_index = 0
    code = 1
    for byte in data:
        if byte == 0:
            out[code_index] = code
            code_index = len(out)
            out.append(0)
            code = 1
        else:
            out.append(byte)
            code += 1
            if code == 0xFF:
                out[code_index] = code
                code_index = len(out)
                out.append(0)
                code = 1
    out[code_index] = code
    return bytes(out)


def frame(window: list[int]) -> bytes:
    """Two's complement and COBS-encode a window and append the delimiter."""
    return cobs_encode(bytes(value & 0xFF for value in window)) + bytes([FRAME_END])


def _interp_month(table: tuple[float, ...], month_position: float) -> float:
    """Interpolate a mid-month table at a fractional position in the year."""
    position = month_position % 12.0
    index = int(position)
    fraction = position - index
    return table[index] * (1.0 - fraction) + table[(index + 1) % 12] * fraction


class SyntheticTimeline:
    """Continuous 4-day-block seasonal timeline.

    Blocks are generated on demand, so a demo can run indefinitely without
    precomputing a fixed number of years. The same seed always produces the
    same timeline.
    """

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.blocks: list[tuple[int, float, float]] = []
        self.temp_walk = 0.0
        self.phyco_walk = 0.0

    def _extend(self, count: int) -> None:
        while len(self.blocks) < count:
            index = len(self.blocks)
            day = TIMELINE_START + timedelta(days=BLOCK_DAYS * index)
            doy = day.timetuple().tm_yday
            position = (doy - 15) / 30.44

            self.temp_walk = 0.9 * self.temp_walk + self.rng.gauss(0.0, 0.45)
            temp = _interp_month(TEMP_BY_MONTH, position) + self.temp_walk
            temp = min(TEMP_MAX, max(TEMP_MIN, temp))

            self.phyco_walk = 0.85 * self.phyco_walk + self.rng.gauss(0.0, 0.35)
            phyco = _interp_month(PHYCO_BY_MONTH, position) + self.phyco_walk
            phyco = min(PHYCO_MAX, max(PHYCO_MIN, phyco))

            self.blocks.append((day.month, temp, phyco))

    def window(self, start_block: int) -> list[tuple[int, float, float]]:
        """Return ``TIMESTEPS`` consecutive blocks starting at ``start_block``."""
        if start_block < 0:
            raise ValueError("start_block must be non-negative")
        self._extend(start_block + TIMESTEPS)
        return self.blocks[start_block:start_block + TIMESTEPS]


def start_block_for(scenario: str) -> int:
    """First 4-day block on or after the scenario's starting month."""
    month = SCENARIO_START_MONTH[scenario]
    offset_days = (date(TIMELINE_START.year, month, 1) - TIMELINE_START).days
    return (offset_days + BLOCK_DAYS - 1) // BLOCK_DAYS


def encode_window(window: list[tuple[int, float, float]]) -> list[int]:
    """Physical window -> the int8 z-score codes the model expects."""
    codes: list[int] = []
    for month, temp, phyco in window:
        for sensor, value in enumerate((month, temp, phyco)):
            z = (value - MEAN[sensor]) / STD[sensor]
            code = round(z / MODEL_SCALE) + MODEL_ZP
            codes.append(max(-128, min(127, code)))
    return codes


def describe_window(window: list[tuple[int, float, float]]) -> str:
    """Summarise a physical window in sensor units."""
    first_month = window[0][0]
    last_month = window[-1][0]
    parts = [f"month {MONTH_NAMES[first_month - 1]}..{MONTH_NAMES[last_month - 1]}"]
    for sensor in (1, 2):
        values = [block[sensor] for block in window]
        parts.append(f"{SENSOR_NAMES[sensor]} {min(values):.1f}..{max(values):.1f}"
                     f"{SENSOR_UNITS[sensor]}")
    return " | ".join(parts)


def find_port(explicit: str | None) -> str:
    """Use ``--port``, else the ESP32's USB-UART bridge."""
    if explicit:
        return explicit
    from serial.tools import list_ports

    ports = list(list_ports.comports())
    if not ports:
        raise SystemExit("No serial ports found. Is the ESP32-C6 connected?")

    def rank(port) -> tuple[int, int]:
        known = port.vid in KNOWN_VIDS if port.vid is not None else False
        # macOS: /dev/cu.* does not wait for carrier detect, /dev/tty.* does.
        cu = 1 if port.device.startswith("/dev/cu.") else 0
        return (1 if known else 0, cu)

    best = max(ports, key=rank)
    if not rank(best)[0]:
        print("No known USB-UART bridge found; available ports:", file=sys.stderr)
        for port in ports:
            print(f"  {port.device}: {port.description}", file=sys.stderr)
    return best.device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", help="serial port (default: autodetect)")
    parser.add_argument("--rate", type=float, default=0.2,
                        help="windows per second, 0 = as fast as possible")
    parser.add_argument("--windows", type=int, default=0,
                        help="how many to send, 0 = until Ctrl-C")
    parser.add_argument(
        "--scenario",
        choices=tuple(SCENARIO_START_MONTH),
        default="year",
        help="starting season (default: year, which starts in January)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"timeline seed (default: {DEFAULT_SEED})")
    parser.add_argument(
        "--step-days",
        type=int,
        default=DEFAULT_STEP_DAYS,
        help=f"days between window starts (default: {DEFAULT_STEP_DAYS})",
    )
    parser.add_argument("--dry-run", action="store_true", help="print frames, no serial")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.windows < 0:
        raise SystemExit("--windows must be >= 0")
    if args.step_days <= 0:
        raise SystemExit("--step-days must be positive")

    timeline = SyntheticTimeline(args.seed)
    start_block = start_block_for(args.scenario)
    step_blocks = max(1, round(args.step_days / BLOCK_DAYS))
    step_days = step_blocks * BLOCK_DAYS

    print(f"source: synthetic timeline, seed {args.seed} -- not field data")
    print(f"  scenario: {args.scenario} "
          f"(starts {MONTH_NAMES[SCENARIO_START_MONTH[args.scenario] - 1]}), "
          f"{step_days} days between windows")
    print(f"  window: {TIMESTEPS} blocks x {BLOCK_DAYS} days = {WINDOW_DAYS} days")
    print("  encoding: z-scored model codes")

    ser = None
    if not args.dry_run:
        import serial

        port = find_port(args.port)
        ser = serial.Serial(port, BAUD, timeout=1)
        print(f"port {port} @ {BAUD} 8N1")

    period = 1.0 / args.rate if args.rate else 0.0
    sent = 0
    next_at = time.monotonic()
    try:
        while args.windows == 0 or sent < args.windows:
            start = start_block + sent * step_blocks
            window = timeline.window(start)
            start_date = TIMELINE_START + timedelta(days=BLOCK_DAYS * start)
            shown = describe_window(window)
            payload = frame(encode_window(window))
            if ser is not None:
                ser.write(payload)
                ser.flush()
            print(f"[{sent:04d}] start={start_date.isoformat()} {len(payload)} B  {shown}")
            if args.dry_run and sent == 0:
                print(f"  frame: {payload.hex()}")

            sent += 1
            if period:
                next_at += period
                delay = next_at - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_at = time.monotonic()
    except KeyboardInterrupt:
        print()
    finally:
        if ser is not None:
            ser.close()
    print(f"sent {sent} window(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

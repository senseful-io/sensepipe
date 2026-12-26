# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Write the synthetic data of the examples, the same bytes every time.

    python tools/make_example_data.py            # into examples/
    python tools/make_example_data.py --out DIR  # into DIR/moorings/data and DIR/stations/data

Every value is made up: smooth curves with a little noise from a seeded generator,
rounded to a fixed number of decimals. Only ``random.random`` is used for the noise,
whose sequence Python keeps the same across versions. A few values are set apart on
purpose, so that the checks of the pipelines have something to find:

- M1/SBE37-001: temperature 30.0 at 06:02:30 (outside the fail range, flag 4) and
  salinity 30.5 at 12:02:30 (outside the suspect range, flag 3);
- M2/SBE37-002: temperature 7.5 at 09:00 (suspect only under M2's own thresholds);
- each cast: one temperature spike, 2.0 degC above its neighbours, and the scans where
  the profiler sank slower than 0.1 dbar/s marked in ``flag``.
"""

from __future__ import annotations

import argparse
import math
import random
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261225
DAY = datetime(2025, 8, 1, tzinfo=timezone.utc)
TIDE = 12.42 * 3600.0  # seconds: a semidiurnal period


def stamp(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def write(path: Path, header: Sequence[str], rows: Iterable[Sequence[str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ",".join(header) + "\n" + "".join(",".join(row) + "\n" for row in rows)
    path.write_bytes(text.encode("utf-8"))
    return path


class Noise:
    """Uniform noise in [-amplitude, amplitude] from one seeded generator per file."""

    def __init__(self, name: str):
        self.generator = random.Random(f"{SEED}:{name}")

    def __call__(self, amplitude: float) -> float:
        return amplitude * (2.0 * self.generator.random() - 1.0)


def series(start: datetime, step: timedelta, count: int) -> list[datetime]:
    return [start + k * step for k in range(count)]


def tide(when: datetime, amplitude: float, phase: float = 0.0) -> float:
    seconds = (when - DAY).total_seconds()
    return amplitude * math.sin(2.0 * math.pi * seconds / TIDE + phase)


# ------------------------------------------------------------------------- moorings


def ctd(name: str, times: list[datetime], depth: float, base: float,
        special: Callable[[datetime, dict[str, float]], None]) -> tuple[list[str], list[list[str]]]:
    noise = Noise(name)
    rows = []
    for when in times:
        values = {"temperature": base + tide(when, 0.4) + noise(0.005),
                  "salinity": 34.9 + tide(when, 0.02, 1.0) + noise(0.002),
                  "pressure": depth * 1.0065 + tide(when, 0.8, 0.5) + noise(0.01)}
        special(when, values)
        conductivity = 29.0 + 1.1 * (values["temperature"] - base) + 0.9 * (values["salinity"] - 34.9)
        rows.append([stamp(when), f"{values['temperature']:.4f}", f"{conductivity:.4f}",
                     f"{values['salinity']:.4f}", f"{values['pressure']:.3f}"])
    return ["time", "temperature [degC]", "conductivity [mS/cm]", "salinity [1]", "pressure [dbar]"], rows


def moorings(folder: Path) -> list[Path]:
    def m1(when: datetime, values: dict[str, float]) -> None:
        if when == DAY + timedelta(hours=6, minutes=2, seconds=30):
            values["temperature"] = 30.0
        if when == DAY + timedelta(hours=12, minutes=2, seconds=30):
            values["salinity"] = 30.5

    def m2(when: datetime, values: dict[str, float]) -> None:
        if when == DAY + timedelta(hours=9):
            values["temperature"] = 7.5

    written = []
    header, rows = ctd("SBE37-001", series(DAY + timedelta(seconds=150), timedelta(minutes=5), 288), 100.0, 3.0, m1)
    written.append(write(folder / "M1" / "SBE37-001.csv", header, rows))

    noise = Noise("RBR-201")
    rows = [[stamp(when), f"{2.6 + tide(when, 0.3, 0.4) + noise(0.005):.4f}"]
            for when in series(DAY + timedelta(minutes=1), timedelta(minutes=2), 720)]
    written.append(write(folder / "M1" / "RBR-201.csv", ["time", "temperature [degC]"], rows))

    header, rows = ctd("SBE37-002", series(DAY, timedelta(minutes=5), 288), 150.0, 2.8, m2)
    written.append(write(folder / "M2" / "SBE37-002.csv", header, rows))

    noise = Noise("ADCP-301")
    rows = []
    for when in series(DAY + timedelta(minutes=10), timedelta(minutes=20), 72):
        rows.append([stamp(when), f"{tide(when, 0.25) + noise(0.01):.3f}", f"{tide(when, 0.12, 1.6) + noise(0.01):.3f}",
                     f"{2.4 + tide(when, 0.2, 0.3) + noise(0.005):.4f}", f"{300 * 1.0065 + tide(when, 0.8):.3f}"])
    written.append(write(folder / "M2" / "ADCP-301.csv",
                         ["time", "east_velocity [m/s]", "north_velocity [m/s]", "temperature [degC]",
                          "pressure [dbar]"], rows))
    return written


# ------------------------------------------------------------------------- stations


def cast(name: str, start: datetime, scans: int, surface: float, gradient: float, spike_at: int) -> list[list[str]]:
    """A downcast at one scan per second; a slower stretch of descent a third of the way down."""
    noise = Noise(name)
    rows, pressure = [], 0.3
    for scan in range(scans):
        slow = scans // 3 <= scan < scans // 3 + 6
        step = 0.05 if slow else 0.18
        if scan:
            pressure += step + noise(0.01)
        temperature = surface - gradient * pressure + noise(0.01)
        if scan == spike_at:
            temperature += 2.0
        salinity = 31.0 + 0.05 * pressure + noise(0.002)
        conductivity = 38.0 + 0.9 * (temperature - surface) + 1.1 * (salinity - 31.0)
        marked = 1 if scan and step < 0.1 else 0
        rows.append([stamp(start + timedelta(seconds=scan)), f"{pressure:.3f}", f"{temperature:.4f}",
                     f"{conductivity:.4f}", f"{salinity:.4f}", str(marked)])
    return rows


def stations(folder: Path) -> list[Path]:
    header = ["Time", "Pressure [dbar]", "Temperature [degC]", "Conductivity [mS/cm]", "Salinity [1]", "flag"]
    day = datetime(2026, 5, 12, tzinfo=timezone.utc)
    casts = [("S01-1", day + timedelta(hours=8), 120, 14.0, 0.2, 40),
             ("S01-2", day + timedelta(hours=9), 100, 14.1, 0.2, 70),
             ("S02-1", day + timedelta(hours=11, minutes=30), 140, 13.6, 0.15, 90)]
    return [write(folder / f"{name}.csv", header, cast(name, *rest)) for name, *rest in casts]


def make(out: Path) -> list[Path]:
    return moorings(out / "moorings" / "data") + stations(out / "stations" / "data")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the synthetic data of the examples.")
    parser.add_argument("--out", type=Path, default=ROOT / "examples",
                        help="folder that holds moorings/ and stations/ (default: examples/)")
    args = parser.parse_args(argv)
    for path in make(args.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

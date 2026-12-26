# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""A toy domain (sensor < station < network) with synthetic data, and the test plugin.

``toy(tmp_path)`` writes a network of stations with their sensors and a small CSV
series per sensor; ``write_pipeline`` adds a pipeline file next to them. Each test
gets a fresh copy, so nothing outside ``tmp_path`` is written.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = Path(__file__).resolve().parent / "support" / "toy_plugin.py"
DOMAIN = {"name": "toy", "scopes": [{"name": "sensor"}, {"name": "station"}, {"name": "network"}]}
TIMES = ["2026-01-01T00:00:00", "2026-01-01T00:10:00", "2026-01-01T00:20:00"]


@dataclass
class Toy:
    root: Path
    network: Path
    stations: dict[str, Path]
    raw: dict[str, Path]

    @property
    def out(self) -> Path:
        return self.root / "out"

    def pipeline(self, stages: Sequence[Mapping[str, Any]], name: str = "pipeline.yaml", **top: Any) -> Path:
        return write_pipeline(self.root / name, stages, **top)


def write_yaml(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def write_pipeline(path: Path, stages: Sequence[Mapping[str, Any]], **top: Any) -> Path:
    data = {"domain": "domain.yaml", "defaults": {"output_dir": "./out"}, **top, "pipeline": list(stages)}
    return write_yaml(path, data)


def make_toy(root: Path, stations: Mapping[str, Sequence[str]] | None = None,
             sensors: Mapping[str, Mapping[str, Any]] | None = None,
             station_attrs: Mapping[str, Mapping[str, Any]] | None = None) -> Toy:
    """The files of a toy network; *sensors* adds attributes per sensor id."""
    stations = stations or {"S1": ["T-1", "T-2"], "S2": ["T-3"]}
    write_yaml(root / "domain.yaml", DOMAIN)
    raw, station_files = {}, {}
    for number, (station, ids) in enumerate(stations.items()):
        entries = []
        for index, sensor in enumerate(ids):
            path = root / "data" / f"{sensor}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            base = 10.0 * (number + 1) + index
            path.write_text("time,value\n" + "".join(f"{t},{base + k}\n" for k, t in enumerate(TIMES)),
                            encoding="utf-8")
            raw[sensor] = path
            entries.append({"id": sensor, "raw": f"../data/{sensor}.csv", **(sensors or {}).get(sensor, {})})
        station_files[station] = write_yaml(root / station / "station.yaml",
                                            {"id": station, **(station_attrs or {}).get(station, {}),
                                             "sensors": entries})
    network = write_yaml(root / "network.yaml",
                         {"id": "N1", "station_files": [f"{s}/station.yaml" for s in stations]})
    return Toy(root, network, station_files, raw)


@pytest.fixture
def toy(tmp_path: Path) -> Toy:
    return make_toy(tmp_path / "toy")


@pytest.fixture
def plugin_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    log = tmp_path / "plugin.log"
    monkeypatch.setenv("TOY_PLUGIN_LOG", str(log))
    return log


def cli(*args: str | Path, cwd: Path | None = None, env: Mapping[str, str] | None = None) -> subprocess.CompletedProcess:
    """The command line in a fresh process, as a user runs it."""
    import os
    import shutil

    script = shutil.which("sensepipe", path=str(Path(sys.executable).parent)) or "sensepipe"
    return subprocess.run([script, *map(str, args)], capture_output=True, text=True, timeout=300, cwd=cwd,
                          env={**os.environ, **(env or {})}, check=False)


def protocol(out: Path, run_id: str | None = None) -> dict[str, Any]:
    path = out / "processing.protocol.json" if run_id is None else out / "processing" / f"{run_id}.protocol.json"
    return json.loads(path.read_text(encoding="utf-8"))


def read_step(key: str = "toy.read_csv") -> dict[str, Any]:
    return {"id": key}


def export_step(path: str, level: str = "L1") -> dict[str, Any]:
    return {"id": "toy.export", "params": {"path": path, "level": level}}

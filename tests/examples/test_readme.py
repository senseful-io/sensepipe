# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The examples work as their README and the main README describe them.

Each ``sensepipe`` command in a code block of ``examples/README.md``, and in the
section "Use" of the main README, runs as a separate process in a copy of the
examples, in the order given; so does the Python block of that section. The
products hold what the two READMEs say they hold, and the plugin in the README is
the one in ``examples/plugins/mylab``.
"""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from conftest import cli

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
PLUGIN = EXAMPLES / "plugins" / "mylab"
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _commands(text: str, sections: set[str] | None = None) -> dict[str, list[list[str]]]:
    """The sensepipe commands in the code blocks of a README, by section, each as its arguments."""
    found: dict[str, list[list[str]]] = {}
    heading = None
    in_block = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_block = not in_block
        elif not in_block and line.startswith("## "):
            heading = line[3:]
        elif in_block and line.startswith("sensepipe ") and (sections is None or heading in sections):
            found.setdefault(heading, []).append(shlex.split(line)[1:])
    return found


COMMANDS = {
    **_commands((EXAMPLES / "README.md").read_text(encoding="utf-8")),
    **{f"README: {heading}": commands for heading, commands in _commands(README, {"Use"}).items()},
}


def _section(name: str) -> str:
    text = README[README.index(f"\n## {name}\n"):]
    return text[:text.index("\n## ", 1)]


def _copy(tmp_path: Path) -> Path:
    shutil.copytree(EXAMPLES, tmp_path / "examples", ignore=shutil.ignore_patterns("__pycache__", "output", "out"))
    return tmp_path


def _values(path: Path, name: str, **selection: str) -> list | float | int:
    with xr.open_dataset(path) as ds:
        value = ds[name].sel({k: np.datetime64(v) if k == "time" else v for k, v in selection.items()}).values
    return value.tolist()


def test_every_example_has_commands():
    assert set(COMMANDS) == {"Moorings", "Stations", "Notebook", "Plugin", "README: Use"}
    for heading, commands in COMMANDS.items():
        assert commands, heading


@pytest.mark.parametrize("heading", sorted(COMMANDS))
def test_each_command_runs_in_the_order_given(heading, tmp_path):
    work = _copy(tmp_path)
    for args in COMMANDS[heading]:
        done = cli(*args, cwd=work)
        assert done.returncode == 0, f"sensepipe {shlex.join(args)}\n{done.stdout}{done.stderr}"
        if args[0] == "run":
            out = work / args[args.index("--out") + 1]
            assert (out / "processing.protocol.json").is_file()
            assert "complete" in done.stdout


def test_the_products_hold_what_the_readme_says(tmp_path):
    work = _copy(tmp_path)
    (args,) = COMMANDS["README: Use"]
    assert cli(*args, cwd=work).returncode == 0
    out = work / args[args.index("--out") + 1]
    with xr.open_dataset(out / "S01" / "S01-1.nc") as cast:
        assert cast.attrs["processing_level"] == "L2" and "temperature_qc" in cast
    with xr.open_dataset(out / "S01" / "S01_series.nc") as station:
        assert station.attrs["processing_level"] == "L3"
        assert station.sizes["sample"] == 2 and set(np.diff(station["pressure_bnds"].values, axis=-1).ravel()) == {1.0}
    stations = out / "NS-2026_stations.nc"
    assert _values(stations, "station") == ["S01", "S01", "S02"]
    with xr.open_dataset(stations) as ds:
        assert ds.attrs["processing_level"] == "L4"
    assert len(list((out / "processing").glob("*.protocol.json"))) == 1


def test_the_moorings_hold_what_the_examples_readme_says(tmp_path):
    work = _copy(tmp_path)
    for args in COMMANDS["Moorings"]:
        if args[0] == "run":
            assert cli(*args, cwd=work).returncode == 0
    m1 = work / "out" / "array" / "M1" / "netcdf"
    ctd = m1 / "instrument" / "seabird-SBE37-001.nc"
    assert _values(ctd, "temperature", time="2025-08-01T06:02:30") == 30.0
    assert _values(ctd, "temperature_qc", time="2025-08-01T06:02:30") == 4
    assert _values(ctd, "salinity", time="2025-08-01T12:02:30") == 30.5
    assert _values(ctd, "salinity_qc", time="2025-08-01T12:02:30") == 3
    # left out of the grid and never bridged: the grid point next to the failed sample stays missing
    assert np.isnan(_values(m1 / "M1_aggregate.nc", "temperature", instrument="SBE37-001", time="2025-08-01T06:00"))
    assert _values(m1 / "M1_aggregate.nc", "temperature_qc", instrument="SBE37-001", time="2025-08-01T06:00") == 9
    # M2 narrows the CTD's temperature interval and grids every 30 minutes
    m2 = work / "out" / "m2" / "M2" / "netcdf"
    assert _values(m2 / "instrument" / "seabird-SBE37-002.nc", "temperature_qc", time="2025-08-01T09:00") == 3
    with xr.open_dataset(m2 / "M2_aggregate.nc") as ds:
        assert ds.sizes["time"] == 48
    assert not (work / "out" / "m2" / "FS-2025_aggregate.nc").exists()  # the run for M2 skips the array stage


def test_the_python_block_of_the_readmes_use_section_runs_as_written(tmp_path):
    (code,) = re.findall(r"^```python\n(.*?)^```", _section("Use"), re.S | re.M)
    work = _copy(tmp_path)
    run = subprocess.run([sys.executable, "-c", code], cwd=work, text=True, capture_output=True,
                         stdin=subprocess.DEVNULL, timeout=300, check=False)
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith("complete ")
    assert (work / "out" / "python" / "NS-2026_stations.nc").is_file()


def test_the_plugin_in_the_readme_is_the_example_plugin():
    plugin = _section("Plugins")
    (code,) = re.findall(r"^```python\n(.*?)^```", plugin, re.S | re.M)
    (toml,) = re.findall(r"^```toml\n(.*?)^```", plugin, re.S | re.M)
    source = (PLUGIN / "mylab_steps" / "__init__.py").read_text(encoding="utf-8")
    assert source.split("\n\n", 1)[1] == code  # the file adds its licence header
    shown, real = tomllib.loads(toml), tomllib.loads((PLUGIN / "pyproject.toml").read_text(encoding="utf-8"))
    for key, value in shown["project"].items():
        assert real["project"][key] == value, key

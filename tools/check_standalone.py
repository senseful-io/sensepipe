# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""sensepipe on its own, with the example plugin installed as a user would.

    python -I tools/check_standalone.py before WORK
    (install WORK/plugins/mylab)
    python -I tools/check_standalone.py after WORK

Run in an environment with the sensepipe wheel and no plugin package; ``nox -s
standalone`` does all of it. ``before`` copies the examples into WORK and runs
``check_moorings``, ``check_stations`` and ``check_station_restart`` with the
command line: the files each run writes and what they hold are compared with the
manifests in ``tests/examples/manifests/``, the plans of the mooring array and the
stations, from two working directories, with ``tests/examples/plans/``.
Then the plugin cases that need no installed package: the notebook's step called
directly and with ``sp.apply``, the notebook run as a script, the same step from a
file with ``--plugin``, a misspelled parameter, a duplicate key and a definition
run twice. ``after`` checks that the installed example plugin is found with no
flag, runs in a pipeline that names it, and is recorded with its package.

``plans WORK`` writes the plans of the mooring array and the stations into
``tests/examples/plans/``, for a change that is meant to alter them.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
import yaml

ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = ROOT / "tests" / "examples" / "manifests"
PLANS = ROOT / "tests" / "examples" / "plans"
PROVENANCE = ("sensepipe_version", "sensepipe_run_id", "sensepipe_domain", "sensepipe_pipeline", "sensepipe_stage",
              "processing_level", "date_modified", "history", "summary")
VOLATILE = ("sensepipe_run_id", "date_modified", "date_created", "history", "processor_execution_time_utc")


def sensepipe(*args: str | Path, cwd: Path) -> subprocess.CompletedProcess:
    """The installed command line, in a process of its own."""
    script = shutil.which("sensepipe", path=str(Path(sys.executable).parent)) or "sensepipe"
    return subprocess.run([script, *map(str, args)], capture_output=True, text=True, cwd=cwd, timeout=600,
                          check=False)


def copy_examples(work: Path) -> Path:
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(ROOT / "examples", work, ignore=shutil.ignore_patterns("__pycache__", "output", "out*"))
    return work


def protocol(out: Path) -> dict[str, Any]:
    return json.loads((out / "processing.protocol.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------- manifests


def manifest(name: str) -> dict[str, Any]:
    data = yaml.safe_load((MANIFESTS / name).read_text(encoding="utf-8"))
    if "include" in data:
        data["files"] = {**manifest(data.pop("include"))["files"], **data["files"]}
    return data


def roles(ds: xr.Dataset) -> dict[str, list[str]]:
    """The variables by role, as the manifests list them."""
    bounds = {str(v.attrs["bounds"]) for v in ds.variables.values() if "bounds" in v.attrs}
    found: dict[str, list[str]] = {"coordinates": sorted(map(str, ds.coords)), "flags": [], "counts_of": [],
                                   "bounds": [], "measurements": [], "others": []}
    for name, var in ds.data_vars.items():
        name = str(name)
        role = ("bounds" if name in bounds else "flags" if "flag_values" in var.attrs else
                "counts_of" if name.endswith("_count") else "measurements" if "units" in var.attrs else "others")
        found[role].append(name)
    return {role: sorted(names) for role, names in found.items()}


def _label(value: Any) -> Any:
    if isinstance(value, str) and len(value) >= 19 and value[4] == "-" and value[10] == "T":
        return np.datetime64(value, "ns")
    return value


def _plain(value: Any) -> Any:
    """Values as the manifests write them: lists, numbers, text; times to the millisecond; NaN as null."""
    if isinstance(value, np.ndarray) and value.dtype.kind == "M":
        texts = [str(np.datetime64(v, "ms")).rstrip("0").rstrip(".") for v in value.ravel()]
        return texts if value.ndim else texts[0]
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value] if value.ndim else _plain(value.item())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _same(got: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        return isinstance(got, list) and len(got) == len(expected) and all(map(_same, got, expected))
    if isinstance(expected, float) and isinstance(got, (int, float)) and got is not None:
        return math.isclose(got, expected, rel_tol=0, abs_tol=1e-9)
    return got == expected


def check_file(path: Path, entry: dict[str, Any], run_id: str, domain: str) -> list[str]:
    problems = []
    with xr.open_dataset(path) as ds:
        found = roles(ds)
        for role in ("coordinates", "measurements", "flags", "counts_of", "bounds", "others"):
            if sorted(entry.get(role, [])) != found[role] and (role in entry or found[role]):
                problems.append(f"{path.name}: {role} {found[role]}, expected {sorted(entry.get(role, []))}")
        sizes = {str(k): int(v) for k, v in ds.sizes.items()}
        if sizes != entry["sizes"]:
            problems.append(f"{path.name}: sizes {sizes}, expected {entry['sizes']}")
        for name, links in entry.get("links", {}).items():
            if ds[name].attrs.get("ancillary_variables") != links:
                problems.append(f"{path.name}: {name} links {ds[name].attrs.get('ancillary_variables')!r}, "
                                f"expected {links!r}")
        for name, var in ds.data_vars.items():
            qartod = var.attrs.get("flag_meanings") == "pass not_evaluated suspect fail missing"
            if qartod and (var.dtype != np.int8 or "_FillValue" in var.encoding):
                problems.append(f"{path.name}: {name} is {var.dtype} with encoding {var.encoding}, expected int8 "
                                "without a fill value")
        for name, selection, expected in entry.get("values", []):
            got = _plain(ds[name].sel({k: _label(v) for k, v in selection.items()}).values)
            if not _same(got, expected):
                problems.append(f"{path.name}: {name} at {selection} is {got}, expected {expected}")
        for name, selection, expected in entry.get("sums", []):
            got = int(ds[name].sel(selection).sum())
            if got != expected:
                problems.append(f"{path.name}: {name} at {selection} sums to {got}, expected {expected}")
        for name, selection, expected in entry.get("counts", []):
            got = dict(Counter(_plain(ds[name].sel(selection).values)))
            if got != expected:
                problems.append(f"{path.name}: {name} holds {got}, expected {expected}")
        for name, attrs in entry.get("variable_attributes", {}).items():
            for key, value in attrs.items():
                if ds[name].attrs.get(key) != value:
                    problems.append(f"{path.name}: {name}.{key} is {ds[name].attrs.get(key)!r}, expected {value!r}")
        expected_attrs = {"processing_level": entry["level"], "sensepipe_stage": entry["stage"],
                          "sensepipe_run_id": run_id, "sensepipe_domain": domain, **entry.get("attributes", {})}
        for key, value in expected_attrs.items():
            if ds.attrs.get(key) != value:
                problems.append(f"{path.name}: attribute {key} is {ds.attrs.get(key)!r}, expected {value!r}")
        problems += [f"{path.name}: attribute {key} missing" for key in PROVENANCE if key not in ds.attrs]
        problems += [f"{path.name}: attribute {key} should be gone" for key in entry.get("absent_attributes", [])
                     if key in ds.attrs]
        if not str(ds.attrs.get("sensepipe_pipeline", "")).startswith("pipeline.yaml sha256:"):
            problems.append(f"{path.name}: sensepipe_pipeline is {ds.attrs.get('sensepipe_pipeline')!r}")
    return problems


def check_run(out: Path, name: str) -> list[str]:
    """The files of a run equal its manifest's, each with what the manifest says it holds."""
    data, record = manifest(name), protocol(out)
    written = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.nc"))
    problems = [] if written == sorted(data["files"]) else [
        f"{name}: the run wrote {written}, the manifest lists {sorted(data['files'])}"]
    protocols = sorted(p.name for p in (out / "processing").glob("*.protocol.json"))
    if f"{record['run_id']}.protocol.json" not in protocols:
        problems.append(f"{name}: no protocol of run {record['run_id']} in {out / 'processing'}")
    for relative, entry in data["files"].items():
        if (out / relative).is_file():
            problems += check_file(out / relative, entry, record["run_id"], data["domain"])
    return problems


# ------------------------------------------------------------------- example runs


def run(work: Path, *args: str | Path, expect: int = 0) -> tuple[subprocess.CompletedProcess, list[str]]:
    done = sensepipe("run", *args, cwd=work)
    if done.returncode != expect:
        return done, [f"sensepipe run {' '.join(map(str, args))}: exit {done.returncode}, expected {expect}\n"
                      f"{done.stdout}{done.stderr}"]
    return done, []


def check_moorings(work: Path) -> list[str]:
    _, problems = run(work, "moorings/M2/mooring.yaml", "moorings/pipeline.yaml", "--out", "out/m2")
    if not problems:
        problems += check_run(work / "out" / "m2", "moorings-m2.yaml")
        skipped = [s for s in protocol(work / "out" / "m2")["stages"] if s.get("skipped")]
        if [s.get("title") for s in skipped] != ["Aggregate array"]:
            problems.append(f"check_moorings, one mooring: skipped stages {skipped}, expected Aggregate array")
    _, more = run(work, "moorings/array.yaml", "moorings/pipeline.yaml", "--out", "out/array")
    return problems + (more or check_run(work / "out" / "array", "moorings-array.yaml"))


def check_stations(work: Path) -> list[str]:
    _, problems = run(work, "stations/cruise.yaml", "stations/pipeline.yaml", "--out", "out/b")
    return problems or check_run(work / "out" / "b", "stations.yaml")


def _bare(path: Path) -> xr.Dataset:
    """The dataset without its global attributes; variables keep theirs."""
    with xr.open_dataset(path) as ds:
        bare = ds.load()
    bare.attrs = {}
    return bare


def check_station_restart(work: Path) -> list[str]:
    """A full run, a continuation that gives the same products, and a cast file from elsewhere."""
    out, target = work / "out" / "f", ("stations/cruise.yaml", "stations/pipeline.yaml", "--out", "out/f")
    _, problems = run(work, *target)
    if problems:
        return problems
    first = protocol(out)["run_id"]
    kept = {name: out.parent / f"f-first-{Path(name).name}"
            for name in ("S01/S01_series.nc", "S02/S02_series.nc", "NS-2026_stations.nc")}
    for name, copy in kept.items():
        shutil.copy2(out / name, copy)
    _, more = run(work, *target, "--stages", "2-3")
    if more:
        return more
    record = protocol(out)
    if record["source_run"] != first:
        problems.append(f"check_station_restart: the continuation's source is {record['source_run']}, "
                        f"expected run {first}")
    if len(list((out / "processing").glob("*.protocol.json"))) != 2:
        problems.append("check_station_restart: both protocols should be kept")
    for name, copy in kept.items():
        if not _bare(out / name).identical(_bare(copy)):
            problems.append(f"check_station_restart: {name} differs from the first run's beyond its global "
                            "attributes")
        with xr.open_dataset(out / name) as again, xr.open_dataset(copy) as before:
            for key in set(before.attrs) | set(again.attrs):
                if key not in VOLATILE and before.attrs.get(key) != again.attrs.get(key):
                    problems.append(f"check_station_restart: {name} attribute {key} changed: "
                                    f"{before.attrs.get(key)!r} → {again.attrs.get(key)!r}")
    # A cast file replaced by one from elsewhere: the plan stops by default ...
    (out / "S01" / "S01-2.nc").write_bytes((out / "S02" / "S02-1.nc").read_bytes())
    done, more = run(work, *target, "--stages", "2-3", expect=2)
    problems += more
    if not more and "S01-2.nc is not the file run" not in done.stdout + done.stderr:
        problems.append(f"check_station_restart: the refusal does not name the file:\n{done.stdout}{done.stderr}")
    # ... and with --keep-going the cast is left out and its station series names it.
    _, more = run(work, *target, "--stages", "2-3", "--keep-going", expect=1)
    problems += more
    if not more:
        record = protocol(out)
        if record["status"] != "partial" or [f["key"] for f in record["failures"]] != ["NS-2026/S01/S01-2"]:
            problems.append(f"check_station_restart: status {record['status']}, failures {record['failures']}")
        with xr.open_dataset(out / "S01" / "S01_series.nc") as ds:
            if ds.attrs.get("sensepipe_members_missing") != "S01-2" or ds["sample"].values.tolist() != ["S01-1"]:
                problems.append(f"check_station_restart: S01_series.nc holds {ds['sample'].values.tolist()}, missing "
                                f"{ds.attrs.get('sensepipe_members_missing')!r}")
    return problems


# ------------------------------------------------------------------- stored plans

TARGETS = {"moorings-array.txt": ("moorings/array.yaml", "moorings/pipeline.yaml"),
           "stations.txt": ("stations/cruise.yaml", "stations/pipeline.yaml")}


def plan_text(work: Path, target: str, pipeline: str, cwd: Path) -> str:
    out = work / "out" / "plan"
    done = sensepipe("plan", work / target, work / pipeline, "--out", out, cwd=cwd)
    return done.stdout.replace(str(out), "<out>").replace(str(work), "<examples>")


def check_plans(work: Path) -> list[str]:
    problems = []
    for name, (target, pipeline) in TARGETS.items():
        stored = (PLANS / name).read_text(encoding="utf-8")
        for cwd in (work, work / "moorings" / "M1"):
            if plan_text(work, target, pipeline, cwd) != stored:
                problems.append(f"the plan of {target} from {cwd} differs from tests/examples/plans/{name}")
    return problems


def write_plans(work: Path) -> list[str]:
    copy_examples(work)
    PLANS.mkdir(parents=True, exist_ok=True)
    for name, (target, pipeline) in TARGETS.items():
        (PLANS / name).write_text(plan_text(work, target, pipeline, work), encoding="utf-8")
    return []


# ------------------------------------------------------------------- plugins

DUPLICATE = '''
import xarray as xr
from sensepipe import processor


@processor("my.offset")
def offset(ds: xr.Dataset, variable: str, value: float) -> xr.Dataset:
    return ds
'''


def _offsets(out: Path, mooring: str, suffix: str, work: Path) -> list[str]:
    """Each instrument's temperature is its raw value + 0.5, and its history names the step."""
    problems = []
    for serial in ("SBE37-001", "RBR-201"):
        raw = np.loadtxt(work / "moorings" / "data" / mooring / f"{serial}.csv", delimiter=",", skiprows=1,
                         usecols=1)
        with xr.open_dataset(out / mooring / f"{serial}{suffix}.nc") as ds:
            if not np.allclose(ds["temperature"].values - raw, 0.5, atol=1e-9):
                problems.append(f"{out}: {serial}'s temperature is not the raw value + 0.5")
            if "offset(variable=temperature, value=0.5)" not in ds.attrs.get("history", ""):
                problems.append(f"{out}: {serial}'s history names no offset step")
    return problems


def plugins_before(work: Path) -> list[str]:
    import sensepipe as sp

    problems = []
    spec = importlib.util.spec_from_file_location("my_steps", work / "notebook" / "my_steps.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ds = xr.Dataset({"temperature": ("time", [1.0, 2.0])})
    if module.offset(ds, variable="temperature", value=0.5)["temperature"].values.tolist() != [1.5, 2.5]:
        problems.append("plugins: the step called directly does not add 0.5")
    if sp.apply("my.offset", ds, variable="temperature", value=0.5)["temperature"].values.tolist() != [1.5, 2.5]:
        problems.append("plugins: sp.apply does not add 0.5")
    try:
        sp.apply("my.offset", ds, variable="temperature", valeu=0.5)
        problems.append("plugins: a misspelled parameter is accepted")
    except sp.ParameterError as error:
        if "the closest match is `value`" not in str(error):
            problems.append(f"plugins: a misspelled parameter gives {error}")
    # A definition run twice (a notebook cell): the same module and name replace the registration.
    namespace = {"__name__": "notebook_cell"}
    for _ in range(2):
        exec(compile(DUPLICATE.replace("my.offset", "my.twice"), "<cell>", "exec"), namespace)  # noqa: S102
    from sensepipe.registry.store import REGISTRY

    if REGISTRY.processors["my.twice"].func is not namespace["offset"]:
        problems.append("plugins: a definition run twice does not replace the first")

    done = subprocess.run([sys.executable, "notebook_example.py"], capture_output=True, text=True,
                          cwd=work / "notebook", timeout=600, check=False)
    if done.returncode:
        return problems + [f"plugins: the notebook script fails:\n{done.stdout}{done.stderr}"]
    out = work / "notebook" / "out"
    problems += _offsets(out, "M1", "_offset", work)
    if protocol(out)["processors"].get("my.offset") != "session (unpinned)":
        problems.append(f"plugins: the notebook's step is recorded as {protocol(out)['processors'].get('my.offset')!r}")

    args = ("../moorings/M1/mooring.yaml", "notebook.pipeline.yaml", "--out", "out-cli")
    done = sensepipe("run", *args, "--plugin", "my_steps.py", cwd=work / "notebook")
    if done.returncode:
        return problems + [f"plugins: --plugin my_steps.py fails:\n{done.stdout}{done.stderr}"]
    problems += _offsets(work / "notebook" / "out-cli", "M1", "_offset", work)
    provider = protocol(work / "notebook" / "out-cli")["processors"].get("my.offset", "")
    if not provider.startswith(f"file {(work / 'notebook' / 'my_steps.py').resolve()} sha256 "):
        problems.append(f"plugins: the plugin file is recorded as {provider!r}")

    (work / "notebook" / "dup_steps.py").write_text(DUPLICATE, encoding="utf-8")
    done = sensepipe("validate", *args[:2], "--plugin", "my_steps.py", "--plugin", "dup_steps.py",
                     cwd=work / "notebook")
    if done.returncode != 2 or "my.offset is registered already by" not in done.stdout + done.stderr:
        problems.append(f"plugins: a duplicate key gives exit {done.returncode}:\n{done.stdout}{done.stderr}")
    listed = sensepipe("list", "processors", cwd=work)
    if "mylab.offset" in listed.stdout:
        problems.append("plugins: mylab.offset is listed before the plugin is installed")
    return problems


PLUGIN_PIPELINE = '''
domain: ../domains/moorings.yaml
plugins: [mylab_steps]
pipeline:
  - stage: "Offset"
    for-each: instrument
    apply:
      - id: read_raw
      - id: mylab.offset
        params: { variable: temperature, value: 0.5 }
      - id: mylab.offset
        params: { variable: east_velocity, value: 1.0 }
      - id: export_nc
        params: { path: "{output_dir}/{mooring.id}/{instrument.serial}_mylab.nc", level: L2 }
'''


def plugins_after(work: Path) -> list[str]:
    problems = []
    listed = sensepipe("list", "processors", cwd=work)
    if "mylab.offset" not in listed.stdout:
        problems.append(f"plugins: the installed plugin is not listed:\n{listed.stdout}{listed.stderr}")
    (work / "notebook" / "mylab.pipeline.yaml").write_text(PLUGIN_PIPELINE, encoding="utf-8")
    done = sensepipe("run", "../moorings/M1/mooring.yaml", "mylab.pipeline.yaml", "--out", "out-mylab",
                     cwd=work / "notebook")
    if done.returncode:
        return problems + [f"plugins: the installed plugin's pipeline fails:\n{done.stdout}{done.stderr}"]
    out = work / "notebook" / "out-mylab"
    problems += _offsets(out, "M1", "_mylab", work)
    record = protocol(out)
    if not str(record["processors"].get("mylab.offset", "")).startswith("package mylab-steps 0.1.0"):
        problems.append(f"plugins: the installed plugin is recorded as {record['processors'].get('mylab.offset')!r}")
    skipped = [(s["key"], s["note"]) for s in record["steps"] if s["status"] == "skipped"]
    if skipped != [("M1/SBE37-001", "no east_velocity"), ("M1/RBR-201", "no east_velocity")]:
        problems.append(f"plugins: the step should be skipped where there is no east_velocity: {skipped}")
    return problems


# ------------------------------------------------------------------- main


def before(work: Path) -> list[str]:
    copy_examples(work)
    return (check_moorings(work) + check_stations(work) + check_station_restart(work) + check_plans(work)
            + plugins_before(work))


def after(work: Path) -> list[str]:
    return plugins_after(work)


def main(argv: list[str]) -> int:
    phases = {"before": before, "after": after, "plans": write_plans}
    if len(argv) != 3 or argv[1] not in phases:
        print(__doc__, file=sys.stderr)
        return 2
    problems = phases[argv[1]](Path(argv[2]).resolve())
    for problem in problems:
        print(f"standalone: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"standalone {argv[1]}: every check passed.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

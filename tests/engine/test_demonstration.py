# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The engine's guarantees end to end, in one demonstration.

One small run in a temporary folder with a later protected input, two deferred exports
that resolve to the same name, a forced interruption and an explicit restart in a fresh
process. Every command runs in a process of its own, as a user runs it.
"""

from __future__ import annotations

import xarray as xr

from conftest import PLUGIN, cli, make_toy, protocol

L1 = "{output_dir}/L1/{sensor.id}.nc"


def pipeline_stages():
    return [
        {"stage": "1 sensors", "for-each": "sensor",
         "apply": [{"id": "toy.read_csv"}, {"id": "toy.export", "params": {"path": L1}}]},
        {"stage": "2 named", "for-each": "sensor",
         "apply": [{"id": "toy.read_nc", "params": {"path": L1}},
                   {"id": "toy.interrupt", "params": {"when": "{stop}"}},
                   {"id": "toy.scale", "params": {"factors": {"factor_file": "{output_dir}/L2/factors.nc"}}},
                   {"id": "toy.export", "params": {"path": "{output_dir}/L2/{dataset.name}.nc", "level": "L2"}}]},
    ]


def test_protected_input_repeated_name_interruption_and_restart(tmp_path):
    # T-1 and T-2 are both named "alpha"; T-3 is named like the factor file the stage reads.
    toy = make_toy(tmp_path / "demo", sensors={"T-1": {"label": "alpha"}, "T-2": {"label": "alpha"},
                                               "T-3": {"label": "factors"}})
    pipeline = toy.pipeline(pipeline_stages(), defaults={"output_dir": "./out", "stop": ""})
    factors = toy.out / "L2" / "factors.nc"
    factors.parent.mkdir(parents=True)
    xr.Dataset(attrs={"factor": 2.0}).to_netcdf(factors, engine="netcdf4")
    original = factors.read_bytes()
    command = ["run", toy.network, pipeline, "--plugin", PLUGIN, "--keep-going"]

    # The plan knows the deferred names only by their known prefix, inside the output folder.
    shown = cli("plan", toy.network, pipeline, "--plugin", PLUGIN)
    assert shown.returncode == 0, shown.stdout
    assert f"{{output_dir}}/L2/{{dataset.name}}.nc → {toy.out / 'L2'} (deferred" in shown.stdout

    # Run A: the repeated name and the protected input are refused at the write; the run is partial.
    a = cli(*command)
    assert a.returncode == 1, a.stderr
    record_a = protocol(toy.out)
    run_a = record_a["run_id"]
    assert record_a["status"] == "partial" and record_a["exit_code"] == 1
    failures = {f["key"]: f["error"] for f in record_a["failures"]}
    assert set(failures) == {"N1/S1/T-2", "N1/S2/T-3"}
    assert "written for N1/S1/T-1 already: the repeated name for N1/S1/T-2 is refused" in failures["N1/S1/T-2"]
    assert f"{factors} is an input of this run; no step may write it" in failures["N1/S2/T-3"]
    assert [(e["key"], e["stage_index"]) for e in record_a["excluded"]] == [("N1/S1/T-2", 2), ("N1/S2/T-3", 2)]
    assert sorted(p.relative_to(toy.out).as_posix() for p in toy.out.rglob("*.nc")) == [
        "L1/T-1.nc", "L1/T-2.nc", "L1/T-3.nc", "L2/alpha.nc", "L2/factors.nc"]
    assert factors.read_bytes() == original
    level1 = {p.name: p.read_bytes() for p in (toy.out / "L1").iterdir()}
    with xr.open_dataset(toy.out / "L2" / "alpha.nc") as ds:
        assert ds["value"].values.tolist() == [20.0, 22.0, 24.0] and ds.attrs["sensepipe_run_id"] == run_a

    # Run B continues A from stage 2 and is interrupted at T-3.
    b = cli(*command, "--stages", "2", "--set", "stop=T-3")
    assert b.returncode == 1 and "interrupted" in b.stderr
    record_b = protocol(toy.out)
    run_b = record_b["run_id"]
    assert record_b["status"] == "interrupted" and record_b["source_run"] == run_a
    # Stage 2 is chosen again, so A's failures in it are retried, not carried: B lists only its own.
    assert [(e["key"], e["why"]) for e in record_b["excluded"]] == [("N1/S1/T-2", f"failed in run {run_b} (stage 2)")]
    assert [e["path"] for e in record_b["written"]] == [str(toy.out / "L2" / "alpha.nc")]
    assert [e["foreign"] for e in record_b["replaced"]] == [None]  # A's file, so sensepipe's own

    # An interrupted run is no source; the plan says so and nothing runs.
    refused = cli(*command, "--stages", "2", "--from-run", run_b)
    assert refused.returncode == 2 and f"run {run_b} ended 'interrupted'" in refused.stderr
    assert protocol(toy.out)["run_id"] == run_b

    # Run C, the explicit restart in a fresh process, from A again.
    shown = cli("plan", toy.network, pipeline, "--plugin", PLUGIN, "--stages", "2", "--from-run", run_a)
    assert shown.returncode == 0 and f"continues run {run_a}" in shown.stdout
    c = cli(*command, "--stages", "2", "--from-run", run_a, cwd=tmp_path)
    assert c.returncode == 1, c.stderr
    record_c = protocol(toy.out)
    run_c = record_c["run_id"]
    assert record_c["status"] == "partial" and record_c["source_run"] == run_a
    assert {f["key"] for f in record_c["failures"]} == {"N1/S1/T-2", "N1/S2/T-3"}
    assert {e["path"]: e["run_id"] for e in record_c["checkpoints"]} == {
        str(toy.out / "L1" / f"T-{n}.nc"): run_a for n in (1, 2, 3)}
    assert [e["foreign"] for e in record_c["replaced"]] == [None]  # B's file: B's protocol is final

    # What survives: A's level-1 files as A wrote them, the input untouched, C's alpha.nc.
    assert {p.name: p.read_bytes() for p in (toy.out / "L1").iterdir()} == level1
    assert factors.read_bytes() == original
    with xr.open_dataset(toy.out / "L2" / "alpha.nc") as ds:
        assert ds["value"].values.tolist() == [20.0, 22.0, 24.0] and ds.attrs["sensepipe_run_id"] == run_c
    states = {path.name.split(".")[0]: protocol(toy.out, path.name.split(".")[0])["status"]
              for path in (toy.out / "processing").iterdir()}
    assert states == {run_a: "partial", run_b: "interrupted", run_c: "partial"}

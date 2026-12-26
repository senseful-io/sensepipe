# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Restarts: a stage-only run continues a source run."""

from __future__ import annotations

import json

import pytest
import xarray as xr

import sensepipe as sp
from conftest import PLUGIN, cli, export_step, make_toy, protocol

L1 = "{output_dir}/{station.id}/{sensor.id}.nc"
STATION = "{output_dir}/{station.id}.nc"
NETWORK = "{output_dir}/{network.id}.nc"


def two_stages(*extra):
    return [{"stage": "1 sensors", "for-each": "sensor", "apply": [{"id": "toy.read_csv"}, *extra, export_step(L1)]},
            {"stage": "2 stations", "for-each": "station", "input": "list",
             "apply": [{"id": "toy.read_nc", "params": {"path": L1}}, {"id": "toy.stack"},
                       export_step(STATION, "L3")]}]


def run(toy, pipeline, **options):
    return sp.run(toy.network, pipeline, plugins=[PLUGIN], **options)


def test_a_stage_only_run_continues_its_source_and_gives_the_full_runs_products(toy):
    pipeline = toy.pipeline(two_stages())
    full = run(toy, pipeline)
    expected = (toy.out / "S1.nc").read_bytes()
    with xr.open_dataset(toy.out / "S1.nc") as ds:
        before = ds["value"].values.tolist()
    again = run(toy, pipeline, stages="2")
    assert again.status == "complete"
    with xr.open_dataset(toy.out / "S1.nc") as ds:
        assert ds["value"].values.tolist() == before
    assert (toy.out / "S1.nc").read_bytes() != expected  # a new file: its run id and history are new
    record = protocol(toy.out)
    assert record["source_run"] == full.run_id
    inherited = {entry["path"]: entry["run_id"] for entry in record["checkpoints"]}
    assert inherited == {str(toy.out / "S1" / f"{s}.nc"): full.run_id for s in ("T-1", "T-2")} | {
        str(toy.out / "S2" / "T-3.nc"): full.run_id}
    assert {entry["stage_index"] for entry in record["checkpoints"]} == {1}


def test_a_second_continuation_keeps_the_original_producer_of_each_checkpoint(toy):
    pipeline = toy.pipeline(two_stages())
    full = run(toy, pipeline)
    first = run(toy, pipeline, stages="2")
    second = run(toy, pipeline, stages="2")
    record = protocol(toy.out, second.run_id)
    assert record["source_run"] == first.run_id
    assert {entry["run_id"] for entry in record["checkpoints"]} == {full.run_id}


def test_a_file_at_the_right_path_from_another_run_is_refused(toy):
    pipeline = toy.pipeline(two_stages())
    run(toy, pipeline)
    other = make_toy(toy.root.parent / "other")
    run(other, other.pipeline(two_stages({"id": "toy.offset", "params": {"value": 7.0}})))
    (toy.out / "S1" / "T-1.nc").write_bytes((other.out / "S1" / "T-1.nc").read_bytes())
    with pytest.raises(sp.InvalidInput) as caught:
        run(toy, pipeline, stages="2")
    (problem,) = caught.value.problems
    assert problem.key == "N1/S1/T-1" and problem.stage == "2 stations" and problem.step == "toy.read_nc"
    assert "its bytes changed since; a file from another run is refused" in problem.message
    # With --keep-going the entity fails at the read and is left out of its station's stack, which
    # names it: the engine does so for an aggregating step that does not.
    result = run(toy, pipeline, stages="2", keep_going=True)
    assert result.status == "partial" and [f.key for f in result.failures] == ["N1/S1/T-1"]
    assert "neither this run nor the run it continues wrote it as it is now" in result.failures[0].error
    with xr.open_dataset(toy.out / "S1.nc") as ds:
        assert ds["sensor"].values.tolist() == ["T-2"]
        assert ds.attrs["sensepipe_members_missing"] == "T-1"


@pytest.mark.parametrize("change, difference", [
    ("definition", "the definition files"),
    ("input", "the input"),
    ("settings", "the settings of stage 1"),
])
def test_a_source_run_with_other_inputs_or_settings_cannot_be_continued(toy, change, difference):
    pipeline = toy.pipeline(two_stages({"id": "toy.offset"}))
    run(toy, pipeline)
    if change == "definition":
        toy.stations["S2"].write_text(toy.stations["S2"].read_text(encoding="utf-8") + "depth: 3\n", encoding="utf-8")
    elif change == "input":
        toy.raw["T-3"].write_text(toy.raw["T-3"].read_text(encoding="utf-8") + "2026-01-01T00:30:00,99\n",
                                  encoding="utf-8")
    else:
        pipeline = toy.pipeline(two_stages({"id": "toy.offset", "params": {"value": 0.25}}))
    problems = sp.validate(toy.network, pipeline, plugins=[PLUGIN], stages="2")
    errors = [p.message for p in problems if p.severity == "error"]
    assert len(errors) == 1 and "cannot be continued" in errors[0] and difference in errors[0]
    with pytest.raises(sp.InvalidInput):
        run(toy, pipeline, stages="2")


def test_a_source_whose_checkpoints_a_later_run_replaced_is_refused_in_the_plan(toy):
    pipeline = toy.pipeline(two_stages())
    first = run(toy, pipeline)
    run(toy, pipeline)
    problems = sp.validate(toy.network, pipeline, plugins=[PLUGIN], stages="2", from_run=first.run_id)
    assert {p.key for p in problems if "is not the file run" in p.message} == {"N1/S1/T-1", "N1/S1/T-2", "N1/S2/T-3"}


def test_a_running_or_stopped_record_is_no_source(toy):
    pipeline = toy.pipeline(two_stages())
    with pytest.raises(sp.StepError):
        run(toy, toy.pipeline(two_stages({"id": "toy.fail", "params": {"when": ["T-2"]}})))
    problems = sp.validate(toy.network, pipeline, plugins=[PLUGIN], stages="2")
    assert any("no complete or partial run" in p.message for p in problems)
    stopped = protocol(toy.out)["run_id"]
    problems = sp.validate(toy.network, pipeline, plugins=[PLUGIN], stages="2", from_run=stopped)
    assert any(f"run {stopped} ended 'stopped'" in p.message for p in problems)


def test_plan_shows_and_pins_the_source_run(toy):
    pipeline = toy.pipeline(two_stages())
    first = run(toy, pipeline)
    second = run(toy, pipeline, stages="2")
    assert str(sp.plan(toy.network, pipeline, plugins=[PLUGIN], stages="2")).count(f"source run {second.run_id}") == 2
    shown = str(sp.plan(toy.network, pipeline, plugins=[PLUGIN], stages="2", from_run=first.run_id))
    assert f"continues run {first.run_id}" in shown and f"source run {first.run_id}" in shown
    result = run(toy, pipeline, stages="2", from_run=first.run_id)
    assert protocol(toy.out, result.run_id)["source_run"] == first.run_id != second.run_id



# ------------------------------------------------------------------ continuation and retry


def profiles_toy(root):
    return make_toy(root, {"S1": ["P-1", "P-2"], "S2": ["P-3", "P-4"], "S3": ["P-5", "P-6"], "S4": ["P-7", "P-8"]})


def profile_stages():
    """Stage 1 exports each station, then fails for the stations named in {fail}; stage 2 counts profiles."""
    return [{"stage": "1 stations", "for-each": "station", "input": "list",
             "apply": [{"id": "toy.read_csv"}, {"id": "toy.stack"}, export_step(STATION, "L2"),
                       {"id": "toy.fail", "params": {"when": "{fail}"}}]},
            {"stage": "2 network", "for-each": "network", "input": "list",
             "apply": [{"id": "toy.read_nc", "params": {"path": STATION}}, {"id": "toy.count"},
                       export_step(NETWORK, "L3")]}]


def profiles(path):
    with xr.open_dataset(path) as ds:
        return ds.sizes["profile"]


def test_continuation_keeps_an_earlier_failure_out_and_a_retry_brings_it_back(tmp_path):
    toy = profiles_toy(tmp_path / "toy")
    pipeline = toy.pipeline(profile_stages(), defaults={"output_dir": "./out", "fail": "S2"})
    first = run(toy, pipeline, keep_going=True)
    assert first.status == "partial" and (toy.out / "S2.nc").exists()  # the failure came after the export
    assert profiles(toy.out / "N1.nc") == 6

    continued = run(toy, pipeline, stages="2")
    assert continued.status == "partial" and continued.exit_code == 1  # a member is missing, inherited
    assert profiles(toy.out / "N1.nc") == 6
    record = protocol(toy.out, continued.run_id)
    assert [(e["key"], e["stage_index"]) for e in record["excluded"]] == [("N1/S2", 1)]

    again = run(toy, pipeline, stages="2")
    assert again.status == "partial" and profiles(toy.out / "N1.nc") == 6
    assert protocol(toy.out, again.run_id)["source_run"] == continued.run_id

    fixed = toy.pipeline(profile_stages(), defaults={"output_dir": "./out", "fail": ""})
    retried = run(toy, fixed, stages="1-2")
    assert retried.status == "complete" and retried.exit_code == 0
    assert profiles(toy.out / "N1.nc") == 8


def test_a_restart_in_a_fresh_process(toy):
    pipeline = toy.pipeline(two_stages())
    done = cli("run", toy.network, pipeline, "--plugin", PLUGIN)
    assert done.returncode == 0, done.stderr
    first = protocol(toy.out)["run_id"]
    restarted = cli("run", toy.network, pipeline, "--plugin", PLUGIN, "--stages", "2", "--from-run", first,
                    cwd=toy.root.parent)
    assert restarted.returncode == 0, restarted.stderr
    record = protocol(toy.out)
    assert record["source_run"] == first and record["status"] == "complete"
    assert record["command"].startswith("sensepipe run ") and "--from-run" in record["command"]
    assert json.loads((toy.out / "processing" / f"{first}.protocol.json").read_text())["status"] == "complete"


def test_restart_rejects_changed_default_in_deferred_parameter(toy):
    calibrate = {"id": "toy.calibrate", "params": {"calibration": {"factor": "{factor}", "serial": "{dataset.id}"}}}
    for factor in (1, 2):
        pipeline = toy.pipeline(two_stages(calibrate), defaults={"output_dir": "./out", "factor": factor})
        if factor == 1:
            run(toy, pipeline)
    found = [p.message for p in sp.validate(toy.network, pipeline, plugins=[PLUGIN], stages="2")
             if p.severity == "error"]
    assert len(found) == 1 and "the settings of stage 1 (parameters, defaults or processors) differ" in found[0]
    fresh = run(toy, pipeline, output_dir=toy.root / "fresh")
    with xr.open_dataset(toy.root / "fresh" / "S1" / "T-1.nc") as ds:
        assert ds["value"].values.tolist() == [20.0, 22.0, 24.0]
    step = next(s for s in protocol(toy.root / "fresh", fresh.run_id)["steps"] if s["step"] == "toy.calibrate")
    assert step["deferred"] == {"calibration": str({"factor": "{factor}", "serial": "{dataset.id}"})}
    assert step["effective"] == {"calibration": {"factor": 2, "serial": "T-1"}}


def test_every_continuation_checks_the_inputs_of_the_runs_before_it(toy):
    pipeline = toy.pipeline(two_stages())
    run(toy, pipeline)
    first = run(toy, pipeline, stages="2")
    assert protocol(toy.out, first.run_id)["inherited_inputs"] == {
        str(path): __import__("hashlib").sha256(path.read_bytes()).hexdigest() for path in toy.raw.values()}
    toy.raw["T-1"].write_text(toy.raw["T-1"].read_text(encoding="utf-8") + "2026-01-01T00:30:00,13\n",
                              encoding="utf-8")
    found = [p.message for p in sp.validate(toy.network, pipeline, plugins=[PLUGIN], stages="2")
             if p.severity == "error"]
    assert found == [f"run {first.run_id} cannot be continued: since then the input {toy.raw['T-1']} changed; run "
                     "every stage, or use a fresh --out"]


def test_a_product_lists_the_files_it_came_from_as_they_were_at_its_export(toy):
    pipeline = toy.pipeline(two_stages())
    result = run(toy, pipeline)
    written = {entry["path"]: entry for entry in protocol(toy.out, result.run_id)["written"]}
    for sensor, raw in toy.raw.items():
        station = "S2" if sensor == "T-3" else "S1"
        assert list(written[str(toy.out / station / f"{sensor}.nc")]["inputs"]) == [str(raw)]
    assert sorted(written[str(toy.out / "S1.nc")]["inputs"]) == sorted(
        [str(toy.raw["T-1"]), str(toy.raw["T-2"]), str(toy.out / "S1" / "T-1.nc"), str(toy.out / "S1" / "T-2.nc")])


def test_an_aggregate_credits_only_the_members_it_was_made_of(toy):
    stages = two_stages({"id": "toy.fail", "params": {"when": ["T-1"]}})
    result = run(toy, toy.pipeline(stages), keep_going=True)
    written = {entry["path"]: entry for entry in protocol(toy.out, result.run_id)["written"]}
    assert sorted(written[str(toy.out / "S1.nc")]["inputs"]) == [str(toy.raw["T-2"]), str(toy.out / "S1" / "T-2.nc")]

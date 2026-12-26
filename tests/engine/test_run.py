# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Running a plan: data where the steps are, failures, skips and what stays unchanged."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import sensepipe as sp
from conftest import PLUGIN, export_step, make_toy, protocol

L1 = "{output_dir}/{station.id}/{sensor.id}.nc"
STATION = "{output_dir}/{station.id}.nc"


def sensors_stage(*extra, title="1 sensors"):
    return {"stage": title, "for-each": "sensor", "apply": [{"id": "toy.read_csv"}, *extra, export_step(L1)]}


def stations_stage(*steps, title="2 stations"):
    return {"stage": title, "for-each": "station", "input": "list",
            "apply": [{"id": "toy.read_nc", "params": {"path": L1}}, *steps]}


def run(toy, stages, **options):
    return sp.run(toy.network, toy.pipeline(stages), plugins=[PLUGIN], **options)


def values(path):
    with xr.open_dataset(path) as ds:
        return ds["value"].values.tolist()


def test_a_two_stage_run_writes_each_file_with_its_provenance(toy):
    result = run(toy, [sensors_stage({"id": "toy.offset"}),
                       stations_stage({"id": "toy.stack"}, export_step(STATION, "L3"))])
    assert result.status == "complete" and result.exit_code == 0
    assert sorted(e.path.relative_to(toy.out).as_posix() for e in result.exports) == [
        "S1.nc", "S1/T-1.nc", "S1/T-2.nc", "S2.nc", "S2/T-3.nc"]
    assert values(toy.out / "S1" / "T-2.nc") == [11.5, 12.5, 13.5]
    with xr.open_dataset(toy.out / "S1.nc") as ds:
        assert ds["value"].dims == ("sensor", "time") and ds["sensor"].values.tolist() == ["T-1", "T-2"]
        assert ds.attrs["processing_level"] == "L3" and ds.attrs["sensepipe_run_id"] == result.run_id
        assert ds.attrs["sensepipe_stage"] == "2 stations"
        assert ds.attrs["time_coverage_start"] == "2026-01-01T00:00:00Z"
        assert ds.attrs["history"].count("toy.offset") == 1 and "toy.stack" in ds.attrs["history"]
    record = protocol(toy.out)
    assert record["status"] == "complete" and record["run_id"] == result.run_id
    assert record["processors"]["toy.offset"].startswith(f"file {PLUGIN} sha256 ")
    assert {e["path"] for e in record["read"]} >= {str(p) for p in toy.raw.values()}


def test_a_params_block_takes_precedence_over_the_step(toy):
    station = toy.stations["S2"]
    station.write_text(station.read_text(encoding="utf-8") + "params:\n  toy.offset: {value: 2.0}\n", encoding="utf-8")
    run(toy, [sensors_stage({"id": "toy.offset", "params": {"value": 1.0}})])
    assert values(toy.out / "S1" / "T-1.nc") == [11.0, 12.0, 13.0]
    assert values(toy.out / "S2" / "T-3.nc") == [22.0, 23.0, 24.0]
    step = next(s for s in protocol(toy.out)["steps"] if s["key"] == "N1/S2/T-3" and s["step"] == "toy.offset")
    assert step["sources"]["value"] == ["params of N1/S2"]


@pytest.mark.parametrize("keep_going", [False, True])
def test_a_failing_member_stops_the_run_or_is_left_out(toy, keep_going):
    stages = [sensors_stage({"id": "toy.fail", "params": {"when": ["T-2"]}}, title="1: sensors"),
              stations_stage({"id": "toy.stack"}, export_step(STATION, "L3"))]
    if not keep_going:
        with pytest.raises(sp.StepError) as caught:
            run(toy, stages)
        assert caught.value.exit_code == 1 and caught.value.result.status == "stopped"
        assert protocol(toy.out)["status"] == "stopped"
        assert not (toy.out / "S1.nc").exists()
        return
    result = run(toy, stages, keep_going=True)
    assert result.status == "partial" and result.exit_code == 1
    assert [(f.key, f.step, f.error) for f in result.failures] == [
        ("N1/S1/T-2", "toy.fail", "ValueError: toy failure for T-2")]  # a stage title with ": " stays out
    with xr.open_dataset(toy.out / "S1.nc") as ds:
        assert ds["sensor"].values.tolist() == ["T-1"]
        assert ds.attrs["sensepipe_members_missing"] == "T-2"
    assert (toy.out / "S2.nc").exists()


def test_all_members_failing_leaves_the_list_without_data(toy):
    result = run(toy, [sensors_stage({"id": "toy.fail", "params": {"when": ["*"]}}),
                       stations_stage({"id": "toy.stack"}, export_step(STATION, "L3"))], keep_going=True)
    assert result.status == "partial" and len(result.failures) == 3
    assert not (toy.out / "S1.nc").exists() and not (toy.out / "S2.nc").exists()
    assert any("toy.stack skipped (no member has data)" in skip for skip in result.skips)


def test_a_failing_list_step_fails_its_entity_only(toy):
    toy.stations["S1"].write_text(toy.stations["S1"].read_text(encoding="utf-8") + "kind: broken\n", encoding="utf-8")
    stages = [sensors_stage(), stations_stage({"id": "toy.stack"},
                                              {"select": [{"if": {"kind": "broken"}, "then": [{"id": "toy.fail",
                                                                                                "params": {"when": ["*"]}}]}]},
                                              export_step(STATION, "L3"))]
    result = run(toy, stages, keep_going=True)
    assert [(f.key, f.step) for f in result.failures] == [("N1/S1", "toy.fail")]
    assert (toy.out / "S2.nc").exists() and not (toy.out / "S1.nc").exists()


def test_a_failing_preparation_stops_the_run_even_with_keep_going(toy):
    stages = [{"stage": "0 prepare", "apply": [{"id": "toy.note", "params": {"fail": True}}]}, sensors_stage()]
    with pytest.raises(sp.StepError) as caught:
        run(toy, stages, keep_going=True)
    assert caught.value.result.status == "stopped" and caught.value.key is None
    assert not (toy.out / "S1").exists()


@pytest.mark.parametrize("step, message", [("toy.drop_one", "returned ['T-2']"),
                                           ("toy.add_one", "returned ['T-1', 'T-2', 'extra']")])
def test_a_list_step_must_return_exactly_the_keys_it_received(toy, step, message):
    result = run(toy, [sensors_stage(), stations_stage({"id": step}, {"id": "toy.stack"},
                                                       export_step(STATION, "L3"))], keep_going=True)
    failure = next(f for f in result.failures if f.key == "N1/S1")
    assert message in failure.error and "exactly the keys it received" in failure.error


def test_a_list_step_that_returns_the_list_changes_each_member(toy):
    run(toy, [sensors_stage(), stations_stage({"id": "toy.shift_all"}, {"id": "toy.stack"},
                                              export_step(STATION, "L3"))])
    with xr.open_dataset(toy.out / "S1.nc") as ds:
        assert ds["value"].values.tolist() == [[11.0, 12.0, 13.0], [12.0, 13.0, 14.0]]


def test_a_skip_during_an_aggregation_ends_the_stage_for_that_entity(toy):
    result = run(toy, [sensors_stage(), stations_stage({"id": "toy.skip_all"}, export_step(STATION, "L3"))])
    assert result.status == "partial"
    assert not (toy.out / "S1.nc").exists()
    assert any("aggregation was skipped" in skip for skip in result.skips)


def test_a_skipped_step_passes_its_data_on_and_notes_why(toy):
    result = run(toy, [sensors_stage({"id": "toy.skip"})])
    assert result.status == "complete"
    with xr.open_dataset(toy.out / "S1" / "T-1.nc") as ds:
        assert "skipped: nothing to do here" in ds.attrs["history"]


def test_the_children_stay_unchanged_after_an_aggregation_and_after_a_step_tried_to_change_its_input(toy):
    stages = [sensors_stage(),
              stations_stage({"id": "toy.stack"}, {"id": "toy.offset", "params": {"value": 100.0}},
                             export_step(STATION, "L3")),
              {"stage": "3 sensors again", "for-each": "sensor",
               "apply": [{"id": "toy.values"}, {"id": "toy.mutate"}]},
              {"stage": "4 sensors once more", "for-each": "sensor",
               "apply": [{"id": "toy.values"}, export_step("{output_dir}/again/{sensor.id}.nc")]}]
    result = run(toy, stages, keep_going=True)
    assert {f.step for f in result.failures} == {"toy.mutate"}
    assert all("read-only" in f.error for f in result.failures)
    # The members failed in stage 3, so stage 4 leaves them out; the aggregate kept its own values.
    with xr.open_dataset(toy.out / "S1.nc") as ds:
        assert ds["value"].values[0].tolist() == [110.0, 111.0, 112.0]
    record = protocol(toy.out)
    notes = [s["note"] for s in record["steps"] if s["step"] == "toy.values" and s["stage"] == "3 sensors again"]
    assert notes[0] == "values [10.0, 11.0, 12.0]"


def test_a_processor_called_through_apply_gets_a_read_only_view():
    sp.load_plugin(PLUGIN)
    ds = xr.Dataset({"value": ("time", np.array([1.0, 2.0]))})
    with pytest.raises(ValueError, match="read-only"):
        sp.apply("toy.mutate", ds)
    assert ds["value"].values.tolist() == [1.0, 2.0]
    ds["value"].values[0] = 5.0  # the caller's own arrays stay writable


def test_a_file_whose_producer_is_left_out_is_refused_alike_in_a_used_and_a_fresh_folder(tmp_path):
    root = tmp_path / "toy"
    kinds = {sensor: {"kind": "a"} for sensor in ("T-1", "T-2", "T-3")}
    toy = make_toy(root, sensors=kinds)
    first = sensors_stage()
    first["having"] = {"kind": "a"}
    stages = [first, stations_stage({"id": "toy.stack"}, export_step(STATION, "L3"))]
    assert run(toy, stages).status == "complete"
    toy = make_toy(root, sensors={**kinds, "T-1": {"kind": "b"}})  # one sensor leaves the first stage
    said = {}
    for folder in ("out", "fresh"):
        found = [p for p in sp.validate(toy.network, toy.pipeline(stages), plugins=[PLUGIN],
                                        output_dir=root / folder) if p.severity == "error"]
        said[folder] = [p.message.replace(str(root / folder), "OUT") for p in found]
    assert said["out"] == said["fresh"] == [
        "OUT/S1/T-1.nc is written by toy.export in stage 1 for N1/S1/T-1, which does not run here (left out by "
        "having), and no source run provides it. Run the stages before it again, or choose them too"]
    kept = {}
    for folder in ("out", "fresh"):
        result = run(toy, stages, output_dir=root / folder, keep_going=True)
        assert result.status == "partial"
        assert [(f.key, f.step) for f in result.failures] == [("N1/S1/T-1", "toy.read_nc")]
        with xr.open_dataset(root / folder / "S1.nc") as ds:
            kept[folder] = ds["sensor"].values.tolist()
    assert kept["out"] == kept["fresh"] == ["T-2"]


def test_a_member_whose_result_is_no_dataset_fails_its_list_step(toy):
    result = run(toy, [sensors_stage(), stations_stage({"id": "toy.lose_one"}, {"id": "toy.stack"},
                                                       export_step(STATION, "L3"))], keep_going=True)
    failure = next(f for f in result.failures if f.key == "N1/S1")
    assert failure.step == "toy.lose_one" and failure.error == (
        "returned no dataset for T-1 (NoneType): a list step returns a dataset for each key")
    assert result.status == "partial"
    with pytest.raises(sp.StepError, match="toy.lose_one: returned no dataset for T_1"):
        sp.apply("toy.lose_one", sp.DatasetList(T_1=xr.Dataset(), T_2=xr.Dataset()), ctx=sp.context(platform={"id": "P"}))

    @sp.processor("session.whole")
    def whole(members: sp.DatasetList) -> sp.DatasetList:
        return next(iter(members.values()))

    with pytest.raises(sp.StepError, match=r"returned Dataset, but a list step returns exactly the keys it received: "
                                           r"\['T_1'\]"):
        sp.apply("session.whole", sp.DatasetList(T_1=xr.Dataset({"v": ("x", [1.0])})))


def test_a_processors_own_check_runs_once_a_deferred_value_is_known(tmp_path):
    toy = make_toy(tmp_path / "toy", sensors={"T-1": {"label": "refused"}, "T-2": {"label": "fine"},
                                              "T-3": {"label": "fine"}})
    literal = sp.validate(toy.network, toy.pipeline([sensors_stage({"id": "toy.guarded",
                                                                     "params": {"word": "refused"}})]),
                          plugins=[PLUGIN])
    assert {p.blocks_run for p in literal if "is refused when the step runs" in p.message} == {True}
    result = run(toy, [sensors_stage({"id": "toy.guarded", "params": {"word": "{dataset.name}"}})], keep_going=True)
    assert [(f.key, f.step) for f in result.failures] == [("N1/S1/T-1", "toy.guarded")]
    assert "word 'refused' is refused when the step runs" in result.failures[0].error

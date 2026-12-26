# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``validate``: every problem of a broken pipeline at once, each where it is."""

from __future__ import annotations

import pytest

import sensepipe as sp
from conftest import PLUGIN, cli, export_step, make_toy

L1 = "{output_dir}/{station.id}/{sensor.id}.nc"


def sensors(*steps):
    return {"stage": "1 sensors", "for-each": "sensor", "apply": [{"id": "toy.read_csv"}, *steps, export_step(L1)]}


def problems(toy, stage_list, severity="error", **options):
    pipeline = toy.pipeline(stage_list, **options.pop("top", {}))
    found = sp.validate(toy.network, pipeline, plugins=[PLUGIN], **options)
    return [p for p in found if p.severity == severity]


def test_a_valid_pipeline_has_no_problem(toy):
    assert problems(toy, [sensors({"id": "toy.offset"})]) == []
    done = cli("validate", toy.network, toy.root / "pipeline.yaml", "--plugin", PLUGIN)
    assert done.returncode == 0 and "valid:" in done.stderr


def test_every_problem_of_a_broken_pipeline_at_once_with_its_place(toy):
    stages = [sensors({"id": "toy.ofset"}, {"id": "toy.offset", "params": {"valu": 1}}),
              {"stage": "2 stations", "for-each": "station", "input": "list",
               "apply": [{"id": "toy.read_nc", "params": {"path": L1}}, {"id": "toy.stack"}, {"id": "toy.stack"}]}]
    found = problems(toy, stages)
    assert [(p.location, p.key, p.stage, p.step) for p in found] == [
        ("pipeline[0].apply[1]", None, "1 sensors", "toy.ofset"),
        ("pipeline[0].apply[2]", "N1/S1/T-1", "1 sensors", "toy.offset"),
        ("pipeline[0].apply[2]", "N1/S1/T-2", "1 sensors", "toy.offset"),
        ("pipeline[0].apply[2]", "N1/S2/T-3", "1 sensors", "toy.offset"),
        ("pipeline[1].apply[2]", "N1/S1", "2 stations", "toy.stack"),
        ("pipeline[1].apply[2]", "N1/S2", "2 stations", "toy.stack"),
    ]
    assert "the closest match is toy.offset" in found[0].message
    assert "`valu` is not a parameter of toy.offset; the closest match is `value`" in found[1].message
    assert "an earlier step already made the station's own dataset" in found[4].message
    assert all(p.file == toy.root / "pipeline.yaml" for p in found)
    done = cli("validate", toy.network, toy.root / "pipeline.yaml", "--plugin", PLUGIN)
    assert done.returncode == 2 and done.stderr.count("error:") == 6


@pytest.mark.parametrize("stage, location, text", [
    ({"stage": "s", "for-each": "sensor", "scope": "sensor", "apply": [{"id": "toy.read_csv"}]}, "pipeline[0]",
     "give only one of for-each, scope"),
    ({"stage": "s", "for-each": "sensor", "apply": [{"select": [{"if": {"kind": "x"}, "then": [
        {"id": "toy.stack"}]}]}]}, "pipeline[0].apply[0].select[0].then[0]", "cannot stand inside select"),
    ({"stage": "s", "apply": [{"id": "toy.offset"}]}, "pipeline[0].apply[0]", "a run stage has none"),
    ({"stage": "s", "for-each": "sensor", "apply": [{"id": "toy.read_csv", "params": {"path": "{dataset.id}.csv"}}]},
     "pipeline[0].apply[0]", "needs the one dataset a step receives"),
    ({"stage": "s", "for-each": "sensor", "apply": [{"id": "toy.read_csv"}, {"id": "toy.export", "params": {
        "path": "{output_dir}/{station.bad_key}/{sensor.id}.nc"}}]}, "pipeline[0].apply[1]",
     "N1/S1 has no attribute 'bad_key'"),
    ({"stage": "s", "for-each": "sensor", "apply": [{"id": "toy.read_csv", "if_missing": "skip"}]},
     "pipeline[0].apply[0].if_missing", "unknown key `if_missing`"),
    ({"stage": "s", "for-each": "sensor", "apply": [{"id": "toy.read_csv"}, {"id": "toy.offset",
                                                                              "params": {"value": None}}]},
     "pipeline[0].apply[1]", "toy.offset: `value` input should be a valid number"),
])
def test_one_problem_per_broken_rule(toy, stage, location, text):
    found = problems(toy, [stage])
    assert found and found[0].location == location and text in found[0].message, found


def test_explicit_null_passes_none_where_the_type_allows_it(toy):
    assert problems(toy, [sensors({"id": "toy.read_csv", "params": {"name": None}})]) == []


def test_invalid_defaults_are_reported_with_their_key(toy):
    found = problems(toy, [sensors()], top={"defaults": {"output_dir": "./out", "bad-key": 1, "nested": {"a": 1}}})
    assert sorted(p.location for p in found) == ["defaults.bad-key", "defaults.nested"]


def test_cyclic_fragments_are_reported_once(toy):
    found = problems(toy, [{"stage": "s", "for-each": "sensor", "apply": [{"id": "toy.read_csv"}, {"use": "a"}]}],
                     top={"fragments": {"a": [{"use": "b"}], "b": [{"use": "a"}]}})
    assert len(found) == 2 and all("fragments refer to each other in a cycle" in p.message for p in found)
    assert {p.message.rpartition(": ")[2] for p in found} == {"a → b → a", "b → a → b"}


def test_an_unused_params_block_is_a_warning(toy):
    toy.stations["S1"].write_text(toy.stations["S1"].read_text(encoding="utf-8") + "params:\n  toy.scale: {}\n",
                                  encoding="utf-8")
    (warning,) = problems(toy, [sensors()], severity="warning")
    assert warning.key == "N1/S1" and warning.location == "params.toy.scale" and warning.file == toy.stations["S1"]


def test_a_required_value_only_some_entities_give_is_missing_for_the_others(toy):
    toy.stations["S2"].write_text(toy.stations["S2"].read_text(encoding="utf-8") + "params:\n  toy.shift: {by: 1}\n",
                                  encoding="utf-8")
    found = problems(toy, [sensors({"id": "toy.shift", "params": {}})])
    assert [p.key for p in found] == ["N1/S1/T-1", "N1/S1/T-2"]
    assert all("`by` field required" in p.message for p in found)


def test_repeated_step_ids_and_children_with_the_same_id_under_two_parents_are_fine(toy, tmp_path):
    from conftest import make_toy

    twins = make_toy(tmp_path / "twins", {"S1": ["T-1"], "S2": ["T-1"]})
    stages = [sensors({"id": "toy.offset"}, {"id": "toy.offset", "params": {"value": 2.0}})]
    assert problems(twins, stages) == []
    shown = str(sp.plan(twins.network, twins.root / "pipeline.yaml", plugins=[PLUGIN]))
    assert "N1/S1/T-1" in shown and "N1/S2/T-1" in shown and shown.count("toy.offset") == 4


def test_a_stage_chosen_with_stages_that_needs_data_nothing_provides(toy):
    stages = [sensors(), {"stage": "2 again", "for-each": "sensor", "apply": [{"id": "toy.offset"}]}]
    found = problems(toy, stages, stages="2")
    assert found and all("needs data that neither a reader nor an earlier chosen stage provides" in p.message
                         for p in found[1:])


def test_a_definition_file_that_cannot_be_read_gives_one_problem_and_no_follow_on_errors(toy):
    toy.stations["S1"].write_text("id: S1\nsensors: [\n", encoding="utf-8")
    found = problems(toy, [sensors()])
    assert len(found) == 1 and found[0].file == toy.stations["S1"]
    toy.stations["S1"].write_text("id: S1\nsensors:\n  - {id: T-1, raw: a.csv}\n  - {id: T-1, raw: b.csv}\n",
                                  encoding="utf-8")
    (problem,) = problems(toy, [sensors()])
    assert "sensor id 'T-1' is used twice among the children of N1/S1" in problem.message


def test_a_platform_listed_twice_in_a_collection_is_an_error(toy):
    toy.network.write_text("id: N1\nstation_files: [S1/station.yaml, S2/station.yaml, ./S1/station.yaml]\n",
                           encoding="utf-8")
    (problem,) = problems(toy, [sensors()])
    assert problem.location == "station_files[2]" and "listed twice" in problem.message


def test_the_plan_is_the_same_from_another_working_directory(toy, tmp_path, monkeypatch):
    pipeline = toy.pipeline([sensors({"id": "toy.offset"})])
    first = str(sp.plan(toy.network, pipeline, plugins=[PLUGIN]))
    monkeypatch.chdir(tmp_path)
    assert str(sp.plan(toy.network.relative_to(tmp_path), pipeline.relative_to(tmp_path),
                       plugins=[PLUGIN])) == first


@pytest.mark.parametrize("text", ["", "# only a comment\n", "null\n", "[]\n", "{}\n"])
@pytest.mark.parametrize("keep_going", [None, True])
def test_an_empty_definition_file_is_an_error_naming_it(toy, text, keep_going):
    toy.stations["S2"].write_text(text, encoding="utf-8")
    (problem,) = problems(toy, [sensors()], keep_going=keep_going)
    assert problem.file == toy.stations["S2"] and problem.severity == "error"
    assert problem.message.startswith("the definition file is empty") or "not a mapping" in problem.message
    with pytest.raises(sp.InvalidInput):
        sp.run(toy.network, toy.pipeline([sensors()]), plugins=[PLUGIN], keep_going=keep_going)


@pytest.mark.parametrize("value, chosen", [(True, ["T-1"]), (1, ["T-2"]), (None, ["T-3"]), ("missing", ["T-4"])])
@pytest.mark.parametrize("rule", ["having", "select"])
def test_having_and_select_compare_as_the_schemas_do(tmp_path, value, chosen, rule):
    toy = make_toy(tmp_path / "toy", stations={"S1": ["T-1", "T-2", "T-3", "T-4"]},
                   sensors={"T-1": {"on": True}, "T-2": {"on": 1}, "T-3": {"on": None}})
    stage = sensors()
    if rule == "having":
        stage["having"] = {"on": value}
    else:
        stage["apply"].insert(1, {"select": [{"if": {"on": value}, "then": [{"id": "toy.offset"}]}]})
    shown = sp.plan(toy.network, toy.pipeline([stage]), plugins=[PLUGIN])
    assert shown.errors == []
    ran = sorted(c.current.id for c in shown.calls() if c.spec.key == ("toy.read_csv" if rule == "having"
                                                                          else "toy.offset"))
    assert ran == chosen


@pytest.mark.parametrize("path, says", [
    (5, "toy.export: `path"),
    ([1], "toy.export: `path"),
    ("{station.id/x.nc", "path: '{station.id/x.nc': expected '}'"),
    ("{station.id}}/x.nc", "path: '{station.id}}/x.nc': Single '}'"),
    ("{dataset.title}_{nokey}.nc", "path: {nokey} is no defaults key"),
])
def test_a_bad_path_ends_with_exit_2_naming_where_and_writes_nothing(toy, path, says):
    pipeline = toy.pipeline([{"stage": "1 sensors", "for-each": "sensor",
                              "apply": [{"id": "toy.read_csv"}, {"id": "toy.export", "params": {"path": path}}]}])
    done = cli("run", toy.network, pipeline, "--plugin", PLUGIN)
    assert done.returncode == 2 and "Traceback" not in done.stderr
    said = [line for line in done.stderr.splitlines() if " · N1/S1/T-1 · " in line]
    assert len(said) == 1, "a value is reported once, not again by the checks after it"
    assert said[0].startswith(f"error: {pipeline}:pipeline[0].apply[1] · N1/S1/T-1 · stage '1 sensors' · toy.export: ")
    assert says in said[0]
    assert not toy.out.exists()

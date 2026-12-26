# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""What no pipeline or definition file can make sensepipe do."""

from __future__ import annotations

import json
import os
import stat
import sys
import textwrap
from pathlib import Path

import pytest
import xarray as xr

import sensepipe as sp
from conftest import PLUGIN, cli, export_step, protocol, write_pipeline

L1 = "{output_dir}/{station.id}/{sensor.id}.nc"


def sensors(*steps, path=L1):
    return [{"stage": "1 sensors", "for-each": "sensor", "apply": [{"id": "toy.read_csv"}, *steps, export_step(path)]}]


def errors(toy, pipeline, **options):
    return [p for p in sp.validate(toy.network, pipeline, plugins=[PLUGIN], **options) if p.severity == "error"]


# ------------------------------------------------------------------ imports and calls


def test_schema_imports_no_plugin_and_validate_and_plan_call_no_processor(toy, plugin_log, tmp_path):
    pipeline = toy.pipeline(sensors())
    assert cli("schema", "station", "--domain", toy.root / "domain.yaml").returncode == 0
    assert not plugin_log.exists()
    for command in ("validate", "plan"):
        done = cli(command, toy.network, pipeline, "--plugin", PLUGIN)
        assert done.returncode == 0, done.stderr
    assert plugin_log.read_text(encoding="utf-8").split("\n")[:-1] == ["import", "import"]
    assert not (toy.out).exists()
    assert cli("run", toy.network, pipeline, "--plugin", PLUGIN).returncode == 0
    assert "call toy.read_csv N1/S1/T-1" in plugin_log.read_text(encoding="utf-8")


def test_a_pipeline_cannot_name_a_plugin_file(toy):
    pipeline = toy.pipeline(sensors(), plugins=["./steps.py"])
    (toy.root / "steps.py").write_text("raise SystemExit('imported')\n", encoding="utf-8")
    found = errors(toy, pipeline)
    assert [p.location for p in found] == ["plugins[0]"]


def test_a_local_module_named_like_a_plugins_module_is_not_imported_in_its_place(toy, tmp_path):
    site = tmp_path / "site"
    (site / "toyshadow-1.0.dist-info").mkdir(parents=True)
    (site / "toyshadow-1.0.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: toyshadow\nVersion: 1.0\n",
                                                               encoding="utf-8")
    (site / "toyshadow-1.0.dist-info" / "entry_points.txt").write_text(
        "[sensepipe.plugins]\ntoyshadow = toyshadow_steps\n", encoding="utf-8")
    (site / "toyshadow_steps.py").write_text(textwrap.dedent("""
        import xarray as xr
        from sensepipe import processor

        @processor("shadow.mark")
        def mark(ds: xr.Dataset) -> xr.Dataset:
            return ds.assign_attrs(origin="installed")
    """), encoding="utf-8")
    for folder in (toy.root, toy.root / "S1"):
        (folder / "toyshadow_steps.py").write_text("raise SystemExit('the local module was imported')\n",
                                                   encoding="utf-8")
    pipeline = toy.pipeline(sensors({"id": "shadow.mark"}), plugins=["toyshadow_steps"])
    done = cli("run", toy.network, pipeline, "--plugin", PLUGIN, cwd=toy.root,
               env={"PYTHONPATH": str(site)})
    assert done.returncode == 0, done.stderr
    with xr.open_dataset(toy.out / "S1" / "T-1.nc") as ds:
        assert ds.attrs["origin"] == "installed"
    assert protocol(toy.out)["processors"]["shadow.mark"] == "package toyshadow 1.0"


def test_a_pipeline_naming_a_module_no_installed_plugin_names_is_invalid(toy):
    (problem,) = errors(toy, toy.pipeline(sensors(), plugins=["nowhere_steps"]))
    assert "no installed plugin names the module nowhere_steps" in problem.message


# ------------------------------------------------------------------ permissions


@pytest.mark.parametrize("top, location", [
    ({"policy": {"allow_delete": True}}, "policy"),
    ({"defaults": {"output_dir": "./out", "allow_write": "/"}}, "defaults"),
    ({"defaults": {"output_dir": "./out", "allow_delete": True}}, "defaults"),
])
def test_no_pipeline_file_grants_itself_a_permission(toy, top, location):
    found = errors(toy, toy.pipeline(sensors(), **top))
    assert found and all(p.location.startswith(location) for p in found)


def test_an_output_folder_outside_the_pipelines_folder_needs_allow_write(toy, tmp_path):
    pipeline = toy.pipeline(sensors(), defaults={"output_dir": "../elsewhere"})
    (problem,) = errors(toy, pipeline)
    assert problem.location == "defaults.output_dir" and "--out DIR" in problem.message
    assert "--allow-write DIR" in problem.message
    assert errors(toy, pipeline, allow_write=[tmp_path / "elsewhere"]) == []
    done = cli("plan", toy.network, pipeline, "--plugin", PLUGIN)
    assert done.returncode == 2 and "--allow-write" in done.stdout


@pytest.mark.parametrize("path", ["{output_dir}/../x/{sensor.id}.nc", "/tmp/{sensor.id}.nc"])
def test_a_write_outside_the_output_folder_is_refused(toy, path):
    found = errors(toy, toy.pipeline(sensors(path=path)))
    assert len(found) == 3 and all("lies outside the output folder" in p.message for p in found)
    assert all("--allow-write DIR" in p.message for p in found)


def test_a_link_out_of_the_output_folder_is_followed_and_refused(toy, tmp_path):
    (toy.out).mkdir()
    (tmp_path / "far").mkdir()
    (toy.out / "link").symlink_to(tmp_path / "far", target_is_directory=True)
    found = errors(toy, toy.pipeline(sensors(path="{output_dir}/link/{sensor.id}.nc")))
    assert len(found) == 3 and all(str(tmp_path / "far") in p.message for p in found)


def test_allow_write_adds_a_folder_and_nothing_else(toy, tmp_path):
    extra = tmp_path / "extra"
    pipeline = toy.pipeline(sensors(path=str(extra) + "/{sensor.id}.nc"))
    assert errors(toy, pipeline, allow_write=[extra]) == []
    result = sp.run(toy.network, pipeline, plugins=[PLUGIN], allow_write=[extra])
    assert sorted(p.name for p in extra.iterdir()) == ["T-1.nc", "T-2.nc", "T-3.nc"]
    assert protocol(toy.out)["permissions"]["allow_write"] == [str(extra.resolve())]
    assert result.status == "complete"
    other = toy.pipeline(sensors(path=str(tmp_path / "other") + "/{sensor.id}.nc"), name="other.yaml")
    assert len(errors(toy, other, allow_write=[extra])) == 3


def test_out_puts_the_output_elsewhere_while_the_raw_data_stay_read_only(toy, tmp_path):
    pipeline = toy.pipeline(sensors())
    data = toy.root / "data"
    for path in (*data.iterdir(), data, *toy.stations.values(), toy.network, pipeline):
        path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    try:
        done = cli("run", toy.network, pipeline, "--plugin", PLUGIN, "--out", tmp_path / "drive" / "out")
    finally:
        for path in (data, *data.iterdir(), *toy.stations.values(), toy.network, pipeline):
            path.chmod(path.stat().st_mode | stat.S_IWUSR)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "drive" / "out" / "S2" / "T-3.nc").exists() and not toy.out.exists()


# ------------------------------------------------------------------ what is reserved


@pytest.mark.parametrize("target", ["definition", "pipeline", "domain", "plugin", "raw", "protocol", "latest"])
def test_a_reserved_file_is_written_under_no_grant(toy, target):
    paths = {"definition": toy.stations["S1"], "pipeline": toy.root / "pipeline.yaml",
             "domain": toy.root / "domain.yaml", "plugin": PLUGIN, "raw": toy.raw["T-2"],
             "protocol": toy.out / "processing" / "20260101T000000Z-0000.protocol.json",
             "latest": toy.out / "processing.protocol.json"}
    stages = sensors() + [{"stage": "2 one more", "for-each": "station", "having": {"id": "S2"},
                           "input": "list", "apply": [{"id": "toy.read_nc", "params": {"path": L1}},
                                                      {"id": "toy.stack"}, export_step(str(paths[target]))]}]
    pipeline = toy.pipeline(stages)
    found = errors(toy, pipeline, allow_write=["/"], allow_delete=True)
    assert len(found) == 1, found
    assert "no step may write it" in found[0].message or "which toy.read_csv reads earlier" in found[0].message


def test_reading_back_from_the_declared_producer_is_allowed(toy):
    stages = sensors() + [{"stage": "2 back", "for-each": "sensor",
                           "apply": [{"id": "toy.read_nc", "params": {"path": L1}}, {"id": "toy.values"}]}]
    assert errors(toy, toy.pipeline(stages)) == []


def test_a_step_that_would_overwrite_a_file_read_earlier_in_the_run_is_refused(toy):
    stages = [{"stage": "1 back", "for-each": "sensor", "apply": [
        {"id": "toy.read_nc", "params": {"path": "{output_dir}/in/{sensor.id}.nc"}}, {"id": "toy.values"}]},
        {"stage": "2 write", "for-each": "sensor", "apply": [
            {"id": "toy.read_csv"}, export_step("{output_dir}/in/{sensor.id}.nc")]}]
    found = errors(toy, toy.pipeline(stages))
    assert len(found) == 3 and all("which toy.read_nc reads earlier in the run" in p.message for p in found)


def test_a_file_written_twice_in_one_run_is_refused(toy):
    found = errors(toy, toy.pipeline(sensors(path="{output_dir}/{station.id}.nc")))
    assert len(found) == 1 and "written twice in one run" in found[0].message and found[0].key == "N1/S1/T-2"


# ------------------------------------------------------------------ what may be replaced


def test_a_rerun_replaces_its_own_files_and_records_it(toy):
    pipeline = toy.pipeline(sensors())
    first = sp.run(toy.network, pipeline, plugins=[PLUGIN])
    second = sp.run(toy.network, pipeline, plugins=[PLUGIN])
    replaced = protocol(toy.out, second.run_id)["replaced"]
    assert len(replaced) == 3 and all(entry["foreign"] is None for entry in replaced)
    assert first.run_id != second.run_id


@pytest.mark.parametrize("case", ["users", "changed", "other pipeline", "crash"])
def test_a_file_that_is_not_sensepipes_own_stops_the_plan_and_is_replaced_only_with_allow_delete(toy, case):
    pipeline = toy.pipeline(sensors())
    victim = toy.out / "S1" / "T-1.nc"
    if case == "users":
        victim.parent.mkdir(parents=True)
        victim.write_bytes(b"the user's own file")
    else:
        sp.run(toy.network, pipeline if case != "other pipeline" else toy.pipeline(sensors(), name="b.yaml"),
               plugins=[PLUGIN])
        if case == "changed":
            victim.write_bytes(victim.read_bytes() + b"\0")
        if case == "crash":  # the process died after the rename, before the protocol was final
            latest = protocol(toy.out)
            path = toy.out / "processing" / f"{latest['run_id']}.protocol.json"
            text = path.read_text(encoding="utf-8").replace('"status": "complete"', '"status": "running"')
            for copy in (path, toy.out / "processing.protocol.json"):
                copy.write_text(text, encoding="utf-8")
    found = errors(toy, pipeline)
    assert any(str(victim) in p.message and "not sensepipe's own" in p.message and "fresh --out" in p.message
               for p in found)
    if case == "crash":
        assert any("never finished" in p.message for p in found)
    shown = str(sp.plan(toy.network, pipeline, plugins=[PLUGIN]))
    assert f"replacement blocked: {victim} is not sensepipe's own (" in shown
    shown = str(sp.plan(toy.network, pipeline, plugins=[PLUGIN], allow_delete=True))
    assert f"replaces {victim}: not sensepipe's own" in shown
    result = sp.run(toy.network, pipeline, plugins=[PLUGIN], allow_delete=True)
    assert result.status == "complete"
    replaced = {entry["path"]: entry["foreign"] for entry in protocol(toy.out)["replaced"]}
    assert replaced[str(victim)] is not None


def test_a_failed_write_leaves_the_old_file_and_is_not_recorded(toy, monkeypatch):
    pipeline = toy.pipeline(sensors())
    sp.run(toy.network, pipeline, plugins=[PLUGIN])
    victim = toy.out / "S1" / "T-1.nc"
    before = victim.read_bytes()

    def broken(self, path, *args, **kwargs):
        Path(path).write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(xr.Dataset, "to_netcdf", broken)
    with pytest.raises(sp.StepError, match="disk full"):
        sp.run(toy.network, pipeline, plugins=[PLUGIN])
    assert victim.read_bytes() == before
    assert sorted(p.name for p in victim.parent.iterdir()) == ["T-1.nc", "T-2.nc"]
    assert protocol(toy.out)["written"] == [] and protocol(toy.out)["status"] == "stopped"


# ------------------------------------------------------------------ the end of a run


def test_ctrl_c_ends_the_run_as_interrupted(toy):
    pipeline = toy.pipeline(sensors({"id": "toy.interrupt", "params": {"when": ["T-2"]}}))
    with pytest.raises(KeyboardInterrupt):
        sp.run(toy.network, pipeline, plugins=[PLUGIN])
    record = protocol(toy.out)
    assert record["status"] == "interrupted" and record["exit_code"] == 1
    assert [entry["key"] for entry in record["written"]] == ["N1/S1/T-1"]
    done = cli("run", toy.network, pipeline, "--plugin", PLUGIN)
    assert done.returncode == 1 and "interrupted" in done.stderr


def test_a_failed_protocol_write_keeps_the_original_error(toy, monkeypatch):
    from sensepipe.execution import protocol as record

    pipeline = toy.pipeline(sensors({"id": "toy.fail", "params": {"when": ["T-2"]}}))

    def broken(self, status):
        raise OSError("protocol folder gone")

    monkeypatch.setattr(record.Record, "finish", broken)
    with pytest.raises(sp.StepError, match="toy failure for T-2"):
        sp.run(toy.network, pipeline, plugins=[PLUGIN])
    with pytest.raises(OSError, match="protocol folder gone"):
        sp.run(toy.network, toy.pipeline(sensors(), name="fine.yaml"), plugins=[PLUGIN], output_dir=toy.root / "o2")


def test_exit_codes_and_exceptions_agree(toy):
    good = toy.pipeline(sensors())
    bad = toy.pipeline(sensors({"id": "toy.nothing"}), name="bad.yaml")
    failing = toy.pipeline(sensors({"id": "toy.fail", "params": {"when": ["T-2"]}}), name="failing.yaml")
    def out(name):
        return ["--plugin", PLUGIN, "--out", toy.root / name]

    assert cli("run", toy.network, good, *out("a")).returncode == sp.run(
        toy.network, good, plugins=[PLUGIN], output_dir=toy.root / "b").exit_code == 0
    assert cli("run", toy.network, bad, *out("c")).returncode == sp.InvalidInput([]).exit_code == 2
    assert cli("run", toy.network, failing, *out("d")).returncode == sp.StepError("x").exit_code == 1
    partial = sp.run(toy.network, failing, plugins=[PLUGIN], keep_going=True, output_dir=toy.root / "e")
    assert cli("run", toy.network, failing, *out("f"), "--keep-going").returncode == partial.exit_code == 1


def test_run_ids_are_created_exclusively_and_a_collision_is_retried(toy, monkeypatch):
    import secrets

    from sensepipe.execution import protocol as record

    tokens = iter(["abcd", "abcd", "ef01"])
    monkeypatch.setattr(secrets, "token_hex", lambda n: next(tokens))
    monkeypatch.setattr(record, "now", lambda: __import__("datetime").datetime(2026, 1, 1, tzinfo=__import__(
        "datetime").timezone.utc))
    pipeline = toy.pipeline(sensors())
    first = sp.run(toy.network, pipeline, plugins=[PLUGIN])
    second = sp.run(toy.network, pipeline, plugins=[PLUGIN])
    assert (first.run_id, second.run_id) == ("20260101T000000Z-abcd", "20260101T000000Z-ef01")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_the_protocol_records_the_permissions(toy, tmp_path):
    extra = tmp_path / "x"
    sp.run(toy.network, toy.pipeline(sensors()), plugins=[PLUGIN], allow_write=[extra], allow_delete=True)
    assert protocol(toy.out)["permissions"] == {"output_dir": str(toy.out), "output_from": "defaults.output_dir",
                                                 "allow_write": [str(extra)], "allow_delete": True}
    assert os.access(toy.out / "processing.protocol.json", os.R_OK)


# ------------------------------------------------------------------ options and the engine's own files


@pytest.mark.parametrize("given", ["text", "path"])
def test_one_folder_given_as_text_or_a_path_is_one_folder(toy, tmp_path, given):
    extra = tmp_path / "extra"
    shown = sp.plan(toy.network, toy.pipeline(sensors()), plugins=PLUGIN if given == "text" else Path(PLUGIN),
                    allow_write=str(extra) if given == "text" else extra)
    assert shown.errors == []
    assert shown.roots == [toy.out, extra.resolve()]


@pytest.mark.parametrize("option, value", [("allow_write", 5), ("plugins", [PLUGIN, 5]), ("allow_delete", "false"),
                                           ("keep_going", 1), ("output_dir", 3), ("stages", 2),
                                           ("defaults", ["a"])])
def test_a_wrong_option_is_invalid_before_any_plugin_loads(toy, plugin_log, option, value):
    pipeline = toy.pipeline(sensors())
    given = {"plugins": [PLUGIN], option: value}
    (problem,) = sp.validate(toy.network, pipeline, **given)
    assert problem.message.startswith(f"{option}={value!r}: ") and "for example sp.run(" in problem.message
    assert [p.message for p in sp.plan(toy.network, pipeline, **given).problems] == [problem.message]
    with pytest.raises(sp.InvalidInput, match="for example"):
        sp.run(toy.network, pipeline, **given)
    assert not plugin_log.exists()


@pytest.mark.parametrize("given", ["text", "path"])
def test_the_domain_file_is_reserved_however_it_is_given(toy, given):
    stages = sensors() + [{"stage": "2 over", "for-each": "station", "having": {"id": "S2"}, "input": "list",
                           "apply": [{"id": "toy.read_nc", "params": {"path": L1}}, {"id": "toy.stack"},
                                     export_step(str(toy.root / "domain.yaml"))]}]
    pipeline = toy.root / "nodomain.yaml"
    pipeline.write_text(__import__("yaml").safe_dump({"defaults": {"output_dir": "./out"}, "pipeline": stages}),
                        encoding="utf-8")
    domain = toy.root / "domain.yaml"
    found = errors(toy, pipeline, domain=str(domain) if given == "text" else domain, allow_write=[toy.root],
                   allow_delete=True)
    assert [p.message for p in found] == [f"path: {domain} is the domain file; no step may write it"]


@pytest.mark.parametrize("case", ["unrelated text", "another run's copy", "a folder", "a link"])
def test_a_latest_protocol_that_is_no_copy_of_a_record_stops_the_plan_and_nothing_is_written(toy, tmp_path, case):
    pipeline = toy.pipeline(sensors())
    latest = toy.out / "processing.protocol.json"
    if case == "unrelated text":
        latest.parent.mkdir(parents=True)
        latest.write_text("my notes\n", encoding="utf-8")
    elif case == "another run's copy":
        sp.run(toy.network, pipeline, plugins=[PLUGIN])
        data = protocol(toy.out)
        latest.write_text(json.dumps({**data, "status": "partial"}), encoding="utf-8")
    elif case == "a folder":
        latest.mkdir(parents=True)
    else:
        latest.parent.mkdir(parents=True)
        (tmp_path / "mine.json").write_text("{}", encoding="utf-8")
        latest.symlink_to(tmp_path / "mine.json")
    before = {path: path.read_bytes() for path in toy.out.rglob("*") if path.is_file()}
    found = errors(toy, pipeline)
    assert [p.message for p in found if "processing.protocol.json" in p.message] == [
        f"{latest} is no copy of a protocol in {toy.out / 'processing'}, and a run would replace it: move it away, "
        "or use a fresh --out"]
    with pytest.raises(sp.InvalidInput):
        sp.run(toy.network, pipeline, plugins=[PLUGIN])
    assert {path: path.read_bytes() for path in toy.out.rglob("*") if path.is_file()} == before


def test_the_latest_protocol_of_a_finished_or_crashed_run_is_replaced(toy):
    pipeline = toy.pipeline(sensors())
    first = sp.run(toy.network, pipeline, plugins=[PLUGIN])
    record = toy.out / "processing" / f"{first.run_id}.protocol.json"
    started = {**json.loads(record.read_text(encoding="utf-8")), "status": "running", "finished": None}
    (toy.out / "processing.protocol.json").write_text(json.dumps(started), encoding="utf-8")  # the final copy missed
    second = sp.run(toy.network, pipeline, plugins=[PLUGIN], allow_delete=True)
    assert protocol(toy.out)["run_id"] == second.run_id


def test_a_protocol_folder_that_is_a_link_or_an_input_there_stops_the_plan(toy, tmp_path):
    pipeline = toy.pipeline(sensors())
    toy.out.mkdir()
    (tmp_path / "elsewhere").mkdir()
    (toy.out / "processing").symlink_to(tmp_path / "elsewhere")
    assert any("processing is a link" in p.message for p in errors(toy, pipeline))
    (toy.out / "processing").unlink()
    moved = toy.out / "processing" / "inside.yaml"
    write_pipeline(moved, sensors(), domain=str(toy.root / "domain.yaml"))
    found = [p.message for p in sp.validate(toy.network, moved, plugins=[PLUGIN], output_dir=toy.out)
             if p.severity == "error"]
    assert f"{moved} is the pipeline file, and lies where the engine writes its protocols: use another --out" in found


def test_a_run_stage_with_having_is_refused(toy):
    stages = [{"stage": "0 prepare", "for-each": "run", "having": {"enable_delete": True},
               "apply": [{"id": "clean_output_dir", "params": {"if_exists": "clean"}}]}, *sensors()]
    found = errors(toy, toy.pipeline(stages), allow_delete=True)
    assert [p.message for p in found] == [
        "a run stage has no entity for `having` to test: use it in a stage for-each scope"]


def test_clean_keeps_a_file_whose_folder_leads_elsewhere_since_it_was_written(toy):
    clean = {"stage": "0 prepare", "for-each": "run",
             "apply": [{"id": "clean_output_dir", "params": {"if_exists": "clean"}}]}
    sp.run(toy.network, toy.pipeline(sensors()), plugins=[PLUGIN])
    (toy.out / "S1").rename(toy.out / "moved")
    (toy.out / "S1").symlink_to(toy.out / "moved")
    shown = sp.plan(toy.network, toy.pipeline([clean, *sensors(path="{output_dir}/new/{sensor.id}.nc")]),
                    plugins=[PLUGIN], allow_delete=True)
    kept = sorted(path.name for path, why in shown.kept.items() if "leads elsewhere" in why)
    assert kept == ["T-1.nc", "T-2.nc"]
    assert sorted(path.name for path in shown.removals) == ["T-3.nc"]

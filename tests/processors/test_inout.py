# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The output folder, the files the definitions name, reading and writing, in runs."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest
import xarray as xr

import sensepipe as sp
from conftest import make_toy, protocol

L1 = "{output_dir}/{tag}/{sensor.id}.nc"


def sensors(*before, path=L1, tag="a"):
    return dict(stages=[{"stage": "1 sensors", "for-each": "sensor",
                         "apply": [*before, {"id": "read_raw"}, {"id": "export_nc", "params": {"path": path,
                                                                                               "level": "L1"}}]}],
                defaults={"output_dir": "./out", "tag": tag})


def errors(toy, pipeline, **options):
    return [p.message for p in sp.validate(toy.network, pipeline, **options) if p.severity == "error"]


def held(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


# ------------------------------------------------------------------ clean_output_dir


def test_keep_leaves_an_unrelated_file(toy):
    mine = toy.out / "notes.txt"
    mine.parent.mkdir(parents=True)
    mine.write_text("mine", encoding="utf-8")
    result = sp.run(toy.network, toy.pipeline(**sensors({"id": "clean_output_dir"})))
    assert result.status == "complete"
    assert mine.read_text(encoding="utf-8") == "mine"


def test_fail_stops_the_plan_when_the_folder_holds_files(toy):
    (toy.out).mkdir()
    (toy.out / "notes.txt").write_text("mine", encoding="utf-8")
    pipeline = toy.pipeline(**sensors({"id": "clean_output_dir", "params": {"if_exists": "fail"}}))
    with pytest.raises(sp.InvalidInput, match="if_exists: fail, and the output folder .* holds 1 file"):
        sp.run(toy.network, pipeline)
    assert held(toy.out) == ["notes.txt"]


def test_clean_needs_allow_delete(toy):
    pipeline = toy.pipeline(**sensors({"id": "clean_output_dir", "params": {"if_exists": "clean"}}))
    assert any("allow it with --allow-delete" in m for m in errors(toy, pipeline))


def test_clean_removes_exactly_the_files_earlier_runs_wrote(toy):
    for tag in ("a", "b"):
        assert sp.run(toy.network, toy.pipeline(**sensors(tag=tag))).status == "complete"
    (toy.out / "notes.txt").write_text("mine", encoding="utf-8")
    changed = toy.out / "b" / "T-3.nc"
    changed.write_bytes(changed.read_bytes() + b"\0")
    pipeline = toy.pipeline(**sensors({"id": "clean_output_dir", "params": {"if_exists": "clean"}}, tag="c"))
    shown = sp.plan(toy.network, pipeline, allow_delete=True)
    assert any(f"keeps {changed}" in p.message and p.severity == "warning" for p in shown.problems)
    result = sp.run(toy.network, pipeline, allow_delete=True)
    assert result.status == "complete"
    assert sorted(p.relative_to(toy.out).as_posix() for p in result.removed) == [
        "a/T-1.nc", "a/T-2.nc", "a/T-3.nc", "b/T-1.nc", "b/T-2.nc"]
    files = held(toy.out)
    assert [f for f in files if not f.startswith("processing")] == [
        "b/T-3.nc", "c/T-1.nc", "c/T-2.nc", "c/T-3.nc", "notes.txt"]
    assert len([f for f in files if f.startswith("processing/")]) == 3
    assert (toy.out / "a").is_dir()
    assert sorted(Path(e["path"]).name for e in protocol(toy.out)["removed"]) == ["T-1.nc", "T-1.nc", "T-2.nc",
                                                                                 "T-2.nc", "T-3.nc"]


def test_clean_refuses_to_remove_a_file_the_run_reads(toy):
    sp.run(toy.network, toy.pipeline(**sensors()))
    steps = [{"id": "clean_output_dir", "params": {"if_exists": "clean"}},
             {"id": "read_nc", "params": {"path": "{output_dir}/a/{sensor.id}.nc"}}]
    pipeline = toy.pipeline([{"stage": "1 again", "for-each": "sensor", "apply": steps}])
    found = errors(toy, pipeline, allow_delete=True)
    assert any("if_exists: clean would remove" in m and "a/T-1.nc" in m for m in found)


# ------------------------------------------------------------------ check_files


def test_check_files_resolves_against_the_definition_file(toy, tmp_path, monkeypatch):
    pipeline = toy.pipeline([{"stage": "check", "for-each": "sensor", "apply": [{"id": "check_files"}]}])
    for folder in (tmp_path, toy.root / "S1"):
        monkeypatch.chdir(folder)
        assert sp.run(toy.network, pipeline).status == "complete"


def test_check_files_names_the_entity_and_the_resolved_path(tmp_path):
    toy = make_toy(tmp_path / "t", sensors={"T-2": {"raw_options": {"calibration_file": "../cal/T-2.txt"}}})
    pipeline = toy.pipeline([{"stage": "check", "for-each": "sensor", "apply": [{"id": "check_files"}]}])
    with pytest.raises(sp.StepError, match=f"N1/S1/T-2: {toy.root / 'cal' / 'T-2.txt'} does not exist"):
        sp.run(toy.network, pipeline)
    lenient = toy.pipeline([{"stage": "check", "for-each": "sensor",
                             "apply": [{"id": "check_files", "params": {"fail_on_missing": False}}]}], name="b.yaml")
    assert sp.run(toy.network, lenient).status == "complete"


# ------------------------------------------------------------------ read_raw


def profile_toy(tmp_path, text, **attrs):
    toy = make_toy(tmp_path / "p", stations={"S1": ["P-1"]}, sensors={"P-1": {"raw": "../data/P-1.txt", **attrs}})
    (toy.root / "data" / "P-1.txt").write_text(text, encoding="utf-8")
    return toy


PROFILE = ("time;pressure (dbar);temperature (degC)\n2026-01-01T00:00:00Z;1.0;10.5\n"
           "2026-01-01T00:00:01Z;2.0;10.25\n")


def test_read_raw_reads_with_the_options_given(tmp_path):
    toy = profile_toy(tmp_path, PROFILE, raw_format="csv", raw_options={"delimiter": ";"})
    pipeline = toy.pipeline(**sensors(path="{output_dir}/{sensor.id}.nc"))
    sp.run(toy.network, pipeline)
    with xr.open_dataset(toy.out / "P-1.nc") as ds:
        assert ds["pressure"].attrs["units"] == "dbar"
        assert ds["temperature"].values.tolist() == [10.5, 10.25]
        assert ds.sizes["time"] == 2
        assert ds.attrs["raw_sha256"] == hashlib.sha256((toy.root / "data" / "P-1.txt").read_bytes()).hexdigest()


def test_read_raw_passes_metadata_to_senselib_and_hashes_its_file(tmp_path):
    toy = profile_toy(tmp_path, PROFILE, raw_format="csv", raw_options={"delimiter": ";"})
    meta = toy.root / "meta.json"
    meta.write_text('{"global": {"institution": "From the file", "comment": "file"}, '
                    '"variables": {"pressure": {"long_name": "pressure from the file"}}}', encoding="utf-8")
    read = {"id": "read_raw", "params": {"metadata_file": "meta.json", "metadata": {"global": {"comment": "step"}}}}
    sp.run(toy.network, toy.pipeline([{"stage": "1 sensors", "for-each": "sensor", "apply": [
        read, {"id": "export_nc", "params": {"path": "{output_dir}/{sensor.id}.nc", "level": "L1"}}]}]))
    with xr.open_dataset(toy.out / "P-1.nc") as ds:
        assert (ds.attrs["institution"], ds.attrs["comment"]) == ("From the file", "step")
        assert ds["pressure"].attrs["long_name"] == "pressure from the file"
    assert protocol(toy.out)["inputs"][str(meta)] == hashlib.sha256(meta.read_bytes()).hexdigest()


def test_read_raw_missing_reader_and_missing_time_axis_differ(tmp_path):
    # A missing reader only matters for running: a warning in validate, refused by run before any write.
    toy = profile_toy(tmp_path, PROFILE, raw_format="nope")
    pipeline = toy.pipeline(**sensors())
    (warning,) = [p for p in sp.validate(toy.network, pipeline) if p.severity == "warning"]
    assert "format 'nope': SenseLib has no such reader here (readers: csv, netcdf)" in warning.message
    assert warning.message.endswith("(run refuses this)") and errors(toy, pipeline) == []
    with pytest.raises(sp.InvalidInput) as caught:
        sp.run(toy.network, pipeline)
    assert [p.severity for p in caught.value.problems] == ["error"] and not toy.out.exists()
    toy = profile_toy(tmp_path / "x", PROFILE.replace("time;", "index;").replace("2026-01-01T00:00:0", "1"),
                      raw_format="csv", raw_options={"delimiter": ";", "time_column": "none"})
    with pytest.raises(sp.StepError, match="P-1.txt has no time axis"):
        sp.run(toy.network, toy.pipeline(**sensors()))
    toy = profile_toy(tmp_path / "y", PROFILE)
    assert any("P-1.txt: no reader knows its extension" in p.message and p.blocks_run
               for p in sp.validate(toy.network, toy.pipeline(**sensors())))


# ------------------------------------------------------------------ read_nc


def opened(path: Path) -> bool:
    fds = Path("/proc/self/fd")
    return any(os.path.realpath(fd) == str(path) for fd in fds.iterdir())


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="open files are listed in /proc on Linux")
def test_read_nc_reads_this_runs_file_and_closes_it(toy):
    stages = sensors()["stages"] + [{"stage": "2 again", "for-each": "sensor",
                                      "apply": [{"id": "read_nc", "params": {"path": L1}},
                                                {"id": "export_nc", "params": {"path": "{output_dir}/L2/{sensor.id}.nc",
                                                                               "level": "L2"}}]}]
    pipeline = toy.pipeline(stages, defaults={"output_dir": "./out", "tag": "a"})
    assert sp.run(toy.network, pipeline).status == "complete"
    assert not opened(toy.out / "a" / "T-1.nc")
    restart = sp.run(toy.network, pipeline, stages="2")
    assert restart.status == "complete"
    # Read by another pipeline, the file is an input from elsewhere; broken, it fails the read and is closed.
    (toy.out / "a" / "T-1.nc").write_bytes(b"not netcdf")
    other = [{**stages[1], "apply": [stages[1]["apply"][0]]}]
    result = sp.run(toy.network, toy.pipeline(other, name="b.yaml", defaults={"output_dir": "./out", "tag": "a"}),
                    keep_going=True)
    assert [f.key for f in result.failures] == ["N1/S1/T-1"]
    assert not opened(toy.out / "a" / "T-1.nc")

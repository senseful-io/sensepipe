# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Attributes and variables: set, rename, drop."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from samples import series

import sensepipe as sp
from conftest import make_toy, protocol


def checked():
    return sp.apply("qc_gross_range", series([1, 2]), variables={"x": {"suspect": [0, 10], "fail": [0, 10]}})


def test_set_attrs_global_and_variable():
    ds = series([1, 2])
    before = ds.copy(deep=True)
    out = sp.apply("set_attrs", ds, global_attrs={"title": "T", "summary": "checked", "version": 2},
                   variables={"x": {"long_name": "x value", "valid_range": [0, 10]}})
    assert out.attrs == {"title": "T", "summary": "checked", "version": 2}
    assert out["x"].attrs["long_name"] == "x value"
    assert out["x"].attrs["valid_range"].tolist() == [0, 10]
    xr.testing.assert_identical(ds, before)


@pytest.mark.parametrize(("params", "message"), [
    ({"global_attrs": {"history": "x"}}, "global_attrs.history: sensepipe writes it itself"),
    ({"global_attrs": {"processing_level": "L9"}}, "sensepipe writes it itself"),
    ({"global_attrs": {"sensepipe_run_id": "x"}}, "sensepipe writes it itself"),
    ({"variables": {"x": {"units": "K"}}}, "variables.x.units: units changes how values are read"),
    ({"global_attrs": {"flag": True}}, "netCDF stores no True"),
    ({"global_attrs": {"nested": {"a": 1}}}, "is no attribute value netCDF stores"),
    ({"variables": {"y": {"long_name": "y"}}}, "variables.y: no such variable"),
])
def test_set_attrs_refuses(params, message):
    with pytest.raises(ValueError, match=message):
        sp.apply("set_attrs", series([1, 2]), **params)


def profile(tmp_path, text):
    path = tmp_path / "profile.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_set_attrs_from_a_profile_which_the_step_overrides(tmp_path):
    path = profile(tmp_path, "global_attrs: {title: From the file, license: CC-BY-4.0}\n"
                             "variables:\n  x: {long_name: from the file, comment: kept}\n  w: {long_name: w}\n")
    ctx = sp.context()
    out = sp.apply("set_attrs", series([1, 2]), global_attrs={"title": "T"}, variables={"x": {"long_name": "x value"}},
                   file=path, ctx=ctx)
    assert out.attrs == {"title": "T", "license": "CC-BY-4.0"}
    assert out["x"].attrs == {"units": "degC", "long_name": "x value", "comment": "kept"}
    assert ctx.notes == ["set 2 global and 2 variable attributes",
                         "profile.yaml names variables the dataset lacks, skipped: w"]
    with pytest.raises(ValueError, match="variables.w: no such variable"):
        sp.apply("set_attrs", series([1, 2]), variables={"w": {"long_name": "w"}}, file=path)


@pytest.mark.parametrize(("text", "message"), [
    ("variables:\n  x: {units: K}\n", "profile.yaml: variables.x.units: units changes how values are read"),
    ("global_attrs: {history: x}\n", "profile.yaml: global_attrs.history: sensepipe writes it itself"),
    ("global_attrs: {code: 017}\n", "017 is not a number in JSON form"),
    ("global: {title: T}\n", "unknown key `global`; the closest match is `global_attrs`"),
])
def test_set_attrs_refuses_a_profile_in_validate_and_in_the_call(tmp_path, text, message):
    path = profile(tmp_path, text)
    with pytest.raises((ValueError, sp.InvalidInput), match=message):
        sp.apply("set_attrs", series([1, 2]), file=path)
    toy = make_toy(tmp_path / "toy", stations={"S1": ["T-1"]})
    pipeline = toy.pipeline([{"stage": "S", "for-each": "sensor",
                              "apply": [{"id": "read_raw"}, {"id": "set_attrs", "params": {"file": str(path)}}]}])
    (problem,) = [p for p in sp.validate(toy.network, pipeline) if p.severity == "error"]
    assert message in problem.message and problem.message.startswith("profile.yaml: ")


def test_rename_vars_with_flags_and_references():
    ds = checked().assign(z=("time", [0.5, 0.7], {"coordinates": "x"}))
    out = sp.apply("rename_vars", ds, mapping={"x": "y"})
    assert sorted(out.variables) == ["time", "y", "y_qc", "y_qc_gross_range", "z"]
    assert out["y"].attrs["ancillary_variables"] == "y_qc y_qc_gross_range"
    assert out["z"].attrs["coordinates"] == "y"
    with pytest.raises(ValueError, match="z exists already: renaming x would replace it"):
        sp.apply("rename_vars", ds, mapping={"x": "z"})
    with pytest.raises(ValueError, match="no variable 'w'"):
        sp.apply("rename_vars", ds, mapping={"w": "v"})


def test_drop_vars_names_patterns_and_flags():
    ctx = sp.context()
    ds = checked().assign(y=("time", [3.0, 4.0]), y_extra=("time", [5.0, 6.0]))
    out = sp.apply("drop_vars", ds, names=["x"], patterns=["y_*", "nothing*"], ctx=ctx)
    assert sorted(out.variables) == ["time", "y"]
    assert "pattern 'nothing*' matches no variable" in ctx.notes
    assert ctx.notes[-1] == "dropped x, y_extra, x_qc_gross_range, x_qc"
    with pytest.raises(ValueError, match="no variable 'w'"):
        sp.apply("drop_vars", ds, names=["w"])


def test_drop_vars_keeps_links_of_what_stays_and_refuses_needed_coordinates():
    out = sp.apply("drop_vars", checked(), names=["x_qc_gross_range"])
    assert out["x"].attrs["ancillary_variables"] == "x_qc"
    ds = xr.Dataset({"v": ("level", [1.0, 2.0])}, coords={"level": [0, 1]})
    with pytest.raises(ValueError, match="level is a coordinate that v still need"):
        sp.apply("drop_vars", ds, names=["level"])
    assert np.array_equal(sp.apply("drop_vars", ds, names=["v"])["level"].values, [0, 1])


def test_set_attrs_refuses_unsigned_inline_and_in_a_profile(tmp_path):
    with pytest.raises(ValueError, match="variables.x._Unsigned: _Unsigned changes how values are read"):
        sp.apply("set_attrs", series([-1, 1]), variables={"x": {"_Unsigned": "true"}})
    path = profile(tmp_path, 'variables:\n  x: {_Unsigned: "true"}\n')
    with pytest.raises(ValueError, match="profile.yaml: variables.x._Unsigned: _Unsigned changes how values are read"):
        sp.apply("set_attrs", series([-1, 1]), file=path)


def test_rename_and_drop_follow_the_references_a_file_read_gave(tmp_path):
    ds = xr.Dataset({"v": ("time", [1.0, 2.0])}, coords={"time": series([1, 2])["time"].values,
                                                           "lat": ("time", [54.0, 54.1])})
    ds.to_netcdf(tmp_path / "in.nc")
    read = sp.apply("read_nc", path=tmp_path / "in.nc")
    assert read["v"].encoding["coordinates"] == "lat"
    renamed = sp.apply("rename_vars", read, mapping={"lat": "latitude"})
    assert renamed["v"].encoding["coordinates"] == "latitude"
    renamed.to_netcdf(tmp_path / "out.nc")
    with xr.open_dataset(tmp_path / "out.nc", decode_coords=False) as written:
        assert written["v"].attrs["coordinates"] == "latitude"
    dropped = sp.apply("drop_vars", read.reset_coords("lat"), names=["lat"])
    assert "coordinates" not in dropped["v"].encoding and read["v"].encoding["coordinates"] == "lat"


def test_a_file_name_in_an_attribute_stays_text(tmp_path):
    toy = make_toy(tmp_path / "toy", stations={"S1": ["T-1"]})
    (toy.root / "archive.txt").write_text("not read\n", encoding="utf-8")
    pipeline = toy.pipeline([{"stage": "S", "for-each": "sensor", "apply": [
        {"id": "read_raw"}, {"id": "set_attrs", "params": {"global_attrs": {"source_file": "archive.txt"}}},
        {"id": "export_nc", "params": {"path": "{output_dir}/{sensor.id}.nc", "level": "L1"}}]}])
    result = sp.run(toy.network, pipeline)
    (entry,) = protocol(toy.out, result.run_id)["written"]
    assert list(entry["inputs"]) == [str(toy.raw["T-1"])]
    with xr.open_dataset(toy.out / "T-1.nc") as ds:
        assert ds.attrs["source_file"] == "archive.txt"

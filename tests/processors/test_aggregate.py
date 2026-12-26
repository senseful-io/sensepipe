# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Combining the children's datasets."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from samples import family, flagged, minutes, series, values

import sensepipe as sp


def members(**datasets: xr.Dataset) -> sp.DatasetList:
    return sp.DatasetList(datasets)


def test_concat_along_a_new_dim_by_key():
    ctx = family(["A", "B"])
    a = flagged(series([1, 2]), "x", [1, 4]).assign_attrs(history="read a\nchecked a")
    b = series([3, 4], at=[1, 2]).assign_attrs(institution="lab", title="b", history="read b")
    out = sp.apply("aggregate_ds", members(A=a.assign_attrs(institution="lab", title="a"), B=b), ctx=ctx)
    assert out["element"].values.tolist() == ["A", "B"]
    assert out["x"].dims == ("element", "time")
    assert np.isnan(out["x"].values[1, 0])  # B has no value at minute 0
    assert out["x_qc"].dtype == np.int8
    assert out["x_qc"].values.tolist() == [[1, 4, 9], [9, 2, 2]]
    assert out["x"].attrs["units"] == "degC"
    assert out.attrs["institution"] == "lab" and "title" not in out.attrs
    assert out.attrs["id"] == "P1"
    assert out.attrs["sensepipe_members"] == "A, B"
    assert "sensepipe_members_missing" not in out.attrs
    assert out.attrs["history"].splitlines() == [
        "[A] read a", "[A] checked a", "[B] read b", "aggregate of 2 element datasets by key: A, B"]


def test_untested_member_gets_2_where_present_and_9_where_missing():
    ctx = family(["A", "B"])
    out = sp.apply("aggregate_ds", members(A=flagged(series([1, 2]), "x", [1, 1]), B=series([3, np.nan])), ctx=ctx)
    assert out["x_qc"].values.tolist() == [[1, 1], [2, 9]]


def test_missing_child_and_reverse_order_give_the_same_values_per_key():
    ctx = family(["A", "B", "C"])
    a, b = series([1, 2]), series([3, 4])
    forward = sp.apply("aggregate_ds", members(A=a, B=b), ctx=ctx)
    backward = sp.apply("aggregate_ds", members(B=b, A=a), ctx=ctx)
    assert forward.attrs["sensepipe_members_missing"] == "C"
    for key in ("A", "B"):
        xr.testing.assert_identical(forward["x"].sel(element=key), backward["x"].sel(element=key))


def test_sort_by_is_stable():
    ctx = family(["A", "B", "C"], {"A": {"rank": 2}, "B": {"rank": 1}, "C": {"rank": 2}})
    out = sp.apply("aggregate_ds", members(A=series([1]), B=series([2]), C=series([3])), sort_by=["rank"], ctx=ctx)
    assert out["element"].values.tolist() == ["B", "A", "C"]
    with pytest.raises(ValueError, match="depth: A, B, C has no such attribute"):
        sp.apply("aggregate_ds", members(A=series([1]), B=series([2]), C=series([3])), sort_by=["depth"], ctx=ctx)


def test_units_must_agree_in_concat_and_merge():
    ctx = family(["A", "B"])
    for method in ("concat", "merge"):
        with pytest.raises(ValueError, match="x is in degC in A and in K in B: convert one first"):
            sp.apply("aggregate_ds", members(A=series([1]), B=series([2], units="K")), method=method, ctx=ctx)


def test_merge_complementary_variables_and_refuse_differing_values():
    ctx = family(["A", "B"])
    out = sp.apply("aggregate_ds", members(A=series([1, 2]), B=series([5, 6], name="y")), method="merge", ctx=ctx)
    assert sorted(out.data_vars) == ["x", "y"]
    with pytest.raises(ValueError, match="cannot be combined with merge"):
        sp.apply("aggregate_ds", members(A=series([1, 2]), B=series([1, 3])), method="merge", ctx=ctx)


def test_estimate_above_max_bytes_stops_before_aligning():
    ctx = family(["A", "B"])
    a, b = series(np.zeros(100)), series(np.zeros(100), at=np.arange(100) + 0.5)
    with pytest.raises(ValueError, match=r"the aggregate would take about .* GB, above max_bytes"):
        sp.apply("aggregate_ds", members(A=a, B=b), max_bytes=1000, ctx=ctx)


def scans(values_, pressure, stamp):
    return xr.Dataset({"temperature": ("sample", np.asarray(values_, dtype=float), {"units": "degC"}),
                       "pressure": ("sample", np.asarray(pressure, dtype=float), {"units": "dbar"})},
                      attrs={"source": stamp})


def test_concat_along_an_existing_dim_with_ids_and_labels():
    ctx = family(["S01", "S02"], {"S01": {"latitude": 54.1, "depth": 20.0}, "S02": {"latitude": 54.3, "depth": 30.0}})
    out = sp.apply("aggregate_ds", members(S01=scans([5, 6], [1, 2], "x"), S02=scans([7], [1], "y")), dim="sample",
                   labels=["latitude", "depth"], ctx=ctx)
    assert out.sizes["sample"] == 3
    assert out["element"].values.tolist() == ["S01", "S01", "S02"]
    assert out["latitude"].values.tolist() == [54.1, 54.1, 54.3]
    assert out["latitude"].attrs["units"] == "degrees_north"
    assert out["depth"].attrs == {"units": "m", "standard_name": "depth", "long_name": "depth", "positive": "down",
                                  "axis": "Z"}
    assert "source" not in out.attrs


def test_concatenation_takes_only_the_variables_with_the_dim():
    ctx = family(["A", "B"])
    shared = xr.Dataset({"x": ("sample", [1.0]), "offset": ((), 2.0)})
    out = sp.apply("aggregate_ds", members(A=shared, B=shared.assign(x=("sample", [3.0]))), dim="sample", ctx=ctx)
    assert out["x"].values.tolist() == [1.0, 3.0]
    assert out["offset"].dims == ()


def test_shared_bounds_are_one_variable():
    ctx = family(["A", "B"])
    first = sp.apply("bin_average", xr.Dataset({"v": ("scan", [1.0, 2.0]), "pressure": ("scan", [0.5, 1.5])}),
                     coord="pressure", size=1.0)
    second = sp.apply("bin_average", xr.Dataset({"v": ("scan", [3.0]), "pressure": ("scan", [2.5])}),
                      coord="pressure", size=1.0)
    out = sp.apply("aggregate_ds", members(A=first, B=second), ctx=ctx)
    assert out["pressure"].values.tolist() == [0.5, 1.5, 2.5]
    assert out["pressure_bnds"].dims == ("pressure", "bnds")
    assert out["pressure_bnds"].values.tolist() == [[0, 1], [1, 2], [2, 3]]
    assert values(out, "v_count")[0] == [1, 1, 0]


def cast(pressure, start):
    n = len(pressure)
    return xr.Dataset({"temperature": ("time", np.linspace(10, 9, n), {"units": "degC"}),
                       "pressure": ("time", np.asarray(pressure, dtype=float), {"units": "dbar"})},
                      coords={"time": np.datetime64(start, "ns") + np.arange(n) * np.timedelta64(1, "s")})


def test_binned_profiles_side_by_side_then_end_to_end():
    binned = {key: sp.apply("bin_average", cast(p, start), coord="pressure", size=1.0)
              for key, p, start in (("S01-1", [0.2, 0.9, 1.0], "2026-01-01T10:00"),
                                    ("S01-2", [0.6, 1.2], "2026-01-01T11:00"),
                                    ("S02-1", [0.4, 1.6, 2.5], "2026-01-01T12:00"))}
    series = {}
    for station, casts in (("S01", ["S01-1", "S01-2"]), ("S02", ["S02-1"])):
        series[station] = sp.apply("aggregate_ds", members(**{c: binned[c] for c in casts}), dim="sample",
                                   ctx=family(casts, parent=station))
    s01 = series["S01"]
    assert s01["temperature"].dims == ("sample", "pressure")
    assert s01["time"].dims == ("sample",) and s01["time_bnds"].dims == ("sample", "bnds")
    assert values(s01, "temperature_count") == [[2, 1], [1, 1]]
    ctx = family(["S01", "S02"], {"S01": {"latitude": 54.1}, "S02": {"latitude": 54.2}}, parent="NS-2026")
    cruise = sp.apply("aggregate_ds", members(S01=s01, S02=series["S02"]), dim="sample", labels=["latitude"],
                      ctx=ctx)
    assert cruise["sample"].values.tolist() == ["S01-1", "S01-2", "S02-1"]
    assert cruise["element"].values.tolist() == ["S01", "S01", "S02"]
    assert cruise["latitude"].values.tolist() == [54.1, 54.1, 54.2]
    assert cruise["pressure"].values.tolist() == [0.5, 1.5, 2.5]
    assert cruise["pressure_bnds"].values.tolist() == [[0, 1], [1, 2], [2, 3]]
    assert values(cruise, "temperature_count")[1] == [1, 1, 0]


def test_a_series_of_one_profile_has_the_shape_of_a_longer_one():
    binned = {key: sp.apply("bin_average", cast(p, start), coord="pressure", size=1.0)
              for key, p, start in (("S01-1", [0.2, 0.9, 1.0], "2026-01-01T10:00"),
                                    ("S02-1", [0.4, 1.6, 2.5], "2026-01-01T12:00"))}
    series = {station: sp.apply("aggregate_ds", members(**{key: binned[key]}), dim="sample",
                                ctx=family([key], parent=station))
              for station, key in (("S01", "S01-1"), ("S02", "S02-1"))}
    assert series["S01"]["time"].dims == ("sample",)
    cruise = sp.apply("aggregate_ds", members(**series), dim="sample", ctx=family(["S01", "S02"], parent="NS-2026"))
    assert cruise["sample"].values.tolist() == ["S01-1", "S02-1"]
    assert cruise["time"].values.tolist() == [binned["S01-1"]["time"].values.item(),
                                              binned["S02-1"]["time"].values.item()]


def test_bounds_that_vary_along_an_existing_dim_are_concatenated_with_it():
    def legs(top):
        z = np.array([0.5, 1.5][:top])
        return xr.Dataset({"temperature": (("leg", "pressure"), np.ones((2, top)), {"units": "degC"}),
                           "pressure_bnds": (("leg", "pressure", "bnds"), np.stack([np.stack([z - 0.5, z + 0.5], 1)] * 2))},
                          coords={"pressure": ("pressure", z, {"bounds": "pressure_bnds"})})
    out = sp.apply("aggregate_ds", members(A=legs(2), B=legs(1)), dim="leg", ctx=family(["A", "B"], parent="C"))
    assert out["pressure_bnds"].dims == ("leg", "pressure", "bnds") and out.sizes["leg"] == 4
    assert out["element"].values.tolist() == ["A", "A", "B", "B"]


def test_one_quantity_along_different_dimensions_is_refused_before_aligning():
    ctx = family(["A", "B"])
    a = xr.Dataset({"v": ("time", np.arange(100.0))}, coords={"time": minutes(range(100))})
    b = xr.Dataset({"v": ("pressure", np.arange(100.0))}, coords={"pressure": np.arange(100.0)})
    with pytest.raises(ValueError, match="v lies along time in A and along pressure in B: the members cannot be "
                                         "aligned without repeating values"):
        sp.apply("aggregate_ds", members(A=a, B=b), max_bytes=5000, ctx=ctx)


def test_a_label_or_member_id_named_like_a_variable_of_the_members_is_refused():
    ctx = family(["A", "B"], {"A": {"depth": 100}, "B": {"depth": 200}})
    measured = {key: series([1, 2]).assign(depth=("time", [10.0, 11.0])) for key in ("A", "B")}
    with pytest.raises(ValueError, match="depth: the aggregate would make a variable of this name, and the members "
                                         "have one already"):
        sp.apply("aggregate_ds", members(**measured), labels=["depth"], ctx=ctx)
    along = {key: series([1, 2]).assign(element=("time", ["a", "b"])) for key in ("A", "B")}
    with pytest.raises(ValueError, match="element: the aggregate would make a variable of this name"):
        sp.apply("aggregate_ds", members(**along), dim="time", ctx=ctx)


def test_an_untested_member_gets_each_tests_flag_and_keeps_its_links_in_the_file(tmp_path):
    from sensepipe.execution.netcdf import write_netcdf

    ctx = family(["A", "B"])
    tested = sp.apply("qc_gross_range", series([1, 20]), variables={"x": {"suspect": [0, 10], "fail": [0, 30]}})
    out = sp.apply("aggregate_ds", members(A=tested, B=series([3, np.nan])), ctx=ctx)
    write_netcdf(out, tmp_path / "out.nc")
    with xr.open_dataset(tmp_path / "out.nc") as reopened:
        assert values(reopened, "x_qc") == [[1, 3], [2, 9]]
        assert values(reopened, "x_qc_gross_range") == [[1, 3], [2, 9]]
        assert reopened["x"].attrs["ancillary_variables"] == "x_qc x_qc_gross_range"


def test_bin_average_refuses_a_count_named_like_a_variable():
    ds = xr.Dataset({"v": ("row", [1.0, 2.0]), "v_count": ("row", [3.0, 9.0]), "z": ("row", [0.0, 0.5])})
    with pytest.raises(ValueError, match="v_count: the result would hold two variables of this name"):
        sp.apply("bin_average", ds, coord="z", size=1.0)

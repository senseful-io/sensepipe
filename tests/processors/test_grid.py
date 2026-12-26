# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Gridding in time, regridding and binning."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from samples import FLAG, flagged, minutes, series, stamps, values

import sensepipe as sp


def test_linear_between_samples_and_nothing_extrapolated():
    out = sp.apply("grid_time", series([2, 6], at=[0, 10]), freq="5min", end="2026-01-01T00:20:00Z")
    assert stamps(out["time"]) == stamps(minutes([0, 5, 10, 15, 20]))
    assert values(out, "x") == [2.0, 4.0, 6.0, None, None]
    assert out["x"].attrs["cell_methods"] == "time: point (linear interpolation)"
    assert out.attrs["time_coverage_resolution"] == "P0DT0H5M0S"


def test_interpolation_never_bridges_a_rejection():
    out = sp.apply("grid_time", series([2, 100, 6], at=[0, 5, 10], flags=[1, 4, 1]), freq="5min", max_gap="10min")
    assert values(out, "x") == [2.0, None, 6.0]
    assert values(out, "x_qc") == [1, 9, 1]
    out = sp.apply("grid_time", series([2, 6], at=[0, 10], flags=[1, 4]), freq="5min")
    assert values(out, "x") == [2.0, None, None]
    assert values(out, "x_qc") == [1, 9, 9]


def test_flag_is_the_worst_of_the_samples_never_interpolated():
    out = sp.apply("grid_time", series([2, 6], at=[0, 10], flags=[1, 3]), freq="5min", exclude_flags=[4])
    assert values(out, "x") == [2.0, 4.0, 6.0]
    assert values(out, "x_qc") == [1, 3, 3]
    assert out["x_qc"].dtype == np.int8


def test_gap_longer_than_max_gap():
    out = sp.apply("grid_time", series([2, 6], at=[0, 30]), freq="10min", max_gap="20min")
    assert values(out, "x") == [2.0, None, None, 6.0]


def test_times_must_increase():
    with pytest.raises(ValueError, match="times must increase strictly; record 2"):
        sp.apply("grid_time", series([1, 2, 3], at=[0, 10, 10]), freq="5min")


def test_nearest_takes_the_earlier_sample_on_a_tie_and_does_not_extrapolate():
    out = sp.apply("grid_time", series([1, 2], at=[0, 10]), freq="10min", method="nearest",
                   start="2026-01-01T00:05:00Z")
    assert values(out, "x") == [1.0]
    out = sp.apply("grid_time", series([1, 2], at=[0, 5]), freq="5min", method="nearest",
                   start="2025-12-31T23:55:00Z", end="2026-01-01T00:10:00Z")
    assert values(out, "x") == [None, 1.0, 2.0, None]


def test_grid_points_are_whole_multiples_or_counted_from_start():
    ds = xr.Dataset({"x": ("time", [1.0, 2.0, 3.0])},
                    coords={"time": pd.to_datetime(["2026-01-01T17:05", "2026-01-01T17:12", "2026-01-01T17:35"])})
    whole = sp.apply("grid_time", ds, freq="10min")
    assert [str(t)[11:16] for t in whole["time"].values] == ["17:10", "17:20", "17:30"]
    counted = sp.apply("grid_time", ds, freq="10min", start="2026-01-01T17:05:00Z")
    assert [str(t)[11:16] for t in counted["time"].values] == ["17:05", "17:15", "17:25", "17:35"]


def test_only_measurements_and_their_aggregate_flags_are_gridded():
    ds = sp.apply("qc_gross_range", series([2, 6], at=[0, 10]), variables={"x": {"suspect": [0, 10], "fail": [0, 10]}})
    ds = ds.assign(flag=("time", [0.0, 1.0]))
    out = sp.apply("grid_time", ds, freq="5min")
    assert sorted(out.data_vars) == ["x", "x_qc"]
    assert out["x"].attrs["ancillary_variables"] == "x_qc"


def test_codes_outside_the_scheme_and_text_are_refused():
    with pytest.raises(ValueError, match="x_qc holds codes outside the QARTOD scheme .*: 8"):
        sp.apply("grid_time", series([2, 6], at=[0, 10], flags=[1, 8]), freq="5min")
    with pytest.raises(ValueError, match="note along time is not a number: drop it before gridding"):
        sp.apply("grid_time", series([2, 6], at=[0, 10]).assign(note=("time", ["a", "b"])), freq="5min")


def test_a_numeric_coordinate_along_the_dimension_alone_is_regridded_in_each_profile():
    ds = profiles().assign_coords(depth=("scan", [0.0, 10.0]))
    out = sp.apply("regrid", ds, coord="pressure", dim="scan", levels=[5.0])
    assert out["depth"].dims == ("profile", "pressure")
    assert out["depth"].values.tolist() == [[5.0], [2.5]]


def test_a_text_coordinate_along_the_dimension_is_left_out_with_a_note():
    ds = profiles().assign_coords(serial=("scan", ["a", "b"]))
    ctx = sp.context()
    out = sp.apply("regrid", ds, coord="pressure", dim="scan", levels=[5.0], ctx=ctx)
    assert "serial" not in out.variables
    assert any("serial (labels along scan, not numbers)" in note for note in ctx.notes)


def profiles(order=("profile", "scan"), values_=((0.0, 20.0), (0.0, 20.0)), pressure=((0.0, 10.0), (0.0, 20.0))):
    ds = xr.Dataset({"v": (("profile", "scan"), np.array(values_)),
                     "pressure": (("profile", "scan"), np.array(pressure), {"units": "dbar"})},
                    coords={"profile": ["a", "b"]})
    return ds.transpose(*order)


@pytest.mark.parametrize("order", [("profile", "scan"), ("scan", "profile")])
def test_regrid_each_profile_on_its_own_coordinate(order):
    out = sp.apply("regrid", profiles(order), coord="pressure", dim="scan", levels=[5.0, 10.0, 30.0])
    assert out["v"].dims == ("profile", "pressure")
    assert out["v"].values.tolist()[0][:2] == [10.0, 20.0]
    assert out["v"].values.tolist()[1][:2] == [5.0, 10.0]
    assert np.isnan(out["v"].values[:, 2]).all()
    assert out["pressure"].attrs["units"] == "dbar"


def test_regrid_decreasing_coordinate_and_exact_hits():
    out = sp.apply("regrid", profiles(values_=((20.0, 0.0), (20.0, 0.0)), pressure=((10.0, 0.0), (20.0, 0.0))),
                   coord="pressure", dim="scan", levels=[0.0, 5.0])
    assert out["v"].values.tolist() == [[0.0, 10.0], [0.0, 5.0]]


def test_regrid_leaves_out_a_flagged_value_next_to_a_level():
    ds = xr.Dataset({"v": ("scan", [0.0, 50.0, 20.0]), "pressure": ("scan", [0.0, 5.0, 10.0])})
    out = sp.apply("regrid", flagged(ds, "v", [1, 4, 1]), coord="pressure", levels=[4.0, 5.0])
    assert values(out, "v") == [None, None]
    assert values(out, "v_qc") == [9, 9]


@pytest.mark.parametrize(("levels", "expected"), [
    ({"start": 0, "stop": 20, "step": 10}, [0.0, 10.0, 20.0]),
    ({"start": 0, "stop": 25, "step": 10}, [0.0, 10.0, 20.0]),
    ({"start": 0.1, "stop": 0.3, "step": 0.1}, [0.1, 0.2, 0.3]),
])
def test_regrid_levels_as_a_range_include_stop_where_it_is_on_the_step(levels, expected):
    out = sp.apply("regrid", profiles(), coord="pressure", dim="scan", levels=levels)
    assert out["pressure"].values.tolist() == expected


def test_regrid_levels_as_a_range_are_checked():
    with pytest.raises(sp.ParameterError, match="step"):
        sp.apply("regrid", profiles(), coord="pressure", dim="scan", levels={"start": 0, "stop": 10, "step": 0})
    with pytest.raises(ValueError, match="start 10.0 must not be above stop 0.0"):
        sp.apply("regrid", profiles(), coord="pressure", dim="scan", levels={"start": 10, "stop": 0, "step": 1})


def test_regrid_refuses_duplicate_and_unordered_levels():
    with pytest.raises(ValueError, match=r"the profile profile=b has the level 5.0 twice in pressure"):
        sp.apply("regrid", profiles(pressure=((0.0, 10.0), (5.0, 5.0))), coord="pressure", dim="scan", levels=[5.0])
    ds = xr.Dataset({"v": ("scan", [0.0, 1.0, 2.0, 3.0]), "pressure": ("scan", [0.0, 5.0, 3.0, 10.0])})
    with pytest.raises(ValueError, match="pressure is not monotonic in the profile once flagged values are left out"):
        sp.apply("regrid", ds, coord="pressure", levels=[4.0])
    ok = sp.apply("regrid", flagged(ds, "pressure", [1, 1, 4, 1]), coord="pressure", levels=[4.0])
    assert values(ok, "v") == pytest.approx([0.8])


def test_regrid_nearest_does_not_extrapolate():
    # Each level takes the nearest sample within half the distance to its neighbouring levels.
    ds = xr.Dataset({"v": ("scan", [1.0, 2.0, 3.0]), "pressure": ("scan", [0.0, 4.0, 10.0])})
    out = sp.apply("regrid", ds, coord="pressure", levels=[0.0, 5.0, 10.5], method="nearest")
    assert values(out, "v") == [1.0, 2.0, None]


def binned(pressure, v, flags=None, **params):
    ds = xr.Dataset({"v": ("scan", np.asarray(v, dtype=float), {"units": "degC"}),
                     "pressure": ("scan", np.asarray(pressure, dtype=float), {"units": "dbar"})})
    return sp.apply("bin_average", ds if flags is None else flagged(ds, "v", flags), coord="pressure", **params)


def test_bin_average_reference_case():
    out = binned([0, 0.5, 1, 1.5], [2, 100, 6, 8], [1, 4, 1, 1], edges=[0, 1, 2])
    assert values(out, "v") == [2.0, 7.0]
    assert values(out, "v_count") == [1, 2]
    assert values(out, "v_qc") == [1, 1]
    assert out["pressure_bnds"].dims == ("pressure", "bnds")
    assert out["pressure_bnds"].values.tolist() == [[0, 1], [1, 2]]
    assert out["pressure"].attrs["bounds"] == "pressure_bnds"
    assert out["v"].attrs["cell_methods"] == "pressure: mean"
    assert out["v_count"].attrs == {"long_name": "number of values averaged into v", "units": "1",
                                    "standard_name": "number_of_observations",
                                    "coverage_content_type": "auxiliaryInformation"}


def test_bins_from_size_share_their_centres():
    first = binned([0.2, 0.9, 1.0], [1, 1, 1], size=1.0)
    second = binned([0.6, 1.2], [1, 1], size=1.0)
    assert first["pressure"].values.tolist() == second["pressure"].values.tolist() == [0.5, 1.5]
    assert values(first, "v_count") == [2, 1]
    assert values(second, "v_count") == [1, 1]
    negative = binned([-0.5, 0.3], [1, 2], size=1.0)
    assert negative["pressure"].values.tolist() == [-0.5, 0.5]


def test_empty_bin_last_edge_and_codes_never_averaged():
    out = binned([0.5, 2.5, 3.0], [2, 6, 9], [1, 4, 1], edges=[0, 1, 2, 3], exclude_flags=[])
    assert values(out, "v") == [2.0, None, 6.0]
    assert values(out, "v_count") == [1, 0, 1]
    assert values(out, "v_qc") == [1, 9, 4]
    mixed = binned([0.2, 0.4], [2, 6], [1, 4], edges=[0, 1], exclude_flags=[])
    assert values(mixed, "v_qc") == [4]


def test_flagged_coordinate_leaves_its_row_out_for_all_variables():
    ds = xr.Dataset({"v": ("scan", [2.0, 4.0, 6.0]), "w": ("scan", [1.0, 3.0, 5.0]),
                     "pressure": ("scan", [0.2, 0.4, 0.6])})
    out = sp.apply("bin_average", flagged(ds, "pressure", [1, 4, 1]), coord="pressure", edges=[0, 1])
    assert values(out, "v") == [4.0]
    assert values(out, "w") == [3.0]
    assert values(out, "v_count") == [2]


def test_collapsed_profile_time_is_the_mean_of_its_valid_scans():
    ds = xr.Dataset({"v": (("profile", "scan"), [[1.0, 2.0, 3.0]]),
                     "pressure": (("profile", "scan"), [[0.2, 0.4, np.nan]]),
                     "time": (("profile", "scan"), [minutes([0, 10, 20])])},
                    coords={"profile": ["a"]})
    out = sp.apply("bin_average", ds, coord="pressure", dim="scan", edges=[0, 1])
    assert out["time"].dims == ("profile",)
    assert stamps(out["time"]) == stamps(minutes([5]))
    assert stamps(out["time_bnds"]) == stamps(minutes([0, 10]))
    assert out["time"].attrs["bounds"] == "time_bnds"


def test_bin_average_refuses():
    with pytest.raises(ValueError, match="give size or edges, not both"):
        binned([0.5], [1], size=1.0, edges=[0, 1])
    with pytest.raises(ValueError, match="edges must increase strictly"):
        binned([0.5], [1], edges=[1, 0])


def test_flag_attrs_are_qartod():
    out = binned([0.5], [1], [1], edges=[0, 1])
    assert out["v_qc"].attrs["flag_values"].tolist() == FLAG["flag_values"].tolist()
    assert out["v"].attrs["ancillary_variables"] == "v_qc"


def test_nearest_respects_max_gap():
    ds = series([1, 2, 3], at=[0, 10, 20], flags=[1, 1, 1])
    out = sp.apply("grid_time", ds, freq="10min", start="2026-01-01T00:05:00Z", method="nearest", max_gap="1min")
    assert values(out, "x") == [None, None] and values(out, "x_qc") == [9, 9]
    out = sp.apply("grid_time", ds, freq="10min", start="2026-01-01T00:05:00Z", method="nearest", max_gap="10min")
    assert values(out, "x") == [1.0, 2.0]


@pytest.mark.parametrize("freq, resolution", [("500ms", "P0DT0H0M0.5S"), ("1500ms", "P0DT0H0M1.5S"),
                                              ("1D", "P1DT0H0M0S")])
def test_the_resolution_keeps_fractions_of_a_second(freq, resolution):
    ds = xr.Dataset({"x": ("time", np.arange(4.0))},
                    coords={"time": pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(4) * 1.5, "D")})
    assert sp.apply("grid_time", ds, freq=freq, max_gap="10D").attrs["time_coverage_resolution"] == resolution


def _reference_mean(times: np.ndarray) -> np.datetime64:
    """The mean as integers: the first time plus the mean offset in nanoseconds, rounded half to even."""
    from fractions import Fraction

    ns = [int(t) for t in times.astype("datetime64[ns]").astype(np.int64)]
    return np.datetime64(ns[0] + round(Fraction(sum(n - ns[0] for n in ns), len(ns))), "ns")


def test_the_mean_time_of_a_month_of_minutes_is_exact():
    times = (pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(43_200), "min")).values
    ds = xr.Dataset({"x": ("time", np.ones(times.size)), "z": ("time", np.zeros(times.size))}, coords={"time": times})
    expected = _reference_mean(times)
    assert expected == np.datetime64("2025-01-15T23:59:30", "ns")
    binned = sp.apply("bin_average", ds.swap_dims(time="row").reset_coords("time"), coord="z", size=1.0)
    assert binned["time"].values[()] == expected
    rising = ds.assign(z=("time", np.arange(times.size, dtype=float))).swap_dims(time="row").reset_coords("time")
    regridded = sp.apply("regrid", rising, coord="z", levels=[0.0])
    assert regridded["time"].values[()] == expected


@pytest.mark.parametrize("pair, expected", [((0, 1), 0), ((0, 3), 2), ((0, 5), 2), ((2, 5), 4)])
def test_a_mean_half_way_between_two_nanoseconds_rounds_to_even(pair, expected):
    ds = xr.Dataset({"x": ("row", [1.0, 1.0]), "z": ("row", [0.0, 0.0]),
                     "time": ("row", np.array(pair, dtype="datetime64[ns]"))})
    assert int(sp.apply("bin_average", ds, coord="z", size=1.0)["time"].values.astype(np.int64)) == expected


@pytest.mark.parametrize("step, params, message", [
    ("grid_time", {"freq": "10min", "method": "cubic"}, "method 'cubic': give one of 'linear', 'nearest'"),
    ("regrid", {"coord": "pressure", "levels": [1.0], "method": "cubic"}, "method 'cubic': give one of"),
    ("trim_time", {"start": "2026-01-01", "mode": "cut"}, "mode 'cut': give one of 'drop', 'flag'"),
    ("qc_gross_range", {"variables": {"x": {"suspect": [0, 9], "fail": [0, 9]}}, "if_absent": "ignore"},
     "if_absent 'ignore': give one of 'fail', 'skip'"),
])
def test_a_direct_call_refuses_a_method_it_does_not_implement(step, params, message):
    ds = series([1.0, 2.0]).assign(pressure=("time", [1.0, 2.0]))
    function = getattr(__import__(f"sensepipe.processors.{step}", fromlist=[step]), step)
    with pytest.raises(ValueError, match=message):
        function(ds, **params)
    with pytest.raises(sp.ParameterError):
        sp.apply(step, ds, **params)


def test_what_gridding_leaves_out_is_no_longer_referenced():
    ds = profiles().assign_coords(serial=("scan", ["a", "b"]), lat=54.0)
    ds["v"].attrs["coordinates"] = "serial lat"
    ds["depth_nominal"] = xr.Variable((), 30.0)
    ds["depth_nominal"].encoding["coordinates"] = "serial lat"
    out = sp.apply("regrid", ds, coord="pressure", dim="scan", levels=[5.0])
    assert out["v"].attrs["coordinates"] == "lat"
    assert out["depth_nominal"].encoding["coordinates"] == "lat"
    assert ds["depth_nominal"].encoding["coordinates"] == "serial lat"

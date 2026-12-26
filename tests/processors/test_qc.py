# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""QARTOD tests, masking and the time window."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from samples import flagged, minutes, series, values

import sensepipe as sp

GROSS = {"x": {"suspect": [0, 10], "fail": [-1, 11]}}
SPIKE = {"x": {"suspect": 10, "fail": 50}}


def test_gross_range_codes_and_flag_variables():
    out = sp.apply("qc_gross_range", series([-2, -1, 0, 10, 11, 12, np.nan]), variables=GROSS)
    assert values(out, "x_qc_gross_range") == [4, 3, 1, 1, 3, 4, 9]
    assert values(out, "x_qc") == [4, 3, 1, 1, 3, 4, 9]
    for name, standard in (("x_qc", "aggregate_quality_flag"), ("x_qc_gross_range", "gross_range_test_quality_flag")):
        assert out[name].dtype == np.int8
        assert out[name].attrs["standard_name"] == standard
        assert out[name].attrs["flag_values"].tolist() == [1, 2, 3, 4, 9]
        assert out[name].attrs["flag_meanings"] == "pass not_evaluated suspect fail missing"
    assert out["x"].attrs["ancillary_variables"] == "x_qc x_qc_gross_range"


@pytest.mark.parametrize(("limits", "message"), [
    ({"suspect": [-2, 10], "fail": [-1, 11]}, "must lie within fail"),
    ({"suspect": [10, 0], "fail": [-1, 11]}, "must be finite intervals"),
    ({"suspect": [0, 10], "fail": [-1, 11], "units": "K"}, "the thresholds are in K, the variable in degC"),
])
def test_gross_range_refuses(limits, message):
    with pytest.raises(ValueError, match=message):
        sp.apply("qc_gross_range", series([1.0]), variables={"x": limits})


def test_thresholds_are_required():
    with pytest.raises(sp.ParameterError, match="variables"):
        sp.apply("qc_gross_range", series([1.0]))


@pytest.mark.parametrize("step", ["qc_gross_range", "qc_spike"])
def test_a_variable_the_dataset_lacks_is_an_error_unless_if_absent_skip(step):
    limits = {**(GROSS if step == "qc_gross_range" else SPIKE)}
    limits["salinity"] = limits["x"]
    ds = series([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="no variable 'salinity'"):
        sp.apply(step, ds, variables=limits)
    out = sp.apply(step, ds, variables=limits, if_absent="skip")
    assert "x_qc" in out and "salinity_qc" not in out
    with pytest.raises(sp.SkipStep, match="none of salinity in the dataset"):
        sp.apply(step, ds, variables={"salinity": limits["x"]}, if_absent="skip")


@pytest.mark.parametrize(("x", "expected"), [
    ([0, np.nan, 2], [2, 9, 2]),
    ([np.nan, 1, 2], [9, 2, 2]),
    ([np.nan, np.nan, np.nan], [9, 9, 9]),
    ([0, 100, 2], [2, 4, 2]),
    ([1, 2, np.nan, 4, 5], [2, 2, 9, 2, 2]),
    ([5.0], [2]),
])
def test_spike_codes(x, expected):
    out = sp.apply("qc_spike", series(x), variables=SPIKE)
    assert values(out, "x_qc_spike") == expected


@pytest.mark.parametrize(("residual", "code"), [(10, 1), (50, 3), (99, 4)])
def test_spike_residual_equal_to_a_threshold_is_not_above_it(residual, code):
    out = sp.apply("qc_spike", series([0, residual, 0]), variables=SPIKE)
    assert values(out, "x_qc_spike") == [2, code, 2]


@pytest.mark.parametrize("limits", [{"suspect": -1, "fail": 50}, {"suspect": 60, "fail": 50},
                                    {"suspect": 10, "fail": float("inf")}])
def test_spike_refuses_thresholds(limits):
    with pytest.raises(ValueError, match="must be finite, not negative, and suspect not above fail"):
        sp.apply("qc_spike", series([0, 1, 2]), variables={"x": limits})


@pytest.mark.parametrize("order", [("trace", "scan"), ("scan", "trace")])
def test_spike_along_dim_tests_each_trace_alone(order):
    data = np.array([[0, 100, 2, 3], [0, 1, 2, 3]], dtype=float)
    ds = xr.Dataset({"x": (("trace", "scan"), data, {"units": "degC"})}).transpose(*order)
    out = sp.apply("qc_spike", ds, variables=SPIKE, dim="scan")
    assert out["x_qc_spike"].dims == out["x"].dims
    assert out["x_qc_spike"].transpose("trace", "scan").values.tolist() == [[2, 4, 3, 2], [2, 1, 1, 2]]
    with pytest.raises(ValueError, match="name the one to test along with dim"):
        sp.apply("qc_spike", ds, variables=SPIKE)


def test_failed_endpoint_and_masked_value_keep_their_failure():
    gross = sp.apply("qc_gross_range", series([50, 1, 2, 3]), variables=GROSS)
    spike = sp.apply("qc_spike", gross, variables=SPIKE)
    assert values(spike, "x_qc_gross_range") == [4, 1, 1, 1]
    assert values(spike, "x_qc_spike") == [2, 3, 1, 2]  # r = |1 - (50 + 2) / 2| = 25
    assert values(spike, "x_qc") == [4, 3, 1, 1]
    masked = sp.apply("mask_flags", gross, flags=[4])
    again = sp.apply("qc_spike", masked, variables=SPIKE)
    assert values(again, "x") == [None, 1.0, 2.0, 3.0]
    assert values(again, "x_qc_spike") == [9, 2, 1, 2]
    assert values(again, "x_qc") == [4, 1, 1, 1]
    assert again["x"].attrs["ancillary_variables"] == "x_qc x_qc_gross_range x_qc_spike"


def test_existing_qc_name_that_is_no_qartod_flag_is_refused():
    ds = series([1.0, 2.0]).assign(x_qc=("time", [0.0, 1.0]))
    with pytest.raises(ValueError, match="x_qc is no QARTOD aggregate flag"):
        sp.apply("qc_gross_range", ds, variables=GROSS)
    assert values(ds, "x_qc") == [0.0, 1.0]


def test_a_flag_column_is_no_measurement():
    ds = series([1.0, 2.0]).assign(flag=("time", [0.0, 1.0]))
    with pytest.raises(ValueError, match="flag is not a measurement"):
        sp.apply("qc_gross_range", ds, variables={"flag": {"suspect": [0, 1], "fail": [0, 1]}})


def test_mask_flags():
    out = sp.apply("mask_flags", series([2, 6, 8], flags=[1, 3, 4]), flags=[4])
    assert values(out, "x") == [2.0, 6.0, None]
    assert values(out, "x_qc") == [1, 3, 4]
    with pytest.raises(ValueError, match="y has no aggregate flag y_qc"):
        sp.apply("mask_flags", series([2, 6]).assign(y=("time", [1.0, 2.0])), flags=[4], variables=["y"])
    with pytest.raises(ValueError, match="codes outside the QARTOD scheme .*: 8"):
        sp.apply("mask_flags", series([2, 6], flags=[1, 8]), flags=[4])
    with pytest.raises(sp.ParameterError, match=r"flags.0` input should be 1, 2, 3, 4 or 9"):
        sp.apply("mask_flags", series([2, 6], flags=[1, 4]), flags=[7])


WINDOW = {"start": "2026-01-01T00:05:00Z", "end": "2026-01-01T00:10:00Z"}


def test_trim_time_drop_and_flag():
    ds = series([1, 2, 3, 4], at=[0, 5, 10, 15])
    kept = sp.apply("trim_time", ds, **WINDOW)
    assert kept["time"].values.tolist() == minutes([5, 10]).tolist()
    flagged_out = sp.apply("trim_time", ds, **WINDOW, mode="flag")
    assert flagged_out.sizes["time"] == 4
    assert values(flagged_out, "x_qc_trim_time") == [4, 1, 1, 4]
    assert values(flagged_out, "x_qc") == [4, 1, 1, 4]


def test_trim_time_refuses_empty_and_reversed_windows():
    ds = series([1, 2], at=[0, 5])
    with pytest.raises(ValueError, match="no record lies in"):
        sp.apply("trim_time", ds, start="2026-02-01", end="2026-02-02")
    with pytest.raises(ValueError, match="the window is reversed"):
        sp.apply("trim_time", ds, start=WINDOW["end"], end=WINDOW["start"])


def test_inputs_stay_unchanged():
    ds = flagged(series([50, 1, 2]), "x", [1, 1, 1])
    before = ds.copy(deep=True)
    sp.apply("qc_spike", sp.apply("qc_gross_range", ds, variables=GROSS), variables=SPIKE)
    sp.apply("mask_flags", ds, flags=[1])
    xr.testing.assert_identical(ds, before)


def _decoded(tmp_path, fill=-127):
    """Samples 2 and 100 tested with both intervals [0, 8], their flags stored as int8 with a fill value."""
    ds = sp.apply("qc_gross_range", series([2, 100], at=[0, 10]), variables={"x": {"suspect": [0, 8], "fail": [0, 8]}})
    path = tmp_path / "flags.nc"
    ds.to_netcdf(path, engine="netcdf4", encoding={flag: {"dtype": "int8", "_FillValue": fill}
                                                   for flag in ("x_qc", "x_qc_gross_range")})
    return ds, path


def test_flags_read_back_decoded_give_what_the_integer_flags_give(tmp_path):
    ds, path = _decoded(tmp_path)
    assert values(ds, "x_qc") == [1, 4]
    with xr.open_dataset(path) as opened:
        decoded = opened.load()
    assert decoded["x_qc"].dtype.kind == "f"
    read = sp.apply("read_nc", path=path)
    assert read["x_qc"].dtype == np.int8 and values(read, "x_qc") == [1, 4]
    for given in (ds, decoded, read):
        gridded = sp.apply("grid_time", given, freq="5min", max_gap="10min")
        assert values(gridded, "x") == [2.0, None, None]
        binned = sp.apply("bin_average", given.assign(z=("time", [0.0, 1.0])), coord="z", size=5.0)
        assert values(binned, "x") == [2.0] and values(binned, "x_count") == [1]


@pytest.mark.parametrize("change, message", [
    (lambda ds: ds.assign(x_qc=ds["x_qc"].where(ds["x_qc"] != 4, 7)), "holds values outside the QARTOD codes"),
    (lambda ds: ds.assign(x_qc=ds["x_qc"].assign_attrs(flag_meanings="good bad")), "does not declare the QARTOD scheme"),
    (lambda ds: ds.assign(x_qc=ds["x_qc"].expand_dims(depth=2)), "lies along depth, time, and x along time"),
])
def test_a_decoded_flag_that_does_not_check_out_fails_and_names_itself(tmp_path, change, message):
    _, path = _decoded(tmp_path)
    with xr.open_dataset(path) as opened:
        broken = change(opened.load())
    for step, params in (("grid_time", {"freq": "5min"}), ("qc_spike", {"variables": SPIKE}),
                         ("mask_flags", {"flags": [4]})):
        with pytest.raises(ValueError, match=f"x_qc is a flag of x read back decoded, and it {message}"):
            sp.apply(step, broken, **params)


def test_a_test_runs_once_on_a_variable(tmp_path):
    first = sp.apply("qc_gross_range", series([2, 100]), variables={"x": {"suspect": [0, 8], "fail": [0, 8]}})
    with pytest.raises(ValueError, match="x_qc_gross_range exists: gross range ran on x already"):
        sp.apply("qc_gross_range", first, variables={"x": {"suspect": [0, 200], "fail": [0, 200]}})


@pytest.mark.parametrize("step, params", [("grid_time", {"freq": "5min"}), ("bin_average", {"coord": "z", "size": 1}),
                                          ("regrid", {"coord": "z", "levels": [0.0, 1.0]})])
def test_codes_to_leave_out_must_be_qartod_codes(step, params):
    ds = series([1, 2], flags=[1, 4]).assign(z=("time", [0.0, 1.0]))
    with pytest.raises(sp.ParameterError, match="exclude_flags.0` input should be 1, 2, 3, 4 or 9"):
        sp.apply(step, ds, exclude_flags=[40], **params)
    function = getattr(__import__(f"sensepipe.processors.{step}", fromlist=[step]), step)
    with pytest.raises(ValueError, match=r"exclude_flags: invalid QARTOD flag 40\. Choose 1, 2, 3, 4 or 9\."):
        function(ds, exclude_flags=(40,), **params)

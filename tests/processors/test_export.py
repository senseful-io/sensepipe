# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Products reopened after export: values, flags, links and descriptions."""

from __future__ import annotations

import netCDF4
import pytest
import numpy as np
import xarray as xr

import sensepipe as sp
from conftest import make_toy, protocol
from samples import series

L1 = "{output_dir}/L1/{sensor.id}.nc"
L2 = "{output_dir}/L2/{station.id}.nc"
GROSS = {"value": {"suspect": [0, 15], "fail": [0, 21]}}


def stages():
    return [
        {"stage": "1 sensors", "for-each": "sensor",
         "apply": [{"id": "read_raw"},
                   {"id": "qc_gross_range", "params": {"variables": GROSS}},
                   {"id": "export_nc", "params": {"path": L1, "level": "L1"}}]},
        {"stage": "2 stations", "for-each": "station", "input": "list",
         "apply": [{"id": "read_nc", "params": {"path": L1}},
                   {"id": "grid_time", "params": {"freq": "10min", "max_gap": "10min"}},
                   {"id": "aggregate_ds"},
                   {"id": "set_attrs", "params": {"global_attrs": {
                       "summary": "Values of the station's sensors on a common 10-minute grid, gross-range checked."}}},
                   {"id": "export_nc", "params": {"path": L2, "level": "L2"}}]},
    ]


def test_reopened_products(tmp_path):
    toy = make_toy(tmp_path / "toy", stations={"S1": ["T-1", "T-2"], "S2": ["T-3"]})
    (toy.raw["T-2"]).write_text("time,value\n2026-01-01T00:00:00,11\n2026-01-01T00:20:00,13\n", encoding="utf-8")
    result = sp.run(toy.network, toy.pipeline(stages()))
    assert result.status == "complete"

    with xr.open_dataset(toy.out / "L1" / "T-3.nc") as l1:
        assert l1["value_qc_gross_range"].values.tolist() == [3, 3, 4]  # 20, 21, 22
        assert l1.attrs["processing_level"] == "L1"
        assert l1.attrs["sensepipe_run_id"] == result.run_id
        assert "qc_gross_range" in l1.attrs["history"]

    path = toy.out / "L2" / "S1.nc"
    with netCDF4.Dataset(path) as raw:
        qc = raw["value_qc"]
        assert qc.dtype == np.int8
        assert "_FillValue" not in qc.ncattrs()
        qc.set_auto_maskandscale(False)
        assert qc[:].tolist() == [[1, 1, 1], [1, 9, 1]]  # T-2's samples are 20 minutes apart
        assert raw["value"].getncattr("ancillary_variables") == "value_qc"
        assert raw["time"].getncattr("calendar") in ("proleptic_gregorian", "standard")
        assert raw["time"].getncattr("units_metadata") == "leap_seconds: none"
        assert raw["time"].getncattr("units").startswith(("seconds since", "minutes since", "hours since",
                                                          "days since"))
    with xr.open_dataset(path) as ds:
        assert ds["value_qc"].dtype == np.int8
        assert ds["value_qc"].values.tolist() == [[1, 1, 1], [1, 9, 1]]
        assert ds["value_qc"].attrs["flag_values"].tolist() == [1, 2, 3, 4, 9]
        assert ds["value_qc"].attrs["flag_meanings"] == "pass not_evaluated suspect fail missing"
        assert "value_qc_gross_range" not in ds  # per-test flags stay in L1
        assert ds["value"].values[1].tolist()[0] == 11.0 and np.isnan(ds["value"].values[1, 1])
        assert ds["sensor"].values.tolist() == ["T-1", "T-2"]
        assert ds.attrs["sensepipe_members"] == "T-1, T-2"
        assert ds.attrs["processing_level"] == "L2"
        assert ds.attrs["summary"].startswith("Values of the station's sensors on a common 10-minute grid")
        assert ds.attrs["time_coverage_start"] == "2026-01-01T00:00:00Z"
        assert ds.attrs["time_coverage_end"] == "2026-01-01T00:20:00Z"
        assert ds.attrs["time_coverage_resolution"] == "P0DT0H10M0S"
        assert ds.attrs["date_created"] == ds.attrs["date_modified"]  # the members' dates differ
        history = ds.attrs["history"].splitlines()
        own = history.index("aggregate of 2 sensor datasets by key: T-1, T-2")
        keys = [line.split(" ", 1)[0] for line in history[:own]]
        assert keys == sorted(keys) and set(keys) == {"[T-1]", "[T-2]"}  # member by member, in member order
        assert history[0].startswith("[T-1] ") and "Processed by SenseLib" in history[0]  # the reader's line
        assert any("grid_time(" in line for line in history[:own]) and "aggregate_ds(" in history[own + 1]
    written = {e["path"]: e for e in protocol(toy.out)["written"]}
    assert written[str(path)]["members"] == "T-1, T-2"


def test_export_sets_the_extent_from_coordinates_and_keeps_one_given_without_them(tmp_path):
    toy = make_toy(tmp_path / "bins", stations={"S1": ["T-1"]})
    toy.raw["T-1"].write_text("time,value,depth [m]\n2026-01-01T00:00:00,1,0.2\n2026-01-01T00:10:00,2,1.9\n",
                              encoding="utf-8")
    sp.run(toy.network, toy.pipeline([{"stage": "1 sensors", "for-each": "sensor", "apply": [
        {"id": "read_raw"},
        {"id": "set_attrs", "params": {"global_attrs": {"geospatial_lat_min": 54.0},
                                       "variables": {"depth": {"standard_name": "depth"}}}},
        {"id": "bin_average", "params": {"coord": "depth", "size": 1.0}},
        {"id": "export_nc", "params": {"path": L1, "level": "L1"}}]}]))
    with xr.open_dataset(toy.out / "L1" / "T-1.nc") as ds:
        assert {k: v for k, v in ds.attrs.items() if k.startswith("geospatial")} == {
            "geospatial_lat_min": 54.0,  # no latitude coordinate: as the pipeline set it
            "geospatial_vertical_min": 0.0, "geospatial_vertical_max": 2.0,  # the bounds of the bins
            "geospatial_vertical_units": ds["depth"].attrs["units"], "geospatial_vertical_positive": "down"}

    toy = make_toy(tmp_path / "rows", stations={"S1": ["T-1", "T-2"]},
                   sensors={"T-1": {"height": 2}, "T-2": {"height": 5}})
    sp.run(toy.network, toy.pipeline([
        {"stage": "1 sensors", "for-each": "sensor", "apply": [{"id": "read_raw"}]},
        {"stage": "2 stations", "for-each": "station", "input": "list", "apply": [
            {"id": "aggregate_ds", "params": {"labels": ["height"]}},
            {"id": "export_nc", "params": {"path": L2, "level": "L2"}}]}]))
    with xr.open_dataset(toy.out / "L2" / "S1.nc") as ds:
        assert {k: v for k, v in ds.attrs.items() if k.startswith("geospatial")} == {
            "geospatial_vertical_min": 2.0, "geospatial_vertical_max": 5.0,
            "geospatial_vertical_units": "m", "geospatial_vertical_positive": "up"}


def _written(ds, tmp_path, name="out.nc"):
    from sensepipe.execution.netcdf import write_netcdf

    write_netcdf(ds, tmp_path / name)
    return tmp_path / name


def test_times_are_written_exactly_in_the_coarsest_unit_that_holds_them(tmp_path):
    instants = np.datetime64("2026-01-01T00:00:00", "ns") + np.array([0, 1, 2]) * np.timedelta64(1, "ms")
    ds = xr.Dataset({"x": ("time", [1.0, 2.0, 3.0])}, coords={"time": instants})
    path = _written(ds, tmp_path)
    with netCDF4.Dataset(path) as raw:
        assert raw["time"].units == "milliseconds since 1970-01-01T00:00:00+00:00" and raw["time"].dtype == np.int64
    reopened = sp.apply("read_nc", path=path)
    offsets = (reopened["time"].values - reopened["time"].values[0]).astype(np.int64).tolist()
    assert offsets == [0, 1_000_000, 2_000_000]
    assert sp.apply("grid_time", reopened, freq="1ms")["x"].values.tolist() == [1.0, 2.0, 3.0]
    for unit, step in (("seconds", 1_000_000_000), ("microseconds", 1_000), ("nanoseconds", 1)):
        times = np.datetime64("2026-01-01T00:00:00", "ns") + np.array([0, step])
        with netCDF4.Dataset(_written(ds.isel(time=[0, 1]).assign_coords(time=times), tmp_path, unit)) as raw:
            assert raw["time"].units == f"{unit} since 1970-01-01T00:00:00+00:00"


def test_coverage_keeps_fractions_and_its_duration_and_resolution_are_set_again(tmp_path):
    from sensepipe.execution.outputs import _coverage

    times = np.datetime64("2026-01-01T00:00:00.5", "ns") + np.arange(3) * np.timedelta64(1500, "ms")
    ds = xr.Dataset({"x": ("time", [1.0, 2.0, 3.0])}, coords={"time": times},
                    attrs={"time_coverage_duration": "P1D", "time_coverage_resolution": "P0DT0H0M1.5S"})
    out = _coverage(ds)
    assert (out.attrs["time_coverage_start"], out.attrs["time_coverage_end"]) == (
        "2026-01-01T00:00:00.500Z", "2026-01-01T00:00:03.500Z")
    assert out.attrs["time_coverage_duration"] == "P0DT0H0M3S"
    assert out.attrs["time_coverage_resolution"] == "P0DT0H0M1.5S"
    single = _coverage(ds.isel(time=[1]))
    assert single.attrs["time_coverage_duration"] == "P0DT0H0M0S" and "time_coverage_resolution" not in single.attrs


def test_a_reference_to_a_variable_the_dataset_lacks_is_refused_at_the_write(tmp_path):
    ds = series([1.0, 2.0])
    ds["x"].encoding["coordinates"] = "lat"
    with pytest.raises(ValueError, match="x: its coordinates names lat, which the dataset does not hold"):
        _written(ds, tmp_path)

# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Writing netCDF: one encoding for flags, times and bounds, written atomically."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..constants import BOUNDS, CALENDAR, FILL_VALUE, REFERENCES, UNITS, UNITS_METADATA
from .writes import atomic

if TYPE_CHECKING:
    import xarray as xr

#: The units times are written in, coarsest first, with their length in nanoseconds.
TIME_UNITS = (("seconds", "s", 1_000_000_000), ("milliseconds", "ms", 1_000_000), ("microseconds", "us", 1_000),
              ("nanoseconds", "ns", 1))


def time_unit(*arrays: Any) -> tuple[str, str]:
    """The coarsest unit that holds every time of *arrays* exactly: its name and its numpy code."""
    import numpy as np

    values = [np.asarray(a).astype("datetime64[ns]").ravel() for a in arrays]
    ns = np.concatenate([v[~np.isnat(v)].astype(np.int64) for v in values] or [np.zeros(0, dtype=np.int64)])
    return next((name, code) for name, code, size in TIME_UNITS if not (ns % size).any())


def _times(*variables: Any) -> dict[str, Any]:
    """One encoding for times and their bounds: int64 in the coarsest exact unit since 1970-01-01 UTC."""
    import numpy as np

    unit, _ = time_unit(*(var.values for var in variables))
    gaps = any(np.isnat(var.values.astype("datetime64[ns]")).any() for var in variables)
    return {UNITS: f"{unit} since 1970-01-01T00:00:00Z", CALENDAR: "standard", "dtype": "int64",
            FILL_VALUE: np.iinfo(np.int64).min if gaps else None}


def check_references(ds: xr.Dataset) -> None:
    """Every variable a variable names in ``coordinates``, ``ancillary_variables`` or ``bounds`` (attribute or
    encoding) is in *ds*; raises ValueError naming the first that is not."""
    for name, var in ds.variables.items():
        for held in (var.attrs, var.encoding):
            for key in REFERENCES:
                missing = [word for word in str(held.get(key, "")).split() if word not in ds.variables]
                if missing:
                    raise ValueError(f"{name}: its {key} names {', '.join(missing)}, which the dataset does not hold; "
                                     "rename or drop with rename_vars and drop_vars, which update the references")


def write_netcdf(ds: xr.Dataset, path: Path) -> None:
    """Write *ds* atomically, after :func:`check_references`; flag codes keep their int8 values (no
    _FillValue on integers or bounds); times and their bounds share one encoding, as CF asks, and
    say that they count no leap seconds (CF 1.11 §4.4.3)."""
    check_references(ds)
    ds = ds.copy()
    bounds_of = {str(var.attrs[BOUNDS]) for var in ds.variables.values() if BOUNDS in var.attrs}
    encoding: dict[str, dict[str, Any]] = {
        str(name): {FILL_VALUE: None} for name, var in ds.variables.items()
        if var.dtype.kind in "iub" or var.dtype.kind == "f" and name in ds.coords}
    for name, var in sorted(ds.variables.items(), key=lambda item: str(item[0]) in bounds_of):  # parents first
        if var.dtype.kind == "M" and str(name) in encoding:
            continue  # bounds whose parent set their encoding
        if var.dtype.kind == "M":
            if name not in bounds_of:  # numpy's times count no leap seconds; bounds follow their parent
                var.attrs.setdefault(UNITS_METADATA, "leap_seconds: none")
            bounds = var.attrs.get(BOUNDS)
            times = _times(var, *([ds[bounds].variable] if bounds in ds.variables else []))
            encoding[str(name)] = times
            if bounds in ds.variables:
                encoding[str(bounds)] = times
        elif var.attrs.get(BOUNDS) in ds.variables:
            encoding[str(var.attrs[BOUNDS])] = {FILL_VALUE: None}
    atomic(path, lambda temporary: ds.to_netcdf(temporary, engine="netcdf4", encoding=encoding))

# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``qc_spike``: the QARTOD spike test."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import xarray as xr

from sensepipe import RunContext, processor

from .common import flags as qartod
from .common.context import note
from .common.qc import Thresholds, check_units, present


class Spike(Thresholds):
    suspect: float
    fail: float


def spike_codes(x: np.ndarray, suspect: float, fail: float) -> np.ndarray:
    """One trace: r = |x[n] − (x[n−1] + x[n+1]) / 2|; a missing centre 9, without both neighbours 2."""
    codes = np.full(x.shape, qartod.NOT_EVALUATED, dtype=np.int8)
    gone = qartod.missing(x)
    if x.size >= 3:
        centre = x[1:-1]
        r = np.abs(centre - (x[:-2] + x[2:]) / 2)
        both = ~gone[:-2] & ~gone[2:]
        inner = np.where(r > fail, qartod.FAIL, np.where(r > suspect, qartod.SUSPECT, qartod.PASS))
        codes[1:-1] = np.where(both, inner, qartod.NOT_EVALUATED)
    codes[gone] = qartod.MISSING
    return codes


@processor("qc_spike")
def qc_spike(ds: xr.Dataset, variables: dict[str, Spike], dim: str | None = None,
             if_absent: Literal["fail", "skip"] = "fail", *, ctx: RunContext | None = None) -> xr.Dataset:
    """Flag the values that stand out from their neighbours: the QARTOD spike test.

    For each value V2 with the neighbours V1 and V3 along ``dim``, the test compares
    |V2 − (V1 + V3)/2| with the thresholds: above ``fail`` is 4 (fail), above ``suspect`` 3
    (suspect), else 1 (pass). The first and the last value, and a value next to a missing
    one, are not evaluated (2); a missing value is 9. Each trace along ``dim`` is tested on
    its own. No variable has default thresholds.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset the step receives.
    variables : dict
        The thresholds of each variable, in the variable's units, as
        ``{variable: {suspect: value, fail: value}}``: not negative, and ``suspect`` not
        above ``fail``. An optional ``units`` must equal the variable's ``units``.
    dim : str, optional
        The dimension to test along; needed for a variable with more than one dimension.
    if_absent : str, default "fail"
        As for ``qc_gross_range``.
    ctx : RunContext, optional
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Returns
    -------
    xarray.Dataset
        The dataset with ``<var>_qc_spike`` and the aggregate flag ``<var>_qc``.

    Raises
    ------
    ValueError
        If a threshold is not valid, the units differ, the dimension is not given or not the
        variable's, or the test ran on the variable already.

    Notes
    -----
    The spike test of U.S. IOOS QARTOD, version 2.1 (2020):
    *Manual for Real-Time Quality Control of In-situ Temperature and Salinity Data*.
    The flags follow the QARTOD manual of the flags, version 1.2 (2020):
    *Manual for the Use of Real-Time Oceanographic Data Quality Control Flags*.
    They are 1 pass, 2 not evaluated, 3 suspect, 4 fail and 9 missing, as int8, with
    ``flag_values`` and ``flag_meanings``, and linked to the variable in
    ``ancillary_variables``. The aggregate flag ``<var>_qc`` holds the worst result of the
    variable's tests, in the order 4 > 3 > 1 > 2 > 9. A test runs once on a variable: running
    it again is refused, since its flag and the aggregate flag would disagree.

    Examples
    --------
    ```yaml
    - id: qc_spike
      params: {variables: {temperature: {suspect: 0.5, fail: 1.5}}}
    ```
    """
    variables = present(ds, variables, if_absent, ctx)
    qartod.measurements(ds, list(variables))
    for name, given in variables.items():
        limits = Spike.model_validate(given)
        if not (math.isfinite(limits.suspect) and math.isfinite(limits.fail)) or limits.suspect < 0 \
                or limits.fail < 0 or limits.suspect > limits.fail:
            raise ValueError(f"{name}: suspect {limits.suspect} and fail {limits.fail} must be finite, not negative, "
                             "and suspect not above fail")
        check_units(ds, name, limits.units)
        var = ds[name]
        along = dim or (var.dims[0] if var.ndim == 1 else None)
        if along not in var.dims:
            raise ValueError(f"{name} has the dimensions {', '.join(var.dims)}: name the one to test along with dim")
        moved = var.transpose(..., along).values.astype(float)
        codes = np.apply_along_axis(spike_codes, -1, moved, limits.suspect, limits.fail) if moved.ndim > 1 \
            else spike_codes(moved, limits.suspect, limits.fail)
        order = [*(d for d in var.dims if d != along), along]
        codes = np.moveaxis(codes, list(range(len(order))), [var.dims.index(d) for d in order])
        ds = qartod.add_test(ds, name, "spike", codes, "spike_test_quality_flag")
    note(ctx, f"spike test of {', '.join(variables)}")
    return ds

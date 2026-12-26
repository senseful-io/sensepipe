# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``qc_gross_range``: the QARTOD gross range test."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import xarray as xr

from sensepipe import RunContext, processor

from .common import flags as qartod
from .common.context import note
from .common.qc import Thresholds, check_units, present


class GrossRange(Thresholds):
    suspect: tuple[float, float]
    fail: tuple[float, float]


@processor("qc_gross_range")
def qc_gross_range(ds: xr.Dataset, variables: dict[str, GrossRange], if_absent: Literal["fail", "skip"] = "fail", *,
                   ctx: RunContext | None = None) -> xr.Dataset:
    """Flag the values outside a valid range: the QARTOD gross range test.

    Each variable gets ``<var>_qc_gross_range``, and its aggregate flag ``<var>_qc``. A value
    outside ``fail`` is flagged 4 (fail), one outside ``suspect`` 3 (suspect), the others 1
    (pass), and a missing value 9 (missing). No variable has default thresholds: they come
    from the step, or per entity from a ``params`` block of a definition file.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset the step receives.
    variables : dict
        The thresholds of each variable, in the variable's units, as
        ``{variable: {suspect: [low, high], fail: [low, high]}}``. ``suspect`` lies within
        ``fail``. An optional ``units`` must equal the variable's ``units``.
    if_absent : str, default "fail"
        If a variable is missing, ``fail`` stops the step and ``skip`` ignores that
        variable. If all requested variables are missing, ``skip`` skips the step.
    ctx : RunContext, optional
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Returns
    -------
    xarray.Dataset
        The dataset with the flag variables.

    Raises
    ------
    ValueError
        If an interval is not finite, ``suspect`` does not lie within ``fail``, the units
        differ, or the test ran on the variable already.

    Notes
    -----
    The gross range test of U.S. IOOS QARTOD, version 2.1 (2020):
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
    - id: qc_gross_range
      params:
        variables:
          temperature: {suspect: [-2.0, 30.0], fail: [-2.5, 35.0]}
          pressure: {suspect: [0, 6000], fail: [-5, 6500], units: dbar}
    ```
    """
    variables = present(ds, variables, if_absent, ctx)
    qartod.measurements(ds, list(variables))
    for name, given in variables.items():
        limits = GrossRange.model_validate(given)  # a direct call may pass plain mappings
        (s_lo, s_hi), (f_lo, f_hi) = limits.suspect, limits.fail
        if not all(math.isfinite(v) for v in (s_lo, s_hi, f_lo, f_hi)) or s_lo > s_hi or f_lo > f_hi:
            raise ValueError(f"{name}: suspect {list(limits.suspect)} and fail {list(limits.fail)} must be finite "
                             "intervals [low, high]")
        if not f_lo <= s_lo <= s_hi <= f_hi:
            raise ValueError(f"{name}: suspect {list(limits.suspect)} must lie within fail {list(limits.fail)}")
        check_units(ds, name, limits.units)
        x = ds[name].values.astype(float)
        codes = np.where((x < f_lo) | (x > f_hi), qartod.FAIL,
                         np.where((x < s_lo) | (x > s_hi), qartod.SUSPECT, qartod.PASS))
        codes = np.where(qartod.missing(x), qartod.MISSING, codes)
        ds = qartod.add_test(ds, name, "gross_range", codes, "gross_range_test_quality_flag")
    note(ctx, f"gross range test of {', '.join(variables)}")
    return ds

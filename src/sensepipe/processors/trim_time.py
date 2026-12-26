# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``trim_time``: the records in a time window kept, or the others flagged."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from sensepipe import RunContext, processor
from sensepipe.constants import TIME

from .common import flags as qartod
from .common.context import note, one_of


def _instant(value: str | None, name: str) -> np.datetime64 | None:
    if value is None:
        return None
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return np.datetime64(stamp.to_datetime64(), "ns")


@processor("trim_time")
def trim_time(ds: xr.Dataset, start: str | None = None, end: str | None = None,
              mode: Literal["drop", "flag"] = "drop", *, ctx: RunContext | None = None) -> xr.Dataset:
    """Keep the records in a time window, or flag the others.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset the step receives, with a ``time`` dimension.
    start, end : str, optional
        The first and the last time of the window, both included, such as
        ``"2025-08-01T06:00"``; at least one. A time with a time zone is converted to UTC.
    mode : str, default "drop"
        ``drop`` keeps only the records in the window. ``flag`` keeps every record, and flags
        each measurement in ``<var>_qc_trim_time``: 4 (fail) outside the window, 1 (pass) in
        it, 9 (missing) where a value is missing.
    ctx : RunContext, optional
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Returns
    -------
    xarray.Dataset
        The records in the window, or every record with the new flags.

    Raises
    ------
    ValueError
        If neither time is given, the window is reversed, the dataset has no time dimension,
        or ``drop`` would keep no record.

    Examples
    --------
    ```yaml
    - id: trim_time
      params: {start: "2025-08-01T06:00", end: "2025-08-03T18:00"}
    ```
    """
    one_of("mode", mode, ("drop", "flag"))
    first, last = _instant(start, "start"), _instant(end, "end")
    if first is None and last is None:
        raise ValueError("give start, end or both")
    if first is not None and last is not None and first > last:
        raise ValueError(f"the window is reversed: start {start} is after end {end}")
    if TIME not in ds.dims:
        raise ValueError("the dataset has no time dimension")
    times = ds[TIME].values.astype("datetime64[ns]")
    inside = np.ones(times.shape, dtype=bool)
    if first is not None:
        inside &= times >= first
    if last is not None:
        inside &= times <= last
    if mode == "drop":
        if not inside.any():
            raise ValueError(f"no record lies in [{start}, {end}]; the data run from {times.min()} to {times.max()}")
        note(ctx, f"kept {int(inside.sum())} of {inside.size} records in [{start}, {end}]")
        return ds.isel(time=np.flatnonzero(inside))
    for name in qartod.measurements(ds, dim=TIME):
        var = ds[name]
        window = xr.DataArray(inside, dims=TIME).broadcast_like(var).transpose(*var.dims).values
        codes = np.where(window, qartod.PASS, qartod.FAIL)
        codes = np.where(qartod.missing(var.values) & window, qartod.MISSING, codes)
        ds = qartod.add_test(ds, name, "trim_time", codes, "quality_flag")
    note(ctx, f"flagged {int((~inside).sum())} of {inside.size} records outside [{start}, {end}]")
    return ds

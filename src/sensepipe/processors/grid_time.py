# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``grid_time``: a regular time axis."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from sensepipe import RunContext, processor
from sensepipe.constants import TIME

from .common import flags as qartod
from .common.context import note, one_of
from .common.grid import assemble, flag_var, select, usable, with_values


def _ns(value: str | None) -> int | None:
    if value is None:
        return None
    stamp = pd.Timestamp(value)
    return int((stamp.tz_convert("UTC").tz_localize(None) if stamp.tzinfo else stamp).value)


def _time_axis(ds: xr.Dataset, freq: str, start: str | None, end: str | None,
               max_gap: str | None) -> tuple[pd.Timedelta, int, np.ndarray, np.ndarray]:
    """The step, the widest gap to bridge (ns), the data's times and the grid's (ns since 1970)."""
    try:
        step = pd.Timedelta(freq)
        gap = pd.Timedelta(max_gap) if max_gap is not None else 2 * step
    except ValueError as error:
        raise ValueError(f"freq {freq!r} or max_gap {max_gap!r} is no fixed duration such as 10min: {error}") from None
    if step <= pd.Timedelta(0) or gap <= pd.Timedelta(0):
        raise ValueError("freq and max_gap must be positive")
    if TIME not in ds.dims:
        raise ValueError("the dataset has no time dimension")
    t = ds[TIME].values.astype("datetime64[ns]").astype(np.int64)
    if np.isnat(ds[TIME].values).any():
        raise ValueError("time holds missing values")
    if t.size and (np.diff(t) <= 0).any():
        at = int(np.flatnonzero(np.diff(t) <= 0)[0]) + 1
        raise ValueError(f"times must increase strictly; record {at} ({ds[TIME].values[at]}) does not")
    s = step.value
    first = _ns(start) if start is not None else -(-int(t[0]) // s) * s
    last = _ns(end) if end is not None else int(t[-1])
    grid = first + s * np.arange(0, (last - first) // s + 1) if last >= first else np.array([], dtype=np.int64)
    if not grid.size:
        raise ValueError(f"no grid point at {freq} lies between {start or ds[TIME].values[0]} and "
                         f"{end or ds[TIME].values[-1]}")
    return step, gap.value, t, grid


def _sampler(t: np.ndarray, grid: np.ndarray, method: str, s: int,
             e: int) -> Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """``sample(values, usable, flags)`` of one trace onto *grid*: linear between adjacent samples at most
    *e* apart, or the nearest usable sample within half a step *s*, where the usable samples around the
    grid point are at most *e* apart; a sample at the grid point is taken as it is."""
    n = t.size
    i = np.searchsorted(t, grid)
    exact = (i < n) & (t[np.minimum(i, n - 1)] == grid)
    a, b = i - 1, i
    inside = (grid >= t[0]) & (grid <= t[-1])
    span = (a >= 0) & (b < n) & ~exact
    weight = np.zeros(grid.size)
    weight[span] = (grid[span] - t[a[span]]) / (t[b[span]] - t[a[span]])
    close = span & ((t[np.minimum(b, n - 1)] - t[np.maximum(a, 0)]) <= e)

    def sample(xs: np.ndarray, us: np.ndarray, fs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = np.full(grid.size, np.nan)
        got = np.full(grid.size, qartod.MISSING, dtype=np.int8)
        if method == "linear":
            hit = exact & us[np.minimum(i, n - 1)]
            both = close & us[np.maximum(a, 0)] & us[np.minimum(b, n - 1)]
            out[hit] = xs[i[hit]]
            got[hit] = fs[i[hit]]
            out[both] = xs[a[both]] + weight[both] * (xs[b[both]] - xs[a[both]])
            got[both] = qartod.worst(fs[a[both]], fs[b[both]])
        else:
            usable = np.flatnonzero(us)
            if not usable.size:
                return out, got
            j = np.searchsorted(t[usable], grid)
            before = usable[np.maximum(j - 1, 0)]
            after = usable[np.minimum(j, usable.size - 1)]
            pick = np.where(np.abs(t[before] - grid) <= np.abs(t[after] - grid), before, after)
            near = np.abs(t[pick] - grid)
            take = inside & (near <= s // 2) & ((near == 0) | (t[after] - t[before] <= e))
            out[take] = xs[pick[take]]
            got[take] = fs[pick[take]]
        return out, got

    return sample


@processor("grid_time")
def grid_time(ds: xr.Dataset, freq: str, method: Literal["linear", "nearest"] = "linear", start: str | None = None,
              end: str | None = None, max_gap: str | None = None, exclude_flags: tuple[qartod.Code, ...] = (3, 4),
              variables: list[str] | None = None, *, ctx: RunContext | None = None) -> xr.Dataset:
    """Put the data onto a regular time axis.

    The grid points are whole multiples of ``freq`` since 1970-01-01, from the first sample
    on, or counted from ``start``, up to the last sample or ``end``. Each measurement along
    ``time`` is interpolated onto them, or takes the nearest sample, and its flags follow.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset the step receives, with times that increase strictly.
    freq : str
        The grid step, a fixed duration such as ``"10min"`` or ``"1h"``.
    method : str, default "linear"
        ``linear`` interpolates between adjacent samples; ``nearest`` takes the nearest sample
        within half a grid step.
    start, end : str, optional
        The first and the last grid point, such as ``"2025-08-01T00:00"``. A time with a time
        zone is converted to UTC.
    max_gap : str, optional
        The longest gap between usable samples that is bridged, a duration such as
        ``"30min"``; by default twice ``freq``.
    exclude_flags : list of int, default [3, 4]
        The QARTOD codes of the values to leave out, of 1, 2, 3, 4 and 9.
    variables : list of str, optional
        The variables to grid; by default every measurement along ``time``. Other variables
        along ``time`` are left out, and the history names them.
    ctx : RunContext, optional
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Returns
    -------
    xarray.Dataset
        The dataset on the new time axis, with the flags of each grid point, ``cell_methods``
        such as ``time: point (linear interpolation)``, and ``time_coverage_resolution``.

    Raises
    ------
    ValueError
        If ``freq`` or ``max_gap`` is no positive duration, the times do not increase
        strictly, no grid point lies in the data's time span, or a variable along ``time`` is
        no number.

    Notes
    -----
    Linear interpolation between adjacent samples, or the nearest sample within half a grid
    step; neither extrapolates. Samples flagged with a code of ``exclude_flags`` are left out
    and never bridged, and a gap longer than ``max_gap`` stays missing, for both methods:
    ``nearest`` takes no sample for a grid point between usable samples more than ``max_gap``
    apart, unless a sample lies on the grid point. Flag codes are never interpolated: a grid
    point gets the worst flag of the samples it comes from, or 9. The product describes the
    method with ``cell_methods`` and ``time_coverage_resolution``, as CF 1.13 asks
    (sections 7.1 and 7.3).

    Examples
    --------
    ```yaml
    - id: grid_time
      params: {freq: 10min, max_gap: 30min}
    ```
    """
    exclude_flags = qartod.checked_codes(exclude_flags)
    one_of("method", method, ("linear", "nearest"))
    step, gap, t, grid = _time_axis(ds, freq, start, end, max_gap)
    names, times, ds = select(ds, TIME, variables, (), ctx, "gridding")
    if times:
        raise ValueError(f"{', '.join(times)} along time are not numbers: drop them before gridding")
    sample = _sampler(t, grid, method, step.value, gap)
    results, flags = {}, {}
    for name in names:
        var = ds[name]
        dims = [*(d for d in var.dims if d != TIME), TIME]
        x, codes, ok = usable(ds, name, exclude_flags, dims)
        out = np.full(x.shape[:-1] + (grid.size,), np.nan)
        got = np.full(out.shape, qartod.MISSING, dtype=np.int8)
        for index in np.ndindex(x.shape[:-1]):
            fs = codes[index] if codes is not None else np.ones(t.size, dtype=np.int8)
            out[index], got[index] = sample(x[index], ok[index], fs)
        order = [var.dims.index(d) for d in dims]
        results[name] = with_values(var, var.dims, np.moveaxis(out, list(range(len(dims))), order),
                                    cell_methods=f"time: point ({method} interpolation)")
        if codes is not None:
            flags[f"{name}_qc"] = flag_var(var.dims, np.moveaxis(got, list(range(len(dims))), order), ds[f"{name}_qc"])
    coord = xr.Variable(TIME, grid.astype("datetime64[ns]"), ds[TIME].attrs)
    out = assemble(ds, TIME, TIME, coord, results, flags, {})
    note(ctx, f"{grid.size} points at {freq} ({method})")
    return out.assign_attrs(time_coverage_resolution=step.isoformat())

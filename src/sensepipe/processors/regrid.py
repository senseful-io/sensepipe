# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``regrid``: each profile onto fixed levels of a coordinate."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field

from sensepipe import RunContext, processor
from sensepipe.constants import ANCILLARY_VARIABLES, BOUNDS

from .common import flags as qartod
from .common.context import note, one_of
from .common.grid import (assemble, collapse, flag_var, label, per_profile, profile_dims, rows, select,
                          with_values, without_resolution)


class Levels(BaseModel):
    """Evenly spaced levels from ``start`` up to ``stop``, both included where ``stop`` is on the step."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    start: float
    stop: float
    step: float = Field(gt=0)

    def values(self) -> np.ndarray:
        if not (np.isfinite(self.start) and np.isfinite(self.stop) and np.isfinite(self.step)) \
                or self.stop < self.start:
            raise ValueError(f"levels: start {self.start} must not be above stop {self.stop}")
        count = int(np.floor((self.stop - self.start) / self.step + 1e-9)) + 1
        return np.round(self.start + np.arange(count) * self.step, 9)


def _levels(levels: list[float] | Levels | dict) -> np.ndarray:
    if isinstance(levels, dict):  # a direct call may pass a plain mapping
        levels = Levels.model_validate(levels)
    target = levels.values() if isinstance(levels, Levels) else np.asarray(levels, dtype=float)
    if not target.size or not np.isfinite(target).all() or np.unique(target).size != target.size:
        raise ValueError(f"levels must be finite and distinct: {levels}")
    return target


def _onto(ds: xr.Dataset, coord: str, others: list[str], target: np.ndarray, method: str) -> Callable:
    """``plan(z, valid_coord, index)`` for :func:`per_profile`: one profile onto *target*, in the order given."""
    order = np.argsort(target)
    sorted_levels = target[order]
    mids = (sorted_levels[1:] + sorted_levels[:-1]) / 2
    low = np.concatenate([[sorted_levels[0] - (mids[0] - sorted_levels[0] if mids.size else 0)], mids])
    high = np.concatenate([mids, [sorted_levels[-1] + (sorted_levels[-1] - mids[-1] if mids.size else 0)]])

    def plan(z: np.ndarray, valid_coord: np.ndarray, index: tuple[int, ...]) -> Callable:
        rows = np.flatnonzero(valid_coord)
        zs = z[rows]
        steps = np.diff(zs)
        where = label(ds, others, index)
        if (steps == 0).any():
            raise ValueError(f"{where} has the level {zs[np.flatnonzero(steps == 0)[0]]} twice in {coord}")
        if not ((steps > 0).all() or (steps < 0).all()):
            raise ValueError(f"{coord} is not monotonic in {where} once flagged values are left out")
        rows, zs = (rows[::-1], zs[::-1]) if steps.size and steps[0] < 0 else (rows, zs)
        m = zs.size
        if not m:
            return lambda x, ok, f: (np.full(target.size, np.nan), np.full(target.size, qartod.MISSING, np.int8),
                                     np.zeros(target.size, np.int32))
        j = np.searchsorted(zs, sorted_levels)
        exact = (j < m) & (zs[np.minimum(j, m - 1)] == sorted_levels)
        a, b = rows[np.maximum(j - 1, 0)], rows[np.minimum(j, m - 1)]
        span = (j > 0) & (j < m) & ~exact
        w = np.zeros(sorted_levels.size)
        w[span] = (sorted_levels[span] - z[a[span]]) / (z[b[span]] - z[a[span]])
        inside = (sorted_levels >= zs[0]) & (sorted_levels <= zs[-1])

        def combine(x: np.ndarray, ok: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            v = np.full(sorted_levels.size, np.nan)
            q = np.full(sorted_levels.size, qartod.MISSING, dtype=np.int8)
            if method == "linear":
                hit = exact & ok[b]
                both = span & ok[a] & ok[b]
                v[hit], q[hit] = x[b[hit]], f[b[hit]]
                v[both] = x[a[both]] + w[both] * (x[b[both]] - x[a[both]])
                q[both] = qartod.worst(f[a[both]], f[b[both]])
            else:
                usable = rows[ok[rows]]
                if usable.size:
                    distance = np.abs(z[usable][None, :] - sorted_levels[:, None])
                    near = usable[np.argmin(distance, axis=1)]
                    take = inside & (z[near] >= low) & (z[near] <= high)
                    v[take], q[take] = x[near[take]], f[near[take]]
            back = np.argsort(order)
            return v[back], q[back], (~np.isnan(v[back])).astype(np.int32)

        return combine

    return plan


@processor("regrid")
def regrid(ds: xr.Dataset, coord: str, levels: list[float] | Levels, dim: str | None = None,
           method: Literal["linear", "nearest"] = "linear", exclude_flags: tuple[qartod.Code, ...] = (3, 4),
           variables: list[str] | None = None, *, ctx: RunContext | None = None) -> xr.Dataset:
    """Put each profile onto fixed levels of a coordinate, such as depths.

    Each measurement along the profile is interpolated linearly along the coordinate onto
    the levels, or takes the nearest sample, and ``coord`` becomes the dimension, with the
    levels.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset the step receives.
    coord : str
        The coordinate, such as ``depth``. Along each profile it must be monotonic once the
        flagged values are left out.
    levels : list of float or dict
        The levels, as a list of values, or evenly spaced as
        ``{start: 0, stop: 500, step: 10}``, with ``stop`` included where it lies on a step.
    dim : str, optional
        The dimension that the profile lies along; needed when ``coord`` has more than one.
    method : str, default "linear"
        ``linear`` interpolates between the samples around a level; ``nearest`` takes the
        nearest sample where it lies between the midpoints to the neighbouring levels.
    exclude_flags : list of int, default [3, 4]
        The QARTOD codes of the values to leave out, of 1, 2, 3, 4 and 9.
    variables : list of str, optional
        The variables to regrid; by default every measurement along the profile. Other
        variables along it are left out, and the history names them.
    ctx : RunContext, optional
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Returns
    -------
    xarray.Dataset
        The dataset on the levels, with the flags of each level and ``cell_methods`` such as
        ``depth: point (linear interpolation)``. A time along the profile becomes the
        profile's time, with its bounds.

    Raises
    ------
    ValueError
        If the levels are not finite and distinct, or the coordinate is not monotonic in a
        profile, or holds a level twice.

    Notes
    -----
    Linear interpolation along the coordinate, or the nearest sample; levels outside a
    profile stay missing, and samples flagged with a code of ``exclude_flags`` are left out.
    Flag codes are never interpolated: a level gets the worst flag of the samples it comes
    from, or 9. When the step collapses a profile's time axis, the profile's time is the first valid time
    plus the exact mean of the offsets from it, to the nearest nanosecond, halves to even;
    its bounds are the first and the last valid time, and ``time_coverage_resolution``
    goes.

    Examples
    --------
    ```yaml
    - id: regrid
      params: {coord: depth, levels: {start: 0, stop: 500, step: 10}}
    ```
    """
    exclude_flags = qartod.checked_codes(exclude_flags)
    one_of("method", method, ("linear", "nearest"))
    c, dim, others = profile_dims(ds, coord, dim)
    target = _levels(levels)
    names, times, ds = select(ds, dim, variables, (coord,), ctx, "regridding")
    names = [n for n in names if n != coord]
    values, codes, _ = per_profile(ds, coord, dim, others, names, exclude_flags, target.size,
                                   _onto(ds, coord, others, target, method))
    new = [*others, coord]
    results = {n: with_values(ds[n], new, values[n], cell_methods=f"{coord}: point ({method} interpolation)")
               for n in names}
    flags = {f"{n}_qc": flag_var(new, codes[n], ds[f"{n}_qc"]) for n in names if codes[n] is not None}
    _, valid_coord = rows(ds, coord, dim, others, exclude_flags)
    extra = collapse(ds, times, valid_coord, dim, others)
    attrs = {k: v for k, v in c.attrs.items() if k not in (ANCILLARY_VARIABLES, BOUNDS)}
    out = assemble(ds.drop_vars([f"{coord}_qc"], errors="ignore"), dim, coord, xr.Variable(coord, target, attrs),
                   results, flags, extra)
    note(ctx, f"{len(names)} variables onto {target.size} levels of {coord} ({method})")
    return without_resolution(out, times)

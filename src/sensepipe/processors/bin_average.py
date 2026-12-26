# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``bin_average``: profiles binned into half-open bins of a coordinate."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import xarray as xr

from sensepipe import RunContext, processor
from sensepipe.constants import ANCILLARY_VARIABLES, BOUNDS, LONG_NAME, STANDARD_NAME, UNITS

from .common import flags as qartod
from .common.context import note
from .common.grid import (assemble, collapse, flag_var, per_profile, profile_dims, rows, select, with_values,
                          without_resolution)


def _bins(z: np.ndarray, valid_coord: np.ndarray, coord: str, size: float | None,
          edges: list[float] | None) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """The bounds of the bins, and ``cells(z)``: the bin of each value of a profile (below 0 or beyond: none)."""
    if edges is not None:
        bounds = np.asarray(edges, dtype=float)
        if bounds.size < 2 or not np.isfinite(bounds).all() or (np.diff(bounds) <= 0).any():
            raise ValueError(f"edges must increase strictly, at least two: {edges}")
        return bounds, lambda zp: np.searchsorted(bounds, zp, side="right") - 1
    if not np.isfinite(size) or size <= 0:
        raise ValueError(f"size must be positive: {size}")
    if not valid_coord.any():
        raise ValueError(f"{coord} has no usable value to bin")
    k = np.floor(np.round(z[valid_coord] / size, 9))
    bounds = np.arange(k.min(), k.max() + 2) * size

    def cells(zp: np.ndarray) -> np.ndarray:
        index = np.floor(np.round(np.nan_to_num(zp, nan=-np.inf) / size, 9))
        return np.where(np.isfinite(index), index - k.min(), -1).astype(np.int64)

    return bounds, cells


def _binner(cells: Callable[[np.ndarray], np.ndarray], count: int) -> Callable:
    """``plan(z, valid_coord, index)`` for :func:`per_profile`: the mean, the worst flag and the count of each bin."""

    def plan(zp: np.ndarray, okp: np.ndarray, index: tuple[int, ...]) -> Callable:
        cell = cells(zp)
        valid = okp & (cell >= 0) & (cell < count)

        def combine(x: np.ndarray, ok: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            use = ok & valid
            where = cell[use]
            total = np.bincount(where, weights=x[use], minlength=count)
            found = np.bincount(where, minlength=count).astype(np.int32)
            mask = np.zeros((count, x.size), dtype=bool)
            mask[where, np.flatnonzero(use)] = True
            q = qartod.worst_along(np.broadcast_to(f, mask.shape), mask, axis=1)
            return np.where(found > 0, total / np.maximum(found, 1), np.nan), q, found

        return combine

    return plan


@processor("bin_average")
def bin_average(ds: xr.Dataset, coord: str, size: float | None = None, edges: list[float] | None = None,
                dim: str | None = None, exclude_flags: tuple[qartod.Code, ...] = (3, 4), variables: list[str] | None = None,
                *, ctx: RunContext | None = None) -> xr.Dataset:
    """Average each profile in bins of a coordinate, such as 1-dbar bins of pressure.

    The bins are half-open, [a, b): ``size`` wide from a multiple of ``size``, or between
    ``edges``. Each measurement along the profile gets the mean of its usable values in each
    bin, and ``coord`` becomes the dimension, with the centres of the bins.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset the step receives.
    coord : str
        The coordinate to bin by, such as ``pressure``.
    size : float, optional
        The width of the bins, in the coordinate's units. Give ``size`` or ``edges``.
    edges : list of float, optional
        The edges of the bins, increasing strictly, at least two.
    dim : str, optional
        The dimension that the profile lies along; needed when ``coord`` has more than one.
    exclude_flags : list of int, default [3, 4]
        The QARTOD codes of the values to leave out, of 1, 2, 3, 4 and 9.
    variables : list of str, optional
        The variables to bin; by default every measurement along the profile. Other variables
        along it are left out, and the history names them.
    ctx : RunContext, optional
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Returns
    -------
    xarray.Dataset
        The binned dataset, with ``<coord>_bnds``, ``<var>_count``, the number of values
        averaged into each bin (standard name ``number_of_observations``), the worst flag of
        each bin in ``<var>_qc``, and ``cell_methods`` such as ``pressure: mean``. A time along
        the profile becomes the profile's time, with its bounds.

    Raises
    ------
    ValueError
        If both or neither of ``size`` and ``edges`` are given, the edges do not increase
        strictly, or the coordinate has no usable value.

    Notes
    -----
    The arithmetic mean in half-open bins [a, b). With ``edges``, a value on the last edge
    falls in no bin. A flagged coordinate leaves its row out for all variables. When the
    step collapses a profile's time axis, the profile's time is the first valid time plus
    the exact mean of the offsets from it, to the nearest nanosecond, halves to even; its
    bounds are the first and the last valid time. When the time axis collapses to a single
    profile time, SensePipe removes ``time_coverage_resolution``.
    The product describes the method with ``cell_methods`` and bounds, as CF 1.13 asks
    (sections 7.1 and 7.3). The step holds a matrix of bins by samples for each profile in
    memory (``docs/limitations.md``).

    Examples
    --------
    ```yaml
    - id: bin_average
      params: {coord: pressure, size: 1.0}
    ```
    """
    exclude_flags = qartod.checked_codes(exclude_flags)
    c, dim, others = profile_dims(ds, coord, dim)
    if (size is None) == (edges is None):
        raise ValueError("give size or edges, not both")
    _, valid_coord = rows(ds, coord, dim, others, exclude_flags)
    z = c.transpose(*others, dim).values.astype(float)
    bounds, cells = _bins(z, valid_coord, coord, size, edges)
    centres = (bounds[:-1] + bounds[1:]) / 2
    names, times, ds = select(ds, dim, variables, (coord,), ctx, "binning")
    names = [n for n in names if n != coord]
    values, codes, counts = per_profile(ds, coord, dim, others, names, exclude_flags, centres.size,
                                        _binner(cells, centres.size))
    new = [*others, coord]
    results = {n: with_values(ds[n], new, values[n], cell_methods=f"{coord}: mean") for n in names}
    flags = {f"{n}_qc": flag_var(new, codes[n], ds[f"{n}_qc"]) for n in names if codes[n] is not None}
    extra = collapse(ds, times, valid_coord, dim, others)
    for n in names:
        extra[f"{n}_count"] = xr.Variable(new, counts[n], {LONG_NAME: f"number of values averaged into {n}",
                                                           STANDARD_NAME: "number_of_observations", UNITS: "1",
                                                           "coverage_content_type": "auxiliaryInformation"})
    extra[f"{coord}_bnds"] = xr.Variable((coord, "bnds"), np.stack([bounds[:-1], bounds[1:]], axis=-1))
    attrs = {k: v for k, v in c.attrs.items() if k != ANCILLARY_VARIABLES} | {BOUNDS: f"{coord}_bnds"}
    out = assemble(ds.drop_vars([f"{coord}_qc"], errors="ignore"), dim, coord, xr.Variable(coord, centres, attrs),
                   results, flags, extra)
    note(ctx, f"{len(names)} variables in {centres.size} bins of {coord}")
    return without_resolution(out, times)

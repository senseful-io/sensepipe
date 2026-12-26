# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""What gridding in time, regridding and binning share.

None computes with flag codes, and values flagged ``exclude_flags`` are left out. A
result's flag is the worst of the values it was computed from; a result without values
is missing (NaN, flag 9); nothing is extrapolated, and interpolation uses only the
adjacent original samples, so it never bridges a rejected one. Only measurements and
their aggregate flags are transformed: per-test flags stay in the product before, and
a flag column that is no QARTOD flag of a measurement is left out.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import xarray as xr

from sensepipe import RunContext
from sensepipe.constants import ANCILLARY_VARIABLES, BOUNDS, CELL_METHODS, LONG_NAME, TIME, TIME_COVERAGE_RESOLUTION

from . import flags as qartod
from .context import note

_LEFT_OUT = "left out"


def select(ds: xr.Dataset, dim: str, variables: Sequence[str] | None, keep: Sequence[str], ctx: RunContext,
            what: str) -> tuple[list[str], list[str], xr.Dataset]:
    """The measurements along *dim* to transform, the datetime variables to collapse, and *ds* without the rest.

    The flags of the measurements are checked first, so that no rejected value passes
    for an unflagged one.
    """
    ds = qartod.normalize(ds)
    names = qartod.measurements(ds, variables, dim)
    for name in [*names, *keep]:
        qartod.flags_of(ds, name)
    chosen = set(names) | set(keep)
    aggregates = {qartod.aggregate_of(ds, name) for name in [*names, *keep]} - {None}
    dropped, times, labels = [], [], []
    for name, var in ds.variables.items():
        name = str(name)
        if dim not in var.dims or name in chosen or name in aggregates:
            continue
        if name == dim:
            if var.dtype.kind == "M" and what != "gridding":
                times.append(name)  # a profile's own time axis collapses to its mean
            continue
        if var.dtype.kind == "M":
            times.append(name)
        elif qartod.is_flag(ds, name) or name in ds.data_vars:
            if var.dtype.kind not in "fiub" and not qartod.is_flag(ds, name):
                raise ValueError(f"{name} along {dim} is not a number: drop it before {what}")
            dropped.append(name)
        elif var.dtype.kind in "fiu":
            names.append(name)  # a numeric coordinate along dim is carried like a measurement
        elif name != dim:
            labels.append(name)  # a label of the old rows (a serial per level): it labels nothing afterwards
    if labels:
        note(ctx, f"{_LEFT_OUT} before {what}: {', '.join(sorted(labels))} (labels along {dim}, not numbers)")
        dropped += labels
    if dropped:
        note(ctx, f"{_LEFT_OUT} before {what}: {', '.join(sorted(dropped))} (flags of the earlier product, or "
                 "variables not chosen)")
    return names, times, qartod.forget(ds.drop_vars(dropped), dropped)


def usable(ds: xr.Dataset, name: str, exclude: Sequence[int],
            dims: Sequence[str]) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    # A variable without some of the profile's other dimensions (a label per level) is the same in each profile.
    extra = {d: ds.sizes[d] for d in dims if d not in ds[name].dims}
    values = ds[name].expand_dims(extra).transpose(*dims).values.astype(float)
    codes = qartod.flags_of(ds, name)
    if codes is not None:
        codes = xr.DataArray(codes, dims=ds[name].dims).expand_dims(extra).transpose(*dims).values
    ok = ~qartod.missing(values) & (True if codes is None else ~np.isin(codes, exclude))
    return values, codes, ok


def assemble(ds: xr.Dataset, dim: str, new_dim: str, new_coord: xr.Variable, results: dict[str, xr.Variable],
              flags: dict[str, xr.Variable], extra: dict[str, xr.Variable]) -> xr.Dataset:
    """*ds* with every variable along *dim* replaced by the results along *new_dim*.

    A name made twice, or made and kept from *ds*, is refused before anything is assigned.
    What is left out is no longer named by the references of the rest.
    """
    gone = [n for n, v in ds.variables.items() if dim in v.dims or n == dim or n == new_dim]
    named = [new_dim, *results, *flags, *extra]
    clash = sorted({n for n in named if named.count(n) > 1} | (set(named) & {str(n) for n in ds.variables} - set(map(str, gone))))
    if clash:
        raise ValueError(f"{', '.join(clash)}: the result would hold two variables of this name (a count, bounds or "
                         "a result named like a variable of the input); rename the input's first")
    out = ds.drop_vars(gone)
    out = out.drop_dims([d for d in (dim,) if d in out.dims])
    out = out.assign_coords({new_dim: new_coord})
    made = {**results, **flags, **extra}
    coords = {str(n) for n in ds.coords if n in made}
    out = out.assign({n: v for n, v in made.items() if n not in coords})
    out = out.assign_coords({n: made[n] for n in coords})
    for name in results:
        if name in out.data_vars:
            out = qartod.relink(out, name, [f for f in (f"{name}_qc",) if f in flags])
    return qartod.forget(out, [n for n in map(str, gone) if n not in out.variables])


def flag_var(dims: Sequence[str], codes: np.ndarray, source: xr.DataArray) -> xr.Variable:
    return xr.Variable(dims, codes.astype(np.int8), qartod.flag_attrs(qartod.AGGREGATE, source.attrs.get(LONG_NAME, "")))


def with_values(var: xr.DataArray, dims: Sequence[str], values: np.ndarray, cell_methods: str) -> xr.Variable:
    attrs = {**var.attrs, CELL_METHODS: cell_methods}
    return xr.Variable(dims, values, {k: v for k, v in attrs.items() if k != ANCILLARY_VARIABLES})


def profile_dims(ds: xr.Dataset, coord: str, dim: str | None) -> tuple[xr.DataArray, str, list[str]]:
    if coord not in ds.variables:
        raise ValueError(f"no variable {coord!r}")
    c = ds[coord]
    if dim is None:
        if c.ndim != 1:
            raise ValueError(f"{coord} has the dimensions {', '.join(c.dims)}: name the one to work along with dim")
        dim = str(c.dims[0])
    if dim not in c.dims:
        raise ValueError(f"{coord} does not vary along {dim}")
    return c, dim, [str(d) for d in c.dims if d != dim]


def label(ds: xr.Dataset, others: Sequence[str], index: tuple[int, ...]) -> str:
    parts = [f"{d}={ds[d].values[k] if d in ds.coords else k}" for d, k in zip(others, index, strict=True)]
    return "the profile" + (f" {', '.join(parts)}" if parts else "")


def rows(ds: xr.Dataset, coord: str, dim: str, others: list[str], exclude: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    z, _, ok = usable(ds, coord, exclude, [*others, dim])
    return z, ok


def per_profile(ds: xr.Dataset, coord: str, dim: str, others: list[str], names: list[str], exclude: Sequence[int],
                 cells: int, plan: Callable[[np.ndarray, np.ndarray, tuple[int, ...]], Callable],
                 ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray | None], dict[str, np.ndarray]]:
    """Each variable per profile: *plan(z, ok, index)* returns ``combine(x, usable, flags) -> (values, flags, n)``."""
    z, valid_coord = rows(ds, coord, dim, others, exclude)
    shape = z.shape[:-1] + (cells,)
    values = {n: np.full(shape, np.nan) for n in names}
    codes: dict[str, np.ndarray | None] = {}
    counts = {n: np.zeros(shape, dtype=np.int32) for n in names}
    data = {}
    for name in names:
        x, f, ok = usable(ds, name, exclude, [*others, dim])
        if x.shape != z.shape:
            raise ValueError(f"{name} does not have the dimensions of {coord} ({', '.join([*others, dim])})")
        data[name] = (x, f, ok)
        codes[name] = None if f is None else np.full(shape, qartod.MISSING, dtype=np.int8)
    for index in np.ndindex(z.shape[:-1]):
        combine = plan(z[index], valid_coord[index], index)
        for name, (x, f, ok) in data.items():
            fs = f[index] if f is not None else np.ones(x.shape[-1], dtype=np.int8)
            v, q, k = combine(x[index], ok[index] & valid_coord[index], fs)
            values[name][index], counts[name][index] = v, k
            if codes[name] is not None:
                codes[name][index] = q
    return values, codes, counts


def mean_offset(offsets: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The exact mean of the *valid* nanosecond offsets along the last axis, rounded half to even.

    Each offset is split into two 32-bit halves, so that no sum can overflow; the division
    is done on Python integers.
    """
    high, low = offsets >> 32, offsets & 0xFFFFFFFF
    sums = [np.where(valid, part, 0).sum(axis=-1) for part in (high, low)]
    counts = valid.sum(axis=-1)
    out = np.zeros(counts.shape, dtype=np.int64)
    for index in np.ndindex(counts.shape):
        count = int(counts[index])
        if count:
            quotient, rest = divmod((int(sums[0][index]) << 32) + int(sums[1][index]), count)
            out[index] = quotient + (2 * rest > count or (2 * rest == count and quotient % 2))
    return out


def collapse(ds: xr.Dataset, names: list[str], coord_ok: np.ndarray, dim: str, others: list[str]) -> dict[str, xr.Variable]:
    """Datetime variables along *dim*: the mean of the valid rows' times, first and last in ``<name>_bnds``.

    The mean is the first valid time plus the exact mean of the offsets from it, to the
    nearest nanosecond, halves to even.
    """
    out = {}
    for name in names:
        raw = ds[name].transpose(*others, dim).values.astype("datetime64[ns]")
        valid = coord_ok & ~np.isnat(raw)
        t = raw.astype(np.int64)
        count = valid.sum(axis=-1)
        big = np.iinfo(np.int64)
        first = np.where(valid, t, big.max).min(axis=-1)
        last = np.where(valid, t, big.min).max(axis=-1)
        mean = first + mean_offset(np.where(valid, t - first[..., None], 0), valid)

        def stamp(a: np.ndarray, count: np.ndarray = count) -> np.ndarray:
            return np.where(count > 0, a, np.iinfo(np.int64).min).astype("datetime64[ns]")

        attrs = {**ds[name].attrs, BOUNDS: f"{name}_bnds"}
        out[name] = xr.Variable(others, stamp(mean), attrs)
        out[f"{name}_bnds"] = xr.Variable([*others, "bnds"], np.stack([stamp(first), stamp(last)], axis=-1))
    return out


def without_resolution(ds: xr.Dataset, collapsed: list[str]) -> xr.Dataset:
    """A collapsed time axis has no resolution any more: ``time_coverage_resolution`` goes."""
    if TIME not in collapsed or TIME_COVERAGE_RESOLUTION not in ds.attrs:
        return ds
    out = ds.copy()
    out.attrs = {k: v for k, v in ds.attrs.items() if k != TIME_COVERAGE_RESOLUTION}
    return out

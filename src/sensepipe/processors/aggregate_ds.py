# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``aggregate_ds``: the children's datasets combined into their parent's aggregate."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import xarray as xr

from sensepipe import DatasetList, RunContext, processor
from sensepipe.constants import (BOUNDS, HISTORY, LONG_NAME, POSITIVE, SENSEPIPE_MEMBERS, SENSEPIPE_MEMBERS_MISSING,
                                 STANDARD_NAME, UNITS)

from .common import flags as qartod
from .common.context import needed, note, one_of

#: Attributes for label variables of well-known names, set when the label is created.
LABELS = {
    "latitude": {UNITS: "degrees_north", STANDARD_NAME: "latitude", LONG_NAME: "latitude", "axis": "Y"},
    "longitude": {UNITS: "degrees_east", STANDARD_NAME: "longitude", LONG_NAME: "longitude", "axis": "X"},
    "depth": {UNITS: "m", STANDARD_NAME: "depth", LONG_NAME: "depth", POSITIVE: "down", "axis": "Z"},
    "height": {UNITS: "m", STANDARD_NAME: "height", LONG_NAME: "height", POSITIVE: "up", "axis": "Z"},
}


def _units(members: dict[str, xr.Dataset]) -> None:
    seen: dict[str, tuple[str, str]] = {}
    for key, ds in members.items():
        for name, var in ds.variables.items():
            if var.dtype.kind == "M":
                continue
            units = str(var.attrs.get(UNITS, ""))
            first = seen.setdefault(str(name), (key, units))
            if first[1] != units:
                raise ValueError(f"{name} is in {first[1] or 'no units'} in {first[0]} and in {units or 'no units'} "
                                 f"in {key}: convert one first")


def _dims(members: dict[str, xr.Dataset]) -> None:
    """One variable lies along the same dimensions in every member (their lengths may differ)."""
    seen: dict[str, tuple[str, set[str]]] = {}
    for key, ds in members.items():
        for name, var in ds.variables.items():
            dims = {str(d) for d in var.dims}
            first = seen.setdefault(str(name), (key, dims))
            if first[1] != dims:
                raise ValueError(f"{name} lies along {', '.join(sorted(first[1])) or 'no dimension'} in {first[0]} "
                                 f"and along {', '.join(sorted(dims)) or 'no dimension'} in {key}: the members cannot "
                                 "be aligned without repeating values; make them alike first")


def _untested(members: dict[str, xr.Dataset]) -> tuple[dict[str, xr.Dataset], dict[str, list[str]]]:
    """A member without a flag variable others have gets 2 where it has a value and 9 where not.

    That holds for the aggregate flag and for each test's flag; returns the members and,
    per variable, its flags as the aggregate lists them.
    """
    flags: dict[str, dict[str, dict[str, Any]]] = {}
    for ds in members.values():
        for name in map(str, ds.data_vars):
            qc = qartod.aggregate_of(ds, name)
            if qc is not None:
                for flag in [qc, *qartod.tests_of(ds, name)]:
                    flags.setdefault(name, {}).setdefault(flag, dict(ds[flag].attrs))
    filled = {}
    for key, ds in members.items():
        for name, found in flags.items():
            if name not in ds.data_vars:
                continue
            codes = np.where(qartod.missing(ds[name].values), qartod.MISSING, qartod.NOT_EVALUATED).astype(np.int8)
            for flag, attrs in found.items():
                if flag not in ds.variables:
                    ds = ds.assign({flag: (ds[name].dims, codes, attrs)})
            ds = qartod.relink(ds, name, [*found, *qartod.links(ds, name)])
        filled[key] = ds
    return filled, {name: list(found) for name, found in flags.items()}


def _estimate(members: dict[str, xr.Dataset], dim: str, new: bool, labels: int = 0) -> int:
    sizes: dict[str, int] = {}
    for d in {str(d) for ds in members.values() for d in ds.dims}:
        if d == dim and not new:
            sizes[d] = sum(ds.sizes.get(d, 0) for ds in members.values())
            continue
        indexes = [ds.indexes[d] for ds in members.values() if d in ds.indexes]
        sizes[d] = len(indexes[0].append(indexes[1:]).unique()) if indexes else \
            max(ds.sizes.get(d, 0) for ds in members.values())
    sizes[dim] = sizes.get(dim, len(members))
    total = 0
    for name in {str(n) for ds in members.values() for n in ds.variables}:
        found = [ds[name] for ds in members.values() if name in ds.variables]
        var = found[0]
        dtype = np.result_type(*(v.dtype for v in found))
        if dtype.kind in "iub" and not qartod.is_qartod(var):
            dtype = np.dtype(float)  # where a member lacks a value, it is filled with NaN
        dims = [*var.dims, *([dim] if new and dim not in var.dims and name not in var.dims else [])]
        total += int(np.prod([sizes[str(d)] for d in dims], dtype=np.int64)) * dtype.itemsize
    # What the aggregate adds: its labels and the member id along the dimension.
    return total + (labels + 1) * sizes[dim] * 8


def _bounds(members: dict[str, xr.Dataset], dim: str) -> dict[str, xr.DataArray]:
    """Bounds of shared dimension coordinates (``pressure_bnds``): one variable, the same where members overlap.

    Bounds that vary along *dim* belong to each row and are concatenated like the data.
    """
    names = {str(b) for ds in members.values() for name, var in ds.coords.items()
             if (b := var.attrs.get(BOUNDS)) and name in ds.dims and name != dim and b in ds.variables
             and dim not in ds[b].dims}
    found = {}
    for name in sorted(names):
        parts = [ds[name].reset_coords(drop=True) for ds in members.values() if name in ds.variables]
        try:
            found[name] = xr.merge(parts, compat="no_conflicts", join="outer", combine_attrs="override")[name]
        except xr.MergeError:
            raise ValueError(f"{name} differs between the members where their coordinates meet") from None
    return found


def _along(parts: list[xr.Dataset]) -> list[str]:
    """Coordinates that go along a new dimension: each member's own (without dimensions) and those that differ.

    A scalar coordinate goes along it even when there is one member, so the aggregate's shape does not
    depend on how many members there are or whether their values happen to agree.
    """
    names = []
    for name in sorted({str(n) for ds in parts for n in ds.coords if n not in ds.dims}):
        found = [ds[name].variable for ds in parts if name in ds.coords]
        if found[0].ndim == 0 or any(not var.equals(found[0]) for var in found[1:]):
            names.append(name)
    return names


def _fills(members: dict[str, xr.Dataset]) -> dict[str, Any]:
    fill: dict[str, Any] = {}
    for ds in members.values():
        for name, var in ds.data_vars.items():
            if qartod.is_qartod(var):
                fill[str(name)] = np.int8(qartod.MISSING)
            elif var.dtype.kind in "iu" and str(name).endswith("_count") and str(name)[:-6] in ds.data_vars:
                fill[str(name)] = var.dtype.type(0)
    return fill


def _ordered(ctx: RunContext, members: DatasetList, sort_by: list[str] | None,
             labels: list[str] | None) -> tuple[list[str], dict[str, Any]]:
    """The members' keys, sorted by ``sort_by`` if given, and their entities; each has the attributes named."""
    keys = list(members)
    if not keys:
        raise ValueError("no member has data")
    children = {key: ctx.child(key) for key in keys}
    for attr in [*(sort_by or []), *(labels or [])]:
        lacking = [key for key in keys if attr not in children[key].attrs]
        if lacking:
            raise ValueError(f"{attr}: {', '.join(lacking)} has no such attribute")
    if sort_by:
        keys.sort(key=lambda key: tuple(children[key].attrs[attr] for attr in sort_by))
    return keys, children


def _combine(data: dict[str, xr.Dataset], method: str, dim: str, new: bool, join: str, scope: str) -> xr.Dataset:
    """The members merged, or concatenated along a new or an existing dimension."""
    keys = list(data)
    fill = _fills(data) or xr.core.dtypes.NA
    parts = list(data.values())
    try:
        if method == "merge":
            return xr.merge(parts, compat="equals", join=join, combine_attrs="drop_conflicts", fill_value=fill)
        if new:
            return xr.concat(parts, dim=xr.Variable(dim, keys), data_vars="all", coords=_along(parts),
                             compat="equals", join=join, combine_attrs="drop_conflicts", fill_value=fill)
        out = xr.concat(parts, dim=dim, data_vars="minimal", coords="minimal", compat="equals", join=join,
                        combine_attrs="drop_conflicts", fill_value=fill)
        ids = np.concatenate([np.full(ds.sizes.get(dim, 0), key) for key, ds in data.items()])
        return out.assign_coords({scope: (dim, ids.astype(str))})
    except (ValueError, xr.MergeError) as error:
        raise ValueError(f"the members cannot be combined with {method} along {dim} (join {join}): {error}") from None


def _attributes(parts: list[xr.Dataset], keys: list[str], members: DatasetList, ctx: RunContext) -> dict[str, Any]:
    """The global attributes all members share, with the aggregate's own; members without data are named.

    The history holds each member's lines, in member order and each after the member's key in
    brackets, then the aggregate's own line.
    """
    first = parts[0].attrs
    common = {name: value for name, value in first.items()
              if name != HISTORY and all(name in ds.attrs and np.array_equal(ds.attrs[name], value)
                                         for ds in parts[1:])}
    absent = [child.id for child in ctx.entity.children if child.id not in members]
    lines = [f"[{key}] {line}" for key, ds in zip(keys, parts, strict=True)
             for line in str(ds.attrs.get(HISTORY, "")).splitlines() if line]
    own = f"aggregate of {len(keys)} {ctx.children_scope} datasets by key: {', '.join(keys)}"
    common |= {"id": ctx.entity.id, SENSEPIPE_MEMBERS: ", ".join(keys), HISTORY: "\n".join([*lines, own])}
    if absent:
        common[SENSEPIPE_MEMBERS_MISSING] = ", ".join(absent)
    return common


@processor("aggregate_ds")
def aggregate_ds(members: DatasetList, method: Literal["concat", "merge"] = "concat", dim: str | None = None,
                 labels: list[str] | None = None, join: Literal["outer", "exact"] = "outer",
                 sort_by: list[str] | None = None, max_bytes: int = 2_000_000_000, *,
                 ctx: RunContext | None = None) -> xr.Dataset:
    """Combine the datasets of the members of a platform or a collection into one.

    The step runs on a list (``input: list``): it receives the members that have data, in
    the order of the definition file, or sorted by ``sort_by``. ``concat`` puts them along a
    new dimension, or end to end along a dimension they share; ``merge`` combines members
    whose variables differ.

    Parameters
    ----------
    members : DatasetList
        The members' datasets, by member id.
    method : str, default "concat"
        ``concat`` or ``merge``.
    dim : str, optional
        The dimension to concatenate along; by default the members' scope name, as the domain
        names it. Along a dimension that the members have already, they go end to end,
        and a variable of the members' scope name holds their ids.
    labels : list of str, optional
        Member attributes to add along the dimension, such as ``[depth]``. ``latitude``,
        ``longitude``, ``depth`` and ``height`` get their CF attributes.
    join : str, default "outer"
        How coordinates that differ are combined: ``outer`` joins them and fills the gaps;
        ``exact`` refuses them.
    sort_by : list of str, optional
        Member attributes to sort the members by.
    max_bytes : int, default 2000000000
        The largest aggregate to make, estimated before the members are aligned.
    ctx : RunContext
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Returns
    -------
    xarray.Dataset
        The aggregate. It keeps the global attributes that are equal in all members, and gets
        the entity's ``id``, ``sensepipe_members`` and, where members have no data,
        ``sensepipe_members_missing``. Its ``history`` holds each member's lines, member by
        member and each after the member's key in brackets, then its own. A member without a
        flag variable that others have gets 2 (not evaluated) where it has a value and 9
        where not.

    Raises
    ------
    ValueError
        If a variable has other units or other dimensions in two members, a name that the
        aggregate makes is taken, the estimate is above ``max_bytes``, or the members cannot
        be combined.

    Examples
    --------
    ```yaml
    - stage: Platform aggregate
      for-each: platform
      input: list
      apply:
        - id: aggregate_ds
          params: {labels: [depth], sort_by: [depth]}
    ```
    """
    ctx = needed(ctx, "aggregate_ds")
    one_of("method", method, ("concat", "merge"))
    one_of("join", join, ("outer", "exact"))
    keys, children = _ordered(ctx, members, sort_by, labels)
    data = {key: members[key] for key in keys}
    _units(data)
    dim = dim or ctx.children_scope
    new = method == "concat" and not any(dim in ds.dims for ds in data.values())
    if labels and method == "merge":
        raise ValueError("labels go with concat: a merge has one row per coordinate, not per member")
    data = {key: qartod.normalize(ds) for key, ds in data.items()}
    made = [*(labels or []), *([ctx.children_scope] if method == "concat" and not new else [])]
    taken = sorted({name for name in made if any(name in ds.variables for ds in data.values())}
                   | {name for name in made if made.count(name) > 1})
    if taken:
        raise ValueError(f"{', '.join(taken)}: the aggregate would make a variable of this name, and the members "
                         "have one already (or it is named twice); rename theirs first")
    _dims(data)
    estimate = _estimate(data, dim, new, len(labels or []))
    if estimate > max_bytes:
        raise ValueError(f"the aggregate would take about {estimate / 1e9:.3g} GB, above max_bytes "
                         f"({max_bytes / 1e9:.3g} GB): combine fewer series, or raise max_bytes")
    data, flagged = _untested(data)
    bounds = _bounds(data, dim)
    data = {key: ds.drop_vars([b for b in bounds if b in ds.variables]) for key, ds in data.items()}
    out = _combine(data, method, dim, new, join, ctx.children_scope)
    if bounds:
        out = out.assign({name: var.reindex({d: out.indexes[d] for d in var.dims if d in out.indexes})
                          for name, var in bounds.items()})
    for name, found in flagged.items():  # members' links that differ are dropped when combining: set them again
        if name in out.data_vars:
            out = qartod.relink(out, name, [*found, *qartod.links(out, name)])
    for attr in labels or []:
        values = [children[key].attrs[attr] for key in keys]
        along = values if new else [v for v, ds in zip(values, data.values(), strict=True) for _ in range(ds.sizes[dim])]
        out = out.assign_coords({attr: (dim, np.asarray(along), LABELS.get(attr, {}))})
    attrs = _attributes(list(data.values()), keys, members, ctx)
    absent = attrs.get(SENSEPIPE_MEMBERS_MISSING)
    note(ctx, f"{method} of {', '.join(keys)}" + (f"; without data: {absent}" if absent else ""))
    out.attrs = attrs
    return out

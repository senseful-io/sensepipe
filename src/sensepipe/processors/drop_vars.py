# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``drop_vars``: variables dropped with their flag variables."""

from __future__ import annotations

import fnmatch

import xarray as xr

from sensepipe import RunContext, processor
from sensepipe.constants import BOUNDS, COORDINATES

from .common import flags as qartod
from .common.context import note


@processor("drop_vars")
def drop_vars(ds: xr.Dataset, names: list[str] | None = None, patterns: list[str] | None = None, *,
              ctx: RunContext | None = None) -> xr.Dataset:
    """Drop variables by name and by pattern, with their flag variables.

    The links to the dropped variables in ``coordinates``, ``ancillary_variables`` and
    ``bounds`` are removed from the variables that stay.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset the step receives.
    names : list of str, optional
        The variables to drop; each must exist.
    patterns : list of str, optional
        Shell-style patterns, such as ``"*_raw"``. A pattern that matches no variable is noted
        in the history.
    ctx : RunContext, optional
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Returns
    -------
    xarray.Dataset
        The dataset without the variables and their flag variables.

    Raises
    ------
    ValueError
        If a name is no variable of the dataset, or names a coordinate that another variable
        lies along or links to.

    Examples
    --------
    ```yaml
    - id: drop_vars
      params: {names: [conductivity], patterns: ["*_raw"]}
    ```
    """
    chosen = []
    for name in names or []:
        if name not in ds.variables:
            raise ValueError(f"no variable {name!r} (variables: {', '.join(map(str, ds.variables))})")
        chosen.append(name)
    for pattern in patterns or []:
        found = [str(n) for n in ds.variables if fnmatch.fnmatchcase(str(n), pattern)]
        if not found:
            note(ctx, f"pattern {pattern!r} matches no variable")
        chosen += found
    drop = list(dict.fromkeys(chosen + [flag for name in chosen for flag in qartod.flag_names(ds, name)]))
    rest = [n for n in map(str, ds.variables) if n not in drop]
    for name in drop:
        users = [other for other in rest if name in ds[other].dims
                 or any(name in str(held.get(key, "")).split() for held in (ds[other].attrs, ds[other].encoding)
                        for key in (COORDINATES, BOUNDS))]
        if name in ds.coords and users:
            raise ValueError(f"{name} is a coordinate that {', '.join(users)} still need")
    note(ctx, f"dropped {', '.join(drop) or 'nothing'}")
    return qartod.forget(ds.drop_vars(drop), drop)

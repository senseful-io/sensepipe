# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``rename_vars``: variables renamed with their flag variables."""

from __future__ import annotations

import xarray as xr

from sensepipe import RunContext, processor
from sensepipe.constants import REFERENCES

from .common import flags as qartod
from .common.context import note

def _retarget(ds: xr.Dataset, mapping: dict[str, str]) -> xr.Dataset:
    """References to renamed variables follow them, in the attributes and in the encoding a file read gave."""
    for var in ds.variables.values():
        for held in (var.attrs, var.encoding):
            for key in REFERENCES:
                if key in held:
                    held[key] = " ".join(mapping.get(word, word) for word in str(held[key]).split())
    return ds


@processor("rename_vars")
def rename_vars(ds: xr.Dataset, mapping: dict[str, str], *, ctx: RunContext | None = None) -> xr.Dataset:
    """Rename variables, with their flag variables.

    Renaming ``temperature`` to ``temp`` also renames ``temperature_qc`` and each
    ``temperature_qc_<test>``. The links in ``coordinates``, ``ancillary_variables`` and
    ``bounds`` follow, in the attributes and in the encoding of a file that was read.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset the step receives.
    mapping : dict
        The new names, as ``{old name: new name}``.
    ctx : RunContext, optional
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Returns
    -------
    xarray.Dataset
        The dataset with the new names.

    Raises
    ------
    ValueError
        If an old name is no variable, or a new name exists already.

    Examples
    --------
    ```yaml
    - id: rename_vars
      params: {mapping: {temp: temperature}}
    ```
    """
    full = {}
    for old, new in mapping.items():
        if old not in ds.variables:
            raise ValueError(f"no variable {old!r}")
        full[old] = new
        full |= {flag: new + flag[len(old):] for flag in qartod.flag_names(ds, old)}
    for old, new in full.items():
        if new in ds.variables and new not in full:
            raise ValueError(f"{new} exists already: renaming {old} would replace it")
    out = _retarget(ds.copy(), full).rename(full)
    note(ctx, "renamed " + ", ".join(f"{o} → {n}" for o, n in mapping.items()))
    return out

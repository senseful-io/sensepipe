# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``mask_flags``: values masked by their aggregate flag."""

from __future__ import annotations

import numpy as np
import xarray as xr

from sensepipe import RunContext, processor

from .common import flags as qartod
from .common.context import note


@processor("mask_flags")
def mask_flags(ds: xr.Dataset, flags: list[qartod.Code], variables: list[str] | None = None, *,
               ctx: RunContext | None = None) -> xr.Dataset:
    """Set the values to NaN where their aggregate flag is one of the codes given.

    The flags stay as they are, so that the product still says why a value is missing.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset the step receives.
    flags : list of int
        The QARTOD codes to mask, of 1, 2, 3, 4 and 9, such as ``[3, 4]``.
    variables : list of str, optional
        The variables to mask; by default every variable with an aggregate flag ``<var>_qc``.
    ctx : RunContext, optional
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Returns
    -------
    xarray.Dataset
        The dataset with the values masked.

    Raises
    ------
    ValueError
        If a code is no QARTOD code, or a variable has no aggregate flag.

    Examples
    --------
    ```yaml
    - id: mask_flags
      params: {flags: [4]}
    ```
    """
    qartod.checked_codes(flags, "flags")
    ds = qartod.normalize(ds)
    names = qartod.measurements(ds, variables)
    if variables is None:
        names = [name for name in names if qartod.aggregate_of(ds, name)]
        if not names:
            raise ValueError("no variable has an aggregate flag (<var>_qc): run a QC test first")
    masked = []
    for name in names:
        codes = qartod.flags_of(ds, name)
        if codes is None:
            raise ValueError(f"{name} has no aggregate flag {name}_qc: run a QC test first, or leave it out")
        hit = np.isin(codes, flags)
        ds = ds.assign({name: ds[name].where(~hit)})
        masked.append(f"{name} ({int(hit.sum())})")
    note(ctx, f"masked flags {flags}: {', '.join(masked)}")
    return ds

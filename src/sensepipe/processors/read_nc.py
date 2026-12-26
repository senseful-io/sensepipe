# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``read_nc``: a netCDF file read into memory."""

from __future__ import annotations

import xarray as xr

from sensepipe import InputPath, RunContext, processor

from .common import flags as qartod


@processor("read_nc")
def read_nc(*, path: InputPath, ctx: RunContext | None = None) -> xr.Dataset:
    """Read a netCDF file into memory, and close it.

    Parameters
    ----------
    path : str
        The file, such as a product of an earlier stage: ``"{output_dir}/{element.id}.nc"``.
    ctx : RunContext, optional
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Returns
    -------
    xarray.Dataset
        The data, loaded into memory, with its QARTOD flags as int8.

    Notes
    -----
    A QARTOD flag read from a netCDF file with a fill value comes decoded as floating point,
    NaN where it was missing. ``read_nc`` turns it back into int8, NaN as 9, after checking
    its dimensions, its codes and its ``flag_values`` and ``flag_meanings``; a flag that does
    not check out stops the step and is named. In a run, a file that a stage of the same
    pipeline writes is read only as this run, or the run that a restart continues, wrote it.

    Examples
    --------
    ```yaml
    - id: read_nc
      params: {path: "{output_dir}/{platform.id}/{element.id}.nc"}
    ```
    """
    with xr.open_dataset(ctx.input(path) if ctx else path, engine="netcdf4") as ds:
        return qartod.normalize(ds.load())

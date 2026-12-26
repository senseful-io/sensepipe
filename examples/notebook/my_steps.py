# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The notebook's step as a plugin file, for the command line:

    sensepipe run ../moorings/M1/mooring.yaml notebook.pipeline.yaml --plugin my_steps.py --out out

A pipeline file cannot name a plugin file; only the caller can.
"""

import xarray as xr

from sensepipe import processor


@processor("my.offset")
def offset(ds: xr.Dataset, variable: str, value: float) -> xr.Dataset:
    """Add a constant offset to one variable."""
    return ds.assign({variable: ds[variable] + value})  # a new dataset; `ds` stays as it was

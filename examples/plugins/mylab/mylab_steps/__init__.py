# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

import xarray as xr

from sensepipe import SkipStep, processor


@processor("mylab.offset")
def offset(ds: xr.Dataset, variable: str, value: float) -> xr.Dataset:
    """Add a constant offset to one variable; skipped where the dataset lacks it."""
    if variable not in ds:
        raise SkipStep(f"no {variable}")
    return ds.assign({variable: ds[variable] + value})  # a new dataset; the input is unchanged

# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The built-in processors: registered with the same decorator as any plugin.

Each is a plain function and can be called directly, with ``sp.apply`` or on its own.
Each has a module of its own, named by its key; what two or more share is in ``common``.
Built-in processors use the same public API as plugins.
"""

from .aggregate_ds import aggregate_ds
from .bin_average import bin_average
from .check_files import check_files
from .clean_output_dir import clean_output_dir
from .drop_vars import drop_vars
from .export_nc import export_nc
from .grid_time import grid_time
from .mask_flags import mask_flags
from .qc_gross_range import qc_gross_range
from .qc_spike import qc_spike
from .read_nc import read_nc
from .read_raw import read_raw
from .regrid import regrid
from .rename_vars import rename_vars
from .set_attrs import set_attrs
from .trim_time import trim_time

__all__ = [
    "aggregate_ds",
    "bin_average",
    "check_files",
    "clean_output_dir",
    "drop_vars",
    "export_nc",
    "grid_time",
    "mask_flags",
    "qc_gross_range",
    "qc_spike",
    "read_nc",
    "read_raw",
    "regrid",
    "rename_vars",
    "set_attrs",
    "trim_time",
]

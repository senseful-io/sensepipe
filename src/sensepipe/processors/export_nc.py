# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``export_nc``: netCDF written with the provenance attributes."""

from __future__ import annotations

import xarray as xr

from sensepipe import OutputPath, RunContext, processor

from .common.context import needed


@processor("export_nc")
def export_nc(ds: xr.Dataset, path: OutputPath, level: str, *, ctx: RunContext | None = None) -> None:
    """Write the dataset as a netCDF file, with the provenance attributes.

    The file is checked as every write of the run is: inside the output folder or a folder
    of ``--allow-write``, written once in the run, never over a file the run reads, and
    replacing only SensePipe's own files without ``--allow-delete``. It is written
    atomically, and the processing protocol records it with its SHA-256. The data passes
    through.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset the step receives.
    path : str
        The file to write, such as ``"{output_dir}/{platform.id}/{element.id}.nc"``.
    level : str
        The processing level, such as ``L2``, written as ``processing_level``.
    ctx : RunContext
        Given by the run. The step needs an active run, and ``sensepipe.context()`` gives
        none.

    Notes
    -----
    ``export_nc`` sets ``history``, ``processing_level``, ``date_modified``, and
    ``date_created`` where the dataset has none, the ``sensepipe_*`` attributes, the time
    coverage and the geospatial extent (``docs/metadata.md``). Times and their bounds are
    written as int64 counts since 1970-01-01 UTC, in the coarsest of seconds, milliseconds,
    microseconds and nanoseconds that holds every value exactly, with
    ``units_metadata = "leap_seconds: none"`` (CF 1.11, section 4.4.3). A link in
    ``coordinates``, ``ancillary_variables`` or ``bounds`` to a variable that the dataset does
    not hold is refused.

    Examples
    --------
    ```yaml
    - id: export_nc
      params: {path: "{output_dir}/{platform.id}/{element.id}.nc", level: L2}
    ```
    """
    needed(ctx, "export_nc").export(ds, path, level=level)

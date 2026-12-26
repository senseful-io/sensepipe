# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``read_raw``: a raw file read with SenseLib."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import xarray as xr

from sensepipe import InputPath, ReaderOptions, RunContext, RunOnly, processor
from sensepipe.constants import TIME

from .common.context import note


def _formats() -> list[dict[str, Any]]:
    import senselib

    return [entry for entry in senselib.list_readers() if entry.get("status", "ok") == "ok"]


def _plan_read_raw(values: Mapping[str, Any]) -> list[str]:
    path, chosen = values.get("path"), values.get("format")
    if path is None:
        return ["no file to read: give path, or the attribute raw on the entity"]
    readers = _formats()
    keys = [entry["key"] for entry in readers]
    if chosen is not None:
        if chosen not in keys:
            return [RunOnly(f"format {chosen!r}: SenseLib has no such reader here (readers: {', '.join(keys)}); "
                            "install the plugin that reads it, or name another format")]
        return []
    name = Path(path).name.lower()
    if not any(name.endswith(ext) for entry in readers for ext in entry.get("extensions", [entry.get("extension")])
               if ext):
        return [RunOnly(f"{Path(path).name}: no reader knows its extension (readers: {', '.join(keys)}); name the "
                        "format with format, or with the attribute raw_format")]
    return []


@processor("read_raw", attrs={"path": "raw", "format": "raw_format", "options": "raw_options"},
           check=_plan_read_raw)
def read_raw(*, path: InputPath | None = None, format: str | None = None, options: ReaderOptions | None = None,
             metadata: dict[str, Any] | None = None, metadata_file: InputPath | None = None,
             base: Path | None = None, require_time: bool = True, ctx: RunContext | None = None) -> xr.Dataset:
    """Read a raw file with SenseLib, into memory.

    ``senselib.read`` chooses the reader by the file's extension, or by ``format``, and gives
    the variables SenseLib's names, units and metadata; what SenseLib records stays in the
    dataset. Without ``path``, the step reads the file that the current entity's attribute
    ``raw`` names, with its ``raw_format`` and ``raw_options``.

    Parameters
    ----------
    path : str, optional
        The raw file; by default the entity's ``raw``. A relative path counts from the folder
        of the file that gives it, or from ``base``.
    format : str, optional
        A SenseLib reader's key, in place of detection; by default the entity's
        ``raw_format``. ``senselib list readers`` shows the keys.
    options : dict, optional
        Options for the reader, such as ``{delimiter: ";", time_column: timestamp}``; by
        default the entity's ``raw_options``. A value whose key ends in ``_file`` names a file
        that the step reads.
    metadata : dict, optional
        Metadata in SenseLib's form, ``{global: {...}, variables: {...}``, which
        ``senselib.read`` applies as it reads the file.
    metadata_file : str, optional
        A JSON file with metadata in the same form; ``metadata`` is applied over it.
    base : str, optional
        The folder that relative paths count from.
    require_time : bool, default True
        Refuse a dataset without a ``time`` dimension.
    ctx : RunContext, optional
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Returns
    -------
    xarray.Dataset
        The data, loaded into memory.

    Raises
    ------
    ValueError
        If there is no file to read, or the dataset has no time dimension and
        ``require_time`` is true.

    Notes
    -----
    ``validate`` and ``plan`` report a file whose extension no installed SenseLib reader
    knows, and a ``format`` without a reader, and ``run`` refuses both before anything runs.

    Examples
    --------
    ```yaml
    - id: read_raw
      params: {options: {delimiter: ";"}, metadata_file: metadata.json}
    ```
    """
    import senselib

    if path is None:
        raise ValueError("no file to read: give path, or the attribute raw on the entity")
    given: dict[str, Any] = {}
    if metadata is not None:
        given["metadata"] = metadata
    if metadata_file is not None:
        given["metadata_file"] = ctx.input(metadata_file) if ctx else metadata_file
    ds = senselib.read(ctx.input(path) if ctx else path, format=format, options=dict(options or {}), **given)
    if require_time and TIME not in ds.dims:
        dims = ", ".join(map(str, ds.dims)) or "none"
        raise ValueError(f"{Path(path).name} has no time axis (dimensions: {dims}); name its time column in "
                         "options (time_column), or allow data without time with require_time: false")
    note(ctx, f"read {Path(path).name} as {ds.attrs.get('raw_format', format or 'its extension says')}")
    return ds.load()

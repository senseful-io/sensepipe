# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""What a step receives: read-only views of its data, and the files it reads, each hashed.

A processor receives read-only views of its inputs, so changing them in place fails
instead of changing data others hold.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..constants import CHECKPOINTS, INPUTS, KEY, PATH, READ, RUN_ID, SHA256, STAGE_INDEX
from ..contracts import DatasetList, FileRole, RunContext
from ..errors import StepError
from ..model import paths
from ..planning.plan import PlannedCall

if TYPE_CHECKING:
    from .run import Run


def frozen(ds: Any) -> Any:
    """A shallow copy of *ds* whose arrays are read-only views; the caller's arrays stay writable."""
    import numpy as np
    import xarray as xr

    copy = ds.copy(deep=False)
    for var in copy.variables.values():
        if not isinstance(var, xr.IndexVariable) and isinstance(var.data, np.ndarray):  # indexes are immutable
            view = var.data.view()
            view.flags.writeable = False
            var.data = view
    return copy


def freeze(data: Any) -> Any:
    if isinstance(data, dict):
        return DatasetList((mid, frozen(ds)) for mid, ds in data.items())
    return frozen(data)


def declared(c: PlannedCall, values: Mapping[str, Any]) -> list[Path]:
    """The files the call declares it reads (input paths, ``*_file`` reader options): each is hashed before the call."""
    found = [Path(values[name]) for name, role in c.spec.files.items()
             if role == FileRole.READS and values.get(name) is not None]
    for name, role in c.spec.files.items():
        if role == FileRole.OPTIONS and isinstance(values.get(name), Mapping):
            found += [Path(v) for k, v in values[name].items() if paths.option_file(k, v)]
    return found


def read(run: Run, ctx: RunContext, path: str | Path) -> Path:
    """A file a step reads: from this run, from the source run, or from elsewhere."""
    plan = run.plan
    base = ctx.entity.dir if ctx.entity is not None else plan.pipeline.dir
    path = paths.resolved(path, base)
    c = run.current
    error_context = dict(stage=ctx.stage, key=c.entity_key if c else None, step=c.spec.key if c else None)
    if path in run.call_reads and paths.sha256(path) == run.call_reads[path]:
        return path
    if not path.is_file():
        raise StepError(f"{path} does not exist", **error_context)
    digest = paths.sha256(path)
    entry: dict[str, Any] = {PATH: str(path), SHA256: digest, RUN_ID: None}
    if path in run.written:
        if run.written[path] != digest:
            raise StepError(f"{path} changed after this run wrote it", **error_context)
        entry[RUN_ID] = run.rec.run_id
    elif path in run.pipeline_writes:
        vouched = plan.checkpoints.get(str(path))
        if vouched is None or vouched.get(SHA256) != digest or vouched.get(KEY) not in run.pipeline_writes[path]:
            raise StepError(f"{path} is a file a stage of this pipeline writes, but neither this run nor the "
                            "run it continues wrote it as it is now, for the entity it is for: a file from "
                            "another run is refused", **error_context)
        entry[RUN_ID] = vouched[RUN_ID]
        if vouched not in run.rec.data[CHECKPOINTS]:
            run.rec.data[CHECKPOINTS].append(vouched)
    else:
        run.rec.data[INPUTS][str(path)] = digest
    run.rec.data[READ].append(entry | {KEY: c.key if c else None, STAGE_INDEX: c.stage.index if c else None})
    if ctx.entity is not None:
        run.inputs.setdefault(ctx.entity.key, {})[str(path)] = digest
    run.read[path] = run.call_reads[path] = digest
    return path

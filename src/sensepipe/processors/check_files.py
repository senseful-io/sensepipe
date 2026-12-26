# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``check_files``: the files the definitions name exist."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sensepipe import RunContext, processor

from .common.context import needed, note


def _named(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [str(value)]


def _resolve(path: str | Path, base: Path) -> Path:
    path = Path(path).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


@processor("check_files")
def check_files(*, attr: str = "raw", paths: list[str] | None = None, fail_on_missing: bool = True,
                base: Path | None = None, ctx: RunContext | None = None) -> None:
    """Check that the files an entity names exist.

    The step checks the files that the current entity's attribute ``attr`` names, with the
    values of the ``*_file`` keys of its ``<attr>_options``, or the files of ``paths``. It
    reads no data, and the data passes through.

    Parameters
    ----------
    attr : str, default "raw"
        The entity attribute that names the files, one or a list.
    paths : list of str, optional
        The files to check, in place of the attribute.
    fail_on_missing : bool, default True
        Stop the step at a missing file. With false, each missing file is logged and noted in
        the history, and the step goes on.
    base : str, optional
        The folder that relative paths count from; by default the folder of the entity's
        definition file, as for ``read_raw``.
    ctx : RunContext
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Raises
    ------
    FileNotFoundError
        If a file is missing and ``fail_on_missing`` is true.
    ValueError
        If the entity names no file, or the step runs in a stage that runs once.

    Examples
    --------
    ```yaml
    - id: check_files
      params: {fail_on_missing: false}
    ```
    """
    ctx = needed(ctx, "check_files")
    entity = ctx.entity
    if entity is None:
        raise ValueError("check_files checks the files of an entity; it cannot run in a run stage")
    folder = base or entity.dir
    named = _named(paths) if paths is not None else _named(entity.attrs.get(attr))
    options = entity.attrs.get(f"{attr}_options") if paths is None else None
    if isinstance(options, Mapping):
        named += [str(v) for k, v in options.items() if k.endswith("_file") and isinstance(v, str)]
    if not named:
        raise ValueError(f"{entity.label} names no file: it has no attribute {attr!r}")
    missing = [path for path in (_resolve(name, folder) for name in named) if not path.is_file()]
    for path in missing:
        message = f"{entity.label}: {path} does not exist"
        if fail_on_missing:
            raise FileNotFoundError(message)
        ctx.log.warning(message)
        note(ctx, f"missing: {path}")
    note(ctx, f"{len(named) - len(missing)} of {len(named)} file(s) found")

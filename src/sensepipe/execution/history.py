# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``history`` attribute: one line per step, appended to the dataset it made."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..constants import HISTORY
from .._version import __version__
from ..contracts import DatasetList
from ..planning.plan import PlannedCall
from . import protocol


def _show(value: Any) -> str:
    if isinstance(value, Path):
        return value.name
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_show(item) for item in value) + "]"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{k}: {_show(v)}" for k, v in value.items()) + "}"
    return str(value)


def line(c: PlannedCall, values: Mapping[str, Any], notes: Sequence[str]) -> str:
    shown = ", ".join(f"{k}={_show(v)}" for k, v in values.items() if k != "ctx" and v is not None)
    text = f"{protocol.stamp(protocol.now())} sensepipe {__version__} [{c.stage.title}] {c.spec.key}({shown})"
    return text + (": " + " ".join(notes) if notes else "")


def append(ds: Any, line: str) -> Any:
    if isinstance(ds, dict):
        return DatasetList((mid, append(member, line)) for mid, member in ds.items())
    if ds is None or not hasattr(ds, "attrs"):
        return ds
    earlier = ds.attrs.get(HISTORY)
    return ds.assign_attrs({HISTORY: f"{earlier}\n{line}" if earlier else line})

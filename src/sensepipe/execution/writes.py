# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Atomic writes.

A write goes to a temporary file in the target folder and is renamed when complete,
so a failed write leaves the old file.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any


def atomic(path: Path, write: Callable[[Path], None]) -> None:
    """Call ``write(temporary)`` in *path*'s folder, then rename the result to *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(handle)
    temporary = Path(name)
    try:
        write(temporary)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n"
    atomic(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))


def create_exclusive(path: Path, data: Mapping[str, Any]) -> bool:
    """Write *path* only if it does not exist yet; False if it does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False, default=str)
            handle.write("\n")
    except FileExistsError:
        return False
    return True

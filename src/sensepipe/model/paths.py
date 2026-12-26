# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Paths and digests.

Every path is resolved here, links followed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def plain(value: Any) -> Any:
    """*value* as JSON can hold it: mappings, lists, numbers, text; anything else as text."""
    match value:
        case None | bool() | int() | float() | str():
            return value
        case Mapping():
            return {str(key): plain(item) for key, item in value.items()}
        case list() | tuple() | set() | frozenset():
            return [plain(item) for item in value]
        case _:
            return str(value)


def digest(value: Any) -> str:
    """The SHA-256 of *value* as canonical JSON."""
    text = json.dumps(plain(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolved(path: str | Path, base: Path | None = None) -> Path:
    """*path* made absolute against *base* (default: the working directory), links followed."""
    path = Path(path).expanduser()
    return ((base or Path.cwd()) / path).resolve() if not path.is_absolute() else path.resolve()


def option_file(key: str, value: Any) -> bool:
    """A reader option that names a file: its key ends in ``_file``."""
    return key.endswith("_file") and isinstance(value, (str, Path))


def inside(path: Path, roots: Iterable[Path]) -> Path | None:
    """The first of *roots* that holds *path* (both resolved), or None."""
    return next((root for root in roots if path == root or path.is_relative_to(root)), None)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

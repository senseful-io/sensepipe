# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Strict reading of YAML and JSON files.

Every file type is read the same way, a JSON-compatible part of YAML: booleans are
only ``true`` and ``false``; dates stay text; a plain scalar that looks like a number
but is not one in JSON form (``017``, ``1_000``, ``0x1f``, ``.5``) must be quoted;
duplicate keys, keys that are not text, anchors, aliases, tags, ``.nan``, ``.inf``,
numbers too large to be finite and nesting deeper than 32 levels are errors.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

MAX_DEPTH = 32
SUFFIXES = {".yaml": "yaml", ".yml": "yaml", ".json": "json"}
_INT = re.compile(r"-?(?:0|[1-9][0-9]*)")
_FLOAT = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?")
_NUMBERISH = re.compile(r"[-+]?(?:\.?[0-9][0-9_]*(?:\.[0-9_]*)?(?:[eE][-+]?[0-9_]+)?|0[xob][0-9a-f_]+)", re.I)
_SPECIAL = re.compile(r"[-+]?\.(?:nan|inf)", re.I)


class ReadError(ValueError):
    """A file that the strict reader refuses; ``line`` counts from 1, if known."""

    def __init__(self, message: str, line: int | None = None):
        self.line = line
        super().__init__(message)


def read(path: str | Path) -> Any:
    """Read a YAML or JSON file strictly (the module docstring has the rules)."""
    path = Path(path)
    kind = SUFFIXES.get(path.suffix.lower())
    if kind is None:
        raise ReadError(f"not a YAML or JSON file (.yaml, .yml, .json): {path.name}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ReadError(f"cannot read the file: {error}") from None
    data = _yaml(text) if kind == "yaml" else _json(text)
    _depth(data, 0)
    return data


def _yaml(text: str) -> Any:
    import yaml

    class Loader(yaml.BaseLoader):
        def compose_node(self, parent: Any, index: Any) -> Any:
            event = self.peek_event()
            line = event.start_mark.line + 1
            if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None):
                raise ReadError("anchors and aliases are not allowed", line)
            if getattr(event, "tag", None) is not None:
                raise ReadError(f"tags are not allowed ({event.tag})", line)
            return super().compose_node(parent, index)

    try:
        node = yaml.compose(text, Loader=Loader)
    except ReadError:
        raise
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        raise ReadError(f"not valid YAML: {getattr(error, 'problem', None) or error}",
                        mark.line + 1 if mark else None) from None
    return None if node is None else _node(node, 0)


def _node(node: Any, depth: int) -> Any:
    import yaml

    line = node.start_mark.line + 1
    if depth > MAX_DEPTH:
        raise ReadError(f"nested deeper than {MAX_DEPTH} levels", line)
    if isinstance(node, yaml.ScalarNode):
        return node.value if node.style else _plain(node.value, line)
    if isinstance(node, yaml.SequenceNode):
        return [_node(item, depth + 1) for item in node.value]
    mapping: dict[str, Any] = {}
    for key_node, value_node in node.value:
        key = _node(key_node, depth + 1)
        if not isinstance(key, str) or not isinstance(key_node, yaml.ScalarNode):
            raise ReadError(f"a key must be text, not {key!r}; quote it", key_node.start_mark.line + 1)
        if key in mapping:
            raise ReadError(f"duplicate key {key!r}", key_node.start_mark.line + 1)
        mapping[key] = _node(value_node, depth + 1)
    return mapping


def _plain(value: str, line: int) -> Any:
    if value in ("", "~", "null"):
        return None
    if value in ("true", "false"):
        return value == "true"
    if _INT.fullmatch(value):
        return int(value)
    if _FLOAT.fullmatch(value):
        return _finite(float(value), value, line)
    if _SPECIAL.fullmatch(value):
        raise ReadError(f"{value} is not allowed: numbers must be finite", line)
    if _NUMBERISH.fullmatch(value):
        raise ReadError(f"{value} is not a number in JSON form; quote it (\"{value}\") if it is text", line)
    return value


def _finite(number: float, text: str, line: int | None) -> float:
    if not math.isfinite(number):
        raise ReadError(f"{text} is not allowed: numbers must be finite", line)
    return number


def _json(text: str) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        mapping: dict[str, Any] = {}
        for key, value in items:
            if key in mapping:
                raise ReadError(f"duplicate key {key!r}")
            mapping[key] = value
        return mapping

    def constant(name: str) -> Any:
        raise ReadError(f"{name} is not allowed: numbers must be finite")

    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=constant,
                          parse_float=lambda raw: _finite(float(raw), raw, None))
    except json.JSONDecodeError as error:
        raise ReadError(f"not valid JSON: {error.msg}", error.lineno) from None


def _depth(data: Any, depth: int) -> None:
    if depth > MAX_DEPTH:
        raise ReadError(f"nested deeper than {MAX_DEPTH} levels")
    children = data.values() if isinstance(data, dict) else data if isinstance(data, list) else ()
    for child in children:
        _depth(child, depth + 1)

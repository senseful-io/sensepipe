# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Checking data against a JSON Schema.

The schemas of sensepipe's file types are the models the engine validates with:
:func:`check` applies the part of JSON Schema (draft 2020-12) they use, so a file
the engine accepts is one an editor accepts with the stored schema.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..constants import Severity
from ..errors import Problem

_TYPES: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}
_NAMES = {"object": "a mapping", "array": "a list", "string": "text", "integer": "a whole number",
          "number": "a number", "boolean": "true or false", "null": "null"}


def location(parts: tuple[str | int, ...]) -> str:
    """``("pipeline", 2, "apply")`` → ``pipeline[2].apply``."""
    text = ""
    for part in parts:
        text += f"[{part}]" if isinstance(part, int) else (f".{part}" if text else str(part))
    return text


def describe(value: Any) -> str:
    for name, test in _TYPES.items():
        if name != "number" and test(value):
            return _NAMES[name]
    return _NAMES["number"]


def check(data: Any, schema: Mapping[str, Any], documents: Mapping[str, Mapping[str, Any]] | None = None,
          file: Path | None = None) -> list[Problem]:
    """Every place where *data* breaks *schema*, as problems; references resolve in *documents*."""
    found: list[tuple[tuple[str | int, ...], str]] = []
    _check(data, schema, (), schema, documents or {}, found)
    return [Problem(Severity.ERROR, message, file, location(where) or None) for where, message in found]


def _resolve(ref: str, root: Mapping[str, Any], documents: Mapping[str, Mapping[str, Any]]):
    name, _, pointer = ref.partition("#")
    document = documents[name] if name else root
    target: Any = document
    for token in filter(None, pointer.split("/")):
        target = target[token.replace("~1", "/").replace("~0", "~")]
    return target, document


def _check(value: Any, schema: Any, where: tuple, root: Any, documents: Any, found: list) -> None:
    if schema is True:
        return
    if schema is False:
        found.append((where, "is not allowed here"))
        return
    if "$ref" in schema:
        target, document = _resolve(schema["$ref"], root, documents)
        _check(value, target, where, document, documents, found)
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_TYPES[name](value) for name in types):
            found.append((where, f"must be {' or '.join(_NAMES[name] for name in types)}, not {describe(value)}"))
            return
    if "enum" in schema and not any(equal(value, item) for item in schema["enum"]):
        found.append((where, f"must be one of {', '.join(map(str, schema['enum']))}, not {value!r}"))
    if "const" in schema and not equal(value, schema["const"]):
        found.append((where, f"must be {schema['const']!r}"))
    if "not" in schema:
        inner: list = []
        _check(value, schema["not"], where, root, documents, inner)
        if not inner:
            found.append((where, schema.get("$comment") or _not_message(value, schema["not"])))
    for key in ("anyOf", "oneOf"):
        if key in schema:
            _alternatives(value, schema[key], key, where, root, documents, found)
    for sub in schema.get("allOf", ()):
        _check(value, sub, where, root, documents, found)
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            found.append((where, "must not be empty" if schema["minLength"] == 1 else "is too short"))
        if "pattern" in schema and not re.search(schema["pattern"], value):
            found.append((where, f"{value!r} is not allowed here: it must match {schema['pattern']}"))
    if isinstance(value, list):
        _check_list(value, schema, where, root, documents, found)
    if isinstance(value, dict):
        _check_mapping(value, schema, where, root, documents, found)


def equal(a: Any, b: Any) -> bool:
    """Equal as JSON Schema compares values: true is not 1 and null is no number, 1 is 1.0;
    lists and mappings item by item."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[key], b[key]) for key in a)
    return type(a) is type(b) and a == b


def _not_message(value: Any, schema: Mapping[str, Any]) -> str:
    if "required" in schema:
        return f"give only one of {', '.join(schema['required'])}"
    if "enum" in schema:
        return f"{value!r} is reserved"
    return f"{value!r} is not allowed here"


def _alternatives(value: Any, options: list, key: str, where: tuple, root: Any, documents: Any,
                  found: list) -> None:
    results = []
    for option in options:
        inner: list = []
        _check(value, option, where, root, documents, inner)
        results.append(inner)
    passed = sum(not inner for inner in results)
    if key == "oneOf" and passed > 1:
        found.append((where, "matches more than one of the allowed forms"))
    if passed:
        return
    # Report the form the value meant: one whose required keys it has, else one of its type.
    def fit(index: int) -> tuple[int, int]:
        option = options[index]
        if "$ref" in option:
            option = _resolve(option["$ref"], root, documents)[0]
        keys = option.get("required", ())
        has_keys = isinstance(value, dict) and bool(keys) and all(k in value for k in keys)
        wrong_type = any(w == where and m.startswith("must be") for w, m in results[index])
        return (0 if has_keys else 1 if not wrong_type else 2, len(results[index]))

    best = min(range(len(options)), key=fit)
    if fit(best)[0] == 2:
        found.append((where, f"is not one of the allowed forms ({describe(value)} given)"))
    else:
        found.extend(results[best])


def _check_list(value: list, schema: Any, where: tuple, root: Any, documents: Any, found: list) -> None:
    if len(value) < schema.get("minItems", 0):
        found.append((where, "must not be empty" if schema["minItems"] == 1 else
                      f"needs at least {schema['minItems']} entries"))
    if "maxItems" in schema and len(value) > schema["maxItems"]:
        found.append((where, f"may have at most {schema['maxItems']} entries"))
    if schema.get("uniqueItems"):
        seen: list = []
        for index, item in enumerate(value):
            if any(equal(item, other) for other in seen):
                found.append((where + (index,), f"{item!r} is listed twice"))
            seen.append(item)
    if "items" in schema:
        for index, item in enumerate(value):
            _check(item, schema["items"], where + (index,), root, documents, found)
    if "contains" in schema:
        count = 0
        for item in value:
            inner: list = []
            _check(item, schema["contains"], where, root, documents, inner)
            count += not inner
        if count < schema.get("minContains", 1) or count > schema.get("maxContains", count):
            found.append((where, schema.get("$comment") or "has the wrong number of matching entries"))


def _check_mapping(value: dict, schema: Any, where: tuple, root: Any, documents: Any, found: list) -> None:
    properties = schema.get("properties", {})
    for name in schema.get("required", ()):
        if name not in value:
            found.append((where, f"`{name}` is required"))
    if len(value) < schema.get("minProperties", 0):
        found.append((where, "must not be empty"))
    for name, item in value.items():
        if "propertyNames" in schema:
            inner: list = []
            _check(name, schema["propertyNames"], where, root, documents, inner)
            if inner:
                found.append((where + (name,), f"`{name}` is not allowed as a key here"))
                continue
        if name in properties:
            if properties[name] is False:
                found.append((where + (name,), f"`{name}` is not allowed here"))
            else:
                _check(item, properties[name], where + (name,), root, documents, found)
        elif "additionalProperties" in schema:
            extra = schema["additionalProperties"]
            if extra is False:
                close = difflib.get_close_matches(name, [k for k, v in properties.items() if v is not False], 1)
                hint = f"; the closest match is `{close[0]}`" if close else ""
                found.append((where + (name,), f"unknown key `{name}`{hint}"))
            else:
                _check(item, extra, where + (name,), root, documents, found)

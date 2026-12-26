# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Placeholders, conditions and the merge of parameters.

Placeholders are substituted once, never evaluated: ``{<scope>.<attr>}`` from the
current entity or an ancestor, ``{<key>}`` from the defaults, ``{dataset.<attr>}``
deferred until the step receives its dataset. A value that is only a placeholder keeps
its type. In a path, the leading placeholder may be a folder (a defaults key or a
``dir``); every other substituted value must be one safe path segment.
"""

from __future__ import annotations

import copy
import re
import string
from collections.abc import Callable, Mapping
from typing import Any

from ..model.domain import Domain
from ..model.tree import Entity
from ..model.validation import equal

DATASET = "dataset"
FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?")
_FORMATTER = string.Formatter()


class PlaceholderError(ValueError):
    """An unknown placeholder, or a substituted value that may not stand in a path."""


class Deferred:
    """A value that waits for the dataset the step receives (``{dataset.…}``)."""

    def __init__(self, template: Any):
        self.template = template

    def __repr__(self) -> str:
        return f"deferred {self.template!r}"


def fields(template: str) -> list[str]:
    """The placeholder names in *template*; raises on a malformed one."""
    try:
        parsed = list(_FORMATTER.parse(template))
    except ValueError as error:
        raise PlaceholderError(f"{template!r}: {error}") from None
    names = []
    for _, name, _, conversion in parsed:
        if name is None:
            continue
        if not FIELD.fullmatch(name) or conversion:
            raise PlaceholderError(f"{{{name}}} in {template!r} is not a placeholder: write {{key}} or {{scope.attribute}}")
        names.append(name)
    return names


def dependencies(value: Any, find: Callable[[str], Any]) -> dict[str, Any]:
    """The placeholders *value* names that do not wait for the dataset, each resolved (None if it cannot be).

    What a deferred value depends on before its step runs: a restart compares them.
    """
    found: dict[str, Any] = {}

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            for inner in item.values():
                visit(inner)
        elif isinstance(item, list):
            for inner in item:
                visit(inner)
        elif isinstance(item, str) and ("{" in item or "}" in item):
            for name in fields(item):
                if name.partition(".")[0] != DATASET and name not in found:
                    try:
                        found[name] = find(name)
                    except PlaceholderError:
                        found[name] = None

    visit(value)
    return found


def lookup(entity: Entity | None, domain: Domain, defaults: Mapping[str, Any]) -> Callable[[str], Any]:
    """Resolve one placeholder name for *entity*; ``dataset.…`` names stay deferred."""

    def find(name: str) -> Any:
        scope, _, attr = name.rpartition(".")
        if not scope:
            if name in defaults:
                return defaults[name]
            raise PlaceholderError(f"{{{name}}} is no defaults key (defaults: {', '.join(sorted(defaults)) or 'none'})")
        if scope == DATASET:
            return Deferred(name)
        if not domain.knows(scope):
            raise PlaceholderError(f"{{{name}}}: domain {domain.name} has no scope {scope!r} ({domain.describe()})")
        holder = entity.at(scope, domain) if entity is not None else None
        if holder is None:
            raise PlaceholderError(f"{{{name}}}: there is no {scope} where this step runs")
        if attr not in holder.attrs:
            raise PlaceholderError(f"{{{name}}}: {holder.label} has no attribute {attr!r}")
        return holder.attrs[attr]

    return find


def substitute(value: Any, find: Callable[[str], Any], *, path: bool = False,
               dataset: Mapping[str, Any] | None = None) -> Any:
    """*value* with its placeholders substituted once; nested mappings and lists too.

    Returns a :class:`Deferred` if a ``{dataset.…}`` placeholder is left and *dataset*
    (the attributes of the dataset the step receives) is not given.
    """
    if isinstance(value, Mapping):
        result = {key: substitute(item, find, path=path, dataset=dataset) for key, item in value.items()}
        return Deferred(value) if any(isinstance(item, Deferred) for item in result.values()) else result
    if isinstance(value, list):
        items = [substitute(item, find, path=path, dataset=dataset) for item in value]
        return Deferred(value) if any(isinstance(item, Deferred) for item in items) else items
    if not isinstance(value, str) or "{" not in value and "}" not in value:
        return value
    fields(value)
    parts = list(_FORMATTER.parse(value))
    values, waiting = [], False
    for _, name, _, _ in parts:
        if name is None:
            values.append(None)
            continue
        found = find(name)
        if isinstance(found, Deferred):
            if dataset is None:
                waiting = True  # the other parts are still checked
                values.append(found)
                continue
            attr = name.partition(".")[2]
            if attr not in dataset:
                raise PlaceholderError(f"{{{name}}}: the dataset has no global attribute {attr!r}")
            found = dataset[attr]
        values.append(found)
    if len(parts) == 1 and parts[0][0] == "" and parts[0][1] is not None and not parts[0][2] and not waiting:
        return copy.deepcopy(values[0]) if not path else _segment(values[0], parts[0][1], leading=True)
    text = []
    for index, ((literal, name, spec, _), found) in enumerate(zip(parts, values, strict=True)):
        text.append(literal)
        if name is None or isinstance(found, Deferred):
            continue
        try:
            formatted = format(found, spec or "")
        except (ValueError, TypeError) as error:
            raise PlaceholderError(f"{{{name}:{spec}}}: {error}") from None
        if path:
            formatted = _segment(formatted, name, leading=index == 0 and literal == "")
        text.append(formatted)
    return Deferred(value) if waiting else "".join(text)


def _segment(value: Any, name: str, *, leading: bool) -> Any:
    """A leading folder value passes; anything else must be one safe path segment."""
    if leading and (name.rpartition(".")[1] == "" or name.endswith(".dir")):
        return value
    text = str(value)
    if not text or text in (".", "..") or "/" in text or "\\" in text or re.match(r"[A-Za-z]:", text):
        raise PlaceholderError(f"{{{name}}} gives {text!r}, which is not one safe path segment "
                               "(not empty, no / or \\, not . or .., not absolute)")
    return text


# ----------------------------------------------------------------------------- conditions


def matches(condition: Mapping[str, Any], entity: Entity, domain: Domain) -> bool:
    """Whether every key of *condition* matches *entity* (dotted keys: an ancestor).

    Values compare as the schemas compare them: 100 is not "100", true is not 1, and
    null matches an attribute that is null, not one that is missing.
    """
    for key, expected in condition.items():
        scope, _, attr = key.rpartition(".")
        holder = entity.at(scope, domain) if scope else entity
        present = holder is not None and attr in holder.attrs
        if expected == "exists":
            ok = present
        elif expected == "missing":
            ok = not present
        else:
            options = expected if isinstance(expected, list) else [expected]
            ok = present and any(equal(holder.attrs[attr], option) for option in options)  # type: ignore[union-attr]
        if not ok:
            return False
    return True


def condition_scopes(condition: Mapping[str, Any]) -> list[str]:
    return [key.rpartition(".")[0] for key in condition if "." in key]


# ------------------------------------------------------------------------------ parameters


def merge(layers: list[tuple[str, Mapping[str, Any]]]) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Merge parameter layers, lowest first: mappings deeply, lists and scalars replaced.

    Returns the merged values and, per key, the layers that set it.
    """
    merged: dict[str, Any] = {}
    sources: dict[str, list[str]] = {}
    for source, layer in layers:
        for key, value in layer.items():
            if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
                merged[key] = _deep(merged[key], value)
                sources[key].append(source)
            else:
                merged[key] = copy.deepcopy(value)
                sources[key] = [source]
    return merged, sources


def _deep(low: Mapping[str, Any], high: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(low)
    for key, value in high.items():
        result[key] = _deep(result[key], value) if isinstance(value, Mapping) and isinstance(result.get(key), Mapping) \
            else copy.deepcopy(value)
    return result

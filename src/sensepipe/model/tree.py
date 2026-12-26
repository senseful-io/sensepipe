# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Definition files → a tree of entities with keys; the schemas of the definition files.

A collection file lists its platforms' files; a platform file lists its elements
inline. The keys of both come from the domain, so their schemas are built per domain.
Inside sensepipe an entity's key is a tuple of ids from the root down; ids contain
no ``/`` or ``\\``, so the key's text form (``N1/S2/T-7``) is unambiguous.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..constants import Severity
from ..errors import InvalidInput, Problem
from . import files, validation
from .domain import Domain

_SCALAR = {"type": ["string", "number", "boolean", "null"]}
DEFS: dict[str, Any] = {
    "id": {"description": "Identifier: non-empty text without / or \\, unique among siblings. Quote numbers "
                          "(\"3026\", \"017\") so that leading zeros survive.",
           "type": "string", "minLength": 1, "pattern": "^[^/\\\\]+$"},
    "params": {"description": "Settings for steps, keyed by processor id; they apply to this entity and the "
                              "entities below it.",
               "type": "object", "propertyNames": {"pattern": "^[a-z][a-z0-9_]*(\\.[a-z][a-z0-9_]*)*$"},
               "additionalProperties": {"type": "object"}},
    "attribute": {"description": "A free attribute, kept flat: a value, a list of values, or one level of "
                                 "key-value pairs.",
                  "anyOf": [_SCALAR, {"type": "array", "items": _SCALAR},
                            {"type": "object", "additionalProperties": _SCALAR}]},
}


@dataclass(eq=False)
class Entity:
    """A node of the definition tree: an element, a platform or a collection."""

    level: int  # 0 = bottom scope
    scope: str  # the scope's name in its domain
    id: str
    key: tuple[str, ...]  # the ids from the root down
    attrs: Mapping[str, Any]  # every key of its entry, plus "id", "dir" and "key"
    params: Mapping[str, Mapping[str, Any]]  # its `params:` block, by processor id
    dir: Path  # folder of the definition file it comes from
    file: Path
    parent: Entity | None = field(default=None, repr=False)
    children: tuple[Entity, ...] = field(default=(), repr=False)

    @property
    def label(self) -> str:
        return "/".join(self.key)

    def lineage(self) -> Iterator[Entity]:
        """Self, then parent, grandparent, ... up to the root."""
        entity: Entity | None = self
        while entity is not None:
            yield entity
            entity = entity.parent

    def at(self, scope: str, domain: Domain) -> Entity | None:
        """Self or the ancestor at ``scope`` (domain name or generic alias)."""
        level = domain.level(scope)
        return next((entity for entity in self.lineage() if entity.level == level), None)

    def walk(self) -> Iterator[Entity]:
        """Self and every descendant, in file order."""
        yield self
        for child in self.children:
            yield from child.walk()


def platform_schema(domain: Domain) -> dict[str, Any]:
    element, platform = domain.scopes[0], domain.scopes[1]
    return _schema(domain, platform, list_key=element.plural, other=platform.files_key, kind="platform",
                   listed={"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/element"}},
                   defs={"element": _entry(element, f"One {element.name}: its {element.id_key}, free attributes, "
                                                    "optional params.")},
                   text=f"its {element.plural} listed inline")


def collection_schema(domain: Domain) -> dict[str, Any]:
    element, platform, collection = domain.scopes[0], domain.scopes[1], domain.scopes[2]
    return _schema(domain, collection, list_key=platform.files_key, other=element.plural, kind="collection",
                   listed={"description": f"The {platform.name} files, relative to this file.", "type": "array",
                           "minItems": 1, "uniqueItems": True, "items": {"type": "string", "minLength": 1}},
                   defs={}, text=f"the files of its {platform.name}s")


def _schema(domain: Domain, scope: Any, *, list_key: str, other: str, kind: str, listed: dict, defs: dict,
            text: str) -> dict[str, Any]:
    properties: dict[str, Any] = {scope.id_key: {"$ref": "#/$defs/id"}, "params": {"$ref": "#/$defs/params"},
                                  list_key: listed}
    # Keys of the other file type and keys the engine sets are refused; local keys come first.
    for name in ("dir", "key", other, "id"):
        properties.setdefault(name, False)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"{scope.name.capitalize()} file (SensePipe 0.0.1, domain {domain.name})",
        "description": f"A {kind} file: one {scope.name}, its attributes, optional params, and {text}. "
                       f"Written by `sensepipe schema {scope.name} --domain {domain.name}`.",
        "type": "object",
        "required": [scope.id_key, list_key],
        "properties": properties,
        "additionalProperties": {"$ref": "#/$defs/attribute"},
        "$defs": defs | DEFS,
    }


def _entry(scope: Any, description: str) -> dict[str, Any]:
    properties: dict[str, Any] = {scope.id_key: {"$ref": "#/$defs/id"}, "params": {"$ref": "#/$defs/params"}}
    for name in ("dir", "key", "id"):
        properties.setdefault(name, False)
    return {"description": description, "type": "object", "required": [scope.id_key],
            "properties": properties, "additionalProperties": {"$ref": "#/$defs/attribute"}}


def load_target(path: str | Path, domain: Domain,
                find_loader: Callable[[Path], Callable[..., Entity] | None] | None = None) -> Entity:
    """Read a platform or collection file into a tree; its type follows from its keys. Reads no data.

    ``find_loader(path)`` names a registered loader that reads a foreign format, or None.
    """
    path = Path(path).resolve()
    problems: list[Problem] = []
    loader = find_loader(path) if find_loader else None
    root = loader(path, domain) if loader else _load(path, domain, None, problems, expect=None)
    if problems or root is None:
        raise InvalidInput(problems)
    return root


def _read(path: Path, problems: list[Problem]) -> dict[str, Any] | None:
    """The file's mapping; None, with the problem noted, if it cannot be read or holds no mapping."""
    try:
        data = files.read(path)
    except files.ReadError as error:
        problems.append(Problem(Severity.ERROR, str(error), path, f"line {error.line}" if error.line else None))
        return None
    if not isinstance(data, dict) or not data:
        what = "is empty" if data is None or data == {} else f"holds {type(data).__name__}, not a mapping of keys"
        problems.append(Problem(Severity.ERROR, f"the definition file {what}: every file the target names must define "
                                                "its entity", path))
        return None
    return data


def _load(path: Path, domain: Domain, parent: Entity | None, problems: list[Problem],
          expect: str | None) -> Entity | None:
    data = _read(path, problems)
    if data is None:
        return None
    element, platform = domain.scopes[0], domain.scopes[1]
    kinds = {"platform": element.plural, "collection": platform.files_key}
    kind = next((name for name, key in kinds.items() if key in data), None)
    if kind is None or (expect and kind != expect):
        wanted = [expect] if expect else list(kinds)
        problems.append(Problem(Severity.ERROR, " or ".join(f"a {name} file needs `{kinds[name]}:`" for name in wanted)
                                + f" (domain {domain.name}: {domain.describe()})", path))
        return None
    found = validation.check(data, platform_schema(domain) if kind == "platform" else collection_schema(domain),
                        file=path)
    if found:
        problems.extend(found)
        return None
    scope = platform if kind == "platform" else domain.scopes[2]
    entity = _entity(scope, data, path, parent, skip={kinds[kind]})
    if kind == "platform":
        children = [_entity(element, entry, path, entity, skip=set()) for entry in data[element.plural]]
    else:
        children, seen = [], set()
        for index, name in enumerate(data[platform.files_key]):
            child_path = (path.parent / name).resolve()
            if child_path in seen:
                problems.append(Problem(Severity.ERROR, f"{name} is listed twice", path, f"{platform.files_key}[{index}]"))
                continue
            seen.add(child_path)
            child = _load(child_path, domain, entity, problems, expect="platform")
            children.append(child) if child else None
    _unique(children, path, problems)
    entity.children = tuple(children)
    return entity


def _entity(scope: Any, data: Mapping[str, Any], path: Path, parent: Entity | None, skip: set[str]) -> Entity:
    ident = data[scope.id_key]
    key = (*parent.key, ident) if parent else (ident,)
    attrs = {name: value for name, value in data.items() if name != "params" and name not in skip}
    attrs |= {"id": ident, "dir": str(path.parent), "key": "/".join(key)}
    return Entity(scope.level, scope.name, ident, key, attrs, dict(data.get("params", {})), path.parent, path, parent)


def _unique(children: list[Entity], path: Path, problems: list[Problem]) -> None:
    seen: dict[str, Entity] = {}
    for child in children:
        if child.id in seen:
            problems.append(Problem(Severity.ERROR, f"{child.scope} id {child.id!r} is used twice among the "
                                    f"children of {'/'.join(child.key[:-1]) or 'the target'}", path))
        seen.setdefault(child.id, child)

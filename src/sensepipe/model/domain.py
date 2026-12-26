# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Scopes and domains: the names of the three levels, and the generic domain.

Scopes are an ordered list, bottom to top. The one place where their number is
limited to three is ``SCHEMA`` (``minItems``/``maxItems``); nothing else counts them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..constants import GENERIC_SCOPES, RESERVED_FILE_KEYS, RESERVED_SCOPE_NAMES, Severity
from ..errors import InvalidInput, Problem
from . import files, validation

_NAME = {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"}

SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Domain file (SensePipe 0.0.1)",
    "description": "Names the three scopes of a domain, bottom to top, and the keys of the definition "
                   "files that follow from the names. Written by `sensepipe schema domain`.",
    "type": "object",
    "required": ["name", "scopes"],
    "additionalProperties": False,
    "properties": {
        "name": {"$ref": "#/$defs/name"},
        "description": {"type": "string"},
        "scopes": {"description": "Bottom to top (element, platform, collection). v0.0.1: exactly three.",
                   "type": "array", "minItems": 3, "maxItems": 3, "items": {"$ref": "#/$defs/scope"}},
    },
    "$defs": {
        "name": _NAME,
        "file_key": {"allOf": [{"$ref": "#/$defs/name"}, {"not": {"enum": sorted(RESERVED_FILE_KEYS)}}],
                     "description": "A key of a definition file; not params, dir or key. That the keys of "
                                    "one file differ is checked by `sensepipe validate`."},
        "scope": {
            "type": "object",
            "required": ["name"],
            "additionalProperties": False,
            "properties": {
                "name": {"allOf": [{"$ref": "#/$defs/name"}, {"not": {"enum": sorted(RESERVED_SCOPE_NAMES)}}],
                         "description": "Used in for-each, placeholders and conditions; unique in the domain."},
                "plural": {"$ref": "#/$defs/file_key",
                           "description": "Elements: the key under which a platform file lists them "
                                          "(default: name + 's')."},
                "id_key": {"$ref": "#/$defs/file_key",
                           "description": "The attribute that identifies an entity (default: id)."},
                "files_key": {"$ref": "#/$defs/file_key",
                              "description": "Platforms: the key under which a collection file lists their "
                                             "files (default: name + '_files')."},
                "aggregate": {"type": "string", "description": "Platforms: a label for their own dataset."},
            },
        },
    },
}


@dataclass(frozen=True)
class Scope:
    """One level of the hierarchy, named for a domain."""

    name: str
    level: int  # 0 = bottom
    plural: str  # elements: the key in the platform file
    id_key: str  # the attribute that identifies an entity
    files_key: str  # platforms: the key in the collection file
    aggregate: str | None = None


@dataclass(frozen=True)
class Domain:
    """Names the scopes for one domain; ``scopes`` is ordered bottom → top."""

    name: str
    scopes: tuple[Scope, ...]
    description: str = ""
    source: Path | None = None

    def level(self, name: str) -> int:
        """Position (0 = bottom) of a scope given by its name or generic alias."""
        for scope in self.scopes:
            if name == scope.name or (scope.level < len(GENERIC_SCOPES) and name == GENERIC_SCOPES[scope.level]):
                return scope.level
        raise LookupError(f"domain {self.name} has no scope {name!r} (scopes: {self.describe()})")

    def scope(self, name: str) -> Scope:
        return self.scopes[self.level(name)]

    def knows(self, name: str) -> bool:
        try:
            self.level(name)
        except LookupError:
            return False
        return True

    def describe(self) -> str:
        return " < ".join(scope.name for scope in self.scopes)


def from_data(data: Any, file: Path | None = None) -> Domain:
    """A domain from a parsed domain file or mapping; every problem at once."""
    problems = validation.check(data, SCHEMA, file=file)
    if problems:
        raise InvalidInput(problems)
    raw = data["scopes"]
    scopes = tuple(Scope(name=entry["name"], level=level, plural=entry.get("plural", entry["name"] + "s"),
                         id_key=entry.get("id_key", "id"), files_key=entry.get("files_key", entry["name"] + "_files"),
                         aggregate=entry.get("aggregate"))
                   for level, entry in enumerate(raw))
    domain = Domain(data["name"], scopes, data.get("description", ""), file)
    problems = [Problem(Severity.ERROR, message, file, location) for location, message in rules(domain)]
    if problems:
        raise InvalidInput(problems)
    return domain


def rules(domain: Domain) -> list[tuple[str, str]]:
    """What the schema cannot check: unique names, generic names in place, distinct file keys."""
    found = []
    names = [scope.name for scope in domain.scopes]
    for level, scope in enumerate(domain.scopes):
        where = f"scopes[{level}].name"
        if names.index(scope.name) != level:
            found.append((where, f"scope name {scope.name!r} is used twice"))
        if scope.name in GENERIC_SCOPES and GENERIC_SCOPES.index(scope.name) != level:
            found.append((where, f"{scope.name!r} is the generic name of level {GENERIC_SCOPES.index(scope.name)}"))
        for key in ("plural", "files_key"):
            if (value := getattr(scope, key)) in RESERVED_FILE_KEYS:
                found.append((f"scopes[{level}]", f"{value!r}, the {key} of {scope.name!r}, is a reserved key "
                              f"({', '.join(sorted(RESERVED_FILE_KEYS))}): give another name or {key}"))
    element, platform, collection = domain.scopes[0], domain.scopes[1], domain.scopes[-1]
    # A platform file is told from a collection file by its list key, so the keys must differ
    # across both file types too.
    lists = {element.plural: "scopes[0].plural", platform.files_key: "scopes[1].files_key"}
    if element.plural == platform.files_key:
        found.append(("scopes[1].files_key", f"{element.plural!r} is also the elements' plural: a platform "
                      "file and a collection file could not be told apart"))
    for level, scope in ((1, platform), (len(domain.scopes) - 1, collection)):
        if scope.id_key in lists:
            found.append((f"scopes[{level}].id_key", f"{scope.id_key!r} is also the list key "
                          f"{lists[scope.id_key]}"))
    return found


GENERIC = from_data({"name": "generic", "description": "Neutral names, used when a pipeline declares no domain",
                     "scopes": [{"name": "element", "plural": "elements"},
                                {"name": "platform", "aggregate": "aggregate"}, {"name": "collection"}]})
_REGISTRY: dict[str, Domain] = {"generic": GENERIC}


def register_domain(source: str | Path | Mapping[str, Any]) -> Domain:
    """Register a domain, so that a pipeline can name it with ``domain:``.

    A plugin registers its domains when it is imported. A domain registered again with the
    same scopes replaces the first.

    Parameters
    ----------
    source : str, os.PathLike or dict
        A domain file in YAML or JSON, or its content as a mapping.

    Returns
    -------
    Domain
        The registered domain.

    Raises
    ------
    InvalidInput
        If the source is no valid domain, or a domain of that name with other scopes is
        registered already.
    """
    domain = load(source)
    known = _REGISTRY.get(domain.name)
    if known is not None and known.scopes != domain.scopes:
        raise InvalidInput([Problem(Severity.ERROR, f"a different domain named {domain.name!r} is registered already",
                                    domain.source)])
    _REGISTRY[domain.name] = domain
    return domain


def registered() -> dict[str, Domain]:
    return dict(_REGISTRY)


def load(source: str | Path | Mapping[str, Any]) -> Domain:
    """A domain from a file or a mapping."""
    if isinstance(source, Mapping):
        return from_data(dict(source))
    path = Path(source)
    try:
        data = files.read(path)
    except files.ReadError as error:
        raise InvalidInput([Problem(Severity.ERROR, str(error), path, f"line {error.line}" if error.line else None)]) from None
    return from_data(data, path.resolve())


def resolve(spec: str | Mapping[str, Any] | Domain, base: Path | None = None) -> Domain:
    """A registered name, a domain file (relative to *base*) or an inline mapping."""
    if isinstance(spec, Domain):
        return spec
    if isinstance(spec, Mapping):
        return from_data(dict(spec))
    if Path(spec).suffix.lower() in files.SUFFIXES:
        return load((base or Path.cwd()) / spec)
    if spec in _REGISTRY:
        return _REGISTRY[spec]
    raise InvalidInput([Problem(Severity.ERROR, f"no domain {spec!r} is registered (registered: "
                                f"{', '.join(sorted(_REGISTRY))}); give a domain file such as domain.yaml")])

# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The pipeline file: its schema, its stages and steps, registered pipelines; every file type's schema.

The grammar is closed: an unknown key is an error everywhere. Every step starts with
its kind (``id``, ``select`` or ``use``) and has exactly one.
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

from ..constants import RUN_SCOPE, OnError, Severity
from ..errors import InvalidInput, Problem
from . import domain as domains
from . import files, validation
from . import profile as profiles
from .domain import Domain
from .tree import collection_schema, platform_schema

_SCALAR = {"type": ["string", "number", "boolean", "null"]}
_KEY = "^[A-Za-z_][A-Za-z0-9_]*$"
RESERVED_DEFAULTS = ("allow_delete", "allow_write")

SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Pipeline file (SensePipe 0.0.1)",
    "description": "How data is processed: stages of steps. Written by `sensepipe schema pipeline`.",
    "type": "object",
    "required": ["pipeline"],
    "additionalProperties": False,
    "properties": {
        "domain": {"description": "A registered domain's name, a domain file (path relative to this file), or a "
                                  "domain written inline.",
                   "anyOf": [{"$ref": "#/$defs/name"}, {"type": "string", "pattern": "\\.(ya?ml|json)$"},
                             {"$ref": "domain.schema.json"}]},
        "plugins": {"description": "Installed plugins this pipeline needs, by the module their sensepipe.plugins "
                                   "entry point names. No files: plugin files come only from the caller (--plugin).",
                    "type": "array", "uniqueItems": True,
                    "items": {"type": "string", "pattern": "^[A-Za-z_][A-Za-z0-9_]*(\\.[A-Za-z_][A-Za-z0-9_]*)*$"}},
        "defaults": {"description": "Values for placeholders such as {output_dir}; --out and --set override them. "
                                    "Not allow_write or allow_delete: permissions come only from the caller.",
                     "type": "object",
                     "propertyNames": {"allOf": [{"$ref": "#/$defs/key"}, {"not": {"enum": list(RESERVED_DEFAULTS)}}]},
                     "properties": {"output_dir": {"type": "string", "minLength": 1,
                                                   "description": "Resolved against the pipeline file; outside its "
                                                                  "folder only with --allow-write DIR."}},
                     "additionalProperties": _SCALAR},
        "fragments": {"description": "Named lists of steps.", "type": "object",
                      "propertyNames": {"$ref": "#/$defs/key"}, "additionalProperties": {"$ref": "#/$defs/steps"}},
        "pipeline": {"description": "The stages, run in file order.", "type": "array", "minItems": 1,
                     "items": {"$ref": "#/$defs/stage"}},
        "policy": {"type": "object", "additionalProperties": False,
                   "properties": {"on_error": {"enum": [str(value) for value in OnError], "default": str(OnError.FAIL)}}},
    },
    "$defs": {
        "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
        "key": {"type": "string", "pattern": _KEY},
        "processor_id": {"type": "string", "pattern": "^[a-z][a-z0-9_]*(\\.[a-z][a-z0-9_]*)*$"},
        "stage": {
            "type": "object", "required": ["stage", "apply"], "additionalProperties": False,
            "not": {"required": ["for-each", "scope"]},
            "properties": {
                "stage": {"description": "Title, shown in logs, history and `sensepipe plan`.", "type": "string",
                          "minLength": 1},
                "for-each": {"description": "`run` (once, the default) or a scope name, domain or generic.",
                             "type": "string", "minLength": 1},
                "scope": {"description": "Synonym of for-each.", "type": "string", "minLength": 1},
                "having": {"$ref": "#/$defs/condition"},
                "input": {"description": "dataset: the entity's own; list: its children's; auto: a list if a step "
                                         "of the stage takes one, else the entity's own.",
                          "enum": ["auto", "dataset", "list"], "default": "auto"},
                "apply": {"$ref": "#/$defs/steps"},
            },
        },
        "steps": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/step"}},
        "step": {
            "description": "A step starts with its kind: id (a processor), select or use.",
            "oneOf": [
                {"type": "object", "required": ["id"], "additionalProperties": False,
                 "properties": {"id": {"$ref": "#/$defs/processor_id"}, "params": {"type": "object"}}},
                {"type": "object", "required": ["select"], "additionalProperties": False,
                 "properties": {"select": {
                     "description": "Rules if/then, at most one else (the last rule; its place is checked by "
                                    "`sensepipe validate`).",
                     "type": "array", "minItems": 1, "items": {"$ref": "#/$defs/rule"},
                     "contains": {"type": "object", "required": ["else"]}, "minContains": 0, "maxContains": 1,
                     "$comment": "at most one else"}}},
                {"type": "object", "required": ["use"], "additionalProperties": False,
                 "properties": {"use": {"$ref": "#/$defs/key"}}},
            ],
        },
        "rule": {
            "oneOf": [
                {"type": "object", "required": ["if"], "additionalProperties": False,
                 "properties": {"if": {"$ref": "#/$defs/condition"}, "then": {"$ref": "#/$defs/target"},
                                "use": {"$ref": "#/$defs/target"}},
                 "oneOf": [{"required": ["then"]}, {"required": ["use"]}]},
                {"type": "object", "required": ["else"], "additionalProperties": False,
                 "properties": {"else": {"$ref": "#/$defs/target"}}},
            ],
        },
        "target": {"description": "A fragment's name, or steps inline.",
                   "anyOf": [{"$ref": "#/$defs/key"}, {"$ref": "#/$defs/steps"}]},
        "condition": {
            "description": "All keys must match: a value (equal), a list (any of), exists or missing. Bare keys: "
                           "the current entity; dotted keys: an ancestor.",
            "type": "object", "minProperties": 1,
            "propertyNames": {"pattern": "^[A-Za-z_][A-Za-z0-9_]*(\\.[A-Za-z_][A-Za-z0-9_]*)?$"},
            "additionalProperties": {"anyOf": [_SCALAR, {"type": "array", "minItems": 1, "items": _SCALAR}]},
        },
    },
}


@dataclass(frozen=True)
class Call:
    """`- id: <processor>` with its `params`."""

    id: str
    params: Mapping[str, Any]
    where: str


@dataclass(frozen=True)
class Rule:
    condition: Mapping[str, Any] | None  # None: `else`
    target: str | tuple[Step, ...]  # a fragment's name or steps inline
    where: str


@dataclass(frozen=True)
class Select:
    rules: tuple[Rule, ...]
    where: str


@dataclass(frozen=True)
class Use:
    fragment: str
    where: str


Step = Union[Call, Select, Use]


@dataclass(frozen=True)
class Stage:
    index: int  # from 1, as `sensepipe plan` numbers them
    title: str
    for_each: str
    having: Mapping[str, Any] | None
    input: str
    steps: tuple[Step, ...]
    where: str


@dataclass(frozen=True)
class Pipeline:
    path: Path
    sha256: str
    name: str  # the file name, or the name it is registered under
    domain: str | Mapping[str, Any] | None
    plugins: tuple[str, ...]
    defaults: Mapping[str, Any]
    fragments: Mapping[str, tuple[Step, ...]]
    stages: tuple[Stage, ...]
    on_error: str

    @property
    def dir(self) -> Path:
        return self.path.parent


_REGISTRY: dict[str, Path] = {}


def register_pipeline(name: str, path: str | Path) -> None:
    """Register a pipeline file under a name, so that a pipeline can be given by its name.

    A plugin registers the pipelines it ships when it is imported. ``run``, ``validate``
    and ``plan`` then take the name in place of a path, and so does the command line.

    Parameters
    ----------
    name : str
        The name, with the plugin's prefix, such as ``"mylab:standard"``.
    path : str or os.PathLike
        The pipeline file.
    """
    _REGISTRY[name] = Path(path)


def registered() -> dict[str, Path]:
    return dict(_REGISTRY)


def load(spec: str | Path) -> Pipeline:
    """A pipeline file, or a pipeline registered by a plugin; checked against the schema."""
    name = str(spec)
    path = _REGISTRY.get(name) if isinstance(spec, str) and name in _REGISTRY else Path(spec).resolve()
    try:
        data = files.read(path)
        raw = path.read_bytes()
    except files.ReadError as error:
        raise InvalidInput([Problem(Severity.ERROR, str(error), path, f"line {error.line}" if error.line else None)]) from None
    problems = validation.check(data, SCHEMA, {"domain.schema.json": domains.SCHEMA}, file=path)
    if problems:
        raise InvalidInput(problems)
    fragments = {fragment: _steps(steps, f"fragments.{fragment}") for fragment, steps in data.get("fragments", {}).items()}
    stages = tuple(Stage(index, entry["stage"], entry.get("for-each", entry.get("scope", RUN_SCOPE)),
                         entry.get("having"), entry.get("input", "auto"), _steps(entry["apply"], f"pipeline[{index - 1}].apply"),
                         f"pipeline[{index - 1}]")
                   for index, entry in enumerate(data["pipeline"], 1))
    return Pipeline(path, hashlib.sha256(raw).hexdigest(), name if name in _REGISTRY else path.name,
                    data.get("domain"), tuple(data.get("plugins", ())), dict(data.get("defaults", {})), fragments,
                    stages, data.get("policy", {}).get("on_error", OnError.FAIL))


def _steps(entries: list[dict[str, Any]], where: str) -> tuple[Step, ...]:
    steps: list[Step] = []
    for index, entry in enumerate(entries):
        here = f"{where}[{index}]"
        if "id" in entry:
            steps.append(Call(entry["id"], entry.get("params", {}), here))
        elif "use" in entry:
            steps.append(Use(entry["use"], here))
        else:
            rules = []
            for number, rule in enumerate(entry["select"]):
                word = next(word for word in ("then", "use", "else") if word in rule)
                target = rule[word]
                inline = _steps(target, f"{here}.select[{number}].{word}") if isinstance(target, list) else target
                rules.append(Rule(rule.get("if"), inline, f"{here}.select[{number}]"))
            steps.append(Select(tuple(rules), here))
    return tuple(steps)


def schema(kind: str, domain: str | Path | Domain = "generic") -> dict[str, Any]:
    """Return the JSON Schema of a file type, as ``sensepipe schema`` writes it.

    Parameters
    ----------
    kind : str
        ``"domain"``, ``"pipeline"``, ``"profile"`` (a metadata profile), or the scope name
        of a definition file of ``domain``, such as ``"platform"``, ``"collection"`` or one of
        the domain's own names.
    domain : str, os.PathLike or Domain, default "generic"
        The domain whose scope names the definition files use.

    Returns
    -------
    dict
        The schema. Each call returns a document of its own.

    Raises
    ------
    InvalidInput
        If the domain has no such scope, or the scope's entries have no file of their own.
    """
    return schemas(kind, domain)[f"{kind}.schema.json"]


def schemas(kind: str, domain: str | Path | Domain = "generic") -> dict[str, dict[str, Any]]:
    """The schema of *kind* and those it refers to, by file name, so that references resolve offline.

    Each call returns documents of its own: changing one changes no other and no check.
    """
    return copy.deepcopy(_schemas(kind, domain))


def _schemas(kind: str, domain: str | Path | Domain) -> dict[str, dict[str, Any]]:
    if kind == "domain":
        return {"domain.schema.json": domains.SCHEMA}
    if kind == "pipeline":
        return {"pipeline.schema.json": SCHEMA, "domain.schema.json": domains.SCHEMA}
    if kind == "profile":
        return {"profile.schema.json": profiles.SCHEMA}
    named = domains.resolve(domain if isinstance(domain, (Domain, Mapping)) else str(domain))
    try:
        level = named.level(kind)
    except LookupError as error:
        raise InvalidInput([Problem(Severity.ERROR, f"{error}; or give domain or pipeline")]) from None
    if level == 0:
        raise InvalidInput([Problem(Severity.ERROR, f"{named.scopes[0].name} entries have no file of their own: they are "
                                    f"listed in their {named.scopes[1].name}'s file")])
    built = platform_schema(named) if level == 1 else collection_schema(named)
    return {f"{kind}.schema.json": built}

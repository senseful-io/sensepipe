# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The plan that ``validate``, ``plan`` and ``run`` share: stages × entities × steps, and its rows."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..constants import OnError, Severity
from ..errors import InvalidInput, Problem
from ..model.domain import Domain
from ..model.pipeline import Call, Pipeline, Stage
from ..model.tree import Entity
from ..registry.spec import ProcessorSpec
from .render import render
from .resolve import Deferred

#: The built-in that empties the output folder: the plan evaluates its ``if_exists`` before anything runs.
CLEAN = "clean_output_dir"


@dataclass
class Options:
    """What the caller gives: the same for ``validate``, ``plan`` and ``run``."""

    output_dir: str | Path | None = None
    domain: str | Path | None = None
    stages: str | Sequence[int] | None = None
    from_run: str | None = None
    defaults: Mapping[str, Any] | None = None
    plugins: Sequence[str | Path] = ()
    keep_going: bool | None = None
    allow_write: Sequence[str | Path] = ()
    allow_delete: bool = False
    command: str = ""


EXAMPLE = ('sp.run("network.yaml", "pipeline.yaml", output_dir="out", allow_write=["/data/shared"], '
           'stages="2-3", keep_going=True)')


def _path(value: Any) -> bool:
    return isinstance(value, (str, os.PathLike)) and str(value) != ""


def checked(given: Mapping[str, Any], command: str = "") -> Options:
    """The caller's options, checked and normalized alike for ``run``, ``plan`` and ``validate``.

    One folder or file is text or a Path, several are a list or tuple of them; flags are
    True or False. Raises InvalidInput naming each wrong option, with an example of a valid call.
    """
    problems: list[Problem] = []

    def bad(name: str, rule: str) -> None:
        problems.append(Problem(Severity.ERROR, f"{name}={given[name]!r}: {rule}; for example {EXAMPLE}"))

    values = dict(given)
    for name in ("output_dir", "domain"):
        if values.get(name) is not None and not _path(values[name]):
            bad(name, "give one folder or file as text or a Path")
    for name in ("plugins", "allow_write"):
        value = values.get(name, ())
        if _path(value):
            values[name] = (value,)
        elif isinstance(value, (list, tuple)) and all(_path(item) for item in value):
            values[name] = tuple(value)
        else:
            bad(name, "give one path as text or a Path, or several in a list")
    stages = values.get("stages")
    if stages is not None and not isinstance(stages, str) and not (
            isinstance(stages, (list, tuple)) and all(isinstance(n, int) and not isinstance(n, bool) for n in stages)):
        bad("stages", 'give the stages as text such as "2-3", or a list of numbers')
    if values.get("from_run") is not None and not isinstance(values["from_run"], str):
        bad("from_run", "give a run id as text")
    defaults = values.get("defaults")
    if defaults is not None and not (isinstance(defaults, Mapping) and all(isinstance(k, str) for k in defaults)):
        bad("defaults", "give a mapping of defaults keys to values")
    if values.get("keep_going") is not None and not isinstance(values["keep_going"], bool):
        bad("keep_going", "give True or False")
    if not isinstance(values.get("allow_delete", False), bool):
        bad("allow_delete", "give True or False")
    if problems:
        raise InvalidInput(problems)
    return Options(**values, command=command)


@dataclass
class PlannedCall:
    order: int  # position in the run
    stage: Stage
    entity: Entity | None  # the stage's entity
    current: Entity | None  # the entity the call runs for: the member on a list
    call: Call
    spec: ProcessorSpec
    runs: str  # "once", "per member" or "once per list"
    values: dict[str, Any]  # substituted; Deferred where a value waits for the dataset
    sources: dict[str, list[str]]
    templates: dict[str, Any]  # the merged values before substitution
    given: dict[str, Any] = field(default_factory=dict)  # substituted, as written: what the protocol records
    reads: list[Path] = field(default_factory=list)
    writes: list[tuple[str, Path]] = field(default_factory=list)  # (parameter, path)
    pending: list[tuple[str, str, Path]] = field(default_factory=list)  # (parameter, template, known prefix)
    no_data: bool = False  # the step will find no data
    left_out: str | None = None  # planned only for what it would write: why it does not run

    @property
    def deferred(self) -> list[str]:
        return [name for name, value in self.values.items() if isinstance(value, Deferred)]

    @property
    def key(self) -> str:
        return self.current.label if self.current else "run"

    @property
    def entity_key(self) -> str | None:
        return self.current.label if self.current else None


@dataclass
class Slot:
    kind: str  # "list" (once on the list), "members" (per member) or "once"
    calls: dict[str, list[PlannedCall]]  # by member id; "" for a call on the entity


@dataclass
class EntityPlan:
    entity: Entity | None
    skipped: str | None = None
    slots: list[Slot] = field(default_factory=list)
    excluded: dict[str, str] = field(default_factory=dict)  # member id → why it is left out


@dataclass
class StagePlan:
    stage: Stage
    level: int | None  # None: a `run` stage
    input: str  # "dataset", "list" or "none"
    skipped: str | None = None
    entities: list[EntityPlan] = field(default_factory=list)


@dataclass
class WriteRow:
    """One intended write, as ``plan`` shows it."""

    step: str
    key: str
    template: str
    path: str  # the path, or its known prefix when the name is deferred
    deferred: bool
    sources: list[str]
    pending: list[str]
    grant: str
    source_run: str | None


@dataclass
class Plan:
    """A run as planned before anything runs: what ``validate``, ``plan`` and ``run`` share.

    ``str(plan)`` is what ``sensepipe plan`` prints. The attributes below are the ones to
    read; the others serve the run.

    Attributes
    ----------
    problems : list of Problem
        Every error and warning found.
    errors : list of Problem
        The errors among them; ``run`` refuses a plan with any.
    target : Entity
        The platform or collection that the run is for, with its members.
    domain : Domain
        The domain whose scope names the files use.
    output_dir : pathlib.Path
        The output folder.
    defaults : dict
        The pipeline's defaults, after the call's ``output_dir`` and ``defaults``.
    roots : list of pathlib.Path
        The folders the run may write into: the output folder and those of ``allow_write``.
    stages : list
        Each stage, with the entities it runs for.
    removals : dict
        The files that ``clean_output_dir`` removes, by path, each with the id of the run
        that wrote it and its SHA-256.
    """

    problems: list[Problem]
    options: Options
    pipeline: Pipeline | None = None
    domain: Domain | None = None
    target: Entity | None = None
    output_dir: Path | None = None
    output_from: str = ""
    defaults: dict[str, Any] = field(default_factory=dict)
    roots: list[Path] = field(default_factory=list)
    on_error: OnError = OnError.FAIL
    stages: list[StagePlan] = field(default_factory=list)
    run_stages: list[int] = field(default_factory=list)
    source: dict[str, Any] | None = None
    excluded: dict[str, str] = field(default_factory=dict)  # entity key → why (inherited failures)
    excluded_at: dict[str, int] = field(default_factory=dict)  # entity key → the stage it failed in
    checkpoints: dict[str, dict[str, Any]] = field(default_factory=dict)
    registry: dict[str, ProcessorSpec] = field(default_factory=dict)
    definitions: dict[str, str] = field(default_factory=dict)  # definition file → SHA-256
    settings: dict[int, str] = field(default_factory=dict)  # stage → SHA-256 of its calls, values and providers
    reserved: dict[Path, str] = field(default_factory=dict)  # path → why no step may write it
    replace: dict[Path, str] = field(default_factory=dict)  # existing file → "own" or why it is foreign
    removals: dict[Path, tuple[str, str]] = field(default_factory=dict)  # clean: file → (run id, SHA-256)
    kept: dict[Path, str] = field(default_factory=dict)  # clean: a listed file left in place, and why
    produced: set[Path] = field(default_factory=set)  # every static write
    shadow: list[PlannedCall] = field(default_factory=list)  # calls that do not run, kept for what they write
    producers: dict[Path, list[PlannedCall]] = field(default_factory=dict)  # path → every call that writes it
    writes: list[WriteRow] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)

    @property
    def errors(self) -> list[Problem]:
        """The errors among the problems; ``run`` refuses a plan with any."""
        return [problem for problem in self.problems if problem.severity == Severity.ERROR]

    def calls(self) -> Iterator[PlannedCall]:
        """Each planned call of a step, stage by stage and entity by entity."""
        for stage in self.stages:
            for entity in stage.entities:
                for slot in entity.slots:
                    for calls in slot.calls.values():
                        yield from calls

    def __str__(self) -> str:
        return render(self)


def role(c: PlannedCall, name: str) -> str:
    """What a write is for: the same stage, processor and parameter make the same product role."""
    return f"{c.stage.title} · {c.spec.key}.{name}"

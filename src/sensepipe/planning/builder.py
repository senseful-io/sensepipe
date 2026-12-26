# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Building the plan that ``validate``, ``plan`` and ``run`` share.

Building it reads the definition files and the pipeline, never data, and calls no
processor; it may hash files that exist at planned paths. Every problem is collected,
so that ``validate`` reports them all at once.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..constants import OnError, Severity
from ..errors import InvalidInput, PluginError, Problem
from ..model import domain as domains
from ..model import paths
from ..model import pipeline as pipelines
from ..model import tree as trees
from ..model.pipeline import Pipeline, Stage
from ..registry import plugins, store
from . import checks, grants, restart, sources, stages, steps
from .plan import Options, Plan, checked


def build(target: str | Path, pipeline: str | Path, given: Mapping[str, Any], *, command: str = "") -> Plan:
    """The plan for *target* and *pipeline* with the caller's options; its ``problems`` hold everything found.

    The options are checked before any plugin loads.
    """
    plan = Plan([], Options())
    try:
        plan.options = checked(given, command)
        for name, value in (("target", target), ("pipeline", pipeline)):
            if not isinstance(value, (str, os.PathLike)) or str(value) == "":
                raise InvalidInput([Problem(Severity.ERROR, f"{name}={value!r}: give the file as text or a Path")])
        Builder(plan).run(target, pipeline)
    except InvalidInput as error:
        plan.problems.extend(error.problems)
    return plan


class Builder:
    """One plan being built: the plan, the calls' order, and the problems reported once."""

    def __init__(self, plan: Plan):
        self.plan = plan
        self.order = 0
        self.seen: set[tuple[str | None, str]] = set()

    def problem(self, message: str, *, where: str | None = None, key: str | None = None,
                stage: Stage | None = None, step: str | None = None, severity: Severity = Severity.ERROR,
                blocks_run: bool = False) -> None:
        if (where, message) in self.seen and key is None:
            return
        self.seen.add((where, message))
        file = self.plan.pipeline.path if self.plan.pipeline else None
        self.plan.problems.append(Problem(severity, message, file, where, key, stage.title if stage else None, step,
                                          blocks_run))

    @contextmanager
    def quiet(self) -> Iterator[None]:
        """Plan calls only for what they would write: their problems and positions are dropped."""
        count, seen, order = len(self.plan.problems), set(self.seen), self.order
        try:
            yield
        finally:
            del self.plan.problems[count:]
            self.seen, self.order = seen, order

    def run(self, target: str | Path, pipeline: str | Path) -> None:
        plan, options = self.plan, self.plan.options
        plugins.available()
        for path in options.plugins:
            try:
                plugins.load_plugin(path)
            except PluginError as error:
                plan.problems.append(Problem(Severity.ERROR, str(error), Path(path)))
        plan.pipeline = pipe = pipelines.load(pipeline)
        _modules(self, pipe)
        if pipe.domain is not None and options.domain is not None:
            self.problem("the pipeline names its domain; --domain applies only to a pipeline that names none",
                         where="domain")
        spec = pipe.domain if pipe.domain is not None else options.domain or "generic"
        plan.domain = domains.resolve(spec, pipe.dir if pipe.domain is not None else None)
        if plan.domain.source:
            plan.reserved[plan.domain.source.resolve()] = "the domain file"
        plan.target = trees.load_target(target, plan.domain, store.find_loader)
        for entity in plan.target.walk():
            if entity.file not in plan.reserved:
                plan.reserved[entity.file] = "a definition file"
                plan.definitions[str(entity.file)] = paths.sha256(entity.file)
        plan.reserved[pipe.path] = "the pipeline file"
        for path in options.plugins:
            plan.reserved[paths.resolved(path)] = "a plugin file"
        plan.on_error = OnError.CONTINUE if options.keep_going else pipe.on_error
        grants.folders(self, pipe)
        plan.registry = store.snapshot()
        selected = restart.selection(self, len(pipe.stages))
        plan.run_stages = selected
        plan.records = sources.records(plan.output_dir) if plan.output_dir else []
        restart.check_source(self, selected)
        steps.static(self, pipe)
        available: dict[tuple[str, ...], bool] = {}
        for stage in pipe.stages:
            plan.stages.append(stages.stage(self, stage, stage.index in selected, available))
        restart.settings(self)
        checks.cross_checks(self)


def _modules(b: Builder, pipe: Pipeline) -> None:
    """The installed plugins the pipeline names, each imported without error."""
    installed = {status.module: status for status in store.REGISTRY.plugins.values()}
    for index, name in enumerate(pipe.plugins):
        status = installed.get(name)
        if status is None:
            b.problem(f"no installed plugin names the module {name} (installed: "
                      f"{', '.join(sorted(installed)) or 'none'}); plugin files come only from --plugin",
                      where=f"plugins[{index}]")
        elif status.error:
            b.problem(f"plugin {status.name} ({name}) failed to import: {status.error}",
                      where=f"plugins[{index}]")

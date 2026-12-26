# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The stages chosen with ``--stages``, and the source run a selection after the first stage continues."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from typing import Any

from ..constants import (DEFINITIONS, DOMAIN, EXCLUDED, FAILURES, INDEX, INHERITED_INPUTS, INPUTS, KEY, KEYS, PATH,
                         RUN_ID, SCOPES, SETTINGS, STAGES, STAGE_INDEX, TARGET, WHY)
from ..model import paths
from . import sources
from .plan import PlannedCall
from .resolve import Deferred, dependencies, lookup

if TYPE_CHECKING:
    from .builder import Builder


def selection(b: Builder, count: int) -> list[int]:
    chosen = b.plan.options.stages
    if chosen is None:
        return list(range(1, count + 1))
    numbers: list[int] = []
    try:
        if isinstance(chosen, str):
            for part in chosen.split(","):
                first, _, last = part.strip().partition("-")
                numbers += range(int(first), int(last or first) + 1)
        else:
            numbers = [int(number) for number in chosen]
    except ValueError:
        b.problem(f"--stages {chosen!r}: give one stage or a contiguous range, such as 2 or 2-3")
        return []
    numbers = sorted(set(numbers))
    if not numbers or numbers[0] < 1 or numbers[-1] > count:
        b.problem(f"--stages {chosen!r}: the pipeline has stages 1 to {count}")
        return []
    if numbers != list(range(numbers[0], numbers[-1] + 1)):
        b.problem(f"--stages {chosen!r}: a stage between those chosen would leave its dependants stale; "
                  f"choose a range such as {numbers[0]}-{numbers[-1]}")
    return numbers


def check_source(b: Builder, selected: list[int]) -> None:
    """A selection that starts after the first stage continues a source run."""
    plan, options = b.plan, b.plan.options
    if not selected or selected[0] == 1:
        if options.from_run:
            b.problem("--from-run names the run a restart continues; choose the stages with --stages")
        return
    data, why = sources.source(plan.records, options.from_run)
    if data is None:
        b.problem(f"--stages {options.stages}: stages before {selected[0]} do not run, and {why}; run them "
                  "first, or name a source with --from-run")
        return
    plan.source = data
    differences = []
    if data.get(TARGET, {}).get(PATH) != str(plan.target.file):
        differences.append(f"the target ({data.get(TARGET, {}).get(PATH)})")
    if data.get(DOMAIN, {}).get(SCOPES) != [s.name for s in plan.domain.scopes]:
        differences.append("the domain")
    if data.get(DEFINITIONS) != plan.definitions:
        differences.append("the definition files")
    if data.get(KEYS) != [e.label for e in plan.target.walk()]:
        differences.append("the entities")
    for path, digest in {**data.get(INHERITED_INPUTS, {}), **data.get(INPUTS, {})}.items():
        if not Path(path).is_file() or paths.sha256(Path(path)) != digest:
            differences.append(f"the input {path}")
    if differences:
        b.problem(f"run {data[RUN_ID]} cannot be continued: since then {', '.join(differences)} changed; "
                  "run every stage, or use a fresh --out")
    plan.checkpoints = sources.checkpoints(data)
    for path, entry in plan.checkpoints.items():
        if (entry.get(STAGE_INDEX) or 0) < selected[0]:
            plan.reserved.setdefault(Path(path), f"a file of run {entry[RUN_ID]} this run continues from")
    # Exclusions from earlier stages carry through every continuation; a stage chosen again is a retry.
    for item in data.get(EXCLUDED, ()):
        if item[STAGE_INDEX] < selected[0]:
            plan.excluded[item[KEY]], plan.excluded_at[item[KEY]] = item[WHY], item[STAGE_INDEX]
    for failure in data.get(FAILURES, ()):
        if failure.get(KEY) and failure[STAGE_INDEX] < selected[0]:
            plan.excluded[failure[KEY]] = f"failed in run {data[RUN_ID]} (stage {failure[STAGE_INDEX]})"
            plan.excluded_at[failure[KEY]] = failure[STAGE_INDEX]


def settings(b: Builder) -> None:
    """A digest per stage of what it runs; a restart's source must have run the same before."""
    plan = b.plan
    for stage in plan.stages:
        calls = [c for e in stage.entities for s in e.slots for cs in s.calls.values() for c in cs]
        plan.settings[stage.stage.index] = paths.digest([
            [c.key, c.call.where, c.spec.key, c.spec.provider,
             {k: _setting(b, c, v) for k, v in c.values.items()}] for c in calls])
    if plan.source is None:
        return
    recorded = {s.get(INDEX): s.get(SETTINGS) for s in plan.source.get(STAGES, ())}
    changed = [str(index) for index in range(1, plan.run_stages[0]) if recorded.get(index) != plan.settings[index]]
    if changed:
        b.problem(f"run {plan.source[RUN_ID]} cannot be continued: the settings of stage "
                  f"{', '.join(changed)} (parameters, defaults or processors) differ from that run's; "
                  "run every stage, or use a fresh --out")


def _setting(b: Builder, c: PlannedCall, value: Any) -> Any:
    """A value as a restart compares it: a deferred one by its template and what that names before the dataset."""
    if not isinstance(value, Deferred):
        return value
    find = lookup(c.current, b.plan.domain, b.plan.defaults)
    return {"template": value.template, "uses": dependencies(value.template, find)}

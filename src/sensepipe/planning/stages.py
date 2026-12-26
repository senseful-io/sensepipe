# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Each stage planned for its entities: once, per member of a list, or once on the list."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..constants import RUN_SCOPE, Severity
from ..contracts import FileRole, ProcInput, ProcOutput
from ..model.pipeline import Call, Stage, Step
from ..model.tree import Entity
from ..registry.spec import ProcessorSpec
from . import steps as expand
from .calls import call
from .plan import EntityPlan, PlannedCall, Slot, StagePlan
from .resolve import condition_scopes, matches

if TYPE_CHECKING:
    from .builder import Builder


def stage(b: Builder, stage: Stage, selected: bool, available: dict[tuple[str, ...], bool]) -> StagePlan:
    plan = b.plan
    steps = list(expand.top(b, stage.steps))
    list_steps = [s for s in steps if isinstance(s, Call) and s.id in plan.registry
                  and plan.registry[s.id].input_kind == ProcInput.DATASET_LIST]
    if stage.for_each == RUN_SCOPE:
        return _run_stage(b, stage, steps, selected)
    try:
        level = plan.domain.level(stage.for_each)
    except LookupError as error:
        b.problem(str(error), where=f"{stage.where}.for-each", stage=stage)
        return StagePlan(stage, None, "none", "unknown scope")
    mode = stage.input if stage.input != "auto" else ("list" if list_steps else "dataset")
    result = StagePlan(stage, level, mode, None if selected else "not in --stages")
    if _refused(b, stage, result, list_steps):
        return result
    restart_first = bool(plan.source) and selected and stage.index == plan.run_stages[0]
    excluded = plan.excluded if selected else {}  # a stage that does not run is planned as its source ran it
    for entity in (e for e in plan.target.walk() if e.level == level):
        if entity.label in excluded:
            result.entities.append(EntityPlan(entity, excluded[entity.label]))
            _shadow(b, stage, entity, mode, steps, excluded[entity.label])
        elif stage.having and not matches(stage.having, entity, plan.domain):
            result.entities.append(EntityPlan(entity, "left out by having"))
            _shadow(b, stage, entity, mode, steps, "left out by having")
        else:
            result.entities.append(_entity(b, stage, entity, mode, steps, selected, available, restart_first))
    calls = [c for e in result.entities for s in e.slots for cs in s.calls.values() for c in cs]
    for key in {c.call.where: c.call.id for c in calls}.items():
        same = [c for c in calls if c.call.where == key[0]]
        if same and all(c.no_data for c in same) and selected:
            b.problem(f"{key[1]} finds no data for any entity of this stage and will be skipped everywhere",
                      where=key[0], stage=stage, step=key[1], severity=Severity.WARNING)
    return result


def _run_stage(b: Builder, stage: Stage, steps: list[Step], selected: bool) -> StagePlan:
    """A `run` stage: steps without data, once."""
    result = StagePlan(stage, None, "none", None if selected else "not in --stages")
    if stage.input != "auto":
        b.problem("a run stage has no data: leave out `input`", where=f"{stage.where}.input", stage=stage)
    if stage.having:
        b.problem("a run stage has no entity for `having` to test: use it in a stage for-each scope",
                  where=f"{stage.where}.having", stage=stage)
    entity_plan = EntityPlan(None)
    for step in steps:
        for c in (expand.branch(b, [step], None) if not isinstance(step, Call) else [step]):
            spec = b.plan.registry.get(c.id)
            if spec and (spec.input_kind != ProcInput.CONTEXT_ONLY or spec.output_kind != ProcOutput.SIDE_EFFECT):
                b.problem(f"{c.id} works on data, and a run stage has none: use it in a stage for-each "
                          "scope", where=c.where, stage=stage, step=c.id)
            elif spec:
                entity_plan.slots.append(Slot("once", {"": [call(b, c, spec, stage, None, None, "once")]}))
    result.entities.append(entity_plan)
    return result


def _refused(b: Builder, stage: Stage, result: StagePlan, list_steps: list[Call]) -> bool:
    """True if the stage cannot be planned for any entity: above the target, or its input or scopes wrong."""
    plan, level, mode = b.plan, result.level, result.input
    if level > plan.target.level:
        result.skipped = f"above the target ({plan.target.scope} {plan.target.label})"
        return True
    if mode == "list" and level == 0:
        b.problem(f"{stage.for_each} has no children: at the {plan.domain.scopes[0].name} scope the data is "
                  "the entity's own dataset", where=f"{stage.where}.input", stage=stage)
        return True
    if mode == "dataset" and list_steps:
        for step in list_steps:
            b.problem(f"{step.id} takes a list, but the stage works on each entity's own dataset (input: "
                      "dataset)", where=step.where, stage=stage, step=step.id)
        return True
    if stage.having:
        for scope in condition_scopes(stage.having):
            if not plan.domain.knows(scope):
                b.problem(f"having: domain {plan.domain.name} has no scope {scope!r}", where=f"{stage.where}.having",
                          stage=stage)
                return True
    return False


def _entity(b: Builder, stage: Stage, entity: Entity, mode: str, steps: list[Step], selected: bool,
            available: dict[tuple[str, ...], bool], restart_first: bool) -> EntityPlan:
    plan, result = b.plan, EntityPlan(entity)
    excluded = plan.excluded if selected else {}
    members = [child for child in entity.children if child.label not in excluded] if mode == "list" else []
    result.excluded = {child.id: excluded[child.label] for child in entity.children if child.label in excluded}
    has = {m.id: available.get(m.key, False) for m in members}
    own = available.get(entity.key, False) if mode == "dataset" else False
    aggregated = False
    for step in steps:
        if isinstance(step, Call) and step.id in plan.registry and plan.registry[step.id].input_kind == ProcInput.DATASET_LIST:
            spec = plan.registry[step.id]
            if aggregated:
                b.problem(f"{step.id} needs the list, but an earlier step already made the {entity.scope}'s "
                          "own dataset from it", where=step.where, key=entity.label, stage=stage, step=step.id)
                continue
            planned = call(b, step, spec, stage, entity, entity, "once per list")
            planned.no_data = not any(has.values())
            _need(b, planned, restart_first and planned.no_data, stage)
            result.slots.append(Slot("list", {"": [planned]}))
            if spec.output_kind == ProcOutput.DATASET:
                aggregated, own = True, any(has.values())
            continue
        if mode == "list" and not aggregated:
            slot = Slot("members", {})
            for member in members:
                slot.calls[member.id], has[member.id] = _sequence(b, stage, entity, member, step, has[member.id],
                                                                  "per member", restart_first)
            result.slots.append(slot)
        else:
            calls, own = _sequence(b, stage, entity, entity, step, own, "once", restart_first)
            result.slots.append(Slot("once", {"": calls}))
    if selected:
        if mode == "dataset" or aggregated:
            available[entity.key] = own
        else:
            for member in members:
                available[member.key] = has[member.id]
    return result


def _sequence(b: Builder, stage: Stage, entity: Entity, current: Entity, step: Step, has: bool, runs: str,
              restart_first: bool) -> tuple[list[PlannedCall], bool]:
    calls = []
    taken = [step] if isinstance(step, Call) else list(expand.branch(b, [step], current))
    for c in taken:
        spec = b.plan.registry.get(c.id)
        if spec is None:
            continue
        planned = call(b, c, spec, stage, entity, current, runs)
        planned.no_data = spec.input_kind == ProcInput.DATASET and not has
        _need(b, planned, restart_first and planned.no_data, stage)
        if spec.output_kind == ProcOutput.DATASET and not planned.no_data:
            has = True
        calls.append(planned)
    if not isinstance(step, Call):  # the branches not taken: what they would write stays known
        with b.quiet():
            for c, _ in expand.flat(b, [step], (), in_select=False):
                spec = b.plan.registry.get(c.id)
                if spec is not None and _writes(spec) and not any(c is t for t in taken):
                    planned = call(b, c, spec, stage, entity, current, runs)
                    planned.left_out = f"select takes another branch for {current.label}"
                    b.plan.shadow.append(planned)
    return calls, has


def _writes(spec: ProcessorSpec) -> bool:
    return FileRole.WRITES in spec.files.values()


def _shadow(b: Builder, stage: Stage, entity: Entity, mode: str, steps: list[Step], why: str) -> None:
    """The calls of an entity the stage leaves out, planned only for the files they would write.

    A later stage that reads one of them finds its producer: the file needs this run or
    the source run to have written it for that entity, never an older run.
    """
    with b.quiet():
        planned = _entity(b, stage, entity, mode, steps, False, {}, False)
    for slot in planned.slots:
        for calls in slot.calls.values():
            for c in calls:
                if _writes(c.spec):
                    c.left_out = why
                    b.plan.shadow.append(c)


def _need(b: Builder, planned: PlannedCall, missing: bool, stage: Stage) -> None:
    if missing:
        b.problem(f"--stages {b.plan.options.stages}: {planned.call.id} needs data that neither a reader nor "
                  "an earlier chosen stage provides; start the stage with a reader such as read_nc, or choose "
                  "the stages before it too", where=planned.call.where, key=planned.key, stage=stage,
                  step=planned.call.id)

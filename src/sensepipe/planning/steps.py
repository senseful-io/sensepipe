# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The steps of a stage expanded: fragments, ``select`` decided per entity, the pipeline checked once."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ..contracts import ProcInput
from ..model.pipeline import Call, Pipeline, Stage, Step, Use
from ..model.tree import Entity
from ..registry import store
from .resolve import condition_scopes, matches

if TYPE_CHECKING:
    from .builder import Builder


def static(b: Builder, pipe: Pipeline) -> None:
    """What holds for every entity: processors known, fragments without cycles, select well formed."""
    for name, steps in pipe.fragments.items():
        list(flat(b, steps, (name,), in_select=False))
    for stage in pipe.stages:
        list(flat(b, stage.steps, (), in_select=False, stage=stage))


def flat(b: Builder, steps: Sequence[Step], stack: tuple[str, ...], *, in_select: bool,
         stage: Stage | None = None) -> Iterator[tuple[Call, bool]]:
    """Every call below *steps*, through fragments and every select branch."""
    for step in steps:
        if isinstance(step, Call):
            spec = b.plan.registry.get(step.id)
            if step.id in store.REGISTRY.conflicts:
                b.problem(store.REGISTRY.conflicts[step.id], where=step.where, stage=stage, step=step.id)
            elif spec is None:
                b.problem(store.unknown_message(step.id, b.plan.registry), where=step.where, stage=stage,
                          step=step.id)
            elif in_select and spec.input_kind == ProcInput.DATASET_LIST:
                b.problem(f"{step.id} takes the whole list, so it cannot stand inside select: select decides "
                          "per dataset", where=step.where, stage=stage, step=step.id)
            yield step, in_select
        elif isinstance(step, Use):
            yield from _fragment(b, step.fragment, step.where, stack, in_select, stage)
        else:
            for number, rule in enumerate(step.rules):
                if rule.condition is None and number != len(step.rules) - 1:
                    b.problem("else must be the last rule of select", where=rule.where, stage=stage)
                if isinstance(rule.target, str):
                    yield from _fragment(b, rule.target, rule.where, stack, True, stage)
                else:
                    yield from flat(b, rule.target, stack, in_select=True, stage=stage)


def _fragment(b: Builder, name: str, where: str, stack: tuple[str, ...], in_select: bool,
              stage: Stage | None) -> Iterator[tuple[Call, bool]]:
    fragments = b.plan.pipeline.fragments
    if name not in fragments:
        b.problem(f"no fragment {name!r} (fragments: {', '.join(fragments) or 'none'})", where=where, stage=stage)
    elif name in stack:
        b.problem(f"fragments refer to each other in a cycle: {' → '.join((*stack, name))}", where=where,
                  stage=stage)
    else:
        yield from flat(b, fragments[name], (*stack, name), in_select=in_select, stage=stage)


def branch(b: Builder, steps: Sequence[Step], current: Entity, stack: tuple[str, ...] = ()) -> Iterator[Call]:
    """The calls of *steps* for one dataset: select decided for *current*."""
    fragments = b.plan.pipeline.fragments
    for step in steps:
        if isinstance(step, Call):
            yield step
        elif isinstance(step, Use):
            if step.fragment in fragments and step.fragment not in stack:
                yield from branch(b, fragments[step.fragment], current, (*stack, step.fragment))
        else:
            for rule in step.rules:
                if rule.condition is None or (current is not None and _decide(b, rule.condition, current, rule.where)):
                    target = rule.target
                    if isinstance(target, str):
                        if target in fragments and target not in stack:
                            yield from branch(b, fragments[target], current, (*stack, target))
                    else:
                        yield from branch(b, target, current, stack)
                    break


def _decide(b: Builder, condition: Mapping[str, Any], entity: Entity, where: str) -> bool:
    domain = b.plan.domain
    for scope in condition_scopes(condition):
        if not domain.knows(scope):
            b.problem(f"condition key {scope}.…: domain {domain.name} has no scope {scope!r} "
                      f"({domain.describe()})", where=where)
            return False
    return matches(condition, entity, domain)


def top(b: Builder, steps: Sequence[Step], stack: tuple[str, ...] = ()) -> Iterator[Step]:
    """The stage's steps with `use` expanded in place: each runs for all members before the next."""
    for step in steps:
        if isinstance(step, Use):
            fragments = b.plan.pipeline.fragments
            if step.fragment in fragments and step.fragment not in stack:
                yield from top(b, fragments[step.fragment], (*stack, step.fragment))
        else:
            yield step

# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""One call planned: its values merged from their layers, placeholders filled, paths resolved, checked."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..constants import Severity
from ..contracts import FileRole, ProcInput, RunOnly
from ..errors import ParameterError
from ..model import paths
from ..model.pipeline import Call, Stage
from ..model.tree import Entity
from ..registry.spec import ProcessorSpec
from .plan import PlannedCall
from .resolve import Deferred, PlaceholderError, lookup, merge, substitute

if TYPE_CHECKING:
    from .builder import Builder


def call(b: Builder, call: Call, spec: ProcessorSpec, stage: Stage, entity: Entity | None, current: Entity | None,
         runs: str) -> PlannedCall:
    plan = b.plan
    b.order += 1
    owners: dict[str, Entity] = {}
    layers: list[tuple[str, Mapping[str, Any]]] = [("default", spec.defaults)]
    if current is not None:
        for name, attr in spec.attrs.items():
            if attr in current.attrs:
                layers.append((f"attribute {attr}", {name: current.attrs[attr]}))
                owners[f"attribute {attr}"] = current
    layers.append(("step", call.params))
    for holder in reversed(list(current.lineage()) if current else []):
        if spec.key in holder.params:
            layers.append((f"params of {holder.label}", holder.params[spec.key]))
            owners[f"params of {holder.label}"] = holder
    merged, sources = merge(layers)
    planned = PlannedCall(b.order, stage, entity, current, call, spec, runs, {}, sources, merged)
    error_context = dict(where=call.where, key=planned.key, stage=stage, step=call.id)
    find = lookup(current, plan.domain, plan.defaults)
    failed = []  # reported here once: the checks below leave them out
    for name, value in merged.items():
        try:
            planned.values[name] = substitute(value, find, path=name in spec.paths)
        except PlaceholderError as error:
            b.problem(f"{name}: {error}", **error_context)
            planned.values[name] = None
            failed.append(name)
    if planned.deferred and spec.input_kind != ProcInput.DATASET:
        what = "a list" if spec.input_kind == ProcInput.DATASET_LIST else "no dataset"
        b.problem(f"{', '.join(planned.deferred)}: a {{dataset.…}} value needs the one dataset a step receives, "
                  f"and {call.id} receives {what} here", **error_context)
    resolve_paths(b, planned, owners)
    planned.given = dict(planned.values)
    try:
        checked = spec.check(planned.values, deferred=[*planned.deferred, *failed])
        planned.values = planned.values if planned.deferred or failed else checked
    except ParameterError as error:
        b.problem(str(error), **error_context)
    else:
        if spec.plan_check is not None and not planned.deferred and not failed:
            for message in spec.plan_check(planned.values):
                if isinstance(message, RunOnly):
                    b.problem(f"{message} (run refuses this)", **error_context, severity=Severity.WARNING,
                              blocks_run=True)
                else:
                    b.problem(str(message), **error_context)
    return planned


def resolve_paths(b: Builder, planned: PlannedCall, owners: Mapping[str, Entity]) -> None:
    """Resolve path parameters, then note the files the call reads and writes."""
    plan, spec, values = b.plan, planned.spec, planned.values

    def base_of(name: str) -> Path:
        last = planned.sources.get(name, ["default"])[-1]
        return owners[last].dir if last in owners else plan.pipeline.dir

    if "base" in spec.paths and isinstance(values.get("base"), (str, Path)):
        values["base"] = paths.resolved(values["base"], base_of("base"))
    for name in spec.paths:
        value = values.get(name)
        if name == "base" or not isinstance(value, (str, Path)):
            continue  # None, deferred, or no path: the parameter check reports a wrong value
        base = values["base"] if isinstance(values.get("base"), Path) else base_of(name)
        values[name] = paths.resolved(value, base)
    for name, role in spec.files.items():
        value = values.get(name)
        if role == FileRole.OPTIONS:
            if isinstance(value, Mapping):
                base = values["base"] if isinstance(values.get("base"), Path) else base_of(name)
                values[name] = {k: str(paths.resolved(v, base)) if paths.option_file(k, v) else v for k, v in value.items()}
                planned.reads += [Path(v) for k, v in values[name].items() if paths.option_file(k, v)]
            continue
        if not isinstance(value, (str, Path, Deferred)):
            continue
        if isinstance(value, Deferred):
            if role == FileRole.READS:
                b.problem(f"{name}: in 0.0.1 a file a step reads cannot wait for the dataset ({{dataset.…}})",
                          where=planned.call.where, key=planned.key, stage=planned.stage, step=planned.call.id)
                continue
            template = str(planned.templates[name])
            known = substitute(template.split("{dataset.")[0].rpartition("/")[0] or ".", lookup(
                planned.current, plan.domain, plan.defaults), path=True)
            planned.pending.append((name, template, paths.resolved(known, plan.pipeline.dir)))
        elif role == FileRole.READS:
            planned.reads.append(Path(value))
        else:
            planned.writes.append((name, Path(value)))

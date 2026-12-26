# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The plan as ``sensepipe plan`` prints it."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..constants import RUN_ID
from .resolve import Deferred

if TYPE_CHECKING:
    from .plan import Plan, PlannedCall, StagePlan


def _text(value: Any) -> str:
    if isinstance(value, Deferred):
        return f"⟨{value.template}⟩"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{k}: {_text(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_text(v) for v in value) + "]"
    return str(value)


def _short(value: Any) -> str:
    text = _text(value)
    return text if isinstance(value, Path) or len(text) <= 60 else text[:57] + "…"


def _describe(c: PlannedCall) -> str:
    shown = ", ".join(f"{k}={_short(v)}" for k, v in (c.given or c.values).items()
                      if any(source != "default" for source in c.sources.get(k, [])))
    text = f"{c.call.id}({shown})" if shown else c.call.id
    text += "".join(f" ← {path}" for path in c.reads)
    text += "".join(f" → {path}" for _, path in c.writes)
    text += "".join(f" → {template} (deferred)" for _, template, _ in c.pending)
    return text + (" (no data: skipped)" if c.no_data else "")


def render(plan: Plan) -> str:
    """The plan as ``sensepipe plan`` prints it."""
    lines = _head(plan)
    for stage in plan.stages:
        lines += _stage(stage)
    return "\n".join(lines + _tail(plan))


def _head(plan: Plan) -> list[str]:
    """The domain and target, the output folder and its grants, the run a restart continues."""
    lines = []
    if plan.domain and plan.target:
        d, t = plan.domain, plan.target
        found = {level: sum(1 for e in t.walk() if e.level == level) for level in range(t.level)}
        counts = "".join(f" · {found[level]} {d.scopes[level].name if found[level] == 1 else d.scopes[level].plural}"
                         for level in range(t.level - 1, -1, -1))
        lines.append(f"domain {d.name} ({d.describe()}) · target {t.scope} {t.label}{counts}")
    if plan.output_dir:
        also = "".join(f" · also writes in {root} (--allow-write)" for root in plan.roots[1:])
        lines.append(f"output folder {plan.output_dir} ({plan.output_from}){also} · " +
                     ("may replace files that are not its own and delete (--allow-delete)" if plan.options.allow_delete
                      else "replaces only its own files · deletes nothing"))
    if plan.source:
        lines.append(f"continues run {plan.source[RUN_ID]}" +
                     "".join(f" · left out: {key} ({why})" for key, why in plan.excluded.items()))
    return lines


def _stage(stage: StagePlan) -> list[str]:
    """A stage's head line, then each entity with its calls."""
    s = stage.stage
    head = f"{s.index} {s.title!r}  " + ("run" if stage.level is None else f"for-each {s.for_each}")
    head += f" · having {_text(s.having)}" if s.having else ""
    head += f" · input {stage.input}" if stage.level is not None else ""
    lines = [head + (f" — skipped: {stage.skipped}" if stage.skipped else "")]
    if stage.skipped:
        return lines
    for entity in stage.entities:
        label = entity.entity.label if entity.entity else "run"
        if entity.skipped:
            lines.append(f"  {label}  skipped: {entity.skipped}")
            continue
        parts = []
        for slot in entity.slots:
            if slot.kind == "members":
                for member, calls in slot.calls.items():
                    parts += [f"[{member}] {_describe(c)}" for c in calls]
            else:
                parts += [_describe(c) + (" once on the list" if slot.kind == "list" else "")
                          for c in slot.calls[""]]
        lines.append(f"  {label}" + "".join(f"\n      {part}" for part in parts))
        lines += [f"      left out: {member} ({why})" for member, why in entity.excluded.items()]
    return lines


def _tail(plan: Plan) -> list[str]:
    """The writes, the files removed, kept and replaced, the totals and the problems."""
    lines = []
    if plan.writes:
        lines.append("writes (step · entity · template → path or known prefix · values from · grant):")
        for row in plan.writes:
            text = f"  {row.step} · {row.key} · {row.template} → {row.path}"
            text += f" (deferred; checked before the write: {', '.join(row.pending)})" if row.deferred else ""
            text += f" · from {', '.join(row.sources) or 'default'} · {row.grant}"
            lines.append(text + (f" · source run {row.source_run}" if row.source_run else ""))
    for path, (run_id, _) in plan.removals.items():
        lines.append(f"removes {path}: written by run {run_id}, unchanged (clean_output_dir, --allow-delete)")
    for path, why in plan.kept.items():
        lines.append(f"keeps {path}: {why}")
    for path, why in plan.replace.items():
        if why == "own":
            lines.append(f"replaces {path}: sensepipe's own from an earlier run")
        elif plan.options.allow_delete:
            lines.append(f"replaces {path}: not sensepipe's own ({why}); allowed by --allow-delete")
        else:
            lines.append(f"replacement blocked: {path} is not sensepipe's own ({why})")
    deferred = sum(1 for row in plan.writes if row.deferred)
    static = len(plan.writes) - deferred
    reads = sum(1 for c in plan.calls() if c.stage.index in plan.run_stages for p in c.reads if p in plan.produced)
    errors = len(plan.errors)
    lines.append(f"{static} files to write · {reads} read back · {deferred} deferred · {errors} errors · "
                 f"{len(plan.problems) - errors} warnings")
    lines += [str(problem) for problem in plan.problems]
    return lines

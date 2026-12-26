# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Running a plan: steps where the data is, the error policy, history and the protocol.

Every entity holds one dataset (none at the start). On a list, each step runs for all
members before the next one starts; a list step that returns a dataset makes the
entity's own dataset, the aggregate.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..constants import (EXCLUDED, FAILURES, KEY, STAGE, STAGE_INDEX, STATUS, WHY, OnError, RunStatus, Severity,
                         StepStatus)
from ..contracts import DatasetList, Failure, FileRole, ProcInput, ProcOutput, RunContext, RunResult, SkipStep
from ..errors import InvalidInput, ParameterError, StepError
from ..model import paths
from ..model.tree import Entity
from ..planning import plan as plans
from ..planning.plan import Plan, PlannedCall
from ..planning.resolve import Deferred, PlaceholderError, lookup, substitute
from . import history, inputs, outputs, protocol

if TYPE_CHECKING:
    import xarray as xr

log = logging.getLogger(__name__)


class Run:
    """The state of one run: datasets by entity key, what was read and written."""

    def __init__(self, plan: Plan, rec: protocol.Record):
        self.plan, self.rec = plan, rec
        self.data: dict[tuple[str, ...], Any] = {}
        self.produced_by: dict[tuple[str, ...], int] = {}
        self.inputs: dict[tuple[str, ...], dict[str, str]] = {}
        self.failed: dict[tuple[str, ...], int] = {}
        self.written: dict[Path, str] = {}
        self.writers: dict[Path, str] = {}  # path → the key it was written for
        self.read: dict[Path, str] = {}
        # Every static path a call of the pipeline writes, also those that do not run: path → the key it is for.
        self.pipeline_writes = {path: {c.key for c in made} for path, made in plan.producers.items()}
        self.reserved_deferred: dict[Path, str] = {}  # deferred destinations resolved so far → key
        self.deferred_planned = sum(len(c.pending) for c in plan.calls() if c.stage.index in plan.run_stages)
        self.deferred_written = 0
        self.missing_members = any("failed" in why for why in plan.excluded.values())
        self.current: PlannedCall | None = None
        self.current_values: dict[str, Any] = {}
        self.call_reads: dict[Path, str] = {}  # what the current call has read, checked once
        self.result = RunResult(rec.run_id, RunStatus.COMPLETE, protocol.now(), protocol=rec.path)

    # ---------------------------------------------------------------- stages

    def stages(self) -> None:
        for stage in self.plan.stages:
            if stage.skipped:
                self.rec.data["skips"].append({STAGE_INDEX: stage.stage.index, STAGE: stage.stage.title,
                                               KEY: None, WHY: stage.skipped})
                continue
            for entity in stage.entities:
                key = entity.entity.key if entity.entity else ()
                if entity.skipped or key in self.failed:
                    why = entity.skipped or f"failed in stage {self.failed[key]}"
                    self.skip(stage.stage, entity.entity, why)
                    continue
                try:
                    if stage.level is None:
                        self.once(stage, entity, None)
                    elif stage.input == "list":
                        self.on_list(stage, entity)
                    else:
                        self.data[key] = self.once(stage, entity, self.data.get(key))
                        self.produced_by[key] = stage.stage.index
                    self.rec.data["entities"].setdefault(entity.entity.label if entity.entity else "run", "ok")
                except StepError as error:
                    self.fail(stage.stage, entity.entity, error)
                    if stage.level is None or self.plan.on_error == OnError.FAIL:
                        raise

    def once(self, stage: plans.StagePlan, entity: plans.EntityPlan, ds: Any) -> Any:
        for slot in entity.slots:
            for c in slot.calls[""]:
                ds = self.apply(c, ds)
        return ds

    def on_list(self, stage: plans.StagePlan, plan: plans.EntityPlan) -> None:
        entity = plan.entity
        members = {child.id: child for child in entity.children if child.id not in plan.excluded}
        work = {mid: self.data.get(child.key) for mid, child in members.items() if child.key not in self.failed}
        missing = [mid for mid in members if mid not in work] + [mid for mid, why in plan.excluded.items()
                                                                  if "failed" in why]
        aggregate, aggregated = None, False
        for slot in plan.slots:
            if slot.kind == "members":
                for mid, calls in slot.calls.items():
                    if mid not in work:
                        continue
                    try:
                        for c in calls:
                            work[mid] = self.apply(c, work[mid])
                    except StepError as error:
                        self.fail(stage.stage, members[mid], error)
                        del work[mid]
                        missing.append(mid)
                        if self.plan.on_error == OnError.FAIL:
                            raise
            elif slot.kind == "list":
                c = slot.calls[""][0]
                listed = DatasetList((mid, ds) for mid, ds in work.items() if ds is not None)
                if not listed:
                    self.step(c, StepStatus.SKIPPED, "no member has data")
                result = self.apply(c, listed) if listed else None
                if c.spec.output_kind == ProcOutput.DATASET:
                    if result is None:  # a skipped aggregation ends the stage for the entity
                        aggregated = True
                        self.skip(stage.stage, entity, "the aggregation was skipped: the remaining steps do not run")
                        break
                    # Any aggregate names the children it was built without, unless its step did.
                    absent = [child.id for child in entity.children if child.id not in listed]
                    if absent and "sensepipe_members_missing" not in result.attrs:
                        result = result.assign_attrs(sensepipe_members_missing=", ".join(absent))
                    aggregated, aggregate = True, result
                    self.missing_members |= bool(missing)
                elif isinstance(result, dict):
                    work.update(result)
            elif aggregate is not None:
                for c in slot.calls[""]:
                    aggregate = self.apply(c, aggregate)
        if aggregated:
            # The aggregate becomes the entity's own dataset, also when it is None, so that a later
            # stage never takes an older dataset for this stage's result.
            self.data[entity.key], self.produced_by[entity.key] = aggregate, stage.stage.index
        else:
            for mid, ds in work.items():
                self.data[members[mid].key], self.produced_by[members[mid].key] = ds, stage.stage.index

    # ----------------------------------------------------------------- one call

    def apply(self, c: PlannedCall, data: Any) -> Any:
        spec, key = c.spec, c.current.key if c.current else ()
        error_context = dict(stage=c.stage.title, key=c.entity_key, step=c.call.id)
        if spec.input_kind != ProcInput.CONTEXT_ONLY and data is None:
            self.step(c, StepStatus.SKIPPED, "no data")
            return data
        values = self.values(c, data)
        ctx = RunContext(self.rec.run_id, c.stage.title, c.current.scope if c.current else "run", c.current,
                         self.plan.domain, self.plan.defaults, self.plan.output_dir,
                         logging.getLogger(f"sensepipe.step.{spec.key}"), hooks=self)
        args = []
        if spec.data is not None:
            args.append(None if data is None else inputs.freeze(data))
        if spec.wants_ctx:
            values["ctx"] = ctx
        self.current, self.current_values, self.call_reads = c, values, {}
        try:
            for path in inputs.declared(c, values):
                self.input(ctx, path)
            result = spec.func(*args, **values)
        except SkipStep as skip:
            self.step(c, StepStatus.SKIPPED, str(skip))
            line = history.line(c, values, [f"skipped: {skip}"])
            return None if spec.input_kind == ProcInput.DATASET_LIST and spec.output_kind == ProcOutput.DATASET \
                else history.append(data, line)
        except StepError:
            raise
        except Exception as error:
            self.step(c, StepStatus.FAILED, f"{type(error).__name__}: {error}")
            raise StepError(f"{type(error).__name__}: {error}", **error_context) from error
        finally:
            self.current = None
        out = self.result_of(c, data, result)
        self.step(c, StepStatus.APPLIED, "; ".join(ctx.notes), values)
        line = history.line(c, values, ctx.notes)
        if spec.input_kind == ProcInput.DATASET_LIST and spec.output_kind == ProcOutput.DATASET:
            # The aggregate's lineage: what its contributing members came from, and what the step read itself.
            contributors = [member for member in c.current.children if member.id in data]
            self.inputs[key] = {**{p: s for member in contributors for p, s in self.inputs.get(member.key, {}).items()},
                                **self.inputs.get(key, {})}
        return history.append(out, line)

    def result_of(self, c: PlannedCall, data: Any, result: Any) -> Any:
        """The call's result, checked before the run's state changes; a wrong one fails the step."""
        if why := c.spec.wrong_result(data, result):
            self.step(c, StepStatus.FAILED, why)
            raise StepError(why, stage=c.stage.title, key=c.entity_key, step=c.call.id)
        if c.spec.output_kind == ProcOutput.SIDE_EFFECT:
            return data
        return DatasetList(result) if c.spec.output_kind == ProcOutput.DATASET_LIST else result

    def values(self, c: PlannedCall, data: Any) -> dict[str, Any]:
        """The call's parameters with deferred values resolved from *data*, checked against the signature."""
        values = dict(c.values)
        error_context = dict(stage=c.stage.title, key=c.entity_key, step=c.call.id)
        if c.deferred:
            attrs = dict(data.attrs) if data is not None and hasattr(data, "attrs") else {}
            find = lookup(c.current, self.plan.domain, self.plan.defaults)
            try:
                for name in c.deferred:
                    values[name] = substitute(c.templates[name], find, path=name in c.spec.paths, dataset=attrs)
                    if name in c.spec.paths:
                        values[name] = paths.resolved(values[name], self.plan.pipeline.dir)
                values = c.spec.check(values)
                c.spec.check_call(values)  # the plan could not: the values waited for the dataset
            except (PlaceholderError, ParameterError) as error:
                self.step(c, StepStatus.FAILED, str(error))
                raise StepError(str(error), **error_context) from None
            for name in c.deferred:
                if c.spec.files.get(name) == FileRole.WRITES:
                    outputs.reserve(self, c, Path(values[name]))
        return values

    # ------------------------------------------------------------- what is recorded

    def step(self, c: PlannedCall, status: StepStatus, note: str, values: dict[str, Any] | None = None) -> None:
        key = c.current.key if c.current else ()
        self.rec.data["steps"].append({
            STAGE_INDEX: c.stage.index, STAGE: c.stage.title, KEY: c.key, "step": c.spec.key,
            "where": c.call.where, "runs": c.runs, STATUS: status, "note": note,
            "params": paths.plain({k: v for k, v in c.given.items() if not isinstance(v, Deferred)}),
            "deferred": {name: str(c.templates[name]) for name in c.deferred},
            "effective": paths.plain({name: values[name] for name in c.deferred if name in values}) if values else {},
            "sources": c.sources, "data_from_stage": self.produced_by.get(key), "provider": c.spec.provider})
        if status == StepStatus.SKIPPED:
            self.result.skips.append(f"{c.key}: {c.spec.key} skipped ({note})")

    def skip(self, stage: Any, entity: Entity | None, why: str) -> None:
        label = entity.label if entity else "run"
        self.rec.data["skips"].append({STAGE_INDEX: stage.index, STAGE: stage.title, KEY: label, WHY: why})
        self.result.skips.append(f"{label}: stage {stage.index} skipped ({why})")

    def fail(self, stage: Any, entity: Entity | None, error: StepError) -> None:
        label = entity.label if entity else None
        if entity is not None:
            self.failed[entity.key] = stage.index
            self.rec.data["entities"][label] = StepStatus.FAILED
        message = error.message
        self.rec.data[FAILURES].append({STAGE_INDEX: stage.index, STAGE: stage.title, KEY: label,
                                        "step": error.step, "error": message})
        self.result.failures.append(Failure(stage.title, label, error.step, message))
        log.error("%s", error)

    def status(self) -> RunStatus:
        planned = {p for c in self.plan.calls() if c.stage.index in self.plan.run_stages for _, p in c.writes}
        complete = not self.result.failures and planned <= set(self.written) and not self.missing_members \
            and self.deferred_written >= self.deferred_planned
        return RunStatus.COMPLETE if complete else RunStatus.PARTIAL

    # ------------------------------------------------------------- RunContext hooks

    def input(self, ctx: RunContext, path: str | Path) -> Path:
        return inputs.read(self, ctx, path)

    def export(self, ctx: RunContext, ds: xr.Dataset, path: str | Path, level: str) -> Path:
        return outputs.export(self, ctx, ds, path, level)

    def clean(self, ctx: RunContext) -> list[Path]:
        return outputs.clean(self, ctx)


def execute(plan: Plan) -> RunResult:
    """Run *plan* exactly; raises InvalidInput (nothing ran) or StepError (the run stopped)."""
    if plan.errors or any(problem.blocks_run for problem in plan.problems):
        raise InvalidInput([dataclasses.replace(p, severity=Severity.ERROR) if p.blocks_run else p for p in plan.problems])
    rec = protocol.Record.start(plan.output_dir, protocol.header(plan))
    run = Run(plan, rec)
    log.info("run %s: %s with %s → %s", rec.run_id, plan.target.label, plan.pipeline.name, plan.output_dir)
    try:
        run.stages()
    except KeyboardInterrupt:
        _finish(run, RunStatus.INTERRUPTED, keep=True)
        raise
    except BaseException as error:
        _finish(run, RunStatus.STOPPED, keep=True)
        if isinstance(error, StepError):
            error.result = run.result
        raise
    _finish(run, run.status(), keep=False)
    return run.result


def _finish(run: Run, status: RunStatus, *, keep: bool) -> None:
    """Write the final protocol. With *keep*, an error is on its way and a failed write must not hide it."""
    run.result.status = status  # type: ignore[assignment]
    run.rec.data["exit_code"] = 0 if status == RunStatus.COMPLETE else 1
    for key, stage in run.failed.items():
        run.rec.data[EXCLUDED].append({KEY: "/".join(key), WHY: f"failed in run {run.rec.run_id} (stage {stage})",
                                       STAGE_INDEX: stage})
    try:
        run.rec.finish(status)
    except OSError:
        if not keep:
            raise

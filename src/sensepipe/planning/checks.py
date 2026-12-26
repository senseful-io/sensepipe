# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""What only the whole plan shows: writes against writes and reads, cleaning, unused ``params`` blocks."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..constants import KEY, PATH, RUN_ID, SHA256, STAGE_INDEX, STATUS, WRITTEN, OnError, Severity
from ..errors import Problem
from ..model import paths
from ..registry import store
from . import sources
from .grants import check_write, grant
from .plan import CLEAN, PlannedCall, WriteRow

if TYPE_CHECKING:
    from .builder import Builder


def cross_checks(b: Builder) -> None:
    plan = b.plan
    calls = list(plan.calls())
    run = [c for c in calls if c.stage.index in plan.run_stages]
    static = {path for c in run for _, path in c.writes}
    for c in run:  # inputs from outside the run are reserved before any write is checked
        for path in c.reads:
            if path not in static:
                plan.reserved.setdefault(path, "an input of this run")
    latest, folder = sources.control_paths(plan.output_dir)
    for path, why in plan.reserved.items():
        if why != "the engine's protocol" and (path == latest or path.is_relative_to(folder)):
            b.problem(f"{path} is {why}, and lies where the engine writes its protocols: use another --out")
    writers = _writers(b, run)
    plan.produced = set(writers)
    cleaning(b, run)
    _deferred(b, run)
    _reads(b, run, calls, writers)
    unused_params(b, calls)


def _writers(b: Builder, run: list[PlannedCall]) -> dict[Path, PlannedCall]:
    """Each static write of the run, checked, with the call that makes it; a path written twice is refused."""
    writers: dict[Path, PlannedCall] = {}
    for c in run:
        for name, path in c.writes:
            error_context = dict(where=c.call.where, key=c.key, stage=c.stage, step=c.call.id)
            if path in writers:
                first = writers[path]
                b.problem(f"{path} would be written twice in one run: also by {first.call.id} for "
                          f"{first.key} ({first.call.where})", **error_context)
                continue
            writers[path] = c
            check_write(b, c, name, path, error_context)
    return writers


def _deferred(b: Builder, run: list[PlannedCall]) -> None:
    """Writes whose names wait for the dataset: their known part inside the grants, read by no later stage."""
    plan = b.plan
    for c in run:
        for name, template, known in c.pending:
            error_context = dict(where=c.call.where, key=c.key, stage=c.stage, step=c.call.id)
            root = paths.inside(known, plan.roots)
            if root is None:
                b.problem(f"{name}: the known part of {template!r} ({known}) lies outside the output folder; "
                          "allow writing there with --allow-write DIR", **error_context)
            later = [r for r in run if r.order > c.order and r.stage.index > c.stage.index
                     for path in r.reads if path.is_relative_to(known)]
            if later:
                b.problem(f"{name}: a later stage reads below {known}, where a name that waits for the dataset "
                          "is written; in 0.0.1 a deferred path is allowed only in a stage's last export",
                          **error_context)
            plan.writes.append(WriteRow(f"{c.call.id} ({c.call.where})", c.key, template, str(known), True,
                                        c.sources.get(name, []), ["safe name", "inside the allowed folders",
                                                                  "not reserved", "once per run", "replacement"],
                                        grant(b, root), plan.source[RUN_ID] if plan.source else None))


def producers(calls: list[PlannedCall]) -> dict[Path, list[PlannedCall]]:
    """Every call that writes each static path, by path: indexed once for the read checks."""
    found: dict[Path, list[PlannedCall]] = {}
    for c in calls:
        for _, path in c.writes:
            found.setdefault(path, []).append(c)
    return found


def _reads(b: Builder, run: list[PlannedCall], calls: list[PlannedCall], writers: dict[Path, PlannedCall]) -> None:
    """Each read: not overwritten later in the run, and a file another stage or entity writes vouched for.

    A file that a call of this pipeline writes, but that this run does not write (its
    stage does not run, its entity is left out, or select takes another branch), needs
    the source run to have written it for the same entity and stage, unchanged since.
    """
    plan = b.plan
    plan.producers = producers([*calls, *plan.shadow])
    checked: set[Path] = set()
    for c in run:
        error_context = dict(where=c.call.where, key=c.key, stage=c.stage, step=c.call.id)
        later = plan.on_error == OnError.CONTINUE  # --keep-going: refused at the read, the entity left out
        for path in c.reads:
            if path in writers and writers[path].order > c.order:
                w = writers[path]
                b.problem(f"{w.call.id} for {w.key} would overwrite {path}, which {c.call.id} reads earlier in "
                          "the run", where=w.call.where, key=w.key, stage=w.stage, step=w.call.id)
            if path in writers or path not in plan.producers or path in checked:
                continue  # read back from its producer in this run, an input from outside, or checked
            checked.add(path)
            made = plan.producers[path]
            keys = sorted({o.key for o in made})
            first = made[0]
            producer = f"{first.call.id} in stage {first.stage.index} for {first.key}, which does not run here " \
                       f"({first.left_out or 'its stage is not chosen'})"
            entry = plan.checkpoints.get(str(path))
            if len(keys) > 1:
                message = (f"{path} is written for several entities ({', '.join(keys)}) by a stage that does "
                           "not run here: a read cannot tell whose it is; give each entity a path of its own")
            elif plan.source is None:
                message = f"{path} is written by {producer}, and no source run provides it"
            elif entry is None:
                message = f"{path} is written by {producer}, and source run {plan.source[RUN_ID]} did not write it"
            elif not any(entry.get(KEY) == o.key and entry.get(STAGE_INDEX) == o.stage.index for o in made):
                message = (f"{path}: run {entry[RUN_ID]} wrote it for {entry.get(KEY)} in stage "
                           f"{entry.get(STAGE_INDEX)}, but this pipeline writes it for {first.key} in stage "
                           f"{first.stage.index}")
            elif not path.is_file() or paths.sha256(path) != entry.get(SHA256):
                message = (f"{path} is not the file run {entry[RUN_ID]} wrote: "
                           f"{'it is gone' if not path.is_file() else 'its bytes changed since'}; a file from "
                           "another run is refused")
            else:
                continue
            b.problem(message + (f". {c.key} fails at the read and is left out" if later else
                                 ". Run the stages before it again, or choose them too"),
                      severity=Severity.WARNING if later else Severity.ERROR, **error_context)


def cleaning(b: Builder, run: list[PlannedCall]) -> None:
    """The built-in clean_output_dir, evaluated before anything runs: ``fail`` and the files ``clean`` removes."""
    plan = b.plan
    for c in run:
        if c.spec.key != CLEAN or c.spec.provider != store.BUILT_IN:
            continue
        mode = c.values.get("if_exists")
        error_context = dict(where=c.call.where, key=c.key, stage=c.stage, step=c.call.id)
        if mode == "fail":
            held = sorted(p for p in plan.output_dir.rglob("*") if p.is_file()) if plan.output_dir.is_dir() else []
            if held:
                b.problem(f"if_exists: fail, and the output folder {plan.output_dir} holds {len(held)} "
                          f"file(s), such as {held[0]}; use a fresh --out, or if_exists: keep", **error_context)
        elif mode == "clean" and not plan.options.allow_delete:
            b.problem("if_exists: clean removes files: allow it with --allow-delete", **error_context)
        elif mode == "clean":
            latest: dict[str, tuple[str, dict[str, Any]]] = {}
            for data in plan.records:
                if data.get(STATUS) in sources.FINAL:
                    latest |= {entry[PATH]: (data[RUN_ID], entry) for entry in data.get(WRITTEN, ())}
            for name, (run_id, entry) in sorted(latest.items()):
                path = Path(name)
                if not path.is_file() or paths.inside(path, plan.roots) is None:
                    continue  # gone, or where this run may not write
                if path.resolve() != path:
                    plan.kept[path] = f"its path leads elsewhere since run {run_id} wrote it (a moved or linked folder)"
                    b.problem(f"if_exists: clean keeps {path}: {plan.kept[path]}", severity=Severity.WARNING,
                              **error_context)
                elif path in plan.reserved:
                    b.problem(f"if_exists: clean would remove {path}, which is {plan.reserved[path]}", **error_context)
                elif paths.sha256(path) != entry.get(SHA256):
                    plan.kept[path] = f"it changed since run {run_id} wrote it"
                    b.problem(f"if_exists: clean keeps {path}: {plan.kept[path]}", severity=Severity.WARNING,
                              **error_context)
                else:
                    plan.removals[path] = (run_id, entry[SHA256])


def unused_params(b: Builder, calls: list[PlannedCall]) -> None:
    used = {(c.spec.key, holder.key) for c in calls if c.current for holder in c.current.lineage()}
    for entity in b.plan.target.walk():
        for key in entity.params:
            if (key, entity.key) not in used:
                b.plan.problems.append(Problem(
                    Severity.WARNING, f"the params block for {key} is used by no step for {entity.label} or below it",
                    entity.file, f"params.{key}", entity.label))

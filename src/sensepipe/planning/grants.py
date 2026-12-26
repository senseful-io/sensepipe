# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Where a run may write: the output folder, the folders the caller allows, each write checked."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..constants import PROTOCOL_FOLDER, RUN_ID, Severity
from ..errors import InvalidInput, Problem
from ..model import paths
from ..model import pipeline as pipelines
from ..model.pipeline import Pipeline
from . import sources
from .plan import PlannedCall, WriteRow, role

if TYPE_CHECKING:
    from .builder import Builder


def folders(b: Builder, pipe: Pipeline) -> None:
    """The defaults after --out and --set, the output folder and the folders the caller allows."""
    plan, options = b.plan, b.plan.options
    given = dict(options.defaults or {})
    if "output_dir" in given:
        b.problem("give the output folder with --out (output_dir=), not with --set")
        given.pop("output_dir")
    for key in given:
        if key in pipelines.RESERVED_DEFAULTS:
            b.problem(f"{key} is not a defaults key: permissions come from --allow-write and --allow-delete")
    defaults: dict[str, Any] = {}
    for key, value in {**pipe.defaults, **given}.items():
        base = Path.cwd() if key in given else pipe.dir
        folder = key.endswith("_dir") and isinstance(value, str)
        defaults[key] = str(paths.resolved(value, base)) if folder else value
    roots = [paths.resolved(path) for path in options.allow_write]
    if options.output_dir is not None:
        out, plan.output_from = paths.resolved(options.output_dir), "--out"
    elif "output_dir" in pipe.defaults:
        out, plan.output_from = Path(defaults["output_dir"]), "defaults.output_dir"
        base = Path.cwd() if pipe.name in pipelines.registered() else pipe.dir
        if not paths.inside(out, [base.resolve(), *roots]):
            b.problem(f"the output folder {out} lies outside the pipeline file's folder; give --out DIR, or "
                      "allow writing there with --allow-write DIR", where="defaults.output_dir")
    else:
        raise InvalidInput([Problem(Severity.ERROR, "no output folder: give --out DIR, or defaults.output_dir in the "
                                    "pipeline file", pipe.path)])
    defaults["output_dir"] = str(out)
    plan.output_dir, plan.defaults, plan.roots = out, defaults, [out, *roots]
    for path in sources.control_paths(out):
        plan.reserved[path] = "the engine's protocol"
    if why := sources.control_problem(out):
        b.problem(why, where="output folder")


def check_write(b: Builder, c: PlannedCall, name: str, path: Path, error_context: dict[str, Any]) -> None:
    plan = b.plan
    root = paths.inside(path, plan.roots)
    if root is None:
        b.problem(f"{name}: {path} lies outside the output folder {plan.output_dir}; allow writing there with "
                  "--allow-write DIR", **error_context)
    reserved = plan.reserved.get(path) or (
        "the engine's protocol folder" if path.is_relative_to(plan.output_dir / PROTOCOL_FOLDER) else None)
    if reserved:
        b.problem(f"{name}: {path} is {reserved}; no step may write it", **error_context)
    elif path.is_dir():
        b.problem(f"{name}: {path} is a folder", **error_context)
    elif path.exists():
        why = sources.ownership(plan.records, path, target=str(plan.target.file), pipeline=str(plan.pipeline.path),
                                key=c.key, role=role(c, name))
        plan.replace[path] = "own" if why is None else why
        if why is not None and not plan.options.allow_delete:
            b.problem(f"{path} exists and is not sensepipe's own: {why}; use a fresh --out, or allow replacing "
                      "it with --allow-delete", **error_context)
    template = c.templates.get(name)
    plan.writes.append(WriteRow(f"{c.call.id} ({c.call.where})", c.key, str(template), str(path), False,
                                c.sources.get(name, []), [], grant(b, root),
                                plan.source[RUN_ID] if plan.source else None))


def grant(b: Builder, root: Path | None) -> str:
    if root is None:
        return "none"
    return b.plan.output_from if root == b.plan.output_dir else f"--allow-write {root}"

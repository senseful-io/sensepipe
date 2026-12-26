# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""What a step writes and removes: exports with their provenance, deferred destinations, cleaning."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..constants import (BOUNDS, DATE_CREATED, DATE_MODIFIED, GEOSPATIAL, INPUTS, KEY, LATEST_PROTOCOL, PATH, POSITIVE,
                         PROCESSING_LEVEL, PROTOCOL_FOLDER, REMOVED, REPLACED, ROLE, RUN_ID, SENSEPIPE_DOMAIN,
                         SENSEPIPE_MEMBERS, SENSEPIPE_MEMBERS_MISSING, SENSEPIPE_PIPELINE, SENSEPIPE_RUN_ID,
                         SENSEPIPE_STAGE, SENSEPIPE_VERSION, SHA256, STAGE, STAGE_INDEX, STANDARD_NAME, TIME,
                         TIME_COVERAGE_DURATION, TIME_COVERAGE_END, TIME_COVERAGE_RESOLUTION, TIME_COVERAGE_START,
                         UNITS, WRITTEN, StepStatus)
from .._version import __version__
from ..contracts import Export, RunContext
from ..errors import StepError
from ..model import paths
from ..planning import plan as plans
from ..planning import sources
from ..planning.plan import PlannedCall
from ..registry import store
from . import history, protocol
from .netcdf import time_unit, write_netcdf

if TYPE_CHECKING:
    import xarray as xr

    from .run import Run


def reserve(run: Run, c: PlannedCall, path: Path) -> None:
    """A deferred destination, checked against the whole run before it is written."""
    plan, error_context = run.plan, dict(stage=c.stage.title, key=c.entity_key, step=c.call.id)
    why = None
    if paths.inside(path, plan.roots) is None:
        why = f"{path} lies outside the output folder; allow writing there with --allow-write DIR"
    elif path in plan.reserved or path.is_relative_to(plan.output_dir / PROTOCOL_FOLDER):
        why = f"{path} is {plan.reserved.get(path, 'the engine protocol folder')}; no step may write it"
    elif path in run.reserved_deferred or path in plan.produced:
        other = run.reserved_deferred.get(path) or next((o.key for o in plan.producers.get(path, ())), "another step")
        why = f"{path} is written for {other} already: the repeated name for {c.key} is refused"
    if why:
        run.step(c, StepStatus.FAILED, why)
        raise StepError(why, **error_context)
    run.reserved_deferred[path] = c.key


def export(run: Run, ctx: RunContext, ds: xr.Dataset, path: str | Path, level: str) -> Path:
    """Write *ds* with its provenance attributes, after the checks of every write."""
    plan, c = run.plan, run.current
    path = paths.resolved(path, plan.output_dir)
    name = next((n for n, p in c.writes if p == path), "path") if c else "path"
    role = plans.role(c, name) if c else "export"
    replaced = _checked(run, ctx, path, role)
    out = _extent(_coverage(_provenance(run, ctx, ds, level)))
    write_netcdf(out, path)
    digest = paths.sha256(path)
    run.written[path], run.writers[path] = digest, c.key if c else "run"
    run.deferred_written += path in run.reserved_deferred
    key = c.current.key if c and c.current else ()
    entry = {PATH: str(path), KEY: c.key if c else None, STAGE_INDEX: c.stage.index if c else None,
             STAGE: ctx.stage, "level": level, SHA256: digest, ROLE: role,
             INPUTS: dict(run.inputs.get(key, {})),  # as at the export: later reads add to the entity's
             "members": out.attrs.get(SENSEPIPE_MEMBERS), "members_missing": out.attrs.get(SENSEPIPE_MEMBERS_MISSING)}
    run.rec.data[WRITTEN].append(entry)
    if replaced:
        run.rec.data[REPLACED].append(replaced)
    run.result.exports.append(Export(path, entry[KEY] or "run", ctx.stage, level, digest))
    return path


def _checked(run: Run, ctx: RunContext, path: Path, role: str) -> dict[str, Any] | None:
    """The checks of every write; the file replaced, if one is, as the protocol lists it."""
    plan, c = run.plan, run.current
    error_context = dict(stage=ctx.stage, key=c.entity_key if c else None, step=c.spec.key if c else None)
    why = None
    if paths.inside(path, plan.roots) is None:
        why = f"{path} lies outside the output folder; allow writing there with --allow-write DIR"
    elif path in run.written:
        why = f"{path} is written already in this run, for {run.writers[path]}"
    elif path in run.read or (path in plan.reserved and path not in plan.produced) or \
            path.is_relative_to(plan.output_dir / PROTOCOL_FOLDER) or path == plan.output_dir / LATEST_PROTOCOL:
        why = f"{path} is {plan.reserved.get(path, 'a file this run reads')}; no step may write it"
    replaced = None
    if why is None and path.exists():
        own = sources.ownership(plan.records, path, target=str(plan.target.file), pipeline=str(plan.pipeline.path),
                                key=c.key if c else "", role=role)
        if own is not None and not plan.options.allow_delete:
            why = f"{path} exists and is not sensepipe's own: {own}; use a fresh --out, or --allow-delete"
        replaced = {PATH: str(path), SHA256: paths.sha256(path), "foreign": own}
    if why:
        raise StepError(why, **error_context)
    return replaced


def _provenance(run: Run, ctx: RunContext, ds: xr.Dataset, level: str) -> xr.Dataset:
    """*ds* with the history line of the export and the attributes sensepipe writes itself."""
    plan, c = run.plan, run.current
    now = protocol.now()
    line = history.line(c, run.current_values, ctx.notes) if c else ""
    attrs = {PROCESSING_LEVEL: level, DATE_MODIFIED: protocol.stamp(now),
             SENSEPIPE_VERSION: __version__, SENSEPIPE_RUN_ID: run.rec.run_id,
             SENSEPIPE_DOMAIN: plan.domain.name,
             SENSEPIPE_PIPELINE: f"{plan.pipeline.name} sha256:{plan.pipeline.sha256}",
             SENSEPIPE_STAGE: ctx.stage}
    if DATE_CREATED not in ds.attrs:  # an aggregate is a dataset of its own
        attrs[DATE_CREATED] = attrs[DATE_MODIFIED]
    return history.append(ds, line).assign_attrs(attrs)


def _coverage(out: xr.Dataset) -> xr.Dataset:
    """``time_coverage_start``, ``_end`` and ``_duration`` from the times (their bounds, if they have them).

    Start and end keep their fractions of a second. A ``time_coverage_resolution`` stays
    while there are two times or more, as the step that set it left it.
    """
    import numpy as np
    import pandas as pd

    if TIME in out.variables and out[TIME].dtype.kind == "M":
        bounds = out[TIME].attrs.get(BOUNDS)
        times = out[bounds if bounds in out.variables else TIME].values.astype("datetime64[ns]").ravel()
        times = times[~np.isnat(times)]
        if times.size:
            _, code = time_unit(times)
            start, end = (np.datetime_as_string(t, unit=code) + "Z" for t in (times.min(), times.max()))
            out = out.assign_attrs({TIME_COVERAGE_START: start, TIME_COVERAGE_END: end,
                                    TIME_COVERAGE_DURATION: pd.Timedelta(times.max() - times.min()).isoformat()})
        if np.count_nonzero(~np.isnat(out[TIME].values.astype("datetime64[ns]"))) < 2:
            out.attrs.pop(TIME_COVERAGE_RESOLUTION, None)
    return out


def _extent(out: xr.Dataset) -> xr.Dataset:
    """``geospatial_*`` from the coordinates whose ``standard_name`` is latitude, longitude, depth or height.

    Each takes the finite values of every such coordinate (their bounds, if they have
    them); the vertical one is depth if there is one, else height, and needs one unit.
    An extent without such a coordinate stays as the dataset has it.
    """
    import numpy as np

    found: dict[str, list[tuple[dict[str, Any], np.ndarray]]] = {}
    for coord in out.coords.values():
        name = coord.attrs.get(STANDARD_NAME)
        if name in ("latitude", "longitude", "depth", "height") and coord.dtype.kind in "iuf":
            bounds = coord.attrs.get(BOUNDS)
            values = np.asarray((out[bounds] if bounds in out.variables else coord).values, dtype=float).ravel()
            found.setdefault(name, []).append((coord.attrs, values[np.isfinite(values)]))

    def limits(name: str) -> tuple[float, float] | None:
        values = np.concatenate([values for _, values in found.get(name, [])] or [np.empty(0)])
        return (float(values.min()), float(values.max())) if values.size else None

    attrs: dict[str, Any] = {}
    for name, short in (("latitude", "lat"), ("longitude", "lon")):
        if extent := limits(name):
            attrs[f"{GEOSPATIAL}{short}_min"], attrs[f"{GEOSPATIAL}{short}_max"] = extent
    name = "depth" if "depth" in found else "height"
    units = {own.get(UNITS) for own, _ in found.get(name, [])}
    positive = {own.get(POSITIVE) for own, _ in found.get(name, [])}
    if (extent := limits(name)) and len(units) == 1 and None not in units:
        vertical = GEOSPATIAL + "vertical_"
        attrs.update({vertical + "min": extent[0], vertical + "max": extent[1], vertical + UNITS: units.pop(),
                      vertical + POSITIVE: positive.pop() if len(positive) == 1 and None not in positive
                      else "down" if name == "depth" else "up"})
    return out.assign_attrs(attrs)


def clean(run: Run, ctx: RunContext) -> list[Path]:
    """Remove what the plan listed, each file checked again: unchanged, and not read by this run."""
    c, removed = run.current, []
    if c is None or c.spec.key != plans.CLEAN or c.spec.provider != store.BUILT_IN:
        raise StepError("only the built-in clean_output_dir removes files", stage=ctx.stage)
    for path, (run_id, digest) in run.plan.removals.items():
        if not path.is_file():
            continue
        if path.resolve() != path or path in run.read or paths.sha256(path) != digest:
            ctx.note(f"kept {path.name}: it changed, moved or was read since the plan")
            continue
        path.unlink()
        run.rec.data[REMOVED].append({PATH: str(path), SHA256: digest, RUN_ID: run_id})
        run.result.removed.append(path)
        removed.append(path)
    return removed

# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Run ids and the processing protocol.

One protocol per run, all kept: ``processing/<run id>.protocol.json`` in the output
folder, and ``processing.protocol.json``, a copy of the latest. It is written with the
status ``running`` at the start and with ``complete``, ``partial``, ``stopped`` or
``interrupted`` at the end. A protocol still ``running`` marks a crash: it is never a
source, and it vouches for no file. One writer per output folder at a time.
"""

from __future__ import annotations

import logging
import secrets
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..constants import (CHECKPOINTS, DEFINITIONS, DOMAIN, EXCLUDED, FAILURES, INDEX, INHERITED_INPUTS, INPUTS, KEY,
                         KEYS, LATEST_PROTOCOL, PATH, PROTOCOL_FOLDER, PROTOCOL_VERSION, READ, REMOVED, REPLACED,
                         RUN_ID, SCOPES, SEQUENCE, SETTINGS, SHA256, STAGES, STAGE_INDEX, STARTED, STATUS, TARGET, WHY,
                         WRITTEN, RunStatus)
from .._version import __version__
from ..planning.plan import Plan
from ..planning.sources import VERSION, records
from ..registry import store
from . import writes

log = logging.getLogger(__name__)


def now() -> datetime:
    return datetime.now(timezone.utc)


def stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


class Record:
    """The protocol of one run, written at its start and its end."""

    def __init__(self, output_dir: Path, data: dict[str, Any], path: Path):
        self.output_dir, self.data, self.path = output_dir, data, path

    @classmethod
    def start(cls, output_dir: Path, header: Mapping[str, Any]) -> Record:
        """A new run id, created exclusively (a collision is retried), and the protocol `running`."""
        started = now()
        # Runs are ordered by this number, not by the clock: two runs may start in one second.
        sequence = max((data.get(SEQUENCE, 0) for data in records(output_dir)), default=0) + 1
        for _ in range(100):
            run_id = f"{started:%Y%m%dT%H%M%SZ}-{secrets.token_hex(2)}"
            data = {PROTOCOL_VERSION: VERSION, RUN_ID: run_id, SEQUENCE: sequence, STATUS: RunStatus.RUNNING,
                    STARTED: stamp(started), "finished": None, **header,
                    "entities": {}, "steps": [], READ: [], WRITTEN: [], REMOVED: [], REPLACED: [],
                    FAILURES: [], "skips": [], "notes": []}
            path = output_dir / PROTOCOL_FOLDER / f"{run_id}.protocol.json"
            if writes.create_exclusive(path, data):
                record = cls(output_dir, data, path)
                writes.write_json(output_dir / LATEST_PROTOCOL, data)
                return record
        raise RuntimeError("no free run id")  # pragma: no cover - 65 536 ids per second

    @property
    def run_id(self) -> str:
        return self.data[RUN_ID]

    def finish(self, status: RunStatus) -> None:
        """Write the final protocol; a failed write is logged and never hides the run's own error."""
        self.data[STATUS], self.data["finished"] = status, stamp(now())
        try:
            writes.write_json(self.path, self.data)
            writes.write_json(self.output_dir / LATEST_PROTOCOL, self.data)
        except OSError as error:
            log.error("the processing protocol could not be written: %s", error)
            raise


def header(plan: Plan) -> dict[str, Any]:
    """What the protocol records about the run before it starts."""
    used = {c.spec.key: c.spec.provider for c in plan.calls()}
    return {
        "command": plan.options.command,
        "versions": {"sensepipe": __version__, "python": sys.version.split()[0]},
        "processors": {key: provider + (" (unpinned)" if provider == store.SESSION else "")
                       for key, provider in sorted(used.items())},
        "registry_notes": list(store.REGISTRY.notes),
        DOMAIN: {"name": plan.domain.name, SCOPES: [s.name for s in plan.domain.scopes],
                 "source": str(plan.domain.source) if plan.domain.source else None},
        TARGET: {PATH: str(plan.target.file), KEY: plan.target.label},
        KEYS: [entity.label for entity in plan.target.walk()],
        DEFINITIONS: plan.definitions,
        "pipeline": {PATH: str(plan.pipeline.path), "name": plan.pipeline.name, SHA256: plan.pipeline.sha256},
        "permissions": {"output_dir": str(plan.output_dir), "output_from": plan.output_from,
                        "allow_write": [str(root) for root in plan.roots[1:]],
                        "allow_delete": plan.options.allow_delete},
        "policy": {"on_error": plan.on_error},
        STAGES: [{INDEX: s.stage.index, "title": s.stage.title, "skipped": s.skipped,
                  SETTINGS: plan.settings.get(s.stage.index)} for s in plan.stages],
        "source_run": plan.source[RUN_ID] if plan.source else None,
        EXCLUDED: [{KEY: key, WHY: why, STAGE_INDEX: plan.excluded_at.get(key, 0)}
                   for key, why in plan.excluded.items()],
        INPUTS: {}, CHECKPOINTS: [],
        # The inputs of the runs this one continues: every later continuation checks them too.
        INHERITED_INPUTS: {**plan.source.get(INHERITED_INPUTS, {}), **plan.source.get(INPUTS, {})}
        if plan.source else {},
    }

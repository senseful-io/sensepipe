# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The protocols of earlier runs: which files are sensepipe's own, and the run a restart continues.

A protocol still ``running`` marks a crash: it is never a source, and it vouches for
no file. :mod:`sensepipe.execution.protocol` writes the protocols.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..constants import (CHECKPOINTS, KEY, LATEST_PROTOCOL, PATH, PROTOCOL_FOLDER, PROTOCOL_VERSION, ROLE, RUN_ID,
                         SEQUENCE, SHA256, STARTED, STATUS, TARGET, WRITTEN, RunStatus)
from ..model import paths

log = logging.getLogger(__name__)
#: The version of the protocol that this engine writes and reads.
VERSION = 1
FINAL = (RunStatus.COMPLETE, RunStatus.PARTIAL, RunStatus.STOPPED, RunStatus.INTERRUPTED)
SOURCES = (RunStatus.COMPLETE, RunStatus.PARTIAL)
RUN_ID_FORM = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{4}")


def control_paths(output_dir: Path) -> tuple[Path, Path]:
    """The engine's own paths in an output folder; no step may write them."""
    return output_dir / LATEST_PROTOCOL, output_dir / PROTOCOL_FOLDER


def control_problem(output_dir: Path) -> str | None:
    """Why a run may not write its protocol into *output_dir*, or None.

    The output folder and its ``processing`` folder are absent or folders (no link that
    leads elsewhere), and ``processing.protocol.json`` is absent or a copy of a protocol
    in that folder: a run replaces nothing else.
    """
    latest, folder = control_paths(output_dir)
    if output_dir.exists() and not output_dir.is_dir():
        return f"the output folder {output_dir} is a file"
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        return f"{folder} is {'a link' if folder.is_symlink() else 'no folder'}: the protocols are kept in a folder there"
    if not (latest.exists() or latest.is_symlink()):
        return None
    try:
        data = json.loads(latest.read_text(encoding="utf-8")) if latest.is_file() and not latest.is_symlink() else None
        run_id = data.get(RUN_ID) if isinstance(data, dict) else None
        record = folder / f"{run_id}.protocol.json" if isinstance(run_id, str) and RUN_ID_FORM.fullmatch(run_id) else None
        kept = json.loads(record.read_text(encoding="utf-8")) if record is not None else None
    except (OSError, ValueError):
        kept = None
    # A copy, or the start copy of a run whose final write stopped before the copy was replaced.
    if isinstance(kept, dict) and (kept == data or data.get(STATUS) == RunStatus.RUNNING and all(
            kept.get(name) == data.get(name) for name in (RUN_ID, SEQUENCE, STARTED))):
        return None
    return (f"{latest} is no copy of a protocol in {folder}, and a run would replace it: move it away, "
            "or use a fresh --out")


def records(output_dir: Path) -> list[dict[str, Any]]:
    """The readable protocols of an output folder, oldest first (by their sequence number)."""
    found = []
    for path in sorted((output_dir / PROTOCOL_FOLDER).glob("*.protocol.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.warning("ignoring an unreadable protocol: %s", path)
            continue
        if isinstance(data, dict) and isinstance(data.get(RUN_ID), str):
            found.append(data)
    return sorted(found, key=lambda data: (data.get(SEQUENCE) if isinstance(data.get(SEQUENCE), int) else 0,
                                           data[RUN_ID]))


def owner(found: list[dict[str, Any]], path: Path) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The latest finalized protocol that lists *path* as written, and its entry."""
    for data in reversed(found):
        if data.get(STATUS) not in FINAL:
            continue
        for entry in data.get(WRITTEN, ()):
            if entry.get(PATH) == str(path):
                return data, entry
    return None


def ownership(found: list[dict[str, Any]], path: Path, *, target: str, pipeline: str, key: str,
              role: str) -> str | None:
    """None if *path* is sensepipe's own for this write, else why it is foreign.

    Own: the latest finalized protocol for the path names the same target, pipeline,
    entity and product role, and the file's bytes still match its digest.
    """
    entry = owner(found, path)
    if entry is None:
        crashed = [data[RUN_ID] for data in found if data.get(STATUS) == RunStatus.RUNNING]
        return "no finalized protocol of this output folder lists it" + (
            f" (run {', '.join(crashed)} never finished: a crash leaves its files unvouched)" if crashed else "")
    data, written = entry
    expected = {TARGET: target, "pipeline": pipeline}
    for name, value in expected.items():
        if data.get(name, {}).get(PATH) != value:
            return f"run {data[RUN_ID]} wrote it for another {name} ({data.get(name, {}).get(PATH)})"
    if written.get(KEY) != key or written.get(ROLE) != role:
        return f"run {data[RUN_ID]} wrote it for {written.get(KEY)} ({written.get(ROLE)})"
    if paths.sha256(path) != written.get(SHA256):
        return f"it changed since run {data[RUN_ID]} wrote it"
    return None


def source(found: list[dict[str, Any]], run_id: str | None) -> tuple[dict[str, Any] | None, str | None]:
    """The run a restart continues: the one named, or the latest finished one; or why there is none."""
    if run_id is not None:
        data = next((data for data in found if data[RUN_ID] == run_id), None)
        if data is None:
            return None, f"no protocol of run {run_id} in this output folder"
        if data.get(STATUS) not in SOURCES:
            return None, f"run {run_id} ended {data.get(STATUS)!r}: only a complete or partial run is a source"
    else:
        data = next((data for data in reversed(found) if data.get(STATUS) in SOURCES), None)
        if data is None:
            return None, "no complete or partial run in this output folder"
    if data.get(PROTOCOL_VERSION) != VERSION:
        return None, f"run {data[RUN_ID]} has protocol version {data.get(PROTOCOL_VERSION)}"
    return data, None


def checkpoints(data: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The files a source run vouches for, by path: those it wrote and those it inherited."""
    found = {entry[PATH]: {**entry, RUN_ID: entry.get(RUN_ID, data[RUN_ID])}
             for entry in data.get(CHECKPOINTS, ())}
    for entry in data.get(WRITTEN, ()):
        found[entry[PATH]] = {**entry, RUN_ID: data[RUN_ID]}
    return found

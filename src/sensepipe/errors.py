# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The errors sensepipe raises, and the problems ``validate`` reports.

Errors about the caller's input derive from :class:`SensePipeError`. Its
``exit_code`` is the command line's: 2 when nothing ran (invalid input), 1 when
a run stopped.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


from .constants import Severity


@dataclass(frozen=True)
class Problem:
    """One problem that ``validate`` or ``plan`` found; all are reported at once.

    ``str(problem)`` is the line the command line prints: the severity, the file and the
    place in it, the entity, the stage, the step and the message.

    Attributes
    ----------
    severity : str
        ``"error"`` or ``"warning"``.
    message : str
        What is wrong, and where it can, how to put it right.
    file : pathlib.Path or None
        The file.
    location : str or None
        The place in the file, such as ``"pipeline[2].apply[1]"``.
    key : str or None
        The entity, by key, such as ``"N1/S2/T-7"``.
    stage : str or None
        The stage's title.
    step : str or None
        The processor's key.
    blocks_run : bool
        A warning that matters only for running: ``run`` refuses it.
    """

    severity: Severity
    message: str
    file: Path | None = None
    location: str | None = None  # e.g. "pipeline[2].apply[1].params.freq"
    key: str | None = None  # the entity, e.g. "N1/S2/T-7"
    stage: str | None = None
    step: str | None = None
    blocks_run: bool = False  # a warning that only matters for running: ``run`` refuses it

    def __str__(self) -> str:
        where = [str(self.file) + (f":{self.location}" if self.location else "")] if self.file else []
        where += [part for part in (self.key, self.stage and f"stage {self.stage!r}", self.step) if part]
        prefix = " · ".join(where)
        return f"{self.severity}: {prefix + ': ' if prefix else ''}{self.message}"


class SensePipeError(Exception):
    """The base of the errors that SensePipe raises about the caller's input.

    ``exit_code`` is the command line's: 2 when nothing ran, 1 when a run stopped.
    """

    exit_code = 2


class InvalidInput(SensePipeError):
    """The files, the plan or the options are invalid; nothing ran.

    ``problems`` holds every problem found, as ``validate`` returns them; the message lists
    the errors among them.
    """

    def __init__(self, problems: Iterable[Problem]):
        self.problems = list(problems)
        errors = [problem for problem in self.problems if problem.severity == Severity.ERROR]
        super().__init__("\n".join(str(problem) for problem in errors) or "invalid input")


class ParameterError(SensePipeError):
    """A parameter does not fit the processor's signature: it is unknown, missing or of the wrong type."""


class PluginError(SensePipeError):
    """A plugin cannot be registered or loaded, such as a plugin file that fails or a key that is taken."""


class StepError(SensePipeError):
    """A step failed during a run, and the run stopped (exit code 1).

    ``stage``, ``key`` and ``step`` say where; ``result`` holds the run's result once the
    processing protocol is written.
    """

    exit_code = 1

    def __init__(self, message: str, *, stage: str | None = None, key: str | None = None,
                 step: str | None = None):
        self.stage, self.key, self.step, self.message = stage, key, step, message
        self.result: Any = None
        where = " · ".join(part for part in (key, stage and f"stage {stage!r}", step) if part)
        super().__init__(f"{where}: {message}" if where else message)

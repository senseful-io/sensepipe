# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""What processors and callers share with the engine: kinds, paths, the context and results.

Nothing here imports a data library at run time, so ``import sensepipe`` stays cheap.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Protocol

from .constants import RunStatus

if TYPE_CHECKING:
    import xarray as xr


class DatasetList(dict):  # dict[str, xr.Dataset]
    """The datasets of a step on a list: an ordered mapping of member ids to datasets.

    A step on a list receives the members of a platform or a collection that have data, in
    the order of the definition file. A step that returns a list returns exactly these keys,
    so that each result goes back to its member.
    """


class ProcInput(Enum):
    """What a processor receives, inferred from its first positional parameter.

    ``DATASET``, for a parameter hinted ``xarray.Dataset`` or without a hint: one dataset;
    the step is skipped where there is no data. ``DATASET_LIST``, for ``DatasetList``: the
    members of a list that have data. ``CONTEXT_ONLY``, for no positional parameter or
    ``xarray.Dataset | None``: the step runs also without data.
    """

    CONTEXT_ONLY = auto()  # no positional parameter, or `xr.Dataset | None`: runs also without data
    DATASET = auto()  # `xr.Dataset` (or no hint): skipped where there is no data
    DATASET_LIST = auto()  # `DatasetList`: the list's members that have data


class ProcOutput(Enum):
    """What a processor returns, inferred from its return hint; each result is checked against it.

    ``DATASET``, for ``xarray.Dataset`` or no hint; ``DATASET_LIST``, for ``DatasetList``;
    ``SIDE_EFFECT``, for ``None``: the data passes through unchanged.
    """

    SIDE_EFFECT = auto()  # `-> None`: the data passes through
    DATASET = auto()  # `-> xr.Dataset` (or no hint)
    DATASET_LIST = auto()  # `-> DatasetList`


class SkipStep(Exception):  # noqa: N818 - the name says what the processor does
    """Raised by a processor that does not apply to its data, such as a variable it lacks.

    The run logs the message, notes it in the history of the dataset and goes on with the
    data as it was.
    """


class RunOnly(str):
    """A message of a processor's ``check`` about what only running needs, such as a reader.

    ``validate`` and ``plan`` report it as a warning, so that a plan can be checked where
    the run's dependencies are missing; ``run`` refuses it before anything is written.
    """

    __slots__ = ()


class FileRole(Enum):
    READS = "reads"
    WRITES = "writes"
    OPTIONS = "options"  # a reader's options: its ``*_file`` values name files the step reads


#: A parameter that names a file the step reads: the plan shows it, reserves it against
#: writes and, in a restart, checks it against the source run. Relative paths resolve
#: against the folder of the file that gave the value, or against the call's ``base``.
InputPath = Annotated[Path, FileRole.READS]

#: A parameter that names a file the step writes: the plan shows it and checks it like
#: every write (inside the allowed folders, once per run, never over a file the run reads).
OutputPath = Annotated[Path, FileRole.WRITES]

#: A reader's options, a mapping passed on to the reader: a value whose key ends in
#: ``_file`` names a file the step reads, resolved and checked like an ``InputPath``.
#: Only these mappings follow the convention; elsewhere ``InputPath`` declares a file.
ReaderOptions = Annotated[dict[str, Any], FileRole.OPTIONS]


class _Hooks(Protocol):
    def input(self, ctx: RunContext, path: str | Path) -> Path: ...
    def export(self, ctx: RunContext, ds: xr.Dataset, path: str | Path, level: str) -> Path: ...
    def clean(self, ctx: RunContext) -> list[Path]: ...


@dataclass
class RunContext:
    """What a processor sees besides its data and parameters, as a keyword-only ``ctx``.

    Attributes
    ----------
    run_id : str
        The run's id.
    stage : str
        The stage's title.
    scope : str
        The scope name of the current entity, or ``"run"`` in a stage that runs once.
    entity : Entity or None
        The current entity: for a step on a list member, the member; None in a stage that
        runs once.
    domain : Domain
        The run's domain.
    defaults : dict
        The pipeline's defaults, after the call's ``output_dir`` and ``defaults``.
    output_dir : pathlib.Path
        The output folder.
    log : logging.Logger
        The run's logger.
    element, platform, collection : Entity or None
        The current entity or its ancestor at that generic scope.
    """

    run_id: str
    stage: str  # the stage's title
    scope: str  # "run" or the scope of the current entity (domain name)
    entity: Any  # the current Entity (for a step on a list member: the member); None in run stages
    domain: Any  # the Domain
    defaults: Mapping[str, Any]  # pipeline defaults after --out / --set
    output_dir: Path
    log: logging.Logger
    notes: list[str] = field(default_factory=list)
    hooks: _Hooks | None = field(default=None, repr=False)

    def at(self, scope: str) -> Any:
        """Return the current entity or its ancestor at a scope.

        Parameters
        ----------
        scope : str
            A scope name of the domain, or a generic name: element, platform, collection.

        Returns
        -------
        Entity or None
            The entity; None in a stage that runs once.
        """
        return self.entity.at(scope, self.domain) if self.entity is not None else None

    @property
    def element(self) -> Any:
        """The current entity or its ancestor at the generic scope element."""
        return self.at("element")

    @property
    def platform(self) -> Any:
        """The current entity or its ancestor at the generic scope platform."""
        return self.at("platform")

    @property
    def collection(self) -> Any:
        """The current entity or its ancestor at the generic scope collection."""
        return self.at("collection")

    @property
    def children_scope(self) -> str:
        """The scope name of the current entity's children; LookupError if it has none."""
        if self.entity is None or self.entity.level == 0:
            raise LookupError("the current entity has no children")
        return self.domain.scopes[self.entity.level - 1].name

    def child(self, key: str) -> Any:
        """Return the child entity behind a key of a ``DatasetList``.

        Parameters
        ----------
        key : str
            The member's id.

        Returns
        -------
        Entity
            The member.

        Raises
        ------
        KeyError
            If the current entity has no child of that id.
        """
        for child in self.entity.children if self.entity is not None else ():
            if child.id == key:
                return child
        raise KeyError(key)

    def note(self, text: str) -> None:
        """Add a sentence to this step's line in the dataset's ``history``.

        Parameters
        ----------
        text : str
            The sentence.
        """
        self.notes.append(text)

    def input(self, path: str | Path) -> Path:
        """Resolve, check and record a file that the step reads.

        A relative path counts from the folder of the current entity's definition file. The
        file is checked as every input of the run is, and recorded with its SHA-256 in the
        processing protocol. A parameter hinted ``InputPath`` is checked so already; ``input``
        serves files that a processor finds itself.

        Parameters
        ----------
        path : str or os.PathLike
            The file.

        Returns
        -------
        pathlib.Path
            The resolved path.

        Raises
        ------
        StepError
            If the file does not exist, or is a file of this pipeline that the run cannot vouch
            for.
        """
        if self.hooks is None:
            return Path(path)
        return self.hooks.input(self, path)

    def export(self, ds: xr.Dataset, path: str | Path, *, level: str) -> Path:
        """Write a dataset as ``export_nc`` does.

        The file is checked as every write of the run is, written atomically with the
        provenance attributes, and recorded with its SHA-256.

        Parameters
        ----------
        ds : xarray.Dataset
            The data to write.
        path : str or os.PathLike
            The file to write.
        level : str
            The processing level, such as ``"L2"``.

        Returns
        -------
        pathlib.Path
            The file written.

        Raises
        ------
        RuntimeError
            If there is no run, as for a context from ``context()``.
        """
        if self.hooks is None:
            raise RuntimeError("export needs a run: call the processor from a pipeline or sp.run")
        return self.hooks.export(self, ds, path, level)

    def clean(self) -> list[Path]:
        """Remove the files that the plan listed for ``clean_output_dir``.

        Returns
        -------
        list of pathlib.Path
            The files removed.

        Raises
        ------
        RuntimeError
            If there is no run, as for a context from ``context()``.
        """
        if self.hooks is None:
            raise RuntimeError("clean needs a run: call the processor from a pipeline or sp.run")
        return self.hooks.clean(self)


@dataclass(frozen=True)
class Export:
    """A file that a run wrote.

    Attributes
    ----------
    path : pathlib.Path
        The file.
    key : str
        The entity it was written for, by key, or ``"run"``.
    stage : str
        The stage's title.
    level : str
        The processing level.
    sha256 : str
        The file's SHA-256.
    """

    path: Path
    key: str  # the entity
    stage: str
    level: str
    sha256: str


@dataclass(frozen=True)
class Failure:
    """A step that failed in a run.

    Attributes
    ----------
    stage : str
        The stage's title.
    key : str or None
        The entity, by key; None for the run's preparation or a stage that runs once.
    step : str or None
        The processor's key.
    error : str
        The message.
    """

    stage: str
    key: str | None  # None: the run's preparation or a run stage
    step: str | None
    error: str


@dataclass
class RunResult:
    """What a run did.

    Attributes
    ----------
    run_id : str
        The run's id.
    status : str
        ``"complete"``, or ``"partial"`` where failures were recorded and the run went on.
        The result of a ``StepError`` has ``"stopped"``, and a run that was interrupted
        records ``"interrupted"``.
    started : datetime.datetime
        When the run started.
    exports : list of Export
        The files written.
    failures : list of Failure
        The steps that failed.
    skips : list of str
        What was skipped, by key, with the reason.
    removed : list of pathlib.Path
        The files that ``clean_output_dir`` removed.
    protocol : pathlib.Path or None
        The processing protocol, ``processing/<run id>.protocol.json`` in the output folder.
    exit_code : int
        The exit code of the command line: 0 for a complete run, else 1.
    """

    run_id: str
    status: RunStatus
    started: datetime
    exports: list[Export] = field(default_factory=list)
    failures: list[Failure] = field(default_factory=list)
    skips: list[str] = field(default_factory=list)  # what was skipped, by key, with the reason
    removed: list[Path] = field(default_factory=list)  # by clean_output_dir (--allow-delete)
    protocol: Path | None = None  # processing/<run id>.protocol.json in the output folder

    @property
    def exit_code(self) -> int:
        """The exit code of the command line: 0 for a complete run, else 1."""
        return 0 if self.status == RunStatus.COMPLETE else 1

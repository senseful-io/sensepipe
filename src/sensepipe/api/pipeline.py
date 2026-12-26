# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Running, validating and planning a pipeline for a target, with the caller's options.

The three take the same options, keyword-only, and check them alike before any plugin
loads (`sensepipe.planning.plan.checked`):

- ``output_dir``: the output folder (``--out``); ``domain``: a registered domain or a domain
  file, when the pipeline names none (``--domain``).
- ``stages``: the stages to run, as text such as ``"2-3"`` or a list of numbers
  (``--stages``); ``from_run``: the run whose checkpoints a restart continues (``--from-run``).
- ``defaults``: a mapping that overrides the pipeline's ``defaults`` (``--set``).
- ``plugins``: one plugin file or several (``--plugin``).
- ``keep_going``: record a failed step and go on with the other entities (``--keep-going``).
- ``allow_write``: one folder or several outside the output folder that the run may write
  to (``--allow-write``); ``allow_delete``: let cleaning delete files (``--allow-delete``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..contracts import RunResult
from ..errors import Problem
from ..execution.run import execute
from ..planning.builder import build
from ..planning.plan import Options, Plan

_NAMES = tuple(set(Options.__dataclass_fields__) - {"command"})


def _given(scope: Mapping[str, Any]) -> dict[str, Any]:
    return {name: scope[name] for name in _NAMES}


def run(target: str | Path, pipeline: str | Path, *, output_dir: str | Path | None = None,
        domain: str | Path | None = None, stages: str | Sequence[int] | None = None,
        from_run: str | None = None, defaults: Mapping[str, Any] | None = None,
        plugins: str | Path | Sequence[str | Path] = (), keep_going: bool | None = None,
        allow_write: str | Path | Sequence[str | Path] = (), allow_delete: bool = False) -> RunResult:
    """Run a pipeline for a target, as its plan says.

    The target is a platform or a collection file. ``run`` checks the options, loads the
    plugins and plans the run as ``plan`` does, and refuses to start if the plan has an
    error. It then runs each stage for its entities, writes the products and the processing
    protocol into the output folder, and returns what the run did.

    Parameters
    ----------
    target : str or os.PathLike
        The platform or collection file: what was measured.
    pipeline : str or os.PathLike
        The pipeline file, or the name of a pipeline that a plugin registered, such as
        ``"mylab:standard"``.
    output_dir : str or os.PathLike, optional
        The output folder (``--out``). Without it, the pipeline's ``defaults.output_dir``,
        which must lie in the pipeline file's folder.
    domain : str or os.PathLike, optional
        A registered domain or a domain file, for a pipeline that names none (``--domain``).
        Without either, the generic scope names element, platform and collection apply.
    stages : str or list of int, optional
        The stages to run, by position, such as ``"2-3"`` or ``[2, 3]`` (``--stages``), as a
        range without gaps. A range that starts after the first stage continues an earlier
        run in the output folder.
    from_run : str, optional
        The id of the run that a restart with ``stages`` continues (``--from-run``); by
        default the latest finished run in the output folder.
    defaults : dict, optional
        Values over the pipeline's ``defaults``, by key (``--set KEY=VALUE``).
    plugins : str, os.PathLike or list of them, optional
        Plugin files to load for this call (``--plugin``).
    keep_going : bool, optional
        Record a failed step and go on with the other entities (``--keep-going``). Without
        it, the pipeline's ``policy.on_error`` decides: ``fail`` by default, or ``continue``.
    allow_write : str, os.PathLike or list of them, optional
        Folders outside the output folder that the run may write into (``--allow-write``).
    allow_delete : bool, default False
        Let the run replace files that are not SensePipe's own, and remove SensePipe's own
        files of earlier runs (``--allow-delete``).

    Returns
    -------
    RunResult
        The run id, the status, the files written, the failures recorded and the processing
        protocol. The status is ``complete``, or ``partial`` where failures were recorded and
        the run went on.

    Raises
    ------
    InvalidInput
        If an option, a file or the plan is invalid; nothing ran.
    StepError
        If a step failed and the run stopped; its ``result`` holds the run's result.

    Examples
    --------
    ```python
    import sensepipe as sp
    result = sp.run("network.yaml", "pipeline.yaml", output_dir="out")
    result = sp.run("network.yaml", "pipeline.yaml", output_dir="out", stages="2-3")
    result = sp.run("network.yaml", "pipeline.yaml", output_dir="out", keep_going=True,
                    defaults={"freq": "30min"})
    ```
    """
    command = f"sensepipe.run({str(target)!r}, {str(pipeline)!r})"
    return execute(build(target, pipeline, _given(locals()), command=command))


def validate(target: str | Path, pipeline: str | Path, *, output_dir: str | Path | None = None,
             domain: str | Path | None = None, stages: str | Sequence[int] | None = None,
             from_run: str | None = None, defaults: Mapping[str, Any] | None = None,
             plugins: str | Path | Sequence[str | Path] = (), keep_going: bool | None = None,
             allow_write: str | Path | Sequence[str | Path] = (), allow_delete: bool = False) -> list[Problem]:
    """Check a pipeline and its files without running processing steps.

    ``validate`` plans the run as ``run`` would: it reads the definition files and the
    pipeline, loads the plugins and checks the files that the steps read and write, but
    calls no processor. Each problem names its file, the place in it, the entity, the
    stage and the step. A missing file or a bad option comes back as a problem; an error
    can stop the checks that depend on it.

    Parameters
    ----------
    target, pipeline : str or os.PathLike
        As for ``run``.
    output_dir, domain, stages, from_run, defaults, plugins, keep_going, allow_write, allow_delete
        The options of ``run``, with the same meaning and defaults.

    Returns
    -------
    list of Problem
        The errors and warnings found; empty when there is none.

    Examples
    --------
    ```python
    problems = sp.validate("examples/stations/S01/station.yaml", "examples/stations/pipeline.yaml",
                           output_dir="out/stations")
    for problem in problems:
        print(problem.severity, problem.file, problem.location, problem.message)
    errors = [problem for problem in problems if problem.severity == "error"]
    ```
    """
    return build(target, pipeline, _given(locals())).problems


def plan(target: str | Path, pipeline: str | Path, *, output_dir: str | Path | None = None,
         domain: str | Path | None = None, stages: str | Sequence[int] | None = None,
         from_run: str | None = None, defaults: Mapping[str, Any] | None = None,
         plugins: str | Path | Sequence[str | Path] = (), keep_going: bool | None = None,
         allow_write: str | Path | Sequence[str | Path] = (), allow_delete: bool = False) -> Plan:
    """Plan a run without running it: each stage, its entities and their steps.

    The plan is what ``run`` would do: the parameters of each step for each entity, and
    the files each step reads and writes. ``str(plan)`` is what ``sensepipe plan`` prints.
    Planning reads the definition files and the pipeline and loads the plugins, but calls
    no processor. A missing file or a bad option comes back as a problem in ``problems``,
    and ``run`` refuses a plan with errors.

    Parameters
    ----------
    target, pipeline : str or os.PathLike
        As for ``run``.
    output_dir, domain, stages, from_run, defaults, plugins, keep_going, allow_write, allow_delete
        The options of ``run``, with the same meaning and defaults.

    Returns
    -------
    Plan
        The plan, with the errors and warnings found in ``problems`` and the errors alone
        in ``errors``.

    Examples
    --------
    ```python
    plan = sp.plan("examples/stations/S01/station.yaml", "examples/stations/pipeline.yaml",
                   output_dir="out/stations")
    print(plan)
    for problem in plan.errors:
        print(problem.file, problem.location, problem.message)
    ```
    """
    return build(target, pipeline, _given(locals()))

# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""One processor applied outside a pipeline, and the context for it."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..constants import GENERIC_SCOPES
from ..contracts import DatasetList, ProcOutput, RunContext
from ..errors import StepError
from ..execution.inputs import frozen
from ..model.domain import registered as registered_domains
from ..model.tree import Entity
from ..registry import plugins, store


def apply(processor: Any, data: Any = None, /, *, ctx: RunContext | None = None, **params: Any) -> Any:
    """Apply one processor outside a pipeline, with its parameters checked as in a pipeline.

    The processor receives read-only views of the data, as in a run, and its result is
    checked against its return hint. Errors of the processor itself are raised as they are.

    Parameters
    ----------
    processor : str or function
        A processor's key, such as ``"grid_time"``, or the decorated function.
    data : xarray.Dataset, DatasetList or dict, optional
        The data the processor receives; a dict of datasets becomes a ``DatasetList``.
    ctx : RunContext, optional
        The context, for a processor that reads ``ctx``; by default one from ``context()``.
    **params
        The processor's parameters, as a pipeline gives them under ``params:``.

    Returns
    -------
    xarray.Dataset or DatasetList
        The processor's result; for a processor that returns nothing, the data it received.

    Raises
    ------
    PluginError
        If no processor has that key.
    ParameterError
        If a parameter is unknown, missing or of the wrong type.
    StepError
        If the result does not fit the processor's return hint.

    Examples
    --------
    ```python
    checked = sp.apply("qc_gross_range", ds,
                       variables={"temperature": {"suspect": [-2.0, 30.0], "fail": [-2.5, 35.0]}})
    hourly = sp.apply("grid_time", checked, freq="1h")
    ```
    """
    plugins.available()
    spec = store.spec_of(processor)
    values = spec.check(params)
    if spec.wants_ctx:
        values["ctx"] = ctx if ctx is not None else context()
    args = [] if spec.data is None else [None if data is None else
                                         (DatasetList((k, frozen(v)) for k, v in data.items())
                                          if isinstance(data, dict) else frozen(data))]
    result = spec.func(*args, **values)
    if why := spec.wrong_result(data, result):
        raise StepError(why, step=spec.key)
    if spec.output_kind == ProcOutput.SIDE_EFFECT:
        return data
    return DatasetList(result) if spec.output_kind == ProcOutput.DATASET_LIST else result


def context(**scopes: Mapping[str, Any]) -> RunContext:
    """Make a context for calling a processor that reads ``ctx`` outside a pipeline.

    Each keyword names a scope, by the scope name of a registered domain or by a generic
    name (element, platform, collection), with the attributes of its entity. The first
    registered domain that knows every name given is used.

    Parameters
    ----------
    **scopes : dict
        The attributes of each entity, by scope name; ``id`` names the entity.

    Returns
    -------
    RunContext
        A context whose entity is the lowest scope given, with the higher ones as its
        ancestors.

    Raises
    ------
    ValueError
        If no registered domain has every scope named.

    Examples
    --------
    ```python
    ctx = sp.context(platform={"id": "P1", "latitude": 54.2}, element={"id": "T1"})
    ds = sp.apply("read_raw", ctx=ctx, path="T1.csv")
    ```
    """
    candidates = list(registered_domains().values())
    domain = next((d for d in candidates if all(d.knows(name) for name in scopes)), None)
    if domain is None:
        raise ValueError(f"no registered domain has the scopes {', '.join(scopes)} (generic: {', '.join(GENERIC_SCOPES)})")
    entity = None
    for level in range(len(domain.scopes) - 1, -1, -1):
        name = next((n for n in scopes if domain.level(n) == level), None)
        if name is None:
            continue
        attrs = dict(scopes[name])
        scope = domain.scopes[level]
        ident = str(attrs.get(scope.id_key, attrs.get("id", scope.name)))
        key = (*entity.key, ident) if entity else (ident,)
        attrs |= {"id": ident, "key": "/".join(key), "dir": str(Path.cwd())}
        child = Entity(level, scope.name, ident, key, attrs, {}, Path.cwd(), Path.cwd(), entity)
        if entity is not None:
            entity.children = (child,)
        entity = child
    return RunContext("session", "session", entity.scope if entity else "run", entity, domain, {}, Path.cwd(),
                      logging.getLogger("sensepipe.session"))

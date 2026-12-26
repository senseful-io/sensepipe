# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``@processor`` and ``@loader``: a function registered under a key, returned unchanged."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..contracts import ProcInput, ProcOutput
from .spec import make_spec
from .store import REGISTRY


def processor(key: str, /, *, input_kind: ProcInput | None = None, output_kind: ProcOutput | None = None,
              attrs: Mapping[str, str] | None = None,
              check: Callable[[Mapping[str, Any]], list[str]] | None = None) -> Callable[[Any], Any]:
    """Mark a function as a processor and register it under a key.

    The function's first positional parameter takes the data: an ``xarray.Dataset``, a
    ``DatasetList`` for a step on a list, or none for a step without data. Its other
    parameters are the processor's parameters, checked against their type hints before
    anything runs, and a keyword-only ``ctx`` receives the ``RunContext``. The return hint
    says what the result is: a Dataset, a DatasetList, or ``None`` for a step whose data
    passes through. The function is returned unchanged and can still be called as it is.

    Parameters
    ----------
    key : str
        Lower-case words joined by dots. A plugin's key carries the plugin's prefix, such as
        ``"mylab.offset"``; keys without a prefix belong to the built-ins.
    input_kind : ProcInput, optional
        What the step receives, in place of what the first parameter's hint says.
    output_kind : ProcOutput, optional
        What the step returns, in place of what the return hint says.
    attrs : dict, optional
        Entity attributes that supply a parameter the step does not set, as
        ``{parameter: attribute}``: ``{"path": "raw"}`` takes ``path`` from the current
        entity's ``raw``.
    check : function, optional
        ``check(values)`` gets the checked parameters of each call when ``validate`` and
        ``plan`` run, and returns a list of messages about what is wrong; it reads no data.
        A message that is a ``RunOnly`` is a warning that only ``run`` refuses.

    Returns
    -------
    function
        The decorator, which registers the function and returns it unchanged.

    Raises
    ------
    PluginError
        If the key is not valid or is taken, or the signature cannot be checked: ``*args``,
        ``**kwargs``, a positional ``ctx``, or a type hint that cannot be validated.

    Examples
    --------
    ```python
    import xarray as xr
    from sensepipe import processor

    @processor("mylab.offset")
    def offset(ds: xr.Dataset, variable: str, value: float) -> xr.Dataset:
        return ds.assign({variable: ds[variable] + value})
    ```
    """

    def register(func: Any) -> Any:
        spec = make_spec(key, func, input_kind, output_kind, attrs, check)
        REGISTRY.add(spec)
        func.__sensepipe_processor__ = spec
        return func

    return register


def loader(key: str, /, *, sniff: Callable[[Path], bool] | None = None) -> Callable[[Any], Any]:
    """Mark a function that reads a definition file of a format of its own.

    The function takes the file's path and the domain, and returns the target's entity with
    its members. A target file that the loader's ``sniff`` accepts is read by the loader, in
    place of being read as YAML or JSON.

    Parameters
    ----------
    key : str
        The loader's name.
    sniff : function, optional
        ``sniff(path)`` returns whether the loader reads the file. Without it, the loader is
        never chosen.

    Returns
    -------
    function
        The decorator, which registers the function and returns it unchanged.
    """

    def register(func: Any) -> Any:
        REGISTRY.add_loader(key, func, sniff)
        return func

    return register

# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""What ``@processor`` records about a function, read from its signature.

A processor is a plain function; its signature is the contract: the first positional
parameter is the data, every other parameter except ``ctx`` is a parameter, validated
against its type hint. Bare keys are the built-ins'; every other key has a prefix.
"""

from __future__ import annotations

import difflib
import inspect
import re
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..contracts import DatasetList, FileRole, ProcInput, ProcOutput
from ..errors import ParameterError, PluginError
from .store import BUILT_IN, REGISTRY, SESSION

KEY = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*")


@dataclass(frozen=True)
class ProcessorSpec:
    """What ``@processor`` records about a function (attached as ``__sensepipe_processor__``)."""

    key: str
    func: Callable[..., Any]
    params: Any  # a closed Pydantic model built from the parameters and their type hints
    wants_ctx: bool
    input_kind: ProcInput
    output_kind: ProcOutput
    provider: str  # "built-in", "session", "file <path> sha256 <digest>" or "package <name> <version>"
    data: str | None  # the name of the data parameter
    files: Mapping[str, FileRole] = field(default_factory=dict)  # parameters that name files
    paths: frozenset[str] = frozenset()  # parameters that hold paths (files and folders)
    attrs: Mapping[str, str] = field(default_factory=dict)  # parameter → entity attribute that supplies it
    plan_check: Callable[[Mapping[str, Any]], list[str]] | None = None  # what the plan can check without data

    @property
    def origin(self) -> str:
        return f"{self.func.__module__}:{self.func.__qualname__}"

    @property
    def defaults(self) -> dict[str, Any]:
        return {name: info.default for name, info in self.params.model_fields.items() if not info.is_required()}

    def wrong_result(self, data: Any, result: Any) -> str | None:
        """What is wrong with *result* for the data the processor received, or None.

        A dataset processor returns an ``xr.Dataset``, a list processor exactly the keys it
        received, each with an ``xr.Dataset``, and a processor without a result None.
        """
        import xarray as xr

        if self.output_kind == ProcOutput.SIDE_EFFECT:
            return None if result is None else f"returned {type(result).__name__}, but {self.key} declares no result (-> None)"
        if self.output_kind == ProcOutput.DATASET_LIST:
            if not isinstance(result, dict) or list(result) != list(data or {}):  # a Dataset is a Mapping too
                got = list(result) if isinstance(result, dict) else type(result).__name__
                return f"returned {got}, but a list step returns exactly the keys it received: {list(data or {})}"
            wrong = [f"{key} ({type(value).__name__})" for key, value in result.items() if not isinstance(value, xr.Dataset)]
            return f"returned no dataset for {', '.join(wrong)}: a list step returns a dataset for each key" if wrong else None
        if not isinstance(result, xr.Dataset):
            return f"returned {type(result).__name__}, but {self.key} declares a dataset"
        return None

    def check_call(self, values: Mapping[str, Any]) -> None:
        """The processor's own check of resolved values (``check=``); raises ParameterError with what it found."""
        found = [str(message) for message in self.plan_check(values)] if self.plan_check is not None else []
        if found:
            raise ParameterError(f"{self.key}: " + "; ".join(found))

    def check(self, values: Mapping[str, Any], deferred: Sequence[str] = ()) -> dict[str, Any]:
        """The parameters validated against the signature; raises ParameterError naming each problem.

        Values named in *deferred* are not known yet: the others are checked one by one.
        """
        fields = self.params.model_fields
        unknown = [name for name in values if name not in fields]
        if unknown:
            messages = []
            for name in unknown:
                close = difflib.get_close_matches(name, list(fields), 1)
                messages.append(f"`{name}` is not a parameter of {self.key}" +
                                (f"; the closest match is `{close[0]}`" if close else
                                 f" (parameters: {', '.join(fields) or 'none'})"))
            raise ParameterError("; ".join(messages))
        from pydantic import TypeAdapter, ValidationError

        if deferred:
            missing = [n for n, info in fields.items() if info.is_required() and n not in values]
            if missing:
                raise ParameterError(f"{self.key}: `{missing[0]}` is required")
            for name, value in values.items():
                if name not in deferred:
                    try:
                        TypeAdapter(fields[name].annotation).validate_python(value)
                    except ValidationError as error:
                        raise ParameterError(f"{self.key}: `{name}` {error.errors()[0]['msg']}") from None
            return dict(values)
        try:
            model = self.params.model_validate(dict(values))
        except ValidationError as error:
            raise ParameterError("; ".join(
                f"{self.key}: `{'.'.join(map(str, item['loc']))}` {item['msg'][0].lower()}{item['msg'][1:]}"
                for item in error.errors())) from None
        return {name: getattr(model, name) for name in fields}


def _provider(func: Callable[..., Any]) -> str:
    if func.__module__.startswith("sensepipe.processors"):
        return BUILT_IN
    return REGISTRY.providers[-1] if REGISTRY.providers else SESSION


def _is(hint: Any, name: str) -> bool:
    return getattr(hint, "__name__", None) == name and str(getattr(hint, "__module__", "")).startswith("xarray")


def _members(hint: Any) -> tuple[Any, ...]:
    origin = typing.get_origin(hint)
    if origin is typing.Union or (hasattr(types, "UnionType") and origin is types.UnionType):
        return typing.get_args(hint)
    return (hint,)


def _role(hint: Any) -> FileRole | None:
    for member in _members(hint):
        if typing.get_origin(member) is typing.Annotated:
            return next((meta for meta in member.__metadata__ if isinstance(meta, FileRole)), None)
    return None


def _is_path(hint: Any) -> bool:
    for member in _members(hint):
        if typing.get_origin(member) is typing.Annotated:
            member = typing.get_args(member)[0]
        if member is Path:
            return True
    return False


def _kinds(data: inspect.Parameter | None, hints: dict[str, Any], returns: Any) -> tuple[ProcInput, ProcOutput]:
    if data is None:
        input_kind = ProcInput.CONTEXT_ONLY
    else:
        hint = hints.get(data.name, Any)
        members = _members(hint)
        if hint is DatasetList:
            input_kind = ProcInput.DATASET_LIST
        elif type(None) in members and any(_is(member, "Dataset") for member in members):
            input_kind = ProcInput.CONTEXT_ONLY
        else:
            input_kind = ProcInput.DATASET
    if returns is DatasetList:
        output_kind = ProcOutput.DATASET_LIST
    elif returns is None or returns is type(None):
        output_kind = ProcOutput.SIDE_EFFECT
    else:
        output_kind = ProcOutput.DATASET
    return input_kind, output_kind


def make_spec(key: str, func: Callable[..., Any], input_kind: ProcInput | None = None,
              output_kind: ProcOutput | None = None, attrs: Mapping[str, str] | None = None,
              check: Callable[[Mapping[str, Any]], list[str]] | None = None) -> ProcessorSpec:
    name = f"{func.__module__}.{func.__qualname__}"
    if not isinstance(key, str) or not KEY.fullmatch(key):
        raise PluginError(f"{key!r} ({name}) is not a processor key: lower-case words joined by dots, as mylab.offset")
    if "." not in key and not func.__module__.startswith("sensepipe.processors"):
        raise PluginError(f"{key} ({name}): keys without a prefix are reserved for the built-ins; write my.{key}")
    try:
        signature = inspect.signature(func)
        hints = typing.get_type_hints(func, include_extras=True)
    except (TypeError, ValueError, NameError) as error:
        raise PluginError(f"{key} ({name}): the signature cannot be read: {error}") from None
    parameters = list(signature.parameters.values())
    if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in parameters):
        raise PluginError(f"{key} ({name}): *args and **kwargs are not allowed; the parameters are the signature's")
    positional = [p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    data = positional[0] if positional else None
    if any(p.name == "ctx" and p.kind != p.KEYWORD_ONLY for p in parameters):
        raise PluginError(f"{key} ({name}): ctx must be keyword-only (def f(ds, *, ctx))")
    returns = hints.get("return", signature.return_annotation)
    kinds = _kinds(data, hints, Any if returns is inspect.Signature.empty else returns)
    from pydantic import ConfigDict, create_model

    fields: dict[str, Any] = {}
    for parameter in parameters:
        if parameter is data or parameter.name == "ctx":
            continue
        default = ... if parameter.default is inspect.Parameter.empty else parameter.default
        fields[parameter.name] = (hints.get(parameter.name, Any), default)
    config = ConfigDict(extra="forbid", arbitrary_types_allowed=True, protected_namespaces=())
    try:
        model = create_model(f"Params of {key}", __config__=config, **fields)
    except Exception as error:  # pydantic refuses a hint it cannot validate
        raise PluginError(f"{key} ({name}): its parameters cannot be validated: {error}") from None
    unknown = set(attrs or {}) - set(fields)
    if unknown:
        raise PluginError(f"{key} ({name}): attrs names no parameter: {', '.join(sorted(unknown))}")
    return ProcessorSpec(
        key, func, model, any(p.name == "ctx" for p in parameters), input_kind or kinds[0], output_kind or kinds[1],
        _provider(func), data.name if data else None,
        {n: role for n in fields if (role := _role(hints.get(n))) is not None},
        frozenset(n for n in fields if _is_path(hints.get(n))), dict(attrs or {}), check)



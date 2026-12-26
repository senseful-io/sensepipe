# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""SensePipe runs reproducible sensor data pipelines that can produce Level-1 to Level-4 data products.

SensePipe is an independent development of the Senseful I/O open-source
initiative, licensed under the Apache License 2.0.

Importing ``sensepipe`` loads no data library and no plugin; the public names load on
first use. ``dir(sensepipe)`` lists them, and type checkers see them through the
imports under ``TYPE_CHECKING``, which do not run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._version import __version__, get_version

if TYPE_CHECKING:
    from . import contracts as contracts
    from . import errors as errors
    from .api.pipeline import plan as plan
    from .api.pipeline import run as run
    from .api.pipeline import validate as validate
    from .api.session import apply as apply
    from .api.session import context as context
    from .contracts import DatasetList as DatasetList
    from .contracts import Export as Export
    from .contracts import Failure as Failure
    from .contracts import InputPath as InputPath
    from .contracts import OutputPath as OutputPath
    from .contracts import ProcInput as ProcInput
    from .contracts import ReaderOptions as ReaderOptions
    from .contracts import ProcOutput as ProcOutput
    from .contracts import RunContext as RunContext
    from .contracts import RunOnly as RunOnly
    from .contracts import RunResult as RunResult
    from .contracts import SkipStep as SkipStep
    from .errors import InvalidInput as InvalidInput
    from .errors import ParameterError as ParameterError
    from .errors import PluginError as PluginError
    from .errors import Problem as Problem
    from .errors import SensePipeError as SensePipeError
    from .errors import StepError as StepError
    from .model.domain import register_domain as register_domain
    from .model.pipeline import register_pipeline as register_pipeline
    from .model.pipeline import schema as schema
    from .model.profile import read_profile as read_profile
    from .planning.plan import Plan as Plan
    from .registry.decorators import loader as loader
    from .registry.decorators import processor as processor
    from .registry.plugins import load_plugin as load_plugin

_LAZY = {
    "run": "sensepipe.api.pipeline",
    "validate": "sensepipe.api.pipeline",
    "plan": "sensepipe.api.pipeline",
    "apply": "sensepipe.api.session",
    "context": "sensepipe.api.session",
    "processor": "sensepipe.registry.decorators",
    "loader": "sensepipe.registry.decorators",
    "load_plugin": "sensepipe.registry.plugins",
    "register_domain": "sensepipe.model.domain",
    "register_pipeline": "sensepipe.model.pipeline",
    "schema": "sensepipe.model.pipeline",
    "read_profile": "sensepipe.model.profile",
    "Plan": "sensepipe.planning.plan",
    "DatasetList": "sensepipe.contracts",
    "RunContext": "sensepipe.contracts",
    "SkipStep": "sensepipe.contracts",
    "RunOnly": "sensepipe.contracts",
    "ProcInput": "sensepipe.contracts",
    "ProcOutput": "sensepipe.contracts",
    "InputPath": "sensepipe.contracts",
    "OutputPath": "sensepipe.contracts",
    "ReaderOptions": "sensepipe.contracts",
    "RunResult": "sensepipe.contracts",
    "Export": "sensepipe.contracts",
    "Failure": "sensepipe.contracts",
    "Problem": "sensepipe.errors",
    "SensePipeError": "sensepipe.errors",
    "InvalidInput": "sensepipe.errors",
    "ParameterError": "sensepipe.errors",
    "PluginError": "sensepipe.errors",
    "StepError": "sensepipe.errors",
}

_MODULES = ("contracts", "errors")

__all__ = ["__version__", "get_version", *_LAZY]


def __getattr__(name: str) -> Any:
    if name in _LAZY or name in _MODULES:
        from importlib import import_module

        if name in _MODULES:
            return import_module(f"sensepipe.{name}")
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'sensepipe' has no attribute '{name}'")


def __dir__() -> list[str]:
    """The public names: those in ``__all__`` and the modules ``contracts`` and ``errors``."""
    return sorted([*__all__, *_MODULES])

# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The registry: the processors and loaders registered, by whom, and one run's snapshot of it."""

from __future__ import annotations

import difflib
import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import PluginError

if TYPE_CHECKING:
    from .spec import ProcessorSpec

log = logging.getLogger(__name__)
BUILT_IN = "built-in"
SESSION = "session"


@dataclass
class PluginStatus:
    name: str  # the entry point's name
    module: str
    distribution: str
    version: str
    error: str | None = None
    loaded: bool = False
    skipped: list[str] = field(default_factory=list)  # other providers of this name, not imported

    @property
    def provider(self) -> str:
        return f"package {self.distribution} {self.version} ({self.module})"


def owner(provider: str) -> str:
    """Who registers, whatever version: ``file <path>`` for a plugin file, ``package <name>`` for a package."""
    if provider.startswith("file "):
        return provider.rsplit(" sha256 ", 1)[0]
    if provider.startswith("package "):
        return " ".join(provider.split()[:2])
    return provider


class Registry:
    def __init__(self) -> None:
        self.processors: dict[str, ProcessorSpec] = {}
        self.loaders: dict[str, tuple[Callable[..., Any], Callable[[Path], bool] | None]] = {}
        self.loader_owners: dict[str, str] = {}
        self.plugins: dict[str, PluginStatus] = {}
        self.notes: list[str] = []
        self.conflicts: dict[str, str] = {}  # key → why no function may run under it
        self.providers: list[str] = []  # who registers right now (a plugin file, a package)
        self.staged: list[list[tuple[str, Any]]] = []  # what they register, kept until their import succeeded

    @contextmanager
    def importing(self, provider: str) -> Iterator[None]:
        """One provider's import: its registrations take effect together, and only if it succeeds.

        What the same plugin file or package registered before is replaced as a whole, so
        that a key it no longer registers goes too; a failed import changes nothing.
        """
        self.providers.append(provider)
        self.staged.append([])
        try:
            yield
        except BaseException:
            self.staged.pop()
            raise
        else:
            self._commit(owner(provider), self.staged.pop())
        finally:
            self.providers.pop()

    def _commit(self, who: str, staged: list[tuple[str, Any]]) -> None:
        saved = dict(self.processors), dict(self.loaders), dict(self.loader_owners)
        for key in [key for key, spec in self.processors.items() if owner(spec.provider) == who]:
            del self.processors[key]
        for key in [key for key, by in self.loader_owners.items() if by == who]:
            del self.loaders[key], self.loader_owners[key]
        try:
            for kind, item in staged:
                if kind == "processor":
                    self._add(item)
                else:
                    self.loaders[item[0]], self.loader_owners[item[0]] = item[1], who
        except PluginError:
            self.processors, self.loaders, self.loader_owners = saved  # a conflict found stays recorded
            raise

    def add_loader(self, key: str, func: Callable[..., Any], sniff: Callable[[Path], bool] | None) -> None:
        if self.staged:
            self.staged[-1].append(("loader", (key, (func, sniff))))
        else:
            self.loaders[key] = (func, sniff)

    def add(self, spec: ProcessorSpec) -> None:
        if self.staged and spec.provider != BUILT_IN:
            self.staged[-1].append(("processor", spec))
        else:
            self._add(spec)

    def _add(self, spec: ProcessorSpec) -> None:
        known = self.processors.get(spec.key)
        if known is None or known.origin == spec.origin:
            self.processors[spec.key] = spec
            return
        installed = [s.provider.startswith("package ") for s in (known, spec)]
        if all(installed):
            message = (f"two installed plugins register {spec.key}: {known.provider} ({known.origin}) and "
                       f"{spec.provider} ({spec.origin})")
            self.conflicts[spec.key] = message
            raise PluginError(message)
        if not any(installed):
            raise PluginError(f"{spec.key} is registered already by {known.origin} ({known.provider}); "
                              f"{spec.origin} cannot register it too")
        winner, loser = (known, spec) if installed[1] else (spec, known)
        self.processors[spec.key] = winner
        note = f"{spec.key}: {winner.provider} ({winner.origin}) takes precedence over {loser.provider}"
        self.notes.append(note)
        log.info(note)


REGISTRY = Registry()


def find_loader(path: Path) -> Callable[..., Any] | None:
    for func, sniff in REGISTRY.loaders.values():
        if sniff is not None and sniff(path):
            return func
    return None


def snapshot() -> dict[str, ProcessorSpec]:
    """The registry as one run uses it; what is registered later does not change it."""
    return dict(REGISTRY.processors)


def spec_of(processor: str | Callable[..., Any], registry: Mapping[str, ProcessorSpec] | None = None) -> ProcessorSpec:
    if callable(processor):
        spec = getattr(processor, "__sensepipe_processor__", None)
        if spec is None:
            raise PluginError(f"{processor!r} is not a processor: decorate it with @processor")
        return spec
    found = (registry if registry is not None else REGISTRY.processors).get(processor)
    if found is None:
        raise PluginError(unknown_message(processor, registry if registry is not None else REGISTRY.processors))
    return found


def unknown_message(key: str, registry: Mapping[str, ProcessorSpec]) -> str:
    close = difflib.get_close_matches(key, list(registry), 1)
    failed = [s for s in REGISTRY.plugins.values() if s.error]
    message = f"no processor {key} is registered" + (f"; the closest match is {close[0]}" if close else "")
    if failed:
        message += "; plugins that failed to import: " + "; ".join(f"{s.name} ({s.error})" for s in failed)
    return message

# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The built-ins, plugin files and installed plugins (entry points)."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import logging
import sys
import traceback
from pathlib import Path

from ..constants import PLUGIN_GROUP
from ..errors import PluginError
from .store import REGISTRY, PluginStatus, owner

log = logging.getLogger(__name__)


def load_builtins() -> None:
    """Import the built-in processors, if the package is there.

    Built-in processors use the same public API as plugins.
    """
    if importlib.util.find_spec("sensepipe.processors") is not None:
        importlib.import_module("sensepipe.processors")


def load_plugin(path: str | Path) -> list[str]:
    """Run a plugin file and register what its decorators declare, as ``--plugin`` does.

    Only the caller names plugin files; a pipeline file cannot. The file's folder is not
    added to the import path. The registrations take effect once the file ran without an
    error, and loading the file again replaces them as a whole.

    Parameters
    ----------
    path : str or os.PathLike
        The Python file.

    Returns
    -------
    list of str
        The keys of the processors that the file registers.

    Raises
    ------
    PluginError
        If the file cannot be read, fails while it runs, or registers a key that is taken.

    Examples
    --------
    ```python
    sp.load_plugin("my_steps.py")
    ```
    """
    path = Path(path).resolve()
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise PluginError(f"plugin file {path}: {error.strerror or error}") from None
    module_name = f"sensepipe_plugin_{hashlib.sha256(str(path).encode()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise PluginError(f"plugin file {path} is not a Python file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        with REGISTRY.importing(f"file {path} sha256 {digest}"):
            spec.loader.exec_module(module)
    except PluginError:
        sys.modules.pop(module_name, None)
        raise
    except Exception as error:
        sys.modules.pop(module_name, None)
        raise PluginError(f"plugin file {path} failed: {type(error).__name__}: {error}") from error
    return [key for key, s in REGISTRY.processors.items() if owner(s.provider) == f"file {path}"]


def available() -> list[PluginStatus]:
    """The built-ins and the installed plugins, each imported once: how planning, ``apply`` and ``list`` find them."""
    load_builtins()
    return installed()


def installed() -> list[PluginStatus]:
    """The installed plugins (entry points of the group ``sensepipe.plugins``), imported once.

    They load sorted by distribution name, then by entry point name, so the order, the messages
    and the listing do not depend on the order of the file system. Two packages that use one
    entry point name are reported before the second is skipped: the first by distribution name
    is imported, and the registry notes which one that is.
    """
    from importlib.metadata import entry_points

    points = sorted(entry_points(group=PLUGIN_GROUP), key=lambda p: (p.dist.name if p.dist else "", p.name))
    for point in points:
        dist = point.dist
        status = PluginStatus(point.name, point.value.partition(":")[0], dist.name if dist else "?",
                              dist.version if dist else "?")
        known = REGISTRY.plugins.get(point.name)
        if known is not None:
            if status.provider != known.provider and status.provider not in known.skipped:
                known.skipped.append(status.provider)
                note = (f"plugin {point.name}: {known.provider} is used; {status.provider} has the same entry "
                        "point name and is skipped")
                REGISTRY.notes.append(note)
                log.warning(note)
            continue
        REGISTRY.plugins[point.name] = status
        try:
            with REGISTRY.importing(f"package {status.distribution} {status.version}"):
                importlib.import_module(status.module)
            status.loaded = True
        except Exception as error:
            status.error = "".join(traceback.format_exception_only(type(error), error)).strip()
            log.warning("plugin %s (%s) failed to import: %s", status.name, status.module, status.error)
    return list(REGISTRY.plugins.values())

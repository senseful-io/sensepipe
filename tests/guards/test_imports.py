# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The core imports no domain package: an allow-list of what the package may import.

``src/sensepipe`` may import the standard library, sensepipe itself and the
dependencies that ``pyproject.toml`` declares, and nothing else. The list is
read from the declarations, so the check names no package it forbids. Every
import counts: at the top of a module, inside functions, under
``TYPE_CHECKING``, and ``importlib.import_module`` or ``__import__`` with a
literal name.
"""

from __future__ import annotations

import ast
import importlib.metadata
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "sensepipe"


def normalize(name: str) -> str:
    """A distribution name as packaging compares it (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def declared_distributions() -> set[str]:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        requirements = tomllib.load(handle)["project"]["dependencies"]
    return {normalize(re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement).group(0)) for requirement in requirements}


def imported_names(source: str) -> list[tuple[int, str]]:
    """Line and top-level name of every absolute import in *source*."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name.partition(".")[0]) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module.partition(".")[0]))
        elif (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
              and isinstance(node.args[0].value, str) and not node.args[0].value.startswith(".")
              and (isinstance(node.func, ast.Name) and node.func.id in {"__import__", "import_module"}
                   or isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")):
            found.append((node.lineno, node.args[0].value.partition(".")[0]))
    return sorted(found)


def not_allowed(package: Path) -> list[str]:
    """``path:line imports name`` for every import the allow-list does not cover."""
    declared = declared_distributions()
    providers = importlib.metadata.packages_distributions()
    wrong = []
    for path in sorted(package.rglob("*.py")):
        for line, name in imported_names(path.read_text(encoding="utf-8")):
            if name == "sensepipe" or name in sys.stdlib_module_names:
                continue
            if declared & {normalize(dist) for dist in providers.get(name, [])}:
                continue
            wrong.append(f"{path.relative_to(package.parent).as_posix()}:{line} imports {name}")
    return wrong


def test_the_package_imports_only_the_standard_library_itself_and_its_declared_dependencies():
    wrong = not_allowed(PACKAGE)
    assert wrong == [], "the package imports what pyproject.toml does not declare:\n" + "\n".join(wrong)


def test_the_allow_list_fails_on_seeded_imports(tmp_path: Path):
    package = tmp_path / "sensepipe"
    package.mkdir()
    (package / "seeded.py").write_text(
        "from typing import TYPE_CHECKING\n"
        "import yaml\n"
        "from netCDF4 import Dataset\n"
        "if TYPE_CHECKING:\n"
        "    import undeclared_alpha\n"
        "def later():\n"
        "    from undeclared_beta.sub import thing\n"
        "    import importlib\n"
        "    importlib.import_module('undeclared_gamma')\n"
        "    import pytest\n",
        encoding="utf-8",
    )
    assert not_allowed(package) == [
        "sensepipe/seeded.py:5 imports undeclared_alpha",
        "sensepipe/seeded.py:7 imports undeclared_beta",
        "sensepipe/seeded.py:9 imports undeclared_gamma",
        "sensepipe/seeded.py:10 imports pytest",
    ]

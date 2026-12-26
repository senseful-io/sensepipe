# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Packaging checks that run with the normal tests: the version, a cheap import, and the public names.

``import sensepipe`` loads nothing from outside the standard library and no other
sensepipe module. Its public names, and the modules ``contracts`` and ``errors``, load
on first use; ``dir(sensepipe)`` lists exactly these, and the imports for type checkers
name the same objects as the lazy names.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import sensepipe

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from check_cheap_import import loaded_third_party  # noqa: E402


def test_version_matches_pyproject():
    with (ROOT / "pyproject.toml").open("rb") as handle:
        expected = tomllib.load(handle)["project"]["version"]
    assert sensepipe.__version__ == expected
    assert sensepipe.get_version() == expected


def test_import_sensepipe_is_cheap():
    assert loaded_third_party() == []


def test_import_sensepipe_loads_no_plugin_and_no_other_sensepipe_module():
    code = ("import sensepipe, sys; dir(sensepipe); "
            "print(' '.join(sorted(m for m in sys.modules if m.split('.')[0] == 'sensepipe')))")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    assert run.stdout.split() == ["sensepipe", "sensepipe._version"]


def test_dir_lists_the_public_names_and_nothing_else():
    assert dir(sensepipe) == sorted([*sensepipe.__all__, "contracts", "errors"])
    for name in dir(sensepipe):
        assert getattr(sensepipe, name) is not None, name


def test_contracts_and_errors_load_on_first_access_after_a_bare_import():
    code = """
import json, sys
import sensepipe
loaded = lambda: sorted(m for m in sys.modules if m.split(".")[0] == "sensepipe")
before = loaded()
try:
    raise sensepipe.errors.SensePipeError("x")
except sensepipe.errors.SensePipeError:
    caught = True
context = sensepipe.contracts.RunContext
print(json.dumps({"before": before, "after": loaded(), "caught": caught,
                  "same": sensepipe.errors is sys.modules["sensepipe.errors"]
                          and context is sys.modules["sensepipe.contracts"].RunContext}))
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    result = json.loads(run.stdout)
    assert result["before"] == ["sensepipe", "sensepipe._version"]
    assert result["after"] == ["sensepipe", "sensepipe._version", "sensepipe.constants", "sensepipe.contracts",
                               "sensepipe.errors"]
    assert result["caught"] and result["same"]


def test_type_checkers_see_each_lazy_name_from_its_module():
    tree = ast.parse((ROOT / "src" / "sensepipe" / "__init__.py").read_text(encoding="utf-8"))
    block = next(node for node in tree.body if isinstance(node, ast.If)
                 and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING")
    seen, modules = {}, set()
    for node in block.body:
        assert isinstance(node, ast.ImportFrom) and node.level == 1, ast.unparse(node)
        for alias in node.names:
            assert alias.asname == alias.name, f"re-export {alias.name} as {alias.name}"
            if node.module is None:
                modules.add(alias.name)
            else:
                seen[alias.name] = f"sensepipe.{node.module}"
    assert seen == sensepipe._LAZY
    assert modules == set(sensepipe._MODULES) == {"contracts", "errors"}

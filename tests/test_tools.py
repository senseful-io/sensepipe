# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The size report and the schema check, on small inputs with known results."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import check_schemas  # noqa: E402
import check_size  # noqa: E402

SOURCE = textwrap.dedent('''\
    # SPDX header
    """Module docstring,
    on two lines."""

    import os  # a comment after code counts as code


    def f(x):
        """Function docstring."""
        # a comment
        text = """a string
    that is not a docstring"""
        return (x +
                1)


    class C:
        """Class docstring."""

        value = 1
    ''')


def test_code_lines_leave_out_blank_lines_comments_and_docstrings():
    # import, def, text (two lines), return (two lines), class, value
    assert check_size.code_lines(SOURCE) == 8


def test_the_core_and_the_built_ins_are_counted_apart(tmp_path: Path):
    package = tmp_path / "sensepipe"
    (package / "processors").mkdir(parents=True)
    (package / "__init__.py").write_text('"""Docstring only."""\n', encoding="utf-8")
    (package / "engine.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
    (package / "processors" / "grid.py").write_text("c = 3\n", encoding="utf-8")
    assert check_size.count(package) == {"core": 2, "built-ins": 1}


def test_a_budget_exceeded_is_reported_and_does_not_fail(tmp_path: Path, monkeypatch, capsys):
    package = tmp_path / "sensepipe"
    package.mkdir()
    (package / "engine.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
    monkeypatch.setitem(check_size.BUDGETS, "core", 1)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert check_size.main(["check_size.py", str(package)]) == 0
    captured = capsys.readouterr()
    assert "core has 2 lines of code, beyond its budget of about 1: look at what to split off" in captured.err
    assert captured.out.startswith("::warning title=Size budget::core has 2 lines of code")


def _write(folder: Path, name: str, schema: object) -> None:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema) if not isinstance(schema, str) else schema, encoding="utf-8")


DIALECT = "https://json-schema.org/draft/2020-12/schema"


def test_schemas_that_resolve_offline_pass(tmp_path: Path):
    _write(tmp_path, "common.schema.json", {"$schema": DIALECT, "$defs": {"id": {"type": "string"}, "a/b": {}}})
    _write(tmp_path, "sub/pipeline.schema.json", {
        "$schema": DIALECT,
        "properties": {"id": {"$ref": "../common.schema.json#/$defs/id"},
                       "slash": {"$ref": "../common.schema.json#/$defs/a~1b"},
                       "self": {"$ref": "#/$defs/step"}, "whole": {"$ref": "../common.schema.json"}},
        "$defs": {"step": {"type": "object"}},
    })
    files, problems = check_schemas.check_folder(tmp_path)
    assert problems == [] and len(files) == 2


@pytest.mark.parametrize("schema, problem", [
    ("{not json", "not valid JSON"),
    ({"type": "object"}, "names no dialect in $schema"),
    ({"$schema": DIALECT, "items": [{"$ref": "https://example.org/x.json"}]}, "does not resolve offline"),
    ({"$schema": DIALECT, "items": {"$ref": "missing.schema.json"}}, "names no schema file of the folder"),
    ({"$schema": DIALECT, "items": {"$ref": "#/$defs/nothing"}}, "names nothing in its target"),
])
def test_each_broken_schema_is_reported(tmp_path: Path, schema, problem):
    _write(tmp_path, "file.schema.json", schema)
    files, problems = check_schemas.check_folder(tmp_path)
    assert len(problems) == 1 and problem in problems[0], problems

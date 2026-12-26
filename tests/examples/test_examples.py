# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The examples are valid and use the built-ins alone.

Every YAML file of ``examples/`` names its schema in a ``yaml-language-server``
comment and validates against it offline; ``sensepipe validate`` accepts every
example pipeline; the pipelines name built-in processors only, apart from the
notebook's, which uses its own step; ``tools/make_example_data.py`` writes the
example data byte for byte; the generic domain file has the generic domain's
scopes. What the runs of the examples write is checked by ``nox -s standalone``
(``tools/check_standalone.py``), from the wheel.
"""

from __future__ import annotations

import filecmp
import json
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from referencing import Registry, Resource

from conftest import cli
from sensepipe.model import domain as domains
from sensepipe.model import files

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
SCHEMAS = ROOT / "schemas"
NAMES_SCHEMA = re.compile(r"^# yaml-language-server: \$schema=(\S+)$", re.M)
YAML_FILES = sorted(path.relative_to(EXAMPLES).as_posix() for path in EXAMPLES.rglob("*.yaml"))
PIPELINES = {
    "moorings/pipeline.yaml": ["moorings/array.yaml", "moorings/M1/mooring.yaml", "moorings/M2/mooring.yaml"],
    "stations/pipeline.yaml": ["stations/cruise.yaml"],
    "notebook/notebook.pipeline.yaml": ["moorings/M1/mooring.yaml"],
}
OWN_STEPS = {"notebook/notebook.pipeline.yaml": {"my.offset"}}


def _registry() -> Registry:
    return Registry().with_resources(
        (path.resolve().as_uri(), Resource.from_contents(json.loads(path.read_text(encoding="utf-8"))))
        for path in SCHEMAS.rglob("*.schema.json"))


def test_the_pipelines_listed_here_are_all_of_them():
    pipelines = {name for name in YAML_FILES if name.endswith("pipeline.yaml")}
    assert pipelines == set(PIPELINES)


@pytest.mark.parametrize("name", YAML_FILES)
def test_every_example_file_names_its_schema_and_validates(name):
    path = EXAMPLES / name
    named = NAMES_SCHEMA.findall(path.read_text(encoding="utf-8"))
    assert len(named) == 1, f"{name} names no schema, or more than one"
    schema = (path.parent / named[0]).resolve()
    assert schema.is_relative_to(SCHEMAS.resolve()) and schema.is_file(), f"{name}: {named[0]}"
    validator = jsonschema.Draft202012Validator({"$ref": schema.as_uri()}, registry=_registry())
    problems = [f"{'/'.join(map(str, error.absolute_path))}: {error.message}"
                for error in validator.iter_errors(files.read(path))]
    assert problems == []


@pytest.mark.parametrize(("pipeline", "target"),
                         [(pipeline, target) for pipeline, targets in PIPELINES.items() for target in targets])
def test_sensepipe_validate_accepts_every_example_pipeline(pipeline, target):
    plugin = ["--plugin", "my_steps.py"] if pipeline in OWN_STEPS else []
    folder = (EXAMPLES / pipeline).parent
    done = cli("validate", EXAMPLES / target, EXAMPLES / pipeline, *plugin, cwd=folder)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "warning" not in done.stdout + done.stderr


def _steps(node: Any) -> Iterator[str]:
    """The processor keys a pipeline document names, in its stages and its fragments."""
    if isinstance(node, dict):
        if isinstance(node.get("id"), str):
            yield node["id"]
        for key, value in node.items():
            if key != "params":
                yield from _steps(value)
    elif isinstance(node, list):
        for item in node:
            yield from _steps(item)


@pytest.mark.parametrize("pipeline", sorted(PIPELINES))
def test_the_examples_use_the_built_ins_apart_from_the_notebooks_own_step(pipeline):
    from sensepipe.registry.plugins import load_builtins
    from sensepipe.registry.store import BUILT_IN, snapshot

    load_builtins()
    built_ins = {key for key, spec in snapshot().items() if spec.provider == BUILT_IN}
    document = files.read(EXAMPLES / pipeline)
    used = set(_steps(document["pipeline"])) | set(_steps(document.get("fragments", {})))
    assert used - built_ins == OWN_STEPS.get(pipeline, set())
    assert "plugins" not in document


def test_the_data_generator_writes_the_example_data_byte_for_byte(tmp_path):
    subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "make_example_data.py"), "--out", str(tmp_path)],
                   check=True, capture_output=True, text=True, timeout=300)
    written = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file())
    stored = sorted(path.relative_to(EXAMPLES).as_posix() for path in EXAMPLES.glob("*/data/**/*")
                    if path.is_file())
    assert written == stored
    different = [name for name in written if not filecmp.cmp(tmp_path / name, EXAMPLES / name, shallow=False)]
    assert different == []


def test_the_generic_domain_file_has_the_generic_domains_scopes():
    assert domains.load(EXAMPLES / "domains" / "generic.yaml").scopes == domains.resolve("generic").scopes

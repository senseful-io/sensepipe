# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the stored JSON Schemas in schemas/.

    python tools/check_schemas.py [schemas directory]

Every ``*.schema.json`` below the folder must parse, name the JSON Schema
dialect it uses in ``$schema``, and resolve every ``$ref`` offline: a
reference names a fragment of the same file or a file of the folder, given
relative to the referring file, and the JSON pointer after ``#`` must exist
in its target. A reference to the network fails.

The stored schemas must also equal those ``sensepipe schema --out`` writes
from the models: ``domain.schema.json``, ``pipeline.schema.json`` and
``profile.schema.json`` at the top, and one folder per domain with the schemas
of its two definition file types, ``generic/`` for the generic domain and
``<name>/`` for the domain file ``examples/domains/<name>.yaml``. A stored file that sensepipe does not write is
a problem too.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent


def references(node: Any) -> Iterator[str]:
    """Every value of a ``$ref`` key, at any depth."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "$ref" and isinstance(value, str):
                yield value
            else:
                yield from references(value)
    elif isinstance(node, list):
        for item in node:
            yield from references(item)


def resolve_pointer(document: Any, pointer: str) -> bool:
    """Whether the JSON pointer (RFC 6901) names something in *document*."""
    if pointer in ("", "/"):
        return True
    node = document
    for raw in pointer.lstrip("/").split("/"):
        token = unquote(raw).replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and token in node:
            node = node[token]
        elif isinstance(node, list) and token.isdigit() and int(token) < len(node):
            node = node[int(token)]
        else:
            return False
    return True


def check_folder(folder: Path) -> tuple[list[Path], list[str]]:
    """The schema files found and one problem for each thing that is wrong."""
    files = sorted(folder.rglob("*.schema.json"))
    loaded: dict[Path, Any] = {}
    problems = []
    for path in files:
        try:
            loaded[path] = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError) as error:
            problems.append(f"{path.relative_to(folder)}: not valid JSON: {error}")
    for path, schema in loaded.items():
        name = path.relative_to(folder).as_posix()
        if not isinstance(schema, dict) or not isinstance(schema.get("$schema"), str):
            problems.append(f"{name}: names no dialect in $schema")
            continue
        for ref in references(schema):
            parts = urlsplit(ref)
            if parts.scheme or parts.netloc:
                problems.append(f"{name}: $ref {ref} does not resolve offline")
                continue
            target = (path.parent / unquote(parts.path)).resolve() if parts.path else path
            if target not in loaded:
                problems.append(f"{name}: $ref {ref} names no schema file of the folder")
            elif not resolve_pointer(loaded[target], parts.fragment):
                problems.append(f"{name}: $ref {ref} names nothing in its target")
    return files, problems


def generated(folder: Path, domains: Path) -> tuple[dict[str, Any], list[str]]:
    """What ``sensepipe schema --out`` writes for the folders of *folder*, by relative path."""
    from sensepipe.model import domain as domain_files
    from sensepipe.model import pipeline

    expected = {**pipeline.schemas("pipeline"), **pipeline.schemas("profile")}
    problems = []
    for sub in sorted(path for path in folder.iterdir() if path.is_dir()):
        source = "generic" if sub.name == "generic" else domains / f"{sub.name}.yaml"
        if source != "generic" and not source.is_file():
            problems.append(f"{sub.name}/: no domain file {source.relative_to(ROOT) if source.is_relative_to(ROOT) else source}")
            continue
        named = domain_files.resolve(source if source == "generic" else str(source))
        for scope in named.scopes[1:]:
            for name, document in pipeline.schemas(scope.name, named).items():
                expected[f"{sub.name}/{name}"] = document
    return expected, problems


def compare(folder: Path, domains: Path | None = None) -> list[str]:
    """One problem for each stored schema that differs from, or is missing in, what sensepipe writes."""
    expected, problems = generated(folder, domains or ROOT / "examples" / "domains")
    stored = {path.relative_to(folder).as_posix(): path for path in folder.rglob("*.schema.json")}
    for name, document in sorted(expected.items()):
        if name not in stored:
            problems.append(f"{name}: missing; `sensepipe schema --out` writes it")
        elif json.loads(stored[name].read_text(encoding="utf-8")) != document:
            problems.append(f"{name}: differs from what `sensepipe schema --out` writes")
    problems += [f"{name}: sensepipe writes no such schema" for name in sorted(set(stored) - set(expected))]
    return problems


def main(argv: list[str]) -> int:
    folder = Path(argv[1]) if len(argv) > 1 else ROOT / "schemas"
    if not folder.is_dir():
        print(f"No schemas to check: {folder} does not exist.", file=sys.stderr)
        return 1
    files, problems = check_folder(folder.resolve())
    problems += compare(folder.resolve())
    for problem in problems:
        print(f"schema check: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"{len(files)} schemas in {folder} parse, resolve offline and equal what sensepipe writes.",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

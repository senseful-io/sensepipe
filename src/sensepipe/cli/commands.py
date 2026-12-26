# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""What each command does, after its arguments are parsed."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from ..constants import Severity
from ..errors import InvalidInput, Problem
from ..execution.run import execute
from ..model import domain as domains
from ..model import pipeline as pipelines
from ..planning.builder import build
from ..registry import plugins, store


def _given(args: argparse.Namespace, argv: Sequence[str]) -> dict:
    defaults = {}
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise InvalidInput([Problem(Severity.ERROR, f"--set {item!r}: write KEY=VALUE")])
        defaults[key] = value
    return dict(output_dir=args.out, domain=args.domain, stages=args.stages, from_run=args.from_run,
                defaults=defaults, plugins=args.plugin, keep_going=args.keep_going, allow_write=args.allow_write,
                allow_delete=args.allow_delete)


def dispatch(args: argparse.Namespace, argv: Sequence[str]) -> int:
    if args.command in ("run", "validate", "plan"):
        built = build(args.target, args.pipeline, _given(args, argv), command=shlex.join(["sensepipe", *argv]))
        if args.command == "plan":
            print(built)
            return 2 if built.errors else 0
        if args.command == "validate" or built.errors:
            for problem in built.problems:
                print(problem, file=sys.stderr)
            if args.command == "validate" and not built.errors:
                print(f"valid: {args.pipeline} for {args.target}", file=sys.stderr)
            return 2 if built.errors else 0
        result = execute(built)
        print(f"run {result.run_id}: {result.status} · {len(result.exports)} files written · "
              f"{len(result.failures)} failures · protocol {result.protocol}")
        for failure in result.failures:
            print(f"  failed: {failure.key or 'run'} · stage {failure.stage!r} · {failure.step}: {failure.error}")
        return result.exit_code
    if args.command == "schema":
        documents = pipelines.schemas(args.kind, args.domain)
        if args.out is None:
            print(json.dumps(documents[f"{args.kind}.schema.json"], indent=2, ensure_ascii=False))
            return 0
        folder = Path(args.out)
        folder.mkdir(parents=True, exist_ok=True)
        for name, document in documents.items():
            (folder / name).write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(folder / name)
        return 0
    return _list(args.what, args.key)


def _list(what: str, key: str | None) -> int:
    statuses = plugins.available()
    if what == "processors":
        for name, spec in sorted(store.snapshot().items()):
            if key and name != key:
                continue
            params = ", ".join(f"{n}{'' if info.is_required() else '=' + repr(info.default)}"
                               for n, info in spec.params.model_fields.items())
            print(f"{name}  {spec.input_kind.name} → {spec.output_kind.name}  ({params})  {spec.provider}")
    elif what == "domains":
        for name, domain in sorted(domains.registered().items()):
            print(f"{name}  {domain.describe()}")
    elif what == "pipelines":
        for name, path in sorted(pipelines.registered().items()):
            print(f"{name}  {path}")
    else:
        for status in statuses:
            state = f"failed: {status.error}" if status.error else "ok"
            print(f"{status.name}  {status.module}  {status.distribution} {status.version}  {state}")
            for other in status.skipped:
                print(f"{status.name}  {other}  skipped: the name is taken")
    return 0

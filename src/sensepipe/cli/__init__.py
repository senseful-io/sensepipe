# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The command line: run, validate, plan, schema and list.

Exit codes: 0 complete (or valid); 1 partial, stopped or interrupted; 2 invalid input
(usage, files, plan), nothing run.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from .._version import __version__
from ..errors import InvalidInput, SensePipeError, StepError
from .commands import dispatch


def _options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("target", help="a platform or collection file")
    parser.add_argument("pipeline", help="a pipeline file, or a pipeline a plugin registers (name:pipeline)")
    parser.add_argument("--out", metavar="DIR", help="the output folder (any folder)")
    parser.add_argument("--set", metavar="KEY=VALUE", action="append", default=[], help="set a defaults key")
    parser.add_argument("--domain", metavar="NAME|FILE", help="the domain, when the pipeline names none")
    parser.add_argument("--plugin", metavar="FILE", action="append", default=[], help="load a plugin file")
    parser.add_argument("--stages", metavar="2-3", help="the stages to run, as plan numbers them")
    parser.add_argument("--from-run", metavar="ID", help="the run a restart continues (default: the latest finished)")
    parser.add_argument("--keep-going", action="store_true", default=None, help="record a failure and go on")
    parser.add_argument("--allow-write", metavar="DIR", action="append", default=[],
                        help="also write inside DIR (repeatable)")
    parser.add_argument("--allow-delete", action="store_true",
                        help="replace files that are not sensepipe's own; let clean_output_dir remove its own")


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(prog="sensepipe", description=__doc__.splitlines()[0])
    main.add_argument("--version", action="version", version=f"sensepipe {__version__}")
    commands = main.add_subparsers(dest="command", required=True)
    for name, text in (("run", "run a pipeline for a target"),
                       ("validate", "check the pipeline and its files without running processing steps"),
                       ("plan", "show the plan: stages × entities × steps")):
        _options(commands.add_parser(name, help=text, description=text))
    schema = commands.add_parser("schema", help="write a file type's JSON Schema")
    schema.add_argument("kind", help="domain, pipeline, profile, or a scope of the domain")
    schema.add_argument("--domain", metavar="NAME|FILE", default="generic")
    schema.add_argument("--out", metavar="DIR", help="write the schema and those it refers to into DIR")
    listing = commands.add_parser("list", help="list processors, domains, pipelines or plugins")
    listing.add_argument("what", choices=["processors", "domains", "pipelines", "plugins"])
    listing.add_argument("key", nargs="?")
    return main


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        return dispatch(args, argv)
    except InvalidInput as error:
        for problem in error.problems:
            print(problem, file=sys.stderr)
        return 2
    except StepError as error:
        result = error.result
        print(f"error: {error}", file=sys.stderr)
        if result is not None:
            print(f"run {result.run_id}: stopped; protocol {result.protocol}", file=sys.stderr)
        return 1
    except SensePipeError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.exit_code
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 1

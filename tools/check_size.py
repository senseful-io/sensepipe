# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Report the lines of code of the core and of the built-in processors against their budgets.

    python tools/check_size.py [package directory]

A line of code is a line of a ``.py`` file that holds code: blank lines, comments and
statements of string literals alone, such as docstrings, do not count. The core is
everything in the package except ``processors/``; the built-ins are ``processors/``.
Past its budget, a part is due for a look at what to split off. The check is advisory:
the report says so, and in GitHub Actions also as a warning. It fails only if a file
cannot be split into Python tokens.
"""

from __future__ import annotations

import io
import os
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
#: Past these figures, the part is due for a look at what to split off; the check stays advisory.
BUDGETS = {"core": 3700, "built-ins": 1300}
#: Tokens that hold no code of their own.
LAYOUT = {tokenize.COMMENT, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING}
#: The tokens of string literals, f-strings included.
TEXT = {tokenize.STRING, *(getattr(tokenize, name) for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END",
                                                               "TSTRING_START", "TSTRING_MIDDLE", "TSTRING_END")
                          if hasattr(tokenize, name))}


def code_lines(source: str) -> int:
    """The number of lines of *source* that hold code.

    Tokens are grouped into logical lines, each ended by a NEWLINE token. A logical line
    whose tokens are string literals only, such as a docstring, holds no code; any other
    counts every line its tokens touch.
    """
    lines: set[int] = set()
    statement: list[tokenize.TokenInfo] = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
            if any(part.type not in TEXT for part in statement):
                for part in statement:
                    lines.update(range(part.start[0], part.end[0] + 1))
            statement = []
        elif token.type not in LAYOUT:
            statement.append(token)
    return len(lines)


def count(package: Path) -> dict[str, int]:
    totals = dict.fromkeys(BUDGETS, 0)
    for path in sorted(package.rglob("*.py")):
        part = "built-ins" if path.relative_to(package).parts[0] == "processors" else "core"
        totals[part] += code_lines(path.read_text(encoding="utf-8"))
    return totals


def main(argv: list[str]) -> int:
    package = Path(argv[1]) if len(argv) > 1 else ROOT / "src" / "sensepipe"
    try:
        totals = count(package)
    except (SyntaxError, tokenize.TokenError, UnicodeDecodeError) as error:
        print(f"size check: cannot read the package as Python: {error}", file=sys.stderr)
        return 1
    for part, lines in totals.items():
        budget = BUDGETS[part]
        print(f"{part}: {lines} lines of code, budget about {budget}", file=sys.stderr)
        if lines > budget:
            message = f"{part} has {lines} lines of code, beyond its budget of about {budget}: look at what to split off"
            print(f"  {message}", file=sys.stderr)
            if os.environ.get("GITHUB_ACTIONS") == "true":
                print(f"::warning title=Size budget::{message}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

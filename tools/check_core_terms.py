# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Fail if the package names a domain word.

    python tools/check_core_terms.py [package directory]

sensepipe has no domain logic, so its package, built-in processors included,
names no domain: what is specific to a domain comes from plugins. A term is
found where a word starts with it, in any case: "casts" and "Moorings" count,
"broadcast" does not, and in camelCase each capital starts a word. The SPDX
header lines are skipped. Any other allowed occurrence must be listed in
tools/core_terms_allowed.txt as ``<path relative to the package>: <exact line
text>``, so each one is visible in review.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TERMS = ("mooring", "instrument", "cast", "ctd", "salinity", "ocean", "adcp", r"sea[\s_-]?water",
         "cruise", "glider", "seabird", "sbe", "cnv", "gsw")
TERM = re.compile("|".join(TERMS), re.IGNORECASE)
HEADER = re.compile(r"^\s*#\s*SPDX-")
SUFFIXES = {".py", ".pyi", ".json", ".yaml", ".yml", ".toml", ".txt", ".csv", ".md"}
ROOT = Path(__file__).resolve().parent.parent
ALLOWED_FILE = Path(__file__).resolve().parent / "core_terms_allowed.txt"


def starts_a_word(line: str, start: int) -> bool:
    """Whether position *start* begins a word: after a non-letter, or a capital after a small letter."""
    if start == 0 or not line[start - 1].isalpha():
        return True
    return line[start].isupper() and line[start - 1].islower()


def terms_in(line: str) -> list[str]:
    """The terms found in one line, as they are written there."""
    return [match.group(0) for match in TERM.finditer(line) if starts_a_word(line, match.start())]


def load_allowed(path: Path = ALLOWED_FILE) -> set[tuple[str, str]]:
    allowed = set()
    if path.is_file():
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            relative, _, text = raw.partition(": ")
            allowed.add((relative.strip(), text.strip()))
    return allowed


def find_terms(package: Path, allowed: set[tuple[str, str]]) -> list[str]:
    findings = []
    for path in sorted(package.rglob("*")):
        if path.suffix not in SUFFIXES or not path.is_file() or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(package).as_posix()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if HEADER.match(line) or not terms_in(line) or (relative, line.strip()) in allowed:
                continue
            findings.append(f"{relative}:{number}: {line.strip()}")
    return findings


def main(argv: list[str]) -> int:
    package = Path(argv[1]) if len(argv) > 1 else ROOT / "src" / "sensepipe"
    findings = find_terms(package, load_allowed())
    if findings:
        print("The package must not name a domain:", file=sys.stderr)
        for finding in findings:
            print(f"  {finding}", file=sys.stderr)
        print(
            "Use the neutral names (element, platform, collection), move the code into a plugin, "
            f"or, if the line is neutral after all, list it in {ALLOWED_FILE.relative_to(ROOT)}.",
            file=sys.stderr,
        )
        return 1
    print(f"No domain words in {package}.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

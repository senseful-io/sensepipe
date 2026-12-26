# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Fail if ``import sensepipe`` loads a module from outside the standard library.

    python tools/check_cheap_import.py

Imports sensepipe in a fresh interpreter, as installed in the current
environment, and lists the top-level modules that the import added to
``sys.modules`` and that are neither sensepipe nor part of the standard
library. The public API loads what it needs on first use, so a bare import
stays cheap. The check is an allow-list and names no library.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

PROBE = """
import json, sys
before = set(sys.modules)
import sensepipe
added = {name.split(".", 1)[0] for name in set(sys.modules) - before}
print(json.dumps(sorted(added)))
"""


def loaded_third_party(python: str = sys.executable, pythonpath: str | None = None) -> list[str]:
    """The top-level modules from outside the standard library that ``import sensepipe`` loads."""
    env = dict(os.environ)
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    result = subprocess.run([python, "-c", PROBE], check=True, capture_output=True, text=True, env=env)
    added = json.loads(result.stdout.strip().splitlines()[-1])
    return sorted(name for name in added if name != "sensepipe" and name not in sys.stdlib_module_names)


def main() -> int:
    found = loaded_third_party()
    if found:
        print(f"'import sensepipe' loads {', '.join(found)}.", file=sys.stderr)
        print("Load them on first use, inside the functions that need them.", file=sys.stderr)
        return 1
    print("'import sensepipe' loads nothing from outside the standard library.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

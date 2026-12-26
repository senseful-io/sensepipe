# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Check an installed sensepipe wheel from outside the source tree.

    python -I tools/check_wheel.py

Run in a fresh environment that has only the wheel installed; ``nox -s
wheel`` does it from the unpacked sdist. Checks that the package imports from
the installation, not from the source tree; that its metadata states the
version, the licence and the console script; that the licence files are in
the distribution; that it holds the package's files and nothing else, no
examples and ``py.typed`` included; and that no plugin package is installed
alongside it.
"""

from __future__ import annotations

import importlib.metadata
import importlib.resources
import sys
import tomllib
from pathlib import Path

REQUIRED_LICENSE_FILES = {"LICENSE", "NOTICE", "AUTHORS"}
PLUGIN_GROUP = "sensepipe.plugins"
SOURCE = Path(__file__).resolve().parent.parent


def problems_of_the_installed_wheel() -> list[str]:
    problems = []

    import sensepipe

    source_tree = SOURCE / "src"
    package = Path(sensepipe.__file__).resolve().parent
    if package.is_relative_to(source_tree):
        problems.append("sensepipe was imported from the source tree, not from the wheel")

    distribution = importlib.metadata.distribution("sensepipe")
    with (SOURCE / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    if distribution.version != project["version"]:
        problems.append(f"version {distribution.version} differs from pyproject.toml's {project['version']}")

    expression = distribution.metadata.get("License-Expression")
    if expression != "Apache-2.0":
        problems.append(f"License-Expression is {expression!r}, expected 'Apache-2.0'")

    scripts = {entry.name: entry.value for entry in distribution.entry_points if entry.group == "console_scripts"}
    if scripts != {"sensepipe": project["scripts"]["sensepipe"]}:
        problems.append(f"the console scripts are {scripts}, expected the one of pyproject.toml")

    files = [Path(str(f)) for f in distribution.files or ()]
    shipped = {f.name for f in files if "licenses" in f.parts}
    if missing := REQUIRED_LICENSE_FILES - shipped:
        problems.append(f"licence files missing from the wheel: {', '.join(sorted(missing))}")

    if examples := sorted(str(f) for f in files if "examples" in f.parts):
        problems.append(f"the wheel holds examples: {', '.join(examples)}")

    if not importlib.resources.files("sensepipe").joinpath("py.typed").is_file():
        problems.append("py.typed is missing from the wheel")

    def tree(folder: Path) -> set[str]:
        return {p.relative_to(folder).as_posix() for p in folder.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts}

    installed, sources = tree(package), tree(source_tree / "sensepipe")
    if installed != sources:
        problems.append(f"the wheel's files differ from the source tree: only in the wheel "
                        f"{sorted(installed - sources)}, only in the source {sorted(sources - installed)}")

    plugins = sorted({entry.dist.name for entry in importlib.metadata.entry_points(group=PLUGIN_GROUP)
                      if entry.dist is not None and entry.dist.name != "sensepipe"})
    if plugins:
        problems.append(f"plugin packages are installed ({', '.join(plugins)}); "
                        "this check needs an environment with the wheel alone")
    return problems


def main() -> int:
    problems = problems_of_the_installed_wheel()
    for problem in problems:
        print(f"wheel check: {problem}", file=sys.stderr)
    if not problems:
        print("wheel check: the installed sensepipe wheel is complete", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

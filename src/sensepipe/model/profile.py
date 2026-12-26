# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The metadata profile: attributes that ``set_attrs`` sets from a file of their own.

A profile has the shape of the step's parameters, ``global_attrs`` and ``variables``,
such as a project's ACDD block or the fixed attributes of a community convention.
It is read strictly, as every file type is, and checked against :data:`SCHEMA`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..constants import Severity
from ..errors import InvalidInput, Problem
from . import files, validation

SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Metadata profile (SensePipe 0.0.1)",
    "description": "Attributes that set_attrs sets when a step names the file with file: the step's own "
                   "values override the file's. Written by `sensepipe schema profile`.",
    "type": "object",
    "additionalProperties": False,
    "minProperties": 1,
    "properties": {
        "global_attrs": {"description": "Global attributes, by name.",
                         "type": "object", "additionalProperties": {"$ref": "#/$defs/value"}},
        "variables": {"description": "Attributes per variable; a variable the dataset lacks is skipped.",
                      "type": "object",
                      "additionalProperties": {"type": "object", "additionalProperties": {"$ref": "#/$defs/value"}}},
    },
    "$defs": {
        "value": {"description": "What netCDF stores as an attribute: text, a number, a list of numbers.",
                  "anyOf": [{"type": ["string", "number"]},
                            {"type": "array", "minItems": 1, "items": {"type": "number"}}]},
    },
}


def read_profile(path: str | Path) -> dict[str, dict[str, Any]]:
    """Read and check a metadata profile, as ``set_attrs`` reads its ``file``.

    Parameters
    ----------
    path : str or os.PathLike
        The profile, a YAML or JSON file with ``global_attrs`` and ``variables``.

    Returns
    -------
    dict
        ``{"global_attrs": {...}, "variables": {name: {...}}}``.

    Raises
    ------
    InvalidInput
        If the file cannot be read, or does not fit the schema of a profile.
    """
    path = Path(path)
    try:
        data = files.read(path)
    except files.ReadError as error:
        raise InvalidInput([Problem(Severity.ERROR, str(error), path, f"line {error.line}" if error.line else None)]) from None
    problems = validation.check(data, SCHEMA, file=path)
    if problems:
        raise InvalidInput(problems)
    return {"global_attrs": dict(data.get("global_attrs", {})),
            "variables": {name: dict(values) for name, values in data.get("variables", {}).items()}}

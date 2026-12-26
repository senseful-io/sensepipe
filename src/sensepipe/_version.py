# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The version of the installed sensepipe distribution."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version


def get_version() -> str:
    """Return the version of the installed SensePipe.

    Returns
    -------
    str
        The version, such as ``"0.0.1"``, or ``"unknown"`` where the distribution is not
        installed.
    """
    try:
        return version("sensepipe")
    except PackageNotFoundError:
        return "unknown"


__version__ = get_version()

# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The built-ins called directly, without a run: notes are dropped, run-only steps refuse, choices are checked."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def note(ctx: Any, text: str) -> None:
    if ctx is not None:
        ctx.note(text)


def one_of(name: str, value: Any, allowed: Sequence[str]) -> Any:
    """*value*, if it is one of *allowed*: a direct call has no parameter check."""
    if value not in allowed:
        raise ValueError(f"{name} {value!r}: give one of {', '.join(map(repr, allowed))}")
    return value


def needed(ctx: Any, what: str) -> Any:
    if ctx is None:
        raise ValueError(f"{what} needs a context: call it in a pipeline, or with sp.apply(..., ctx=sp.context(...))")
    return ctx

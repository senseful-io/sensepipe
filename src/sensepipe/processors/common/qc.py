# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""What the QARTOD tests share: thresholds per variable, absent variables, units.

No test has default thresholds: they come from the pipeline or from ``params`` blocks,
per variable, in the variable's units. Tests flag the values as they are. A variable the
dataset lacks is an error; with ``if_absent: skip`` it is left out (a block for a whole
platform names the variables of all its elements), and the step is skipped if none is left.
"""

from __future__ import annotations

import xarray as xr
from pydantic import BaseModel, ConfigDict

from sensepipe import RunContext, SkipStep
from sensepipe.constants import UNITS

from .context import note, one_of


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    units: str | None = None


def present(ds: xr.Dataset, variables: dict[str, object], if_absent: str, ctx: RunContext | None) -> dict:
    absent = [name for name in variables if name not in ds.variables]
    if one_of("if_absent", if_absent, ("fail", "skip")) == "fail" or not absent:
        return variables
    if len(absent) == len(variables):
        raise SkipStep(f"none of {', '.join(variables)} in the dataset")
    note(ctx, f"not in the dataset, left out: {', '.join(absent)}")
    return {name: given for name, given in variables.items() if name not in absent}


def check_units(ds: xr.Dataset, name: str, given: str | None) -> None:
    if given is not None and str(ds[name].attrs.get(UNITS, "")) != given:
        raise ValueError(f"{name}: the thresholds are in {given}, the variable in "
                         f"{ds[name].attrs.get(UNITS, 'no units')}; give them in the variable's units")

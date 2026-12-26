# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``set_attrs``: global and variable attributes set, from the step and from a metadata profile."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from sensepipe import InputPath, InvalidInput, RunContext, processor, read_profile
from sensepipe.constants import ENCODING, REWRITTEN, SENSEPIPE

from .common.context import note

def _storable(value: Any, where: str) -> Any:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{where}: netCDF stores no {value!r}; write it as text")
    if isinstance(value, (str, int, float)):
        return value
    if isinstance(value, list) and value and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                 for v in value):
        return np.asarray(value)
    raise ValueError(f"{where}: {value!r} is no attribute value netCDF stores (text, a number, a list of numbers)")


def _checked(global_attrs: Mapping[str, Any] | None, variables: Mapping[str, Mapping[str, Any]] | None,
             source: str = "") -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The global and the variable attributes as netCDF stores them; *source* names a profile in messages."""
    at = f"{source}: " if source else ""
    attrs = {}
    for name, value in (global_attrs or {}).items():
        if name in REWRITTEN or name.startswith(SENSEPIPE):
            raise ValueError(f"{at}global_attrs.{name}: sensepipe writes it itself")
        attrs[name] = _storable(value, f"{at}global_attrs.{name}")
    per_variable: dict[str, dict[str, Any]] = {}
    for variable, given in (variables or {}).items():
        for key, value in given.items():
            where = f"{at}variables.{variable}.{key}"
            if key in ENCODING or key.startswith("_"):
                raise ValueError(f"{where}: {key} changes how values are read, not what they mean; convert the "
                                 "values instead")
            per_variable.setdefault(variable, {})[key] = _storable(value, where)
    return attrs, per_variable


def _plan_set_attrs(values: Mapping[str, Any]) -> list[str]:
    """What validate finds: the step's values, and the profile if it is there (a missing one stops the run)."""
    file = values.get("file")
    try:
        _checked(values.get("global_attrs"), values.get("variables"))
        if file is not None and Path(file).is_file():
            profile = read_profile(file)
            _checked(profile["global_attrs"], profile["variables"], Path(file).name)
    except InvalidInput as error:
        return [f"{Path(file).name}: {p.location + ': ' if p.location else ''}{p.message}" for p in error.problems]
    except ValueError as error:
        return [str(error)]
    return []


@processor("set_attrs", check=_plan_set_attrs)
def set_attrs(ds: xr.Dataset, global_attrs: dict[str, Any] | None = None,
              variables: dict[str, dict[str, Any]] | None = None, file: InputPath | None = None, *,
              ctx: RunContext | None = None) -> xr.Dataset:
    """Set global and variable attributes, in the step or from a metadata profile.

    The step's own values override the profile's. A variable that the step names must exist;
    one that only the profile names, and the dataset lacks, is skipped and noted.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset the step receives.
    global_attrs : dict, optional
        Global attributes, as ``{name: value}``. A value is text, a number or a list of
        numbers.
    variables : dict, optional
        Variable attributes, as ``{variable: {name: value}}``.
    file : str, optional
        A metadata profile: a YAML or JSON file with ``global_attrs`` and ``variables``. A
        relative path counts from the folder of the file that gives it.
    ctx : RunContext, optional
        Given by the run; outside a pipeline, from ``sensepipe.context``.

    Returns
    -------
    xarray.Dataset
        The dataset with the attributes set.

    Raises
    ------
    ValueError
        If a variable that the step names does not exist, an attribute is refused, or a value
        is none that netCDF stores.

    Notes
    -----
    ``set_attrs`` refuses the global attributes that SensePipe writes: ``history``,
    ``processing_level``, ``date_modified``, ``time_coverage_start``, ``time_coverage_end``,
    ``time_coverage_duration`` and every ``sensepipe_*``. It refuses the variable attributes
    that change how values are read: ``units``, ``missing_value``, ``scale_factor``,
    ``add_offset``, ``calendar``, ``dtype`` and every name that begins with an underscore,
    such as ``_FillValue``. ``validate`` checks the profile before anything runs.

    Examples
    --------
    ```yaml
    - id: set_attrs
      params:
        global_attrs: {title: "Platform {platform.id}", featureType: profile}
        variables: {temperature: {long_name: temperature, comment: "primary sensor"}}
        file: profile.yaml
    ```
    """
    missing = [name for name in (variables or {}) if name not in ds.variables]
    if missing:
        raise ValueError(f"variables.{missing[0]}: no such variable")
    attrs, per_variable, skipped = {}, {}, []
    if file is not None:
        profile = read_profile(ctx.input(file) if ctx else file)
        attrs, per_variable = _checked(profile["global_attrs"], profile["variables"], Path(file).name)
        skipped = [name for name in per_variable if name not in ds.variables]
        per_variable = {name: own for name, own in per_variable.items() if name in ds.variables}
    given, given_variables = _checked(global_attrs, variables)
    attrs |= given
    for name, own in given_variables.items():
        per_variable[name] = per_variable.get(name, {}) | own
    out = ds.assign_attrs(attrs)
    for name, own in per_variable.items():
        var = out[name].copy()
        var.attrs.update(own)
        out = out.assign({name: var}) if name in out.data_vars else out.assign_coords({name: var})
    note(ctx, f"set {len(attrs)} global and {sum(map(len, per_variable.values()))} variable attributes")
    if skipped:
        note(ctx, f"{Path(file).name} names variables the dataset lacks, skipped: {', '.join(skipped)}")
    return out

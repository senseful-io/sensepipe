# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Small synthetic datasets for the built-ins, with results known by construction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

import sensepipe as sp
from sensepipe.model.tree import Entity

CODES = np.array([1, 2, 3, 4, 9], dtype=np.int8)
FLAG = {"flag_values": CODES, "flag_meanings": "pass not_evaluated suspect fail missing",
        "standard_name": "aggregate_quality_flag"}


def minutes(values: Sequence[float]) -> np.ndarray:
    return (pd.Timestamp("2026-01-01") + pd.to_timedelta(list(values), "min")).values


def series(values: Sequence[float], at: Sequence[float] | None = None, name: str = "x",
           flags: Sequence[int] | None = None, units: str = "degC") -> xr.Dataset:
    """One variable along time (minutes since 2026-01-01), with its aggregate flag if given."""
    at = range(len(values)) if at is None else at
    ds = xr.Dataset({name: ("time", np.asarray(values, dtype=float), {"units": units})},
                    coords={"time": minutes(at)})
    return flagged(ds, name, flags) if flags is not None else ds


def flagged(ds: xr.Dataset, name: str, flags: Any) -> xr.Dataset:
    """*ds* with ``<name>_qc`` as a QARTOD aggregate flag, linked from *name*."""
    ds = ds.assign({f"{name}_qc": (ds[name].dims, np.asarray(flags, dtype=np.int8), dict(FLAG))})
    ds[name].attrs["ancillary_variables"] = f"{name}_qc"
    return ds


def stamps(values: Any) -> list[str]:
    """Times as ISO text to the second, so that results compare whatever their resolution."""
    return [str(np.datetime64(t, "s")) for t in np.asarray(values).ravel()]


def values(ds: xr.Dataset, name: str) -> list[Any]:
    """Values as a list, NaN as None, so that results compare exactly."""
    return [None if isinstance(v, float) and np.isnan(v) else v for v in ds[name].values.tolist()]


def family(children: Sequence[str], attrs: Mapping[str, Mapping[str, Any]] | None = None,
           parent: str = "P1") -> sp.RunContext:
    """A context at a platform with the given elements as its children (generic domain)."""
    ctx = sp.context(platform={"id": parent})
    entity = ctx.entity
    entity.children = tuple(
        Entity(0, ctx.domain.scopes[0].name, child, (*entity.key, child),
               {"id": child, **(attrs or {}).get(child, {})}, {}, entity.dir, entity.file, entity)
        for child in children)
    return ctx

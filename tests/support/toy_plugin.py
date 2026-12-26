# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Processors for the engine tests, loaded with ``--plugin`` like any plugin file.

When ``TOY_PLUGIN_LOG`` names a file, the plugin appends ``import`` when it is
imported and ``call <key> <entity>`` for every call, so a test can tell what ran.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import xarray as xr

from sensepipe import DatasetList, InputPath, OutputPath, ReaderOptions, RunContext, RunOnly, SkipStep, processor


def _log(text: str) -> None:
    target = os.environ.get("TOY_PLUGIN_LOG")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")


def _called(key: str, ctx: RunContext | None) -> None:
    _log(f"call {key} {ctx.entity.label if ctx is not None and ctx.entity is not None else 'run'}")


_log("import")


@processor("toy.read_csv", attrs={"path": "raw", "name": "label"})
def read_csv(*, path: InputPath, name: str | None = None, ctx: RunContext) -> xr.Dataset:
    _called("toy.read_csv", ctx)
    frame = pd.read_csv(path)
    ds = xr.Dataset({"value": ("time", frame["value"].to_numpy(dtype="float64"))},
                    coords={"time": pd.to_datetime(frame["time"]).to_numpy()})
    return ds.assign_attrs(id=ctx.entity.id, **({"name": name} if name is not None else {}))


@processor("toy.offset")
def offset(ds: xr.Dataset, value: float = 0.5, *, ctx: RunContext) -> xr.Dataset:
    _called("toy.offset", ctx)
    return ds.assign(value=ds["value"] + value)


@processor("toy.shift")
def shift(ds: xr.Dataset, by: float, *, ctx: RunContext) -> xr.Dataset:
    """``by`` has no default: a step or a params block must give it."""
    _called("toy.shift", ctx)
    return ds.assign(value=ds["value"] + by)


@processor("toy.scale")
def scale(ds: xr.Dataset, factors: ReaderOptions, *, ctx: RunContext) -> xr.Dataset:
    """``factors: {factor_file: …}``: a netCDF file whose attribute ``factor`` scales the values."""
    _called("toy.scale", ctx)
    with xr.open_dataset(factors["factor_file"], engine="netcdf4") as source:
        factor = float(source.attrs["factor"])
    return ds.assign(value=ds["value"] * factor)


@processor("toy.mutate")
def mutate(ds: xr.Dataset, *, ctx: RunContext) -> xr.Dataset:
    """Tries to change its input in place; the engine hands out read-only views."""
    _called("toy.mutate", ctx)
    ds["value"].values[0] = 99.0
    return ds


@processor("toy.fail")
def fail(ds: xr.Dataset, when: tuple[str, ...] | str = (), *, ctx: RunContext) -> xr.Dataset:
    """Fails for the entities named in ``when`` (a list, or ids joined by commas); ``*`` names all."""
    _called("toy.fail", ctx)
    when = tuple(when.split(",")) if isinstance(when, str) else when
    if ctx.entity.id in when or "*" in when:
        raise ValueError(f"toy failure for {ctx.entity.id}")
    return ds


@processor("toy.interrupt")
def interrupt(ds: xr.Dataset, when: tuple[str, ...] | str = (), *, ctx: RunContext) -> xr.Dataset:
    """Stands for Ctrl-C at the entities named in ``when`` (a list, or ids joined by commas)."""
    _called("toy.interrupt", ctx)
    when = tuple(when.split(",")) if isinstance(when, str) else when
    if ctx.entity.id in when:
        raise KeyboardInterrupt
    return ds


@processor("toy.skip")
def skip(ds: xr.Dataset, *, ctx: RunContext) -> xr.Dataset:
    _called("toy.skip", ctx)
    raise SkipStep("nothing to do here")


@processor("toy.stack")
def stack(members: DatasetList, *, ctx: RunContext) -> xr.Dataset:
    _called("toy.stack", ctx)
    name = ctx.children_scope
    ds = xr.concat(list(members.values()), dim=xr.Variable(name, list(members)), data_vars="all", coords="minimal",
                   compat="equals", join="outer")
    return ds.assign_coords({name: list(members)}).assign_attrs(id=ctx.entity.id)


@processor("toy.count")
def count(members: DatasetList, *, ctx: RunContext) -> xr.Dataset:
    """The members' series side by side, one per element: profiles of a collection."""
    _called("toy.count", ctx)
    parts = []
    for key, ds in members.items():
        names = [f"{key}/{element}" for element in ds[ds["value"].dims[0]].values] \
            if ds["value"].ndim == 2 else [key]
        values = ds["value"].values.reshape(len(names), -1)
        parts.append(xr.Dataset({"value": (("profile", "time"), values)},
                                coords={"profile": names, "time": ds["time"].values}))
    return xr.concat(parts, dim="profile").assign_attrs(id=ctx.entity.id)


@processor("toy.skip_all")
def skip_all(members: DatasetList, *, ctx: RunContext) -> xr.Dataset:
    _called("toy.skip_all", ctx)
    raise SkipStep("no member worth combining")


@processor("toy.drop_one")
def drop_one(members: DatasetList, *, ctx: RunContext) -> DatasetList:
    _called("toy.drop_one", ctx)
    return DatasetList(list(members.items())[1:])


@processor("toy.add_one")
def add_one(members: DatasetList, *, ctx: RunContext) -> DatasetList:
    _called("toy.add_one", ctx)
    return DatasetList({**members, "extra": next(iter(members.values()))})


@processor("toy.shift_all")
def shift_all(members: DatasetList, value: float = 1.0, *, ctx: RunContext) -> DatasetList:
    _called("toy.shift_all", ctx)
    return DatasetList((key, ds.assign(value=ds["value"] + value)) for key, ds in members.items())


@processor("toy.export")
def export(ds: xr.Dataset, path: OutputPath, level: str = "L1", *, ctx: RunContext) -> None:
    _called("toy.export", ctx)
    ctx.export(ds, path, level=level)


@processor("toy.read_nc")
def read_nc(*, path: InputPath, ctx: RunContext) -> xr.Dataset:
    _called("toy.read_nc", ctx)
    with xr.open_dataset(path, engine="netcdf4") as ds:
        return ds.load()


@processor("toy.note")
def note(ds: xr.Dataset | None = None, fail: bool = False, *, ctx: RunContext) -> None:
    """A step of a run stage: no data."""
    _called("toy.note", ctx)
    if fail:
        raise RuntimeError("the preparation failed")


@processor("toy.values")
def values(ds: xr.Dataset, *, ctx: RunContext) -> xr.Dataset:
    """The values as they are, noted in history: a cheap probe."""
    _called("toy.values", ctx)
    ctx.note(f"values {np.round(ds['value'].values, 3).tolist()}")
    return ds


@processor("toy.calibrate")
def calibrate(ds: xr.Dataset, calibration: dict, *, ctx: RunContext) -> xr.Dataset:
    """``calibration: {factor: …, serial: …}``: the values times the factor, the serial noted."""
    _called("toy.calibrate", ctx)
    ctx.note(f"serial {calibration.get('serial')}")
    return ds.assign(value=ds["value"] * float(calibration["factor"]))


def _plan_guarded(values: dict) -> list:
    return [RunOnly(f"word {values['word']!r} is refused when the step runs")] if values.get("word") == "refused" \
        else []


@processor("toy.guarded", check=_plan_guarded)
def guarded(ds: xr.Dataset, word: str, *, ctx: RunContext) -> xr.Dataset:
    """Refuses the word ``refused`` in its check: the plan's, or the run's once the word is known."""
    _called("toy.guarded", ctx)
    return ds.assign_attrs(word=word)


@processor("toy.lose_one")
def lose_one(members: DatasetList, *, ctx: RunContext) -> DatasetList:
    """The keys it received, but no dataset for the first one: a broken result."""
    _called("toy.lose_one", ctx)
    return DatasetList((key, None if index == 0 else ds) for index, (key, ds) in enumerate(members.items()))

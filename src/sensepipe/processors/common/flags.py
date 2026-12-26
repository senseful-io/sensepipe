# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""QARTOD flags as the built-ins write and read them.

Codes: 1 pass, 2 not evaluated, 3 suspect, 4 fail, 9 missing. Each test writes
``<var>_qc_<test>``; the aggregate ``<var>_qc`` holds the worst result, where worst
means 4 > 3 > 1 > 2 > 9. Flag variables are int8 with ``flag_values``,
``flag_meanings`` and a ``standard_name``, listed in the variable's
``ancillary_variables``. A flag column that is not such a variable (a reader's
``flag``, say) is no measurement, and no built-in computes with it. A flag read back
decoded, as floating point with NaN where it was missing, is turned back into int8
only after it checks out (:func:`normalize`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Literal

import numpy as np
import xarray as xr

from sensepipe.constants import (ANCILLARY_VARIABLES, BOUNDS, COORDINATES, FLAG_MEANINGS, FLAG_VALUES, LONG_NAME,
                                 STANDARD_NAME)

CODES = (1, 2, 3, 4, 9)
Code = Literal[1, 2, 3, 4, 9]  # a code a caller gives, as exclude_flags
PASS, NOT_EVALUATED, SUSPECT, FAIL, MISSING = CODES
MEANINGS = "pass not_evaluated suspect fail missing"
_LISTED = ", ".join(map(str, CODES))  # for messages
_CHOICES = f"{', '.join(map(str, CODES[:-1]))} or {CODES[-1]}"
AGGREGATE = "aggregate_quality_flag"
_RANK = np.zeros(256, dtype=np.int8)
for _rank, _code in enumerate((9, 2, 1, 3, 4), 1):
    _RANK[_code] = _rank
_BY_RANK = np.array([0, 9, 2, 1, 3, 4], dtype=np.int8)
_FLAG_NAME = re.compile(r"(?:^|_)(?:flags?|qc)(?:_|$)", re.IGNORECASE)


def links(ds: xr.Dataset, name: str) -> list[str]:
    return str(ds[name].attrs.get(ANCILLARY_VARIABLES, "")).split()


def is_qartod(var: xr.DataArray) -> bool:
    values = var.attrs.get(FLAG_VALUES)
    return var.dtype.kind in "iu" and values is not None and set(np.atleast_1d(values).tolist()) <= set(CODES)


def is_flag(ds: xr.Dataset, name: str) -> bool:
    """A flag column: flag attributes, a flag standard name, a flag-like name, or named as ancillary."""
    var = ds[name]
    if any(key in var.attrs for key in (FLAG_VALUES, FLAG_MEANINGS, "flag_masks")):
        return True
    if "flag" in str(var.attrs.get(STANDARD_NAME, "")) or _FLAG_NAME.search(name):
        return True
    return any(name in links(ds, other) for other in ds.data_vars if other != name)


def aggregate_of(ds: xr.Dataset, name: str) -> str | None:
    qc = f"{name}_qc"
    if qc in ds.variables and is_qartod(ds[qc]) and ds[qc].attrs.get(STANDARD_NAME) == AGGREGATE:
        return qc
    return None


def tests_of(ds: xr.Dataset, name: str) -> list[str]:
    return [other for other in links(ds, name)
            if other.startswith(f"{name}_qc_") and other in ds.variables and is_qartod(ds[other])]


def measurements(ds: xr.Dataset, names: Sequence[str] | None = None, dim: str | None = None) -> list[str]:
    """The numeric data variables that are no flags (along *dim*, if given); *names* must be among them."""
    found = [name for name, var in ds.data_vars.items()
             if var.dtype.kind in "fiu" and not is_flag(ds, str(name)) and (dim is None or dim in var.dims)]
    if names is None:
        return [str(name) for name in found]
    for name in names:
        if name not in ds.variables:
            raise ValueError(f"no variable {name!r} (variables: {', '.join(map(str, ds.data_vars))})")
        if name not in found:
            raise ValueError(f"{name} is not a measurement" + (f" along {dim}" if dim else "")
                             + ": a flag, a coordinate or not a number")
    return list(names)


def checked_codes(codes: Iterable[int], name: str = "exclude_flags") -> tuple[int, ...]:
    """Codes a caller gives (``exclude_flags``), each one of the scheme's."""
    codes = tuple(codes)
    wrong = [code for code in codes if isinstance(code, bool) or code not in CODES]
    if wrong:
        shown = ", ".join(map(repr, wrong))
        raise ValueError(f"{name}: invalid QARTOD flag{'s' if len(wrong) > 1 else ''} {shown}. Choose {_CHOICES}.")
    return codes


def _claims(var: xr.DataArray) -> bool:
    """Whether a variable declares QARTOD codes: its flag_values are among them."""
    values = var.attrs.get(FLAG_VALUES)
    return values is not None and set(np.atleast_1d(values).tolist()) <= set(CODES)


def normalize(ds: xr.Dataset) -> xr.Dataset:
    """*ds* with every QARTOD flag of a variable as int8.

    A flag decoded from netCDF as floating point, NaN where it was missing, becomes int8
    (NaN as 9) only if it lies along its variable's dimensions, holds only the codes 1, 2,
    3, 4 and 9, and has the scheme's ``flag_values`` and ``flag_meanings``; otherwise a
    ValueError names it.
    """
    out = ds
    for name in map(str, ds.data_vars):
        found = [flag for flag in [f"{name}_qc", *links(ds, name)] if flag in ds.variables]
        found += [flag for flag in flag_names(ds, name) if flag not in found]
        for flag in found:
            var = ds[flag]
            if var.dtype.kind in "iu" or not _claims(var):
                continue  # an integer flag is checked where it is read; one that declares no codes is no QARTOD flag
            values = var.values
            given = np.asarray(var.attrs.get(FLAG_VALUES, []), dtype=float).ravel().tolist()
            usable = values[~np.isnan(values)] if values.dtype.kind == "f" else values
            if values.dtype.kind != "f":
                why = f"holds {values.dtype}, not codes"
            elif set(var.dims) != set(ds[name].dims):
                why = f"lies along {', '.join(map(str, var.dims))}, and {name} along {', '.join(map(str, ds[name].dims))}"
            elif not set(np.unique(usable).tolist()) <= set(CODES):
                why = f"holds values outside the QARTOD codes ({_LISTED})"
            elif given != list(CODES) or str(var.attrs.get(FLAG_MEANINGS, "")).split() != MEANINGS.split():
                why = f"does not declare the QARTOD scheme (flag_values {list(CODES)}, flag_meanings {MEANINGS!r})"
            else:
                codes = np.where(np.isnan(values), MISSING, values).astype(np.int8)
                attrs = {**var.attrs, FLAG_VALUES: np.array(CODES, dtype=np.int8)}
                out = out.assign({flag: xr.Variable(var.dims, codes, attrs)})
                continue
            raise ValueError(f"{flag} is a flag of {name} read back decoded, and it {why}: it cannot be taken "
                             "for QARTOD flags; repair it before a built-in reads it")
    return out


def check_codes(values: np.ndarray, where: str) -> None:
    found = set(np.unique(values).tolist()) - set(CODES)
    if found:
        raise ValueError(f"{where} holds codes outside the QARTOD scheme ({_LISTED}): "
                         f"{', '.join(str(code) for code in sorted(found))}")


def worst(*arrays: np.ndarray) -> np.ndarray:
    """The worst code at each position: 4 > 3 > 1 > 2 > 9."""
    ranks = np.max([_RANK[np.asarray(a, dtype=np.int64)] for a in arrays], axis=0)
    return _BY_RANK[ranks]


def worst_along(codes: np.ndarray, mask: np.ndarray, axis: int = -1) -> np.ndarray:
    """The worst code among the positions *mask* selects, along *axis*; 9 where none is selected."""
    ranks = np.where(mask, _RANK[np.asarray(codes, dtype=np.int64)], 0).max(axis=axis)
    return np.where(ranks == 0, MISSING, _BY_RANK[ranks]).astype(np.int8)


def flag_attrs(standard_name: str, long_name: str) -> dict[str, object]:
    return {LONG_NAME: long_name, STANDARD_NAME: standard_name,
            FLAG_VALUES: np.array(CODES, dtype=np.int8), FLAG_MEANINGS: MEANINGS}


def flags_of(ds: xr.Dataset, name: str) -> np.ndarray | None:
    """The aggregate flags of *name*, checked against the scheme; None if it has none."""
    qc = aggregate_of(ds, name)
    if qc is None:
        if f"{name}_qc" in ds.variables:
            raise ValueError(f"{name}_qc is no QARTOD aggregate flag (int8, flag_values, standard_name "
                             f"{AGGREGATE}); rename it before a built-in reads or writes it")
        return None
    codes = ds[qc].transpose(*ds[name].dims).values
    check_codes(codes, qc)
    return codes


def add_test(ds: xr.Dataset, name: str, test: str, codes: np.ndarray, standard_name: str) -> xr.Dataset:
    """*ds* with ``<name>_qc_<test>`` and the aggregate ``<name>_qc`` updated; refuses names it cannot own."""
    qc, own = f"{name}_qc", f"{name}_qc_{test}"
    ds = normalize(ds)
    before = flags_of(ds, name)
    if own in ds.variables:
        raise ValueError(f"{own} exists: {test.replace('_', ' ')} ran on {name} already, and a test runs once "
                         "on a variable (a second result would disagree with the aggregate flag)")
    dims = ds[name].dims
    codes = np.asarray(codes, dtype=np.int8)
    combined = codes if before is None else worst(before, codes)
    label = ds[name].attrs.get(LONG_NAME, name)
    out = ds.assign({own: (dims, codes, flag_attrs(standard_name, f"{label} {test.replace('_', ' ')} flag")),
                     qc: (dims, combined, flag_attrs(AGGREGATE, f"{label} aggregate quality flag"))})
    return relink(out, name, [qc, *tests_of(ds, name), own])


def relink(ds: xr.Dataset, name: str, flags: Iterable[str]) -> xr.Dataset:
    """Set *name*'s ``ancillary_variables`` to *flags* (those that exist, once each), other links kept."""
    others = [link for link in links(ds, name) if not link.startswith(f"{name}_qc")]
    keep = list(dict.fromkeys(flag for flag in flags if flag in ds.variables)) + others
    var = ds[name].copy()
    var.attrs = {k: v for k, v in var.attrs.items() if k != ANCILLARY_VARIABLES}
    if keep:
        var.attrs[ANCILLARY_VARIABLES] = " ".join(keep)
    return ds.assign({name: var})


def forget(ds: xr.Dataset, names: Iterable[str]) -> xr.Dataset:
    """*ds*, which no longer holds *names*, without references to them, in attributes and encodings.

    ``ancillary_variables`` and ``coordinates`` lose the names, and a ``bounds`` that names
    one goes; every other reference stays, so that export still refuses a broken one.
    """
    gone = set(names)
    out = ds.copy()  # attributes and encodings of its own: the input's stay as they are
    for var in out.variables.values():
        for held in (var.attrs, var.encoding):
            for key in (ANCILLARY_VARIABLES, COORDINATES):
                if key in held:
                    kept = [word for word in str(held[key]).split() if word not in gone]
                    if kept:
                        held[key] = " ".join(kept)
                    else:
                        del held[key]
            if held.get(BOUNDS) in gone:
                del held[BOUNDS]
    return out


def flag_names(ds: xr.Dataset, name: str) -> list[str]:
    """``<name>_qc`` and ``<name>_qc_<test>``: the flag variables that go with *name*."""
    return [n for n in map(str, ds.variables) if n == f"{name}_qc" or n.startswith(f"{name}_qc_")]


def missing(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    return np.isnat(values) if values.dtype.kind == "M" else ~np.isfinite(values.astype(float))

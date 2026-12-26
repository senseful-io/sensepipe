# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The QARTOD built-ins agree with ioos_qc on the same inputs where both define the result."""

from __future__ import annotations

import numpy as np
import pytest
from samples import series

import sensepipe as sp

qartod = pytest.importorskip("ioos_qc.qartod")


def inputs():
    rng = np.random.default_rng(20261225)
    for _ in range(20):
        x = rng.normal(5.0, 4.0, 40)
        x[rng.integers(0, 40, 6)] += rng.choice([-30.0, 30.0], 6)
        x[rng.integers(0, 40, 3)] = np.nan
        yield x


@pytest.mark.parametrize("x", list(inputs()))
def test_gross_range_agrees(x):
    ours = sp.apply("qc_gross_range", series(x), variables={"x": {"suspect": [-5, 15], "fail": [-20, 30]}})
    theirs = qartod.gross_range_test(x, fail_span=(-20, 30), suspect_span=(-5, 15))
    assert ours["x_qc_gross_range"].values.tolist() == np.ma.filled(theirs, 9).tolist()


@pytest.mark.parametrize("x", list(inputs()))
def test_spike_agrees(x):
    ours = sp.apply("qc_spike", series(x), variables={"x": {"suspect": 8, "fail": 20}})
    theirs = qartod.spike_test(x, suspect_threshold=8, fail_threshold=20, method="average")
    assert ours["x_qc_spike"].values.tolist() == np.ma.filled(theirs, 9).tolist()

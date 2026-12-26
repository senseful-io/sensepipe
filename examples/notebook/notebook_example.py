# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

# %% [markdown]
# # SensePipe in a notebook
#
# The example reads data, applies built-in processors as functions, turns a function of its
# own into a processor and runs a pipeline that uses it. The cells are in the "percent"
# format (VS Code, Jupytext); run them, or the whole file with `python notebook_example.py`,
# from this folder (examples/notebook/).

# %%
import numpy as np
import senselib  # raw files → standardized Level-1 datasets
import xarray as xr

import sensepipe as sp
from sensepipe import processor

ds = senselib.read("../moorings/data/M1/SBE37-001.csv", format="csv")  # one instrument

# %% [markdown]
# Built-in processors are functions and can be called directly. QC first, on the native
# samples; then the sampling changes.

# %%
from sensepipe.processors import grid_time, qc_gross_range

checked = qc_gross_range(ds, variables={"temperature": {"suspect": [-1.7, 16.0], "fail": [-2.2, 24.0]}})
hourly = grid_time(checked, freq="1h")  # flagged values (3, 4) are left out
print(hourly["temperature"].values[:4], hourly["temperature_qc"].values[:4])

# %% [markdown]
# A step of one's own: write a function, try it, add `@processor`. The first argument is the
# data, the other arguments are the parameters that the pipeline sets under `params:`.
# Ids without a prefix belong to the built-ins; `my.` is the prefix of the steps made here.


# %%
@processor("my.offset")
def offset(ds: xr.Dataset, variable: str, value: float) -> xr.Dataset:
    """Add a constant offset to one variable."""
    return ds.assign({variable: ds[variable] + value})  # a new dataset; `ds` stays as it was


shifted = offset(checked, variable="temperature", value=0.5)  # the decorated function, called directly
assert np.allclose(shifted["temperature"] - checked["temperature"], 0.5)

# Running this cell again replaces the registration: same module, same function name.

# %% [markdown]
# `sp.apply` calls a processor by its id and checks the parameters as a pipeline does. A
# misspelled parameter is refused, with the closest match:

# %%
try:
    sp.apply("my.offset", checked, variable="temperature", valeu=0.5)
except sp.ParameterError as error:
    print(error)
shifted = sp.apply("my.offset", checked, variable="temperature", value=0.5)

# %% [markdown]
# The decorator registers `my.offset` for this session. The pipeline can now use it without
# installing a package. notebook.pipeline.yaml reads the instruments of mooring M1 and
# applies the step:
#
# ```yaml
#       - id: my.offset
#         params: { variable: temperature, value: 0.5 }
# ```

# %%
result = sp.run("../moorings/M1/mooring.yaml", "notebook.pipeline.yaml", output_dir="out")
print(result.status, result.run_id)  # "complete" and the run's id
for export in result.exports:  # every file written, with its entity key, stage and level
    print(export.key, export.level, export.path.name)
print(result.failures)  # empty when everything worked

# %% [markdown]
# To use the step from the command line, put the function in a file (my_steps.py) and name
# it in the command:
# `sensepipe run ../moorings/M1/mooring.yaml notebook.pipeline.yaml --plugin my_steps.py --out out`.
# A pipeline file cannot name a plugin file itself; to share the step, make it a package
# with one entry point in `sensepipe.plugins` (see ../plugins/mylab), and the pipeline file
# can say that it needs it (`plugins: [mylab_steps]`).

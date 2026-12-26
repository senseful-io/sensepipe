# SensePipe

[![PyPI version](https://img.shields.io/pypi/v/sensepipe)](https://pypi.org/project/sensepipe/)
[![Development status](https://img.shields.io/pypi/status/sensepipe)](https://pypi.org/project/sensepipe/)
[![Python versions](https://img.shields.io/pypi/pyversions/sensepipe)](https://pypi.org/project/sensepipe/)
[![License](https://img.shields.io/pypi/l/sensepipe)](https://github.com/senseful-io/sensepipe#license)
[![CI](https://github.com/senseful-io/sensepipe/actions/workflows/ci.yml/badge.svg)](https://github.com/senseful-io/sensepipe/actions/workflows/ci.yml)

SensePipe is a Python library for building reproducible sensor data pipelines in the Earth system sciences. With processors for each step, built in or added as a plugin, a pipeline can produce Level-1 to Level-4 data products. They are held in memory as [xarray](https://xarray.dev/) `Dataset` objects and can be written as netCDF files, which can carry [CF](https://cfconventions.org/) and [ACDD](https://wiki.esipfed.org/Attribute_Convention_for_Data_Discovery_1-3) metadata. Each run records its inputs, parameters and outputs in a processing protocol, and each step adds a line to the `history` of the data.

SensePipe sets no threshold, name or method of a domain by itself: these come from the pipeline file and from plugins. Its built-in processors cover reading raw files with [SenseLib](https://github.com/senseful-io/senselib), the QARTOD gross range and spike tests, gridding in time, binning of profiles, aggregation, and reading and writing netCDF files.

## Status

SensePipe is in development, and `0.0.1` is an experimental alpha release. Later versions may change names, options and outputs.

The known limitations are listed in [docs/limitations.md](https://github.com/senseful-io/sensepipe/blob/main/docs/limitations.md). The quality-control and gridding methods follow public specifications, but no scientist has reviewed them yet.

## Installation

```
pip install sensepipe
```

In a [uv](https://docs.astral.sh/uv/) project (`uv init` creates one):

```
uv add sensepipe
```

In the project, the commands below run with `uv run`, for example `uv run sensepipe --help`. SensePipe needs Python 3.11 or later, and installs SenseLib, numpy, pandas, xarray, netCDF4, pydantic and PyYAML with it. SensePipe 0.0.1 is tested on Linux and macOS; Windows is not supported yet.

## Use

The examples and their synthetic data are in the repository and in the source archive. The commands below run from the root of a checkout, or of the unpacked source archive, which `pip download --no-deps --no-binary :all: sensepipe` fetches.

Three CTD casts at two stations of a cruise, checked, binned to 1 dbar and combined per station and for the cruise:

```
sensepipe run examples/stations/cruise.yaml examples/stations/pipeline.yaml --out out/stations
```

The first file describes the cruise and its stations, the second the stages and their steps, and `--out` gives the folder of the products. The run writes into `out/stations`:

- one file per cast, with QARTOD flags (L2), such as `S01/S01-1.nc`;
- one file per station, with its casts in 1 dbar bins (L3), such as `S01/S01_series.nc`;
- one file for the cruise, with its three profiles (L4): `NS-2026_stations.nc`;
- the processing protocol in `processing/`, with the inputs, parameters and outputs of the run and their SHA-256 digests.

[docs/metadata.md](https://github.com/senseful-io/sensepipe/blob/main/docs/metadata.md) lists the attributes that SensePipe sets and those that the pipeline sets.

`sensepipe validate`, with the same two files, checks the pipeline and its definition files, and `sensepipe plan` shows each stage with the entities it runs for, each step with its parameters, and each file the run reads and writes. Both read the files and load the plugins, but run no processing step. They end with exit code 2 if they find an error, and with 0 if they find only warnings. `sensepipe list processors` lists the built-in processors and those of plugins, and each command lists its options with `-h`.

From Python:

```python
import sensepipe as sp

result = sp.run("examples/stations/cruise.yaml", "examples/stations/pipeline.yaml", output_dir="out/python")
print(result.status, [export.path.name for export in result.exports])
```

[examples/README.md](https://github.com/senseful-io/sensepipe/blob/main/examples/README.md) gives the commands for this example, two moorings, the notebook example and the plugin below.

## Plugins

A processor is a function with the decorator `@processor("key")`: the data first, its parameters as further arguments, checked against their type hints. Keys without a prefix belong to the built-ins; a plugin's keys carry its own prefix. The example plugin's `mylab_steps/__init__.py`:

```python
import xarray as xr

from sensepipe import SkipStep, processor


@processor("mylab.offset")
def offset(ds: xr.Dataset, variable: str, value: float) -> xr.Dataset:
    """Add a constant offset to one variable; skipped where the dataset lacks it."""
    if variable not in ds:
        raise SkipStep(f"no {variable}")
    return ds.assign({variable: ds[variable] + value})  # a new dataset; the input is unchanged
```

A pipeline uses it like a built-in, with `- id: mylab.offset` and its parameters under `params:`. `--plugin FILE` loads a plugin file for one command. To install it, put the module in a package with one entry point in the group `sensepipe.plugins`:

```toml
[project]
name = "mylab-steps"
version = "0.1.0"
dependencies = ["sensepipe>=0.0.1"]

[project.entry-points."sensepipe.plugins"]
mylab = "mylab_steps"
```

Install the folder with `pip install ./examples/plugins/mylab`, or with `uv add ./examples/plugins/mylab` in a uv project. SensePipe then finds the processor without `--plugin`, and `sensepipe list plugins` shows the package and whether it loaded. A pipeline file that needs the package says so with `plugins: [mylab_steps]`, and SensePipe refuses to run it where the package is missing. The folder [examples/plugins/mylab](https://github.com/senseful-io/sensepipe/tree/main/examples/plugins/mylab) holds this plugin.

## Origin

SensePipe is an independent development of the Senseful I/O open-source initiative.

## License

SensePipe is licensed under the [Apache License 2.0](https://github.com/senseful-io/sensepipe/blob/main/LICENSE). [NOTICE](https://github.com/senseful-io/sensepipe/blob/main/NOTICE) and [AUTHORS](https://github.com/senseful-io/sensepipe/blob/main/AUTHORS) name its copyright holders.

## Citing

If you use SensePipe, please cite it as described in [CITATION.cff](https://github.com/senseful-io/sensepipe/blob/main/CITATION.cff).

## Issues and security

Report bugs and suggest features in [GitHub Issues](https://github.com/senseful-io/sensepipe/issues). For unexpected values, flags or metadata, use the issue form "Scientific discrepancy". Send changes as pull requests, as [CONTRIBUTING.md](https://github.com/senseful-io/sensepipe/blob/main/CONTRIBUTING.md) describes. Report security vulnerabilities privately, as described in [SECURITY.md](https://github.com/senseful-io/sensepipe/blob/main/SECURITY.md).

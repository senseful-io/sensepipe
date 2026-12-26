# Examples

This folder holds two examples with definition files, pipelines and synthetic CSV data, the domain files they use, a notebook example and the plugin from the main README. Every value is made up for these examples and is not a measurement. `tools/make_example_data.py` writes the data again, the same bytes every time; its docstring lists the values set apart on purpose, so that the checks of the pipelines have something to find.

Run the commands from the root of the repository, or of the unpacked source archive. Each run writes its products into the folder given with `--out`, and its processing protocol into `processing/` there.

## Moorings

`moorings/` holds an array, `FS-2025`, of two moorings in the Fram Strait with two instruments each, one day in August 2025: on M1 a CTD at 100 m that samples every 5 minutes and a temperature logger at 200 m that samples every 2 minutes, on M2 a CTD at 150 m and a current meter at 300 m that samples every 20 minutes. `array.yaml` lists the mooring files, and each `mooring.yaml` lists its instruments with their raw files. M2's file narrows the CTD's temperature interval for its depth and grids its instruments every 30 minutes instead of the pipeline's 10.

`pipeline.yaml` checks each CTD's temperature and salinity against gross-range intervals on the native samples, sets the CF standard names of the variables from the metadata profile `standard_names.yaml`, and writes each instrument's file (L2). It then grids each instrument in time, combines the instruments of each mooring (L3) and the moorings of the array (L4). The CTD of M1 has a temperature of 30.0 °C at 06:02:30, which fails (flag 4), and a salinity of 30.5 at 12:02:30, which is suspect (flag 3); flagged samples are left out of the grid and never bridged.

Check the files, show the plan, and run one mooring and the whole array:

```
sensepipe validate examples/moorings/array.yaml examples/moorings/pipeline.yaml
sensepipe plan examples/moorings/M2/mooring.yaml examples/moorings/pipeline.yaml
sensepipe run examples/moorings/M2/mooring.yaml examples/moorings/pipeline.yaml --out out/m2
sensepipe run examples/moorings/array.yaml examples/moorings/pipeline.yaml --out out/array
```

The run for M2 skips the array stage, since its target is a single mooring.

## Stations

`stations/` holds a cruise, `NS-2026`, with two stations in the North Sea: S01 with two casts and S02 with one, on 12 May 2026. Each cast is a downcast with one scan per second: time, pressure, temperature, conductivity, salinity and `flag`, which is 1 where the profiler sank slower than 0.1 dbar/s. Each cast has one temperature spike of 2 °C. The station files give the positions.

`pipeline.yaml` checks pressure and temperature against gross-range intervals and temperature for spikes, and writes each cast (L2). It then reads the casts back and bins each to 1 dbar of pressure: each bin holds bounds and a mean and count for each variable. Pressure flags 3 and 4 exclude the whole scan; temperature flags 3 and 4 exclude only the temperature reading. Profile time is the mean of the times of the scans with accepted pressure. The pipeline then combines the casts of each station (L3) and the stations of the cruise (L4). The station files use the same file structure as the mooring files, with other scope names: the domain file `domains/stations.yaml` names them.

Run the cruise, then the later stages again, which continue the first run in the same output folder:

```
sensepipe run examples/stations/cruise.yaml examples/stations/pipeline.yaml --out out/stations
sensepipe run examples/stations/cruise.yaml examples/stations/pipeline.yaml --out out/stations --stages 2-3
```

The second run reads the cast files the first one wrote, and writes the same station and cruise files, apart from run ids and dates. `out/stations/processing/` then holds both protocols.

## Domains

`domains/` holds the domain files: each names the three scopes of its definition files, from the bottom up, and the keys under which a file lists its members. `generic.yaml` holds the neutral names (element, platform, collection) that SensePipe uses when a pipeline names no domain. The others are examples for moorings, stations, CTD casts, floats and gliders. A pipeline names its domain with `domain:`; `sensepipe schema` writes the JSON Schema of each file type, and the schemas in `schemas/` of the repository are written with it.

## Notebook

`notebook/notebook_example.py` is a notebook in the percent format (VS Code, Jupytext): it reads an instrument with SenseLib, calls built-in processors as functions, turns a function into a processor of its own with `@processor("my.offset")`, and runs `notebook.pipeline.yaml`, which uses that processor, with `sp.run`. Run it from its folder with `python notebook_example.py`. `my_steps.py` holds the same processor as a plugin file, for the command line:

```
sensepipe run examples/moorings/M1/mooring.yaml examples/notebook/notebook.pipeline.yaml --plugin examples/notebook/my_steps.py --out out/notebook
```

Each instrument's file shows the temperature with 0.5 added.

## Plugin

`plugins/mylab` holds the plugin package from the main README: `mylab_steps/__init__.py` with the processor `mylab.offset`, and a `pyproject.toml` with its entry point in the group `sensepipe.plugins`. Install it, and list it:

```
pip install ./examples/plugins/mylab
sensepipe list plugins
```

`sensepipe list processors` then shows `mylab.offset` beside the built-ins, and a pipeline can use it without `--plugin`.

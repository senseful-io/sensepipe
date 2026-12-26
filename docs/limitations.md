# Known limitations

These limitations hold for the current version of SensePipe.

## General

- Windows is not supported yet: on Windows, path checks, line endings of the example data and console output fail.
- The quality-control and gridding methods follow public specifications, which their docstrings name, but no scientist has reviewed them yet. The tests compare them with values computed by hand, and the QARTOD tests with `ioos_qc`.
- `read_raw` reads raw files with SenseLib 0.0.1, which reads CSV and netCDF files only. Other formats need a SenseLib reader plugin, or a processor plugin that reads them.
- Each dataset is held in memory, and an aggregation holds all its members at once. SensePipe does not read chunked or remote data.
- `bin_average` holds a matrix of bins by samples for each profile, so its memory grows with the product of the two: 10 000 samples in 500 bins take about 50 MB.
- Stages, entities and steps run one after another, in one process. SensePipe does not lock the output folder, so two commands that write into one folder at the same time can replace each other's files and records.
- Tested sizes: an array of 5 moorings with 4 instruments each, 30 days of one-minute samples per instrument (20 CSV files of 43 200 rows, 38 MB in all), runs on a laptop within 60 seconds, 500 MB of memory and 16 open files. Larger inputs are not tested.

## Methods

- Of the QARTOD tests, only the gross range test and the spike test are built in. No built-in has default thresholds.
- SensePipe converts no units. A threshold must be given in the units of its variable.
- A QARTOD test runs once on a variable: running it again is refused.
- `bin_average` puts a value on the last edge into no bin.

## Products and metadata

- The products of data that `read_raw` read declare CF 1.13, as SenseLib 0.0.1 writes `Conventions`, but they are checked only with the IOOS compliance checker 6.1.0, which knows CF up to version 1.11 and ACDD 1.3. The checker expects the standard name `air_pressure` for every dimension named `pressure`, also for sea water pressure.
- `featureType` comes from the input, and SenseLib 0.0.1 sets `timeSeries` for any data along time, also for a CTD cast. The built-ins that change the shape of the data do not change it. A single series has no station variable, so a checker may read it as points.
- SensePipe sets no descriptive attributes, such as creator, institution or project, which ACDD recommends, and the examples set none of them. The geospatial extent comes only from coordinates with the standard name `latitude`, `longitude`, `depth` or `height`.
- Times are written as int64 counts with `units_metadata = "leap_seconds: none"`: the encoded values count no leap seconds.
- Text coordinates, such as the instrument ids along `instrument`, are written as netCDF-4 strings, which readers of netCDF-3 or classic strings do not read.
- An aggregate keeps only the global attributes that are equal in all its members.
- An aggregate's `history` grows with its members and their steps: it holds every line of each member's history.

## Plugins, files and protocols

- SensePipe checks the files its own steps write. A plugin that writes files itself, without the run context, is not checked.
- Protocols and products record paths and parameters, and the products of `read_raw` the processor attributes of SenseLib, such as the operating system and the Python version, so they can hold names of folders and users.
- A restart with `--stages` continues only the latest finished run in the output folder, or the one given with `--from-run`. It is refused when an input of that run, or a setting of a stage before it, changed.
- A run is refused in an output folder whose `processing.protocol.json` is not a copy of a protocol in `processing/`.
- A processor receives read-only views of its arrays, but attributes are copied at the top level only: changing a list or an array inside an attribute in place changes the caller's attribute too.

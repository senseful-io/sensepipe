# Metadata

SensePipe writes netCDF files that can carry [CF](https://cfconventions.org/) and [ACDD](https://wiki.esipfed.org/Attribute_Convention_for_Data_Discovery_1-3) metadata. It sets the provenance and what its methods need; the attributes that describe the data come from the pipeline and from the reader of the raw files.

## What SensePipe sets

Every file that `export_nc` writes gets:

- `history`, one line per step, and `processing_level`, from the step's `level`;
- `date_modified`, and `date_created` where the dataset has none, as an aggregate;
- `sensepipe_version`, `sensepipe_run_id`, `sensepipe_domain`, `sensepipe_pipeline` (its name and SHA-256) and `sensepipe_stage`. Through the run id, the processing protocol names the file's inputs;
- `time_coverage_start`, `time_coverage_end` and `time_coverage_duration`, from the times or their bounds;
- the geospatial extent, from the coordinates whose `standard_name` is `latitude`, `longitude`, `depth` or `height`, and their bounds.

Each step appends one line to `history` and keeps the lines before it, such as the line of the reader. An aggregate keeps the history of each member, every line preceded by the member's key in brackets.

The built-ins add what their methods need, as CF describes it: QC flags as ancillary variables with `flag_values` and `flag_meanings`, bounds, `cell_methods`, `time_coverage_resolution`, counts with the standard name `number_of_observations`, and `sensepipe_members` for an aggregate. The links between variables (`coordinates`, `ancillary_variables` and `bounds`) follow the variables that the built-ins rename or leave out, and `export_nc` refuses a link to a variable that the dataset does not hold. The first file of a sensor's data (L1) keeps what its reader wrote, such as SenseLib's attributes, and `Conventions` and `featureType` stay as the input declares them.

## What `set_attrs` refuses

- The attributes that SensePipe writes itself: `history`, `processing_level`, `date_modified`, `time_coverage_start`, `time_coverage_end`, `time_coverage_duration` and every `sensepipe_*`.
- The attributes that change how values are read: `units`, `missing_value`, `scale_factor`, `add_offset`, `calendar`, `dtype`, and every variable attribute that begins with an underscore, such as `_FillValue`.

## What the pipeline sets

SensePipe sets no descriptive attribute, since these belong to a domain or a project: `title`, `summary` and `keywords`; creator, institution, project and licence; the standard names of measured variables; and a `featureType` that a step's result calls for. A pipeline sets them in one of three ways:

- `set_attrs` with `global_attrs` and `variables` in the step;
- `set_attrs` with `file`, a metadata profile: a YAML or JSON file with the same two keys, for attributes used across pipelines, such as a project's ACDD block. A relative path counts from the file that gives it, the step's own values override the file's, and a variable that the file names but the dataset lacks is skipped. `sensepipe validate` checks the profile, and `sensepipe schema profile` writes its JSON Schema:

  ```yaml
  global_attrs:
    institution: Example Institute
    license: CC-BY-4.0
  variables:
    temperature: { standard_name: sea_water_temperature }
  ```

- `read_raw` with SenseLib's options: `metadata`, in SenseLib's form `{"global": {...}, "variables": {...}}`, and `metadata_file`, a JSON file in that form, which `senselib.read` applies as it reads the raw file.

The mooring example sets the standard names of its variables from one profile, `examples/moorings/standard_names.yaml`.

## Conventions

SensePipe knows no community convention, such as OceanSITES. A metadata profile holds a convention's fixed attributes; what a convention asks beyond attributes, such as the names of variables or dimensions, comes as a plugin.

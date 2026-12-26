# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The names that SensePipe writes and reads, each defined once.

The engine, the built-in processors and plugins import them from here: the global
attributes that SensePipe writes itself, the CF attributes that it reads and links,
the time dimension, the keys of the processing protocol, the names of the engine,
and the closed sets of values. A value set is an ``enum.StrEnum``: its members are
the strings that SensePipe writes, and compare equal to them.

Examples
--------
```python
from sensepipe.constants import HISTORY, RunStatus

assert RunStatus.COMPLETE == "complete"
print(ds.attrs[HISTORY])
```
"""

from __future__ import annotations

from enum import StrEnum

# SensePipe's own global attributes, which every export writes.
HISTORY = "history"
PROCESSING_LEVEL = "processing_level"
DATE_CREATED = "date_created"
DATE_MODIFIED = "date_modified"
TIME_COVERAGE_START = "time_coverage_start"
TIME_COVERAGE_END = "time_coverage_end"
TIME_COVERAGE_DURATION = "time_coverage_duration"
TIME_COVERAGE_RESOLUTION = "time_coverage_resolution"
#: The prefix of the extent: ``geospatial_lat_min`` to ``geospatial_vertical_positive``.
GEOSPATIAL = "geospatial_"
#: The prefix of SensePipe's provenance attributes.
SENSEPIPE = "sensepipe_"
SENSEPIPE_VERSION = SENSEPIPE + "version"
SENSEPIPE_RUN_ID = SENSEPIPE + "run_id"
SENSEPIPE_DOMAIN = SENSEPIPE + "domain"
SENSEPIPE_PIPELINE = SENSEPIPE + "pipeline"
SENSEPIPE_STAGE = SENSEPIPE + "stage"
SENSEPIPE_MEMBERS = SENSEPIPE + "members"
SENSEPIPE_MEMBERS_MISSING = SENSEPIPE + "members_missing"
#: What every export writes anew, so that no step sets it: ``set_attrs`` refuses these
#: and every name that begins with :data:`SENSEPIPE`.
REWRITTEN = (HISTORY, PROCESSING_LEVEL, DATE_MODIFIED, TIME_COVERAGE_START, TIME_COVERAGE_END,
             TIME_COVERAGE_DURATION)

# CF attributes.
UNITS = "units"
UNITS_METADATA = "units_metadata"
CALENDAR = "calendar"
STANDARD_NAME = "standard_name"
LONG_NAME = "long_name"
BOUNDS = "bounds"
COORDINATES = "coordinates"
ANCILLARY_VARIABLES = "ancillary_variables"
FLAG_VALUES = "flag_values"
FLAG_MEANINGS = "flag_meanings"
CELL_METHODS = "cell_methods"
POSITIVE = "positive"
FILL_VALUE = "_FillValue"
MISSING_VALUE = "missing_value"
#: The attributes that name other variables of the dataset.
REFERENCES = (COORDINATES, ANCILLARY_VARIABLES, BOUNDS)
#: How values are stored and read, not what they mean; ``set_attrs`` refuses these and
#: every name that begins with an underscore, which netCDF reserves.
ENCODING = (FILL_VALUE, "_Unsigned", MISSING_VALUE, "scale_factor", "add_offset", CALENDAR, UNITS, "dtype")

# The time dimension, which the engine and the built-ins rely on.
TIME = "time"

# The processing protocol: its folder and the copy of the latest, in the output folder.
PROTOCOL_FOLDER = "processing"
LATEST_PROTOCOL = "processing.protocol.json"
# The keys of the protocol that more than one module reads or writes.
PROTOCOL_VERSION = "protocol_version"
RUN_ID = "run_id"
SEQUENCE = "sequence"
STATUS = "status"
STARTED = "started"
TARGET = "target"
DOMAIN = "domain"
SCOPES = "scopes"
DEFINITIONS = "definitions"
KEYS = "keys"
STAGES = "stages"
INDEX = "index"
SETTINGS = "settings"
STAGE_INDEX = "stage_index"
STAGE = "stage"
KEY = "key"
PATH = "path"
SHA256 = "sha256"
ROLE = "role"
WHY = "why"
INPUTS = "inputs"
INHERITED_INPUTS = "inherited_inputs"
CHECKPOINTS = "checkpoints"
READ = "read"
WRITTEN = "written"
REMOVED = "removed"
REPLACED = "replaced"
EXCLUDED = "excluded"
FAILURES = "failures"

# The engine's names.
#: The group of the entry points that installed plugins register.
PLUGIN_GROUP = "sensepipe.plugins"
#: The scope of a stage that runs once.
RUN_SCOPE = "run"
#: The generic names of the three scopes, bottom to top, which every domain accepts too.
GENERIC_SCOPES = ("element", "platform", "collection")
#: Names that no scope of a domain may take.
RESERVED_SCOPE_NAMES = frozenset({RUN_SCOPE, "dataset", "defaults", "params", "dir", KEY})
#: Names that no list key of a domain may take.
RESERVED_FILE_KEYS = frozenset({"params", "dir", KEY})


class RunStatus(StrEnum):
    """The status of a run, as its protocol and :class:`sensepipe.RunResult` give it."""

    RUNNING = "running"  #: the protocol of a run that has not ended; after a crash, it stays
    COMPLETE = "complete"
    PARTIAL = "partial"  #: failures were recorded, and the run went on
    STOPPED = "stopped"
    INTERRUPTED = "interrupted"


class StepStatus(StrEnum):
    """The outcome of a step call, as the protocol records it."""

    APPLIED = "applied"
    SKIPPED = "skipped"
    FAILED = "failed"


class Severity(StrEnum):
    """The severity of a :class:`sensepipe.Problem`."""

    ERROR = "error"
    WARNING = "warning"


class OnError(StrEnum):
    """What a run does when a step fails: the pipeline's ``policy.on_error``."""

    FAIL = "fail"
    CONTINUE = "continue"

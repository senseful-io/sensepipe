# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The schemas and the models agree.

Each case is fed to an independent JSON Schema validator (``jsonschema``, draft
2020-12) with the schema ``sensepipe schema`` writes, and to the loader sensepipe
runs with; both accept or both refuse it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml
from referencing import Registry, Resource

from sensepipe.errors import InvalidInput
from sensepipe.model import domain as domains
from sensepipe.model import pipeline as pipelines
from sensepipe.model import profile as profiles
from sensepipe.model import tree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import check_schemas  # noqa: E402

TOY = {"name": "toy", "scopes": [{"name": "sensor"}, {"name": "station"}, {"name": "network"}]}
SERIALS = {"name": "serials", "scopes": [{"name": "unit", "id_key": "serial", "plural": "units"},
                                         {"name": "rig", "files_key": "rigs"}, {"name": "site", "id_key": "code"}]}
ID_NAMED = {"name": "d", "scopes": [{"name": "id"}, {"name": "station"}, {"name": "network"}]}


def schema_accepts(document: Any, kind: str, domain: Any = "generic") -> bool:
    found = pipelines.schemas(kind, domains.resolve(domain))
    registry = Registry().with_resources(
        (name, Resource.from_contents(schema)) for name, schema in found.items())
    validator = jsonschema.Draft202012Validator(found[f"{kind}.schema.json"], registry=registry)
    return validator.is_valid(document)


def model_accepts(tmp_path: Path, document: Any, kind: str, domain: Any = "generic") -> bool:
    folder = tmp_path / "case"
    folder.mkdir(exist_ok=True)
    path = folder / f"{kind}.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    try:
        if kind == "pipeline":
            pipelines.load(path)
        elif kind == "domain":
            domains.load(path)
        elif kind == "profile":
            profiles.read_profile(path)
        else:
            named = domains.resolve(domain)
            if named.level(kind) == 2:  # a collection lists platform files: give it valid ones
                platform = named.scopes[1]
                for name in document.get(platform.files_key, []) if isinstance(document, dict) else []:
                    if isinstance(name, str) and name:
                        ident = Path(name).parent.name or Path(name).stem
                        child = {platform.id_key: ident, named.scopes[0].plural: [{named.scopes[0].id_key: "a"}]}
                        (folder / name).parent.mkdir(parents=True, exist_ok=True)
                        (folder / name).write_text(yaml.safe_dump(child), encoding="utf-8")
            tree.load_target(path, named)
    except InvalidInput:
        return False
    return True


def both(tmp_path, document, kind, domain="generic") -> tuple[bool, bool]:
    return schema_accepts(document, kind, domain), model_accepts(tmp_path, document, kind, domain)


# ------------------------------------------------------------------ the stored schemas


def test_the_stored_schemas_equal_what_sensepipe_schema_out_writes():
    assert check_schemas.compare(ROOT / "schemas") == []


def test_a_stored_schema_that_differs_is_named(tmp_path):
    import shutil

    shutil.copytree(ROOT / "schemas", tmp_path / "schemas")
    path = tmp_path / "schemas" / "generic" / "platform.schema.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["title"] = "changed"
    path.write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "schemas" / "extra.schema.json").write_text("{}", encoding="utf-8")
    assert check_schemas.compare(tmp_path / "schemas") == [
        "generic/platform.schema.json: differs from what `sensepipe schema --out` writes",
        "extra.schema.json: sensepipe writes no such schema"]


@pytest.mark.parametrize("domain", ["generic", TOY, SERIALS, ID_NAMED])
def test_every_generated_schema_is_a_valid_draft_2020_12_schema(domain):
    named = domains.resolve(domain)
    for kind in ["domain", "pipeline", named.scopes[1].name, named.scopes[2].name]:
        for document in pipelines.schemas(kind, named).values():
            jsonschema.Draft202012Validator.check_schema(document)


# ------------------------------------------------------------- definition files

STATION_OK = {"id": "S1", "depth": 3, "tags": ["a", "b"], "raw_options": {"skip": 2},
              "params": {"toy.offset": {"value": 1}}, "sensors": [{"id": "T-1", "raw": "a.csv"}]}
NETWORK_OK = {"id": "N1", "operator": "lab", "station_files": ["S1/station.yaml", "S2/station.yaml"]}


def station(**change):
    data = json.loads(json.dumps(STATION_OK))
    for key, value in change.items():
        if value is None:
            data.pop(key)
        else:
            data[key] = value
    return data


@pytest.mark.parametrize("document", [
    station(id=None),                                   # the id key is required
    station(id=17),                                     # an id is text
    station(id=""),                                     # not empty
    station(id="A/B"),                                  # no separator: keys stay unambiguous
    station(id="A\\B"),
    station(sensors=None),                              # the list key is required
    station(sensors=[]),                                # and not empty
    station(sensors=[{"raw": "a.csv"}]),                # each entry has its id
    station(sensors=[{"id": "T-1", "deep": {"a": {"b": 1}}}]),  # attributes stay flat
    station(sensors=[{"id": "T-1", "dir": "x"}]),       # the engine sets dir and key
    station(key="x"),
    station(station_files=["x.yaml"]),                  # a key of the other file type
    station(params={"Bad-Id": {}}),                     # params are keyed by processor id
    station(params={"toy.offset": 3}),                  # and hold mappings
    station(tags=[{"a": 1}]),                           # a list holds values
])
def test_a_platform_file_that_breaks_a_rule_is_refused_by_schema_and_model(tmp_path, document):
    assert both(tmp_path, document, "station", TOY) == (False, False)


@pytest.mark.parametrize("document", [
    {"id": "N1", "station_files": []},
    {"id": "N1", "station_files": ["S1/station.yaml", "S1/station.yaml"]},
    {"id": "N1", "station_files": [""]},
    {"id": "N1", "station_files": ["S1/station.yaml"], "sensors": [{"id": "T-1"}]},
    {"station_files": ["S1/station.yaml"]},
    {"id": "N1", "station_files": ["S1/station.yaml"], "params": []},
])
def test_a_collection_file_that_breaks_a_rule_is_refused_by_schema_and_model(tmp_path, document):
    assert both(tmp_path, document, "network", TOY) == (False, False)


@pytest.mark.parametrize("domain, platform, collection", [
    ("generic", {"id": "P", "elements": [{"id": "e"}]}, {"id": "C", "platform_files": ["P/p.yaml"]}),
    (TOY, STATION_OK, NETWORK_OK),
    (SERIALS, {"id": "R", "units": [{"serial": "017", "make": "x"}]}, {"code": "X", "rigs": ["R/r.yaml"]}),
    (ID_NAMED, {"id": "s", "ids": [{"id": "a"}]}, {"id": "n", "station_files": ["s/s.yaml"]}),
])
def test_every_admitted_domain_has_valid_files_of_each_type_and_refuses_a_malformed_child(
        tmp_path, domain, platform, collection):
    named = domains.resolve(domain)
    element, plat, coll = named.scopes
    assert both(tmp_path, platform, plat.name, domain) == (True, True)
    assert both(tmp_path, collection, coll.name, domain) == (True, True)
    broken = {**platform, element.plural: [{"note": "no id"}]}
    assert both(tmp_path, broken, plat.name, domain) == (False, False)
    bare = {**platform, element.plural: [element.id_key]}
    assert both(tmp_path, bare, plat.name, domain) == (False, False)


def test_a_scope_named_id_shares_no_definition_with_the_id_itself(tmp_path):
    """A scope named id: the element's definition is not $defs/id."""
    assert both(tmp_path, {"id": "s", "ids": [{"id": "a"}]}, "station", ID_NAMED) == (True, True)
    assert both(tmp_path, {"id": "s", "ids": ["a"]}, "station", ID_NAMED) == (False, False)


def test_a_domain_whose_elements_plural_is_the_platforms_files_key_is_refused(tmp_path):
    """No instance could pass the schemas built from such a domain."""
    data = {"name": "d", "scopes": [{"name": "sensor", "plural": "items"}, {"name": "station", "files_key": "items"},
                                    {"name": "network"}]}
    with pytest.raises(InvalidInput) as caught:
        domains.from_data(data)
    assert caught.value.problems[0].location == "scopes[1].files_key"
    assert "could not be told apart" in caught.value.problems[0].message


@pytest.mark.parametrize("change", [
    {"scopes": [{"name": "a"}, {"name": "b"}]},
    {"scopes": [{"name": "Sensor"}, {"name": "b"}, {"name": "c"}]},
    {"scopes": [{"name": "run"}, {"name": "b"}, {"name": "c"}]},
    {"scopes": [{"name": "a", "unit": "x"}, {"name": "b"}, {"name": "c"}]},
    {"scopes": [{"name": "a", "plural": "params"}, {"name": "b"}, {"name": "c"}]},
    {"name": ""},
    {"title": "x"},
])
def test_a_domain_file_that_breaks_a_rule_is_refused_by_schema_and_model(tmp_path, change):
    document = {**TOY, **change}
    assert both(tmp_path, document, "domain") == (False, False)


@pytest.mark.parametrize("data, location", [
    ({"name": "d", "scopes": [{"name": "a"}, {"name": "a"}, {"name": "c"}]}, "scopes[1].name"),
    ({"name": "d", "scopes": [{"name": "platform"}, {"name": "b"}, {"name": "c"}]}, "scopes[0].name"),
    ({"name": "d", "scopes": [{"name": "a"}, {"name": "b", "id_key": "as"}, {"name": "c"}]}, "scopes[1].id_key"),
    ({"name": "d", "scopes": [{"name": "param"}, {"name": "b"}, {"name": "c"}]}, "scopes[0]"),
    ({"name": "d", "scopes": [{"name": "a"}, {"name": "b"}, {"name": "param"}]}, "scopes[2]"),
])
def test_the_domain_rules_a_schema_cannot_express_are_the_models(data, location):
    with pytest.raises(InvalidInput) as caught:
        domains.from_data(data)
    assert [p.location for p in caught.value.problems] == [location]


def test_a_changed_schema_document_changes_no_other_and_no_check(tmp_path):
    before = pipelines.schema("collection")
    changed = pipelines.schema("platform")
    changed["$defs"]["id"]["minLength"] = 20
    changed["$defs"]["attribute"]["type"] = "null"
    assert pipelines.schema("collection") == before
    assert pipelines.schema("platform")["$defs"]["id"] == before["$defs"]["id"]
    assert both(tmp_path, {"id": "s", "elements": [{"id": "a", "depth": 3}]}, "platform") == (True, True)


# ------------------------------------------------------------------ pipeline files

BASE = {"pipeline": [{"stage": "S", "apply": [{"id": "read_raw"}]}]}


def pipe(**top):
    return {**top, **BASE}


def stage(**change):
    return {"pipeline": [{"stage": "S", "apply": [{"id": "read_raw"}], **change}]}


def step(entry):
    return {"pipeline": [{"stage": "S", "apply": [entry]}]}


def test_the_smallest_pipeline_is_accepted_by_both(tmp_path):
    assert both(tmp_path, BASE, "pipeline") == (True, True)


@pytest.mark.parametrize("document", [
    # Documents that a looser model would accept and the schema refuses.
    pipe(plugins=["steps/plugin.py"]),
    pipe(defaults={"allow_delete": True}),
    pipe(fragments={"empty": []}),
    step({"id": ""}),
    step({"select": [{"else": "abc"}, {"else": "abc"}]}),
    # The other rules of the pipeline file.
    pipe(on_eror="continue"),
    pipe(policy={"on_error": "ignore"}),
    pipe(policy={"allow_delete": True}),
    pipe(defaults={"allow_write": "/"}),
    pipe(defaults={"output_dir": ""}),
    pipe(defaults={"nested": {"a": 1}}),
    pipe(domain="Not A Name"),
    {"pipeline": []},
    {"pipeline": [{"stage": "S"}]},
    {"pipeline": [{"stage": "S", "apply": []}]},
    {"pipeline": [{"phase": "S", "apply": [{"id": "read_raw"}]}]},
    stage(**{"for-each": "sensor", "scope": "sensor"}),
    stage(input="lists"),
    stage(having={}),
    stage(stage=""),
    step({"id": "read_raw", "select": [{"else": "x"}]}),
    step({"use": "x", "params": {}}),
    step({"id": "Read-Raw"}),
    step({"id": "read_raw", "if_missing": "skip"}),
    step({"select": [{"if": {"a": 1}, "then": "x", "use": "y"}]}),
    step({"select": [{"if": {"a": 1}}]}),
    step({"select": []}),
    step({"select": [{"if": {"a": [], "b": 1}, "then": "x"}]}),
])
def test_a_pipeline_that_breaks_a_rule_is_refused_by_schema_and_model(tmp_path, document):
    assert both(tmp_path, document, "pipeline") == (False, False)


@pytest.mark.parametrize("document", [
    pipe(domain="moorings"),
    pipe(domain="domains/toy.yaml"),
    pipe(domain=TOY),
    pipe(plugins=["mylab_steps"], defaults={"output_dir": "./out", "raw_dir": "../raw"}, policy={"on_error": "continue"}),
    pipe(fragments={"qc": [{"id": "qc_spike"}]}),
    stage(**{"for-each": "sensor"}, having={"kind": ["a", "b"], "station.depth": "exists"}, input="list"),
    stage(scope="sensor"),
    step({"select": [{"if": {"a": 1}, "use": "qc"}, {"if": {"b": "missing"}, "then": [{"id": "x"}]}, {"else": "y"}]}),
])
def test_a_valid_pipeline_is_accepted_by_both(tmp_path, document):
    assert both(tmp_path, document, "pipeline") == (True, True)


# ------------------------------------------------------------------ metadata profiles


@pytest.mark.parametrize(("document", "accepted"), [
    ({"global_attrs": {"title": "T", "version": 2}}, True),
    ({"variables": {"x": {"long_name": "x value", "valid_range": [0, 10.5]}}}, True),
    ({}, False),
    ({"global": {"title": "T"}}, False),
    ({"global_attrs": {"flag": True}}, False),
    ({"global_attrs": {"nested": {"a": 1}}}, False),
    ({"global_attrs": {"empty": []}}, False),
    ({"variables": {"x": {"labels": ["a", "b"]}}}, False),
    ({"variables": {"x": "text"}}, False),
])
def test_a_metadata_profile_is_judged_alike_by_schema_and_model(tmp_path, document, accepted):
    assert both(tmp_path, document, "profile") == (accepted, accepted)

# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""The strict reader: a JSON-compatible part of YAML, and JSON by the same rules."""

from __future__ import annotations

import pytest

from sensepipe.model import files


def read(tmp_path, text, suffix=".yaml"):
    path = tmp_path / f"case{suffix}"
    path.write_text(text, encoding="utf-8")
    return files.read(path)


@pytest.mark.parametrize("text, expected", [
    ("a: no", {"a": "no"}),
    ("a: yes", {"a": "yes"}),
    ("a: on", {"a": "on"}),
    ("a: true\nb: false", {"a": True, "b": False}),
    ("a: null\nb: ~\nc:", {"a": None, "b": None, "c": None}),
    ("a: 2026-01-01", {"a": "2026-01-01"}),
    ("a: 2026-01-01T10:00:00Z", {"a": "2026-01-01T10:00:00Z"}),
    ("a: 17\nb: -3\nc: 0", {"a": 17, "b": -3, "c": 0}),
    ("a: 0.4\nb: -1.5e3\nc: 1E-2", {"a": 0.4, "b": -1500.0, "c": 0.01}),
    ("a: '017'\nb: \"0x1f\"", {"a": "017", "b": "0x1f"}),
    ("a: [1, two, {b: c}]", {"a": [1, "two", {"b": "c"}]}),
    ("a: 10min", {"a": "10min"}),
])
def test_values_are_read_as_written(tmp_path, text, expected):
    assert read(tmp_path, text) == expected


@pytest.mark.parametrize("text, message, line", [
    ("serial: 017", "017 is not a number in JSON form; quote it", 1),
    ("a: 0x1f", "not a number in JSON form", 1),
    ("a: +1", "not a number in JSON form", 1),
    ("a: .5", "not a number in JSON form", 1),
    ("a: 1_000", "not a number in JSON form", 1),
    ("a: .nan", "numbers must be finite", 1),
    ("a: -.inf", "numbers must be finite", 1),
    ("a: 1e9999", "numbers must be finite", 1),
    ("x: 1\na: &anchor 1\nb: *anchor", "anchors and aliases are not allowed", 2),
    ("a: !!str 1", "tags are not allowed", 1),
    ("a: !custom x", "tags are not allowed", 1),
    ("a: 1\nb: 2\na: 3", "duplicate key 'a'", 3),
    ("1: a", "a key must be text", 1),
    ("? [a]\n: b", "a key must be text", 1),
    ("null: a", "a key must be text", 1),
    ("a: [", "not valid YAML", 1),
])
def test_what_the_reader_refuses(tmp_path, text, message, line):
    with pytest.raises(files.ReadError) as caught:
        read(tmp_path, text)
    assert message in str(caught.value) and caught.value.line == line


def test_nesting_deeper_than_32_levels_is_refused(tmp_path):
    assert read(tmp_path, "a: " + "[" * 31 + "]" * 31) is not None
    with pytest.raises(files.ReadError, match="nested deeper than 32 levels"):
        read(tmp_path, "a: " + "[" * 33 + "]" * 33)
    with pytest.raises(files.ReadError, match="nested deeper than 32 levels"):
        read(tmp_path, '{"a": ' + "[" * 33 + "]" * 33 + "}", ".json")


@pytest.mark.parametrize("text, message", [
    ('{"a": 1, "a": 2}', "duplicate key 'a'"),
    ('{"a": NaN}', "NaN is not allowed"),
    ('{"a": Infinity}', "Infinity is not allowed"),
    ('{"a": 1e9999}', "numbers must be finite"),
    ('{"a": ', "not valid JSON"),
])
def test_json_follows_the_same_rules(tmp_path, text, message):
    with pytest.raises(files.ReadError, match=message):
        read(tmp_path, text, ".json")


def test_another_suffix_is_refused(tmp_path):
    with pytest.raises(files.ReadError, match="not a YAML or JSON file"):
        read(tmp_path, "a: 1", ".txt")

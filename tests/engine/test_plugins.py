# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""Processors and plugins: signatures, precedence, providers recorded."""

from __future__ import annotations

import shutil
import textwrap

import pytest
import xarray as xr

import sensepipe as sp
from conftest import PLUGIN, cli, export_step, protocol

STEP = textwrap.dedent('''
    import xarray as xr
    from sensepipe import processor

    @processor("{key}")
    def mark(ds: xr.Dataset) -> xr.Dataset:
        return ds.assign_attrs(mark="{mark}")
''')


def stages(*steps):
    return [{"stage": "1", "for-each": "sensor",
             "apply": [{"id": "toy.read_csv"}, *steps, export_step("{output_dir}/{sensor.id}.nc")]}]


def mark(path):
    with xr.open_dataset(path) as ds:
        return ds.attrs.get("mark")


def test_a_plugin_file_changed_between_two_runs_in_one_process_is_used_and_recorded_as_changed(toy):
    plugin = toy.root / "marks.py"
    plugin.write_text(STEP.format(key="marks.one", mark="first"), encoding="utf-8")
    pipeline = toy.pipeline(stages({"id": "marks.one"}))
    sp.run(toy.network, pipeline, plugins=[PLUGIN, plugin])
    first = protocol(toy.out)["processors"]["marks.one"]
    plugin.write_text(STEP.format(key="marks.one", mark="second"), encoding="utf-8")
    sp.run(toy.network, pipeline, plugins=[PLUGIN, plugin])
    second = protocol(toy.out)["processors"]["marks.one"]
    assert mark(toy.out / "T-1.nc") == "second"
    assert first != second and second.startswith(f"file {plugin} sha256 ")


def test_an_installed_plugin_overridden_by_a_plugin_file_is_noted_in_the_protocol(toy, tmp_path):
    site = tmp_path / "site"
    info = site / "marksdist-2.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: marksdist\nVersion: 2.0\n", encoding="utf-8")
    (info / "entry_points.txt").write_text("[sensepipe.plugins]\nmarks = marks_installed\n", encoding="utf-8")
    (site / "marks_installed.py").write_text(STEP.format(key="marks.two", mark="installed"), encoding="utf-8")
    local = toy.root / "local_marks.py"
    local.write_text(STEP.format(key="marks.two", mark="file"), encoding="utf-8")
    pipeline = toy.pipeline(stages({"id": "marks.two"}))
    done = cli("run", toy.network, pipeline, "--plugin", PLUGIN, "--plugin", local, env={"PYTHONPATH": str(site)})
    assert done.returncode == 0, done.stderr
    record = protocol(toy.out)
    assert mark(toy.out / "T-1.nc") == "file"
    assert record["processors"]["marks.two"].startswith(f"file {local} sha256 ")
    assert [note.startswith(f"marks.two: file {local} sha256 ") and note.endswith(
        "takes precedence over package marksdist 2.0") for note in record["registry_notes"]] == [True]
    listed = cli("list", "plugins", env={"PYTHONPATH": str(site)})
    assert "marks  marks_installed  marksdist 2.0  ok" in listed.stdout


def test_two_installed_plugins_with_the_same_key_are_an_error_that_names_both(toy, tmp_path):
    site = tmp_path / "site"
    for name in ("one", "two"):
        info = site / f"dup{name}-1.0.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: dup{name}\nVersion: 1.0\n", encoding="utf-8")
        (info / "entry_points.txt").write_text(f"[sensepipe.plugins]\ndup{name} = dup_{name}\n", encoding="utf-8")
        (site / f"dup_{name}.py").write_text(STEP.format(key="dup.mark", mark=name), encoding="utf-8")
    done = cli("validate", toy.network, toy.pipeline(stages({"id": "dup.mark"})), "--plugin", PLUGIN,
               env={"PYTHONPATH": str(site)})
    assert done.returncode == 2
    assert "two installed plugins register dup.mark: package dupone 1.0" in done.stderr
    assert "package duptwo 1.0" in done.stderr


@pytest.mark.parametrize("source, message", [
    ("@processor('Bad.Key')\ndef f(ds): return ds", "is not a processor key"),
    ("@processor('bare')\ndef f(ds): return ds", "keys without a prefix are reserved for the built-ins"),
    ("@processor('x.args')\ndef f(ds, *args): return ds", "*args and **kwargs are not allowed"),
    ("@processor('x.ctx')\ndef f(ds, ctx): return ds", "ctx must be keyword-only"),
    ("@processor('x.attrs', attrs={'nothing': 'raw'})\ndef f(ds): return ds", "attrs names no parameter: nothing"),
])
def test_a_processor_whose_signature_breaks_a_rule_is_refused_when_it_is_registered(tmp_path, source, message):
    plugin = tmp_path / "bad.py"
    plugin.write_text("from sensepipe import processor\n" + source + "\n", encoding="utf-8")
    with pytest.raises(sp.PluginError, match=message.replace("*", r"\*")):
        sp.load_plugin(plugin)


def test_a_plugin_file_that_fails_names_itself_and_registers_nothing_from_it(tmp_path):
    plugin = tmp_path / "broken.py"
    plugin.write_text(STEP.format(key="broken.mark", mark="x") + "\nraise RuntimeError('boom')\n", encoding="utf-8")
    with pytest.raises(sp.PluginError, match=f"plugin file {plugin} failed: RuntimeError: boom"):
        sp.load_plugin(plugin)
    with pytest.raises(sp.PluginError, match="no processor broken.mark is registered"):
        sp.apply("broken.mark", xr.Dataset())


def test_loading_a_plugin_file_again_replaces_its_registrations_as_a_whole(tmp_path):
    plugin = tmp_path / "steps.py"
    plugin.write_text(STEP.format(key="again.one", mark="1") + STEP.format(key="again.two", mark="2").replace(
        "def mark", "def mark_two"), encoding="utf-8")
    assert sorted(sp.load_plugin(plugin)) == ["again.one", "again.two"]
    plugin.write_text(STEP.format(key="again.one", mark="new") + "\nraise RuntimeError('half written')\n",
                      encoding="utf-8")
    with pytest.raises(sp.PluginError, match="half written"):
        sp.load_plugin(plugin)
    assert sp.apply("again.two", xr.Dataset()).attrs["mark"] == "2"  # a failed load changes nothing
    assert sp.apply("again.one", xr.Dataset()).attrs["mark"] == "1"
    plugin.write_text(STEP.format(key="again.one", mark="new"), encoding="utf-8")
    assert sp.load_plugin(plugin) == ["again.one"]
    assert sp.apply("again.one", xr.Dataset()).attrs["mark"] == "new"
    with pytest.raises(sp.PluginError, match="no processor again.two is registered"):
        sp.apply("again.two", xr.Dataset())


def test_an_installed_plugin_that_fails_registers_nothing_in_a_long_session(tmp_path):
    import subprocess
    import sys

    site = tmp_path / "site"
    info = site / "halfdist-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: halfdist\nVersion: 1.0\n", encoding="utf-8")
    (info / "entry_points.txt").write_text("[sensepipe.plugins]\nhalf = half_steps\n", encoding="utf-8")
    (site / "half_steps.py").write_text(STEP.format(key="half.mark", mark="x") + "\nraise ImportError('half')\n",
                                        encoding="utf-8")
    script = textwrap.dedent("""
        import xarray as xr
        import sensepipe as sp
        from sensepipe.registry import plugins
        plugins.installed()
        try:
            sp.apply("half.mark", xr.Dataset())
        except sp.PluginError as error:
            print("refused:", error)
    """)
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False,
                          env={**__import__("os").environ, "PYTHONPATH": str(site)})
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("refused: no processor half.mark is registered; plugins that failed to import: "
                                  "half (ImportError: half)")


def test_loading_a_plugin_file_does_not_change_the_import_path(tmp_path):
    import sys

    before = list(sys.path)
    shutil.copy(PLUGIN, tmp_path / "copy_of_toy.py")
    sp.load_plugin(PLUGIN)
    assert sys.path == before


def test_two_installed_packages_with_one_entry_point_name_are_reported_and_the_first_by_name_is_used(toy, tmp_path):
    import os
    import subprocess
    import sys

    sites = []
    for name in ("one", "two"):
        site = tmp_path / f"site-{name}"
        info = site / f"same{name}-1.0.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: same{name}\nVersion: 1.0\n", encoding="utf-8")
        (info / "entry_points.txt").write_text(f"[sensepipe.plugins]\nsame = same_{name}\n", encoding="utf-8")
        (site / f"same_{name}.py").write_text(STEP.format(key=f"same.{name}", mark=name), encoding="utf-8")
        sites.append(str(site))
    env = {"PYTHONPATH": os.pathsep.join(sites)}
    said = ("plugin same: package sameone 1.0 (same_one) is used; package sametwo 1.0 (same_two) has the same "
            "entry point name and is skipped")
    script = 'import xarray as xr, sensepipe as sp; print(sp.apply("same.one", xr.Dataset()).attrs["mark"])'
    fresh = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False,
                           env={**os.environ, **env})
    assert fresh.stdout == "one\n" and said in fresh.stderr
    listed = cli("list", "plugins", env=env)
    assert "same  same_one  sameone 1.0  ok\nsame  package sametwo 1.0 (same_two)  skipped: the name is taken\n" \
        in listed.stdout
    done = cli("run", toy.network, toy.pipeline(stages({"id": "same.one"})), "--plugin", PLUGIN, env=env)
    assert done.returncode == 0 and said in done.stderr
    assert said in protocol(toy.out)["registry_notes"]

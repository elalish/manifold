import json
import subprocess
import sys
from pathlib import Path

PUBLISHER = Path(__file__).parent / "publish_weekly_benchmark_results.py"
METADATA = {name: name for name in (
    "commit_sha", "workflow", "runner", "os", "compiler", "cpu_model", "cpu_count")}


def publish(tmp_path, run_id, editor_load=None):
    suite = tmp_path / f"suite-{run_id}"
    suite.mkdir()
    metadata = {**METADATA, "timestamp": "2026-12-06T02:00:00Z"}
    (suite / "result.json").write_text(json.dumps({"metadata": metadata}))
    (suite / "summary.md").write_text("summary\n")
    args = [sys.executable, PUBLISHER, suite, tmp_path / "data"]
    if editor_load:
        args += ["--editor-load", editor_load]
    subprocess.run(args, check=True, env={"GITHUB_RUN_ID": run_id})
    index = json.loads((tmp_path / "data/weekly/index.json").read_text())
    return next(run for run in index["runs"] if run["run_id"] == run_id)


def test_editor_load_is_stored_beside_the_result(tmp_path):
    editor = tmp_path / "editor-load.json"
    editor.write_text('{"cells": []}\n')
    entry = publish(tmp_path, "1", editor)
    assert entry["editor_load_path"] == "weekly/2026/12/06/1/editor-load.json"
    assert (tmp_path / "data" / entry["editor_load_path"]).read_text() == editor.read_text()


def test_missing_editor_load_still_publishes(tmp_path):
    entry = publish(tmp_path, "2", tmp_path / "absent.json")
    assert "editor_load_path" not in entry
    assert (tmp_path / "data" / entry["result_path"]).exists()

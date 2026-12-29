"""Tests for report_master_failure.py, with the GitHub API replaced by a dict."""

import json

import pytest

import report_master_failure as report

START = "2026-01-02T03:04:05Z"
OK = {"name": "Set up job", "conclusion": "success"}


def job(name, conclusion="failure", steps=("Build",), note=""):
    steps = [OK, *({"name": s, "conclusion": conclusion} for s in steps)]
    return {
        "name": name,
        "conclusion": conclusion,
        "steps": steps,
        "id": note,
        "started_at": START,
    }


@pytest.fixture
def github(tmp_path, monkeypatch):
    """Deliver runs to the script. Keeps the issue and the comments."""
    state = {"issue": None, "comments": [], "jobs": []}

    def api(path, method="GET", **fields):
        if path.endswith("/comments"):
            state["comments"].append(fields["body"])
        elif method != "GET":
            state["issue"] = {"number": 1, "html_url": "", **fields}
            return state["issue"]
        elif "/jobs?" in path:
            return {"jobs": state["jobs"]}
        elif "/check-runs/" in path:
            return [{"message": path.split("/")[-2]}]
        elif "/issues?" in path:
            return [state["issue"]] if state["issue"] else []
        elif "/runs?" in path:
            return {"workflow_runs": []}

    def deliver(run_id, *jobs, conclusion="failure", workflow="CI", attempt=1):
        state["jobs"] = jobs
        run = {
            "id": run_id,
            "run_attempt": attempt,
            "run_number": run_id,
            "workflow_id": 1,
            "conclusion": conclusion,
            "head_sha": "abc",
            "html_url": f"https://github.com/o/r/actions/runs/{run_id}",
            "run_started_at": START,
        }
        repository = {"full_name": "o/r", "html_url": "https://github.com/o/r"}
        event = tmp_path / "event.json"
        event.write_text(
            json.dumps(
                {
                    "workflow_run": run,
                    "workflow": {"name": workflow},
                    "repository": repository,
                }
            )
        )
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
        report.main()
        body = state["issue"]["body"] if state["issue"] else ""
        return [line for line in body.splitlines() if report.parse_row(line)]

    monkeypatch.setattr(report, "api", api)
    deliver.state = state
    return deliver


def test_only_real_failures_are_listed(github):
    no_runner = {**job("No runner"), "steps": []}
    sibling = job("Sibling", "cancelled", note="The operation was canceled.")
    assert github(1, no_runner, job("CI passed")) == []
    hung = job("Hung", "cancelled", note="exceeded the maximum execution time of 1m")
    (row,) = github(2, no_runner, sibling, hung, job("A"), job("CI passed"))
    assert "| `Hung` at `Build` (timed out)<br>`A` at `Build` |" in row


def test_rerun_of_another_job_lists_nothing_twice(github):
    github(1, job("A"))
    old = {**job("A"), "started_at": "2026-01-01T00:00:00Z"}
    assert len(github(1, old, job("CI passed"), attempt=2)) == 1
    assert len(github(1, job("A"), attempt=3)) == 2


def setup_failure(name, step):
    ran = [] if step == "Set up job" else [OK]
    return {**job(name), "steps": [*ran, {"name": step, "conclusion": "failure"}]}


@pytest.mark.parametrize("step", ["Set up job", "Initialize containers"])
def test_setup_failure_is_listed_once_reruns_are_over(github, step):
    failed = setup_failure("A", step)
    no_runner = {**job("No runner"), "steps": []}
    for attempt in (1, 2):
        assert github(1, failed, no_runner, job("CI passed"), attempt=attempt) == []
    (row,) = github(1, failed, job("CI passed"), attempt=3)
    assert f"`A` at `{step}`" in row


def test_setup_failure_is_listed_at_once_without_a_rerun(github):
    failed = setup_failure("A", "Set up job")
    # Another job that ran and didn't succeed blocks the rerun.
    sibling = job("Sibling", "cancelled", note="The operation was canceled.")
    assert len(github(1, failed, sibling)) == 1
    assert "`A`" in github(2, failed, job("B"))[0]
    assert len(github(3, failed, workflow="Deploy documentation")) == 3
    assert len(github(4, failed, conclusion="cancelled")) == 4


def test_comment_only_for_a_job_not_listed(github):
    github(1, job("A"))
    github(2, job("A"), conclusion="success")
    github(3, job("A"))
    assert github.state["comments"] == []
    github(4, job("A"), job("B"))
    github(5, job("A"), workflow="macOS")
    assert [c.splitlines()[2:] for c in github.state["comments"]] == [
        ["- `B` at `Build`"],
        ["- `A` at `Build`"],
    ]


def test_green_run_marks_earlier_rows_of_its_workflow(github):
    github(1, job("A"))
    github(2, job("A"), workflow="macOS")
    github(5, job("A"))
    rows = github(3, conclusion="success")
    assert [row.endswith("[CI #3](%s) |" % row_url(3)) for row in rows] == [
        False,
        False,
        True,
    ]


def row_url(run_id):
    return f"https://github.com/o/r/actions/runs/{run_id}/attempts/1"


def test_text_people_add_is_kept(github):
    github(1, job("A"))
    issue = github.state["issue"]
    issue["body"] = "Note\r\n" + issue["body"].replace("\n", "\r\n") + "\r\nEnd"
    assert len(github(2, job("A"))) == 2
    lines = issue["body"].splitlines()
    now = github.state["issue"]["body"].splitlines()
    assert [line for line in now if line in lines] == lines


def test_long_table_keeps_the_rare_failure(github):
    github(1, job("Rare"))
    for run_id in range(2, 300):
        rows = github(run_id, job("Common"))
    assert sum(map(len, rows)) < report.MAX_TABLE + 1000
    assert "`Rare`" in rows[-1]

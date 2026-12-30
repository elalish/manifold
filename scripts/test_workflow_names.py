"""A workflow_run trigger lists workflows by name, and GitHub ignores a name that
doesn't exist. These tests fail when such a list is out of date."""

from pathlib import Path

import yaml

from report_master_failure import RERUN_WORKFLOWS

WORKFLOWS = Path(__file__).parent.parent / ".github" / "workflows"
REPORTER = "Report master failures"
# Workflows that run on their own but don't get their failures reported.
NOT_REPORTED = {REPORTER, "Rerun infrastructure failures"}


def load_triggers():
    """The triggers of each workflow, by workflow name."""
    triggers = {}
    for path in [*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")]:
        # BaseLoader keeps everything as text. safe_load reads the key `on` as true.
        workflow = yaml.load(path.read_text(encoding="utf-8"), yaml.BaseLoader)
        on = workflow["on"]
        if isinstance(on, str):
            on = [on]
        name = workflow.get("name", f".github/workflows/{path.name}")
        assert name not in triggers, f"two workflows are named {name!r}"
        triggers[name] = on if isinstance(on, dict) else dict.fromkeys(on)
    return triggers


def test_listed_workflows_exist():
    triggers = load_triggers()
    for name, on in triggers.items():
        listed = set(on.get("workflow_run", {}).get("workflows", []))
        missing = listed - triggers.keys()
        assert not missing, f"{name!r} lists workflows that don't exist"


def test_master_failures_are_reported():
    triggers = load_triggers()
    on_their_own = {
        name
        for name, on in triggers.items()
        if on.keys() & {"push", "schedule", "workflow_run"}
    }
    listed = set(triggers[REPORTER]["workflow_run"]["workflows"])
    missing = on_their_own - listed - NOT_REPORTED
    assert not missing, (
        "these run on their own, so add them to report_master_failures.yml "
        "or to NOT_REPORTED in this test"
    )


def test_reporter_knows_which_workflows_are_rerun():
    rerun = load_triggers()["Rerun infrastructure failures"]["workflow_run"]
    assert set(rerun["workflows"]) == RERUN_WORKFLOWS

"""A workflow_run trigger lists workflows by name, and GitHub ignores a name that
doesn't exist. These tests fail when such a list is out of date."""

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).parent.parent / ".github" / "workflows"
REPORTER = "Report master failures"
# Workflows that run on their own but don't get their failures reported.
NOT_REPORTED = {REPORTER, "Rerun infrastructure failures"}


def load_triggers():
    """The triggers of each workflow, by workflow name."""
    triggers = {}
    for path in [*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")]:
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        # YAML 1.1 reads the key `on` as true.
        on = workflow[True]
        if isinstance(on, str):
            on = [on]
        name = workflow.get("name", f".github/workflows/{path.name}")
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
    assert not missing, "add these to report_master_failures.yml or NOT_REPORTED"

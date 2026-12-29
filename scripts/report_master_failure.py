#!/usr/bin/env python3
"""Record a finished master run in the open "Failures on master" issue.

Called by .github/workflows/report_master_failures.yml, whose workflow_run event
is the input. A failed run adds a row to the issue's table, opening the issue if
there is none. A job that the table doesn't list yet also gets a comment, since
edits notify nobody. A green run fills in the last column of its workflow's
earlier rows. A person closes the issue.

The table is the only state. Lines that aren't its rows are left as they are, so
people can write in the description.
"""

import json
import os
import re
import subprocess

TITLE = "Failures on master"
MARKER = "<!-- master-failures: the workflow finds this issue by this line -->"
INTRO = f"""{MARKER}
These runs failed on master. Jobs that never got a runner are not listed. A run that failed only during setup may be rerun first, and is listed if the last rerun fails too.

New failures are added to the table. A comment is posted only for a job that the table doesn't list yet. Write notes above or below the table, since old rows are removed when it gets long. Close this issue once the failures are dealt with. The next failure opens a new one."""
HEADER = (
    "| Run | Started | Failed jobs | Commits since the last green run | Passed again |"
)
DIVIDER = "|---|---|---|---|---|"
# rerun_infra_failures.yml reruns a failed run of these workflows when every
# failed job stopped during setup, until this attempt.
RERUN_WORKFLOWS = {"CI", "macOS"}
LAST_ATTEMPT = 3
# In characters. An issue body holds 65536.
MAX_TABLE = 20000


def api(path, method="GET", **fields):
    command = ["gh", "api", "--method", method, path]
    if fields:
        command += ["--input", "-"]
    result = subprocess.run(
        command, input=json.dumps(fields), check=True, stdout=subprocess.PIPE, text=True
    )
    return json.loads(result.stdout)


def code(text):
    """Text as a code span that fits in a table cell. Mentions don't work in one."""
    return "`" + re.sub(r"[`|<>\s]+", " ", text) + "`"


def failed_in_setup(job):
    """Whether the job stopped before its own steps."""
    failed = [s["name"] for s in job["steps"] if s["conclusion"] == "failure"]
    setup = ("Set up job", "Initialize containers")
    return not job["steps"] or bool(failed and failed[0] in setup)


def find_failures(repo, run, workflow):
    """The jobs that ran and failed, each with its text for the issue."""
    path = f"{repo}/actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs"
    jobs = api(f"{path}?per_page=100")["jobs"]
    if not jobs and run["conclusion"] != "cancelled":
        return {"`workflow file`": "`workflow file` at `startup`"}
    bad = [j for j in jobs if j["conclusion"] not in ("success", "skipped")]
    # "CI passed" fails whenever another job does.
    if len(bad) > 1:
        bad = [j for j in bad if j["name"] != "CI passed"]
    may_rerun = (
        workflow in RERUN_WORKFLOWS
        and run["conclusion"] == "failure"
        and run["run_attempt"] < LAST_ATTEMPT
    )
    if may_rerun and all(map(failed_in_setup, bad)):
        return {}
    failures = {}
    for job in bad:
        # A job that never got a runner has no steps. A rerun lists the jobs it
        # didn't run again with their old start time.
        if not job["steps"] or job["started_at"] < run["run_started_at"]:
            continue
        note = ""
        if job["conclusion"] == "cancelled":
            # A job over its timeout-minutes reads cancelled, like one stopped
            # because another job failed. Only the annotations differ.
            notes = api(f"{repo}/check-runs/{job['id']}/annotations?per_page=100")
            if not any(
                "exceeded the maximum execution time" in n["message"] for n in notes
            ):
                continue
            note = " (timed out)"
        # A step that was cut off reads cancelled, or has no conclusion.
        step = next(
            (
                s["name"]
                for s in job["steps"]
                if s["conclusion"] not in ("success", "skipped")
            ),
            "unknown step",
        )
        name = code(job["name"])
        failures[name] = f"{name} at {code(step)}{note}"
    return failures


def parse_row(line):
    """The workflow, run id and failed jobs of a table row. None for other lines."""
    match = re.match(r"\| \[([^]]+) #\d+\]\(\S+/actions/runs/(\d+)/", line)
    if match:
        jobs = {(match[1], job) for job in re.findall(r"(`[^`]+`) at `", line)}
        return match[1], int(match[2]), jobs


def main():
    with open(os.environ["GITHUB_EVENT_PATH"]) as file:
        event = json.load(file)
    run = event["workflow_run"]
    workflow = event["workflow"]["name"]
    repo = f"repos/{event['repository']['full_name']}"
    run_url = f"{run['html_url']}/attempts/{run['run_attempt']}"
    run_link = f"[{workflow} #{run['run_number']}]({run_url})"

    green = run["conclusion"] == "success"
    failures = {} if green else find_failures(repo, run, workflow)
    if not green and not failures:
        print("Nothing to report.")
        return

    issues = api(f"{repo}/issues?creator=github-actions[bot]&state=open&per_page=100")
    issue = next((i for i in issues if MARKER in (i["body"] or "")), None)
    if green and not issue:
        print("No open issue.")
        return
    # Editing on the web turns line ends into \r\n.
    old = (issue["body"] if issue else INTRO).splitlines()
    lines = list(old)

    if green:
        for i, line in enumerate(lines):
            row = parse_row(line)
            if row and row[0] == workflow and row[1] <= run["id"]:
                if line.endswith("| |"):
                    lines[i] = f"{line[:-1]}{run_link} |"
    elif not any(line.startswith(f"| {run_link} ") for line in lines):
        known = set().union(*(row[2] for row in map(parse_row, lines) if row))
        new = [text for job, text in failures.items() if (workflow, job) not in known]
        # Before the edit, so that an error in between repeats the comment on a
        # rerun and doesn't lose it.
        if issue and new:
            text = "\n- ".join([f"Newly failing in {run_link}:\n", *new])
            api(f"{repo}/issues/{issue['number']}/comments", "POST", body=text)

        path = f"{repo}/actions/workflows/{run['workflow_id']}/runs"
        runs = api(f"{path}?branch=master&status=success&per_page=50")["workflow_runs"]
        head = run["head_sha"]
        commits = "unknown"
        for r in runs:
            # The branch filter also matches a pull request from a branch
            # named master.
            if r["event"] != "pull_request" and r["id"] < run["id"]:
                base = r["head_sha"]
                url = f"{event['repository']['html_url']}/compare/{base}...{head}"
                commits = f"[{base[:9]}...{head[:9]}]({url})"
                break
        started = run["run_started_at"][:10]
        jobs = "<br>".join(failures.values())
        if DIVIDER not in lines:
            lines += ["", HEADER, DIVIDER]
        lines.insert(
            lines.index(DIVIDER) + 1,
            f"| {run_link} | {started} | {jobs} | {commits} | |",
        )

        # Past the limit, keep only rows with a job that no newer row has, so
        # that a rare failure stays. Past twice the limit, keep none.
        size, seen = 0, set()
        for line in list(lines):
            if row := parse_row(line):
                size += len(line)
                if size > MAX_TABLE and (row[2] <= seen or size > 2 * MAX_TABLE):
                    lines.remove(line)
                seen |= row[2]

    body = "\n".join(lines)
    if not issue:
        issue = api(f"{repo}/issues", "POST", title=TITLE, body=body)
    elif lines != old:
        api(f"{repo}/issues/{issue['number']}", "PATCH", body=body)
    print(issue["html_url"])


if __name__ == "__main__":
    main()

import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "set_version.py"


@pytest.fixture
def repo(tmp_path):
    """A copy of every file set_version.py edits, and the Rust publish guard."""
    files = (
        [
            "CMakeLists.txt",
            "Doxyfile",
            "pyproject.toml",
            "flake.nix",
            "bindings/wasm/package.json",
            "bindings/wasm/manifold-cad/package.json",
            "bindings/wasm/package-lock.json",
            "scripts/test-cmake.sh",
            "scripts/test-pkgconfig.sh",
            "bindings/rust/Cargo.toml",
            "bindings/rust/Cargo.lock",
            "bindings/rust/scripts/check-publish-guard.py",
            "bindings/rust/scripts/test-publish-guard.py",
        ]
        + [
            p.relative_to(ROOT).as_posix()
            for p in ROOT.glob("bindings/rust/crates/*/Cargo.toml")
        ]
        + [
            p.relative_to(ROOT).as_posix()
            for p in ROOT.glob("bindings/wasm/examples/*/package-lock.json")
        ]
    )
    for f in files:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, tmp_path / f)
    # Version lines that are not the crates', which set_version.py must
    # leave alone.
    with open(tmp_path / "bindings/rust/Cargo.toml", "a") as f:
        f.write(DECOYS)
    return tmp_path


DECOYS = """
[workspace.dependencies.decoy-table]
version = "9.8.7"

[workspace.dependencies.decoy-pin]
version = "=9.8.6"
"""


def run(root, version):
    return subprocess.run(
        [sys.executable, SCRIPT, version, "--root", root],
        capture_output=True,
        text=True,
    )


def read_versions(root):
    """Every version each ecosystem would see, read back from the files."""
    text = (root / "CMakeLists.txt").read_text()
    cmake = re.search(
        r"MAJOR (\d+)\)\s*set\(\S+ (\d+)\)\s*set\(\S+ (\d+)\)\s*"
        r'set\(MANIFOLD_VERSION_SUFFIX "([^"]*)"\)',
        text,
    ).groups()
    wasm = root / "bindings/wasm"
    cad = json.loads((wasm / "manifold-cad/package.json").read_text())
    return {
        "cmake": "{}.{}.{}{}".format(*cmake),
        "doxygen": re.search(
            r"(?m)^PROJECT_NUMBER[ \t]*=[ \t]*(.*)$", (root / "Doxyfile").read_text()
        )[1],
        "npm": json.loads((wasm / "package.json").read_text())["version"],
        "cad": cad["version"],
        "pin": cad["dependencies"]["manifold-3d"],
        "python": re.search(
            r'(?m)^version = "(.*)"', (root / "pyproject.toml").read_text()
        )[1],
        "nix": re.search(
            r'manifold-version = "(.*)"', (root / "flake.nix").read_text()
        )[1],
        "rust": rust_versions(root),
    }


def rust_versions(root):
    """The Rust workspace's version, if every place that carries it agrees.

    The workspace version, the pins on the crates in [workspace.dependencies]
    and the Cargo.lock entry of every workspace member, which are the entries
    with no source. A disagreement shows up as a set.
    """
    rust = root / "bindings/rust"
    manifest = tomllib.loads((rust / "Cargo.toml").read_text())["workspace"]
    found = {manifest["package"]["version"]}
    found |= {
        dep["version"].removeprefix("=")
        for dep in manifest["dependencies"].values()
        if "path" in dep
    }
    lock = tomllib.loads((rust / "Cargo.lock").read_text())
    found |= {p["version"] for p in lock["package"] if "source" not in p}
    return found.pop() if len(found) == 1 else found


@pytest.mark.parametrize(
    "version, python",
    [
        ("4.0.0-alpha.0", "4.0.0a0"),
        ("4.0.0", "4.0.0"),
        ("4.1.0-alpha.0", "4.1.0a0"),
        ("4.0.1", "4.0.1"),
        ("4.1.0-alpha.12", "4.1.0a12"),
    ],
)
def test_every_ecosystem_gets_its_form(repo, version, python):
    # From whatever the repo holds now, then from a release and from a
    # prerelease, since a file must be matched in either form.
    for start in [None, "9.9.9", "9.9.9-alpha.3"]:
        if start:
            assert run(repo, start).returncode == 0
        result = run(repo, version)
        assert result.returncode == 0, result.stderr
        assert read_versions(repo) == {
            "cmake": version,
            "doxygen": version,
            "npm": version,
            "cad": version,
            "pin": version,
            "python": python,
            "nix": version,
            "rust": version,
        }
        assert run(repo, version).stdout.startswith("Already at")
        assert (repo / "bindings/rust/Cargo.toml").read_text().endswith(DECOYS)


def reorder_package(text):
    # version after another key in [workspace.package].
    return re.sub(
        r'(\[workspace\.package\]\n)(version = "[^"]+"\n)(.*\n)', r"\1\3\2", text
    )


def reorder_pins(text):
    # version before path in each pin's inline table.
    return re.sub(r'\{ (path = "[^"]+"), (version = "[^"]+")', r"{ \2, \1", text)


def crlf(text):
    return text.replace("\n", "\r\n")


@pytest.mark.parametrize("reformat", [reorder_package, reorder_pins, crlf])
def test_rust_manifest_format_does_not_matter(repo, reformat):
    manifest = repo / "bindings/rust/Cargo.toml"
    # read_text() gives LF line endings whatever the checkout has.
    original = manifest.read_text()
    changed = reformat(original)
    assert changed != original
    manifest.write_bytes(changed.encode())
    result = run(repo, "4.1.0")
    assert result.returncode == 0, result.stderr
    assert read_versions(repo)["rust"] == "4.1.0"


def test_doxygen_line_endings_do_not_matter(repo):
    doxyfile = repo / "Doxyfile"
    doxyfile.write_bytes(crlf(doxyfile.read_text()).encode())
    result = run(repo, "4.1.0")
    assert result.returncode == 0, result.stderr
    assert read_versions(repo)["doxygen"] == "4.1.0"
    assert b"\n" not in doxyfile.read_bytes().replace(b"\r\n", b"")


def test_rust_lockfile_line_endings_do_not_matter(repo):
    # A Windows checkout can give Cargo.lock CRLF line endings.
    lock = repo / "bindings/rust/Cargo.lock"
    lock.write_bytes(crlf(lock.read_text()).encode())
    result = run(repo, "4.1.0")
    assert result.returncode == 0, result.stderr
    assert read_versions(repo)["rust"] == "4.1.0"
    assert b"\n" not in lock.read_bytes().replace(b"\r\n", b"")


def test_rust_carrier_that_stops_matching_fails(repo):
    # One crate's lock entry in a form the edit does not expect: the bump
    # must fail rather than leave that entry behind.
    lock = repo / "bindings/rust/Cargo.lock"
    text = lock.read_text()
    lock.write_text(
        text.replace('name = "manifold-csg"\n', 'name = "manifold-csg"\n\n', 1)
    )
    result = run(repo, "4.1.0")
    assert result.returncode != 0
    assert "Cargo.lock: no match" in result.stderr, result.stderr


@pytest.mark.parametrize(
    "bad",
    [
        "v4.0.0",
        "4.0",
        "4.0.0-beta.1",
        "4.0.0-alpha",
        "4.0.0a0",
        "04.0.0",
        "4.0.0-alpha.01",
        "4.0.0\n",
        "4.0.0-alpha.0\n",
    ],
)
def test_rejects(repo, bad):
    before = read_versions(repo)
    assert run(repo, bad).returncode != 0
    assert read_versions(repo) == before


def lock_versions(lock):
    """Every manifold-3d / manifold-cad version a lockfile records."""
    data = json.loads(lock.read_text())
    found = []
    if data.get("name") == "manifold-3d":
        found.append(data["version"])
    for key, entry in data["packages"].items():
        if entry.get("link") or "resolved" in entry:
            continue
        if entry.get("name") == "manifold-3d" or key.endswith("manifold-cad"):
            found.append(entry["version"])
        pin = entry.get("dependencies", {}).get("manifold-3d")
        if pin and not pin.startswith("file:"):
            found.append(pin)
    return found


@pytest.mark.parametrize("version", ["4.1.0-alpha.0", "4.0.1"])
def test_every_carrier_follows(repo, version):
    assert run(repo, version).returncode == 0
    for lock in repo.glob("bindings/wasm/**/package-lock.json"):
        found = lock_versions(lock)
        assert found and set(found) == {version}, (lock, found)
        # Packages from the registry, such as released runtimes, are left
        # as they were.
        original = json.loads((ROOT / lock.relative_to(repo)).read_text())
        for key, entry in json.loads(lock.read_text())["packages"].items():
            if "resolved" in entry:
                assert entry == original["packages"][key], key
    numbers = version.split("-")[0]
    packed = numbers.replace(".", ", ")
    cmake = (repo / "scripts/test-cmake.sh").read_text()
    assert f'find_package(manifold "{numbers}"' in cmake
    assert f"MANIFOLD_VERSION_NUMBER({packed})" in cmake
    pc = (repo / "scripts/test-pkgconfig.sh").read_text()
    assert f"MANIFOLD_VERSION_NUMBER({packed})" in pc


@pytest.mark.parametrize("version", ["4.1.0", "4.2.0-alpha.0", "0.0.1"])
def test_rust_publish_guard_follows(repo, version):
    # rust.yml runs the guard and its test on the release PR this opens.
    assert run(repo, version).returncode == 0
    for script in ["check-publish-guard.py", "test-publish-guard.py"]:
        result = subprocess.run(
            [sys.executable, repo / "bindings/rust/scripts" / script],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, script + result.stdout + result.stderr


def test_repo_versions_agree(repo):
    # The repo as committed: re-applying its own version changes nothing.
    version = read_versions(repo)["npm"]
    result = run(repo, version)
    assert result.stdout.startswith("Already at"), result.stdout + result.stderr


def check_tags(root, tags):
    lines = "".join(f"0123abcd\trefs/tags/{t}\n" for t in tags)
    return subprocess.run(
        [sys.executable, SCRIPT, "--check-tags", "--root", root],
        input=lines,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "version, newest, passes",
    [
        ("4.0.0-alpha.0", "3.5.5", True),
        ("4.0.0", "4.0.0", True),
        ("4.1.0-alpha.0", "4.0.0", True),
        ("4.0.0-alpha.0", "4.0.0", False),
        ("3.5.1", "3.5.5", False),
        ("9.9.9", "10.0.0", False),
        ("4.9.0", "4.10.0", False),
        ("4.0.9", "4.0.10", False),
        ("4.0.0-alpha.0", "4.0.0-alpha.1", False),
        ("4.10.0-alpha.0", "4.9.1", True),
    ],
)
def test_check_tags(repo, version, newest, passes):
    assert run(repo, version).returncode == 0
    tags = ["v1.0.0", f"v{newest}", "v2.3.1a", "v99.0.0-beta.1", "a/v99.0.0", "latest"]
    result = check_tags(repo, tags)
    assert (result.returncode == 0) == passes, result.stdout + result.stderr


def test_check_tags_finds_the_newest(repo):
    # Neither the last tag nor the greatest string is the newest release.
    assert run(repo, "4.9.1").returncode == 0
    assert check_tags(repo, ["v4.10.0", "v4.9.0", "v4.2.0"]).returncode != 0


def test_check_tags_needs_a_release(repo):
    assert check_tags(repo, []).returncode != 0
    assert check_tags(repo, ["v2.3.1a"]).returncode != 0

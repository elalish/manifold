import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "set_version.py"


@pytest.fixture
def repo(tmp_path):
    """A copy of every file set_version.py edits."""
    files = [
        "CMakeLists.txt",
        "pyproject.toml",
        "flake.nix",
        "bindings/wasm/package.json",
        "bindings/wasm/manifold-cad/package.json",
        "bindings/wasm/package-lock.json",
        "scripts/test-cmake.sh",
        "scripts/test-pkgconfig.sh",
    ] + [
        p.relative_to(ROOT).as_posix()
        for p in ROOT.glob("bindings/wasm/examples/*/package-lock.json")
    ]
    for f in files:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, tmp_path / f)
    return tmp_path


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
        "npm": json.loads((wasm / "package.json").read_text())["version"],
        "cad": cad["version"],
        "pin": cad["dependencies"]["manifold-3d"],
        "python": re.search(
            r'(?m)^version = "(.*)"', (root / "pyproject.toml").read_text()
        )[1],
        "nix": re.search(
            r'manifold-version = "(.*)"', (root / "flake.nix").read_text()
        )[1],
    }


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
            "npm": version,
            "cad": version,
            "pin": version,
            "python": python,
            "nix": version,
        }
        assert run(repo, version).stdout.startswith("Already at")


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
        # Packages from the registry, such as released runtimes, keep the
        # version in their tarball name.
        for key, entry in json.loads(lock.read_text())["packages"].items():
            if "resolved" in entry and entry.get("name") == "manifold-3d":
                assert entry["resolved"].endswith(f"-{entry['version']}.tgz"), key
    numbers = version.split("-")[0]
    packed = numbers.replace(".", ", ")
    cmake = (repo / "scripts/test-cmake.sh").read_text()
    assert f'find_package(manifold "{numbers}"' in cmake
    assert f"MANIFOLD_VERSION_NUMBER({packed})" in cmake
    pc = (repo / "scripts/test-pkgconfig.sh").read_text()
    assert f"MANIFOLD_VERSION_NUMBER({packed})" in pc

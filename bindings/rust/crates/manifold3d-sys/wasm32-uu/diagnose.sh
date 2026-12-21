#!/usr/bin/env bash
# Collect host + toolchain info for a wasm32-unknown-unknown build of
# manifold3d-sys, to attach to a bug report after checking it for anything
# private (it prints paths, environment variables and git state):
#
#   bash crates/manifold3d-sys/wasm32-uu/diagnose.sh > bugreport.txt 2>&1
#
# Changes nothing, and asks rustup not to install the pinned toolchain.
# Sections mirror the LLVM search in build/wasm.rs (find_llvm /
# candidate_llvm_bin_dirs) so the report says what the build script would
# see.

set -u
export RUSTUP_AUTO_INSTALL=0

# Resolve the cargo workspace (bindings/rust) from this script's location
# so users can run it from anywhere (target/ below is resolved relative
# to it, not pwd).
script_dir="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$script_dir/../../.." && pwd)"
cd "$repo_root"

section() {
    printf '\n=== %s ===\n' "$1"
}

# Run a command if available; otherwise print "(not installed)".
safe() {
    if command -v "$1" >/dev/null 2>&1; then
        "$@" 2>&1 || printf '(exit %d)\n' "$?"
    else
        printf '(%s not installed)\n' "$1"
    fi
}

# Tail a file with a header, capped to N lines, if it exists.
tail_file() {
    local path="$1" lines="$2"
    if [ -f "$path" ]; then
        printf '\n--- %s (last %s lines) ---\n' "$path" "$lines"
        tail -n "$lines" "$path"
    fi
}

section "Bug report header"
printf 'date:        %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf 'pwd:         %s\n' "$(pwd)"
if command -v git >/dev/null 2>&1 && git rev-parse --git-dir >/dev/null 2>&1; then
    printf 'git sha:     %s\n' "$(git rev-parse HEAD)"
    printf 'git branch:  %s\n' "$(git rev-parse --abbrev-ref HEAD)"
    printf 'dirty files: %s\n' "$(git status --porcelain | wc -l | tr -d ' ')"
else
    printf 'git:         (not a git checkout)\n'
fi

section "Host"
printf 'uname:       %s\n' "$(uname -a)"
if [ -f /etc/os-release ]; then
    printf -- '--- /etc/os-release ---\n'
    cat /etc/os-release
fi
if command -v sw_vers >/dev/null 2>&1; then
    printf -- '--- sw_vers ---\n'
    sw_vers
fi

section "Rust toolchain"
safe rustc -vV
printf -- '--- cargo ---\n'
safe cargo -vV
printf -- '--- rustup show active-toolchain ---\n'
safe rustup show active-toolchain
printf -- '--- rustup target list (wasm32) ---\n'
if command -v rustup >/dev/null 2>&1; then
    rustup target list --installed 2>&1 | grep -i wasm32 || printf '(no wasm32 targets installed)\n'
else
    printf '(rustup not installed)\n'
fi

section "Build tools"
safe cmake --version
printf -- '--- make ---\n'
if command -v make >/dev/null 2>&1; then
    make --version 2>&1 | head -1
else
    printf '(make not installed)\n'
fi
printf -- '--- ninja ---\n'
safe ninja --version
printf -- '--- git ---\n'
safe git --version
printf -- '--- node ---\n'
safe node --version

section "LLVM search"
# Mirrors candidate_llvm_bin_dirs() in build/wasm.rs. For each candidate:
# does clang++ exist there, what does --version say, and are the
# libc++ headers we'd consume present?
probe_llvm_dir() {
    local bin_dir="$1"
    local clangpp="$bin_dir/clang++"
    if [ ! -e "$clangpp" ]; then
        printf '%-50s (no clang++)\n' "$bin_dir"
        return
    fi
    local ver
    ver=$("$clangpp" --version 2>&1 | head -1)
    printf '%-50s %s\n' "$bin_dir" "$ver"
    local llvm_root
    llvm_root="$(dirname -- "$bin_dir")"
    local found=""
    for rel in include/c++/v1 lib/c++/v1; do
        if [ -f "$llvm_root/$rel/vector" ]; then
            found="$llvm_root/$rel"
            break
        fi
    done
    if [ -n "$found" ]; then
        printf '  libc++ headers: %s\n' "$found"
    else
        printf '  libc++ headers: (NOT FOUND under %s)\n' "$llvm_root"
    fi
}

# A set override is the only dir the build tries. A blank one counts as
# unset. Otherwise the same order as candidate_llvm_bin_dirs() in
# build/wasm.rs, which stops at the first dir with clang++ and headers.
if [ -n "$(printf '%s' "${MANIFOLD3D_LLVM_BIN_DIR-}" | tr -d '[:space:]')" ]; then
    case "$MANIFOLD3D_LLVM_BIN_DIR" in
    /*)
        printf 'MANIFOLD3D_LLVM_BIN_DIR is set, so the build tries only:\n'
        probe_llvm_dir "$MANIFOLD3D_LLVM_BIN_DIR"
        ;;
    *)
        printf 'MANIFOLD3D_LLVM_BIN_DIR is %s, which is not an absolute path.\n' \
            "$MANIFOLD3D_LLVM_BIN_DIR"
        printf 'The build rejects it.\n'
        ;;
    esac
else
    for v in 22 21 20; do
        probe_llvm_dir "/opt/homebrew/opt/llvm@${v}/bin"
        probe_llvm_dir "/usr/local/opt/llvm@${v}/bin"
        probe_llvm_dir "/usr/lib/llvm-${v}/bin"
    done
    probe_llvm_dir "/opt/homebrew/opt/llvm/bin"
    probe_llvm_dir "/usr/local/opt/llvm/bin"
fi
printf '\n--- clang++ on PATH (the build does not use it) ---\n'
if command -v clang++ >/dev/null 2>&1; then
    # `which -a` is non-portable; fall back to a manual PATH walk.
    type -a clang++ 2>/dev/null || command -v clang++
    clang++ --version 2>&1 | head -1
else
    printf '(no clang++ on PATH)\n'
fi

section "System libc++ shadow check"
# A failure seen in the field: system libc++ at /usr/include/c++/v1
# leaked into the build instead of the LLVM-versioned one. If this
# directory exists, it's a candidate culprit.
for path in /usr/include/c++/v1 /usr/include/c++/v1/__configuration/hardening.h; do
    if [ -e "$path" ]; then
        printf 'FOUND: %s\n' "$path"
    else
        printf 'absent: %s\n' "$path"
    fi
done

section "Environment variables"
for var in MANIFOLD3D_LLVM_BIN_DIR \
           CC CXX CFLAGS CXXFLAGS LDFLAGS \
           RUSTFLAGS CARGO_BUILD_TARGET \
           CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_LINKER \
           CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS \
           CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER \
           CMAKE_GENERATOR CMAKE_TOOLCHAIN_FILE; do
    if [ -n "${!var-}" ]; then
        printf '%s=%s\n' "$var" "${!var}"
    else
        printf '%s=<unset>\n' "$var"
    fi
done

section "Cached build state"
# Walk target/ for the most recent manifold3d-sys build dir and
# report on the manifold source it used, build tree and runtime archive
# that build.rs leaves there. Useful for diagnosing stale-cache issues
# and for confirming what the build was configured against.
shopt -s nullglob
# Honor CARGO_TARGET_DIR like cargo does. Cargo before 1.100 puts the
# build script's out dir at build/manifold3d-sys-<hash>/out, and 1.100
# at build/manifold3d-sys/<hash>/out, so look for both.
target_dir="${CARGO_TARGET_DIR:-target}"
printf 'target dir:  %s\n' "$target_dir"
build_dirs=()
for d in "$target_dir"/*/build/manifold3d-sys-*/out \
         "$target_dir"/*/build/manifold3d-sys/*/out \
         "$target_dir"/wasm32-unknown-unknown/*/build/manifold3d-sys-*/out \
         "$target_dir"/wasm32-unknown-unknown/*/build/manifold3d-sys/*/out; do
    [ -d "$d" ] && build_dirs+=("$d")
done
if [ "${#build_dirs[@]}" -eq 0 ]; then
    printf '(no manifold3d-sys build dirs under %s - nothing cached yet)\n' "$target_dir"
else
    # Prefer build dirs that hold a wasm32-uu build, since a host build
    # of manifold3d-sys leaves an out dir here too. Then pick the most
    # recently modified one. `ls -td` is portable enough.
    wasm_dirs=()
    for d in "${build_dirs[@]}"; do
        [ -d "$d/manifold-build-wasm32-uu" ] && wasm_dirs+=("$d")
    done
    if [ "${#wasm_dirs[@]}" -gt 0 ]; then
        build_dirs=("${wasm_dirs[@]}")
    else
        printf '(no wasm32-uu build found, showing the newest host build dir)\n'
    fi
    out_dir=$(ls -td "${build_dirs[@]}" 2>/dev/null | head -1)
    printf 'most recent: %s\n' "$out_dir"
    # build/source.rs writes the manifold source tree the build used, and
    # for wasm32-uu the clang++ on the next line.
    if [ -f "$out_dir/.source-stamp" ]; then
        printf '.source-stamp:\n'
        sed 's/^/  /' "$out_dir/.source-stamp"
        printf '\n'
    else
        printf '.source-stamp: (missing)\n'
    fi
    for lib in libmanifold_wasm_rt.a \
               manifold-build-wasm32-uu/src/libmanifold.a \
               manifold-build-wasm32-uu/bindings/c/libmanifoldc.a; do
        if [ -f "$out_dir/$lib" ]; then
            size=$(wc -c < "$out_dir/$lib" | tr -d ' ')
            printf '  %s (%s bytes)\n' "$lib" "$size"
        else
            printf '  %s (missing)\n' "$lib"
        fi
    done
    # build.rs finds the manifold archives by walking the build tree, so
    # list whatever is there in case the layout moved.
    if [ -d "$out_dir/manifold-build-wasm32-uu" ]; then
        printf -- '--- archives under manifold-build-wasm32-uu ---\n'
        find "$out_dir/manifold-build-wasm32-uu" -name '*.a' 2>/dev/null || true
    fi
    # Pull a few interesting lines out of CMakeCache.txt. The full file
    # is huge and noisy. These tell us what compiler and flags cmake
    # locked in.
    path="$out_dir/manifold-build-wasm32-uu/CMakeCache.txt"
    if [ -f "$path" ]; then
        printf '\n--- manifold-build-wasm32-uu/CMakeCache.txt (selected lines) ---\n'
        grep -E '^(CMAKE_(C|CXX)_COMPILER|CMAKE_AR|CMAKE_RANLIB|CMAKE_TOOLCHAIN_FILE|CMAKE_(C|CXX)_FLAGS|CMAKE_BUILD_TYPE|CMAKE_HOME_DIRECTORY|MANIFOLD_[A-Z_]+):' "$path" || \
            printf '(no matching lines)\n'
    fi
    # CMake's own diagnostic logs. When configure fails these are the
    # most useful artifacts. CMakeConfigureLog.yaml replaced the two
    # .log files in CMake 3.26.
    for log in manifold-build-wasm32-uu/CMakeFiles/CMakeError.log \
               manifold-build-wasm32-uu/CMakeFiles/CMakeOutput.log \
               manifold-build-wasm32-uu/CMakeFiles/CMakeConfigureLog.yaml; do
        tail_file "$out_dir/$log" 200
    done
fi

section "Footer"
cat <<'EOF'
What to attach: the output of this script (stdout+stderr), after
checking it for anything you would rather not post.

If you have a partial build failure log from `cargo build`, attach
that too — the cmake/make output streams live and isn't captured
here.

Re-run before posting if you've changed env vars or installed new
toolchain components.
EOF

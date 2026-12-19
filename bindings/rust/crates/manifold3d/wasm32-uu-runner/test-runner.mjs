#!/usr/bin/env node
// crates/manifold3d/wasm32-uu-runner/test-runner.mjs
//
// Cargo runner for wasm32-unknown-unknown test binaries, so that
// `cargo test --target wasm32-unknown-unknown` runs them under Node.
// .cargo/config.toml points `target.wasm32-unknown-unknown.runner` here.
// Cargo calls it as `test-runner.mjs <test.wasm> [libtest args...]`.
//
// A libtest binary on this target has no imports, exports a C `main`,
// and runs every test in-process, one after another. std has no stdout
// or stderr here (writes are discarded), so libtest prints nothing and
// arguments such as a test-name filter never reach it. What is left:
//
// - `main` returns 0 when every test passed (or was ignored).
// - A failing test panics, and with panic=abort that traps. The trap
//   stack names the test function. The panic message is lost.
//
// So a run stops at the first failure. Tests that need threads or
// unwinding are marked #[ignore] on this target.

import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';

if (process.argv.length < 3) {
    console.error('usage: test-runner.mjs <test.wasm> [args ignored]');
    process.exit(2);
}
const file = process.argv[2];
const extra = process.argv.slice(3);
if (extra.length > 0) {
    console.error(`note: libtest arguments are not supported on wasm32-unknown-unknown, ignoring: ${extra.join(' ')}`);
}

const { instance } = await WebAssembly.instantiate(fs.readFileSync(file), {});
const ex = instance.exports;
if (typeof ex.main !== 'function') {
    console.error(`${file}: no exported main. Is it a test or bin wasm?`);
    process.exit(2);
}

const name = path.basename(file);
Error.stackTraceLimit = 200;
const started = Date.now();
try {
    const rc = ex.main(0, 0);
    const secs = ((Date.now() - started) / 1000).toFixed(2);
    if (rc === 0) {
        console.log(`${name}: all tests passed or were ignored (${secs}s)`);
        process.exit(0);
    }
    console.error(`${name}: main returned ${rc} (${secs}s)`);
    process.exit(1);
} catch (e) {
    console.error(`${name}: trapped: ${e.message}`);
    // std has no stderr here, so the panic message is lost. The stack
    // names the failing test.
    const frames = String(e.stack).split('\n').map((l) => l.trim());
    console.error(frames.slice(1, 60).join('\n'));
    process.exit(101);
}

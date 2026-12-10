// tools/wasm-test-harness/run.mjs - Node runner for wasm-test-harness wasms.
//
// Loads a wasm produced by linking against wasm-cxx-shim-test-harness,
// invokes wcs_run_tests(), reads the log buffer and prints it. Exits 0
// when at least one test ran and every test passed, 1 otherwise.
//
// With --expect-fail-suite=S, tests in suite S must fail instead, and
// every other test must still pass. Each test is checked by name, so a
// broken check that turns one pass into a failure and another failure
// into a pass is still caught.
//
// Usage: node run.mjs [--expect-fail-suite=S] <wasm-file>

import fs from 'node:fs';
import process from 'node:process';

let failSuite = null;
let wasmPath;
for (const arg of process.argv.slice(2)) {
    if (arg.startsWith('--expect-fail-suite=')) {
        failSuite = arg.slice('--expect-fail-suite='.length);
    } else {
        wasmPath = arg;
    }
}
if (!wasmPath || failSuite === '') {
    console.error('usage: node run.mjs [--expect-fail-suite=S] <wasm-file>');
    process.exit(2);
}

const bytes = fs.readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(bytes, {});
const exp = instance.exports;

for (const required of ['wcs_run_tests', 'wcs_log_buffer', 'wcs_log_size', 'memory']) {
    if (!exp[required]) {
        console.error(`wasm is missing required export: ${required}`);
        console.error(`available exports: ${Object.keys(exp).join(', ')}`);
        process.exit(1);
    }
}

const failures = exp.wcs_run_tests();

const logPtr  = exp.wcs_log_buffer();
const logSize = exp.wcs_log_size();
const memory  = new Uint8Array(exp.memory.buffer, logPtr, logSize);
const log     = new TextDecoder('utf-8').decode(memory);

process.stdout.write(log);

// A wasm with no registered tests (a lost static initializer, an
// object left out of the link) would otherwise pass with 0 failures.
const summary = log.match(/wasm-test-harness: \d+ passed, \d+ failed, (\d+) total/);
if (!summary || Number(summary[1]) === 0) {
    console.error('run.mjs: no tests ran');
    process.exit(1);
}
// One entry per test, as harness.c writes it: "[ i/ n] Suite.Name ... "
// then either "ok" on the same line, or one "    FAIL file:line: expr"
// line per failed check followed by "FAILED (k assertion failures)" on
// its own line. Anchoring both forms keeps a FAIL line whose expression
// happens to end in "ok" from reading as a pass. The suite ends at the
// first dot.
const results = [...log.matchAll(
    /\[\s*\d+\/\s*\d+\] ([^.\s]+)\.(\S+) \.\.\. (?:(ok)\n|(?: {4}FAIL [^\n]*\n)+FAILED \(\d+ assertion failures\)\n)/g)];
if (results.length !== Number(summary[1])) {
    console.error(`run.mjs: parsed ${results.length} results, summary says ${summary[1]}`);
    process.exit(1);
}
const parsedFailures = results.filter(([, , , ok]) => ok === undefined).length;
if (parsedFailures !== failures) {
    console.error(`run.mjs: parsed ${parsedFailures} failures, wcs_run_tests() says ${failures}`);
    process.exit(1);
}
let wrong = 0;
for (const [, suite, name, ok] of results) {
    const shouldFail = suite === failSuite;
    if ((ok === 'ok') === shouldFail) {
        console.error(`run.mjs: ${suite}.${name} ${shouldFail ? 'passed but must fail' : 'failed'}`);
        ++wrong;
    }
}
if (failSuite !== null && !results.some(([, suite]) => suite === failSuite)) {
    console.error(`run.mjs: no tests in suite ${failSuite}`);
    ++wrong;
}
if (wrong > 0 || (failSuite === null && failures !== 0)) {
    process.exit(1);
}
process.exit(0);

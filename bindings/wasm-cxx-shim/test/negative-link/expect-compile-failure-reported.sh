#!/usr/bin/env bash
# test/negative-link/expect-compile-failure-reported.sh
#
# Runs expect-link-failure.sh (same arguments) on a source that does not
# compile. Passes only if that script exits nonzero AND says the compile
# failed: a script that printed the message but still exited 0 would
# reintroduce the false pass this guards against.
set -u

out=$(bash "$(dirname "$0")/expect-link-failure.sh" "$@" 2>&1)
rc=$?
printf '%s\n' "${out}"
if [ "${rc}" -ne 0 ] && printf '%s\n' "${out}" | grep -q 'the source did not compile'; then
    echo "negative-link compile-failure check: OK"
    exit 0
fi
echo "negative-link compile-failure check: FAIL (rc=${rc}, want nonzero and the compile-failure message)"
exit 1

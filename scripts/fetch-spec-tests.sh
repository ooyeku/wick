#!/bin/sh
# Fetches the official WebAssembly spec test suite and converts it to
# the JSON+wasm form `zig build spec` consumes.
#
# Requires: git, wast2json (from wabt — `brew install wabt`).
# Output: spec-tests/ (gitignored). Files wast2json cannot convert
# (proposals newer than its parser) are reported and skipped.
set -eu

REPO=https://github.com/WebAssembly/testsuite
OUT=spec-tests
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

command -v wast2json >/dev/null 2>&1 || {
    echo "error: wast2json not found (install wabt)" >&2
    exit 1
}

git clone --quiet --depth 1 "$REPO" "$TMP/testsuite"
mkdir -p "$OUT"

converted=0
skipped=0
for wast in "$TMP"/testsuite/*.wast; do
    name=$(basename "$wast" .wast)
    if wast2json "$wast" -o "$OUT/$name.json" >/dev/null 2>&1; then
        converted=$((converted + 1))
    else
        skipped=$((skipped + 1))
        printf 'skip (wast2json cannot parse): %s\n' "$name"
    fi
done

echo "converted $converted test files into $OUT/ ($skipped unconvertible)"

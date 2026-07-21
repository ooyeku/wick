# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- wasm 1.0 core execution: control flow, i32/i64 arithmetic, linear
  memory with bounded growth, globals, active data segments, and the
  bulk-memory ops LLVM toolchains emit.
- f32/f64 support: constants, loads/stores, comparisons, arithmetic
  (wasm-spec NaN, min/max zero-sign, round-ties-to-even `nearest`),
  conversions, reinterprets, and both trapping and saturating
  float→int truncations.
- Funcref tables: table + element section decoding, `call_indirect`
  with runtime signature checks and spec trap behavior.
- `Limits` + `instantiateWithLimits`: instruction fuel
  (`error.OutOfFuel`), call-depth cap (`error.CallDepthExceeded`),
  value-stack cap, host-imposed memory ceiling.
- Typed host bindings (`wick.bind`): comptime marshalling from native
  Zig signatures, including `[]const u8` parameters resolved through
  guest memory with bounds checks.
- Decoder hardening: every section count bounded against the bytes
  backing it, LEB128 overflow rejection, `MAX_FUNCTION_LOCALS` and
  `MAX_TABLE_ENTRIES` caps.
- Phase 0 instrumentation: `zig build bench` (four hand-assembled
  wasm workloads, MIPS via fuel metering), `zig build fuzz` (decode
  and execute targets), and `zig build spec` (official spec test
  suite scoreboard, populated by `scripts/fetch-spec-tests.sh`).

### Fixed

- Decoding a 5-byte negative i32 constant (e.g. `i32.const` of
  `i32.min`) panicked with an integer overflow in the sLEB128
  sign-extension instead of decoding correctly.
- Valid 10-byte sLEB128 i64 constants (e.g. `i64.const` of
  `i64.min`) were rejected with `error.InvalidModule`.
- sLEB128 final-byte payload bits that don't sign-extend are now
  rejected as malformed instead of silently discarded.
- Blocks with parameters (multi-value proposal) corrupted the value
  stack and crashed; they now fail loudly with `error.UnsupportedOp`,
  consistent with wick's other feature gaps.

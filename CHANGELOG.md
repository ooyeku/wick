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

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-07-25

First release: a small, dependency-free WebAssembly interpreter for
embedding plugin systems in Zig applications.

### Added

**Execution**

- wasm 1.0 core: control flow, i32/i64/f32/f64 arithmetic and
  comparisons, linear memory with bounded growth, globals, active
  data and element segments, and the `start` function.
- f32/f64 semantics to spec: NaN propagation, min/max zero-sign,
  round-ties-to-even `nearest`, conversions and reinterprets, and
  both trapping and saturating float→int truncations.
- Funcref tables with `call_indirect`, runtime signature-checked.
- The bulk-memory ops LLVM toolchains emit: `memory.copy`,
  `memory.fill`, `memory.init`, `data.drop`.
- Pre-decoded IR: each function body is translated once at decode
  time — immediates unpacked, branch targets resolved to direct
  indices, stack heights validated — and executed by a
  threaded-dispatch loop over preallocated stacks. Nothing inside
  the interpreter loop allocates. See [ROADMAP.md](ROADMAP.md) for
  the optimization phases and their measurements.

**Host API**

- `wick.Plugin`: decode + instantiate + limits in one call, with the
  layered `decode` / `instantiateWithLimits` / `invoke` API still
  reachable underneath.
- Typed host bindings (`wick.bind`): declare host functions with
  native Zig signatures and comptime codegen does the argument
  unpacking, including `[]const u8` parameters resolved through
  guest memory with bounds checks.
- Typed guest calls (`wick.guest.func`): resolve an export against a
  Zig function type and call it with native values. Signatures are
  checked at resolve time, so a missing export fails with
  `error.ExportNotFound` and a mismatched one with
  `error.SignatureMismatch` before any guest code runs.
- Guest memory helpers on `Instance`: `slice`, `readBytes`,
  `writeBytes`, `read`/`write` for little-endian scalars, and
  `readStruct`/`writeStruct` for `extern struct`s. Zig-layout
  structs and big-endian hosts are compile errors rather than silent
  misreads.
- `wick.GuestAllocator`: a bridge to whatever allocation exports a
  guest provides, named by the host — wasm has no allocation ABI to
  assume.

**Safety**

- Per-instance `Limits`: instruction fuel (`error.OutOfFuel`, so a
  runaway module fails instead of hanging its host), call-depth cap,
  value-stack size, and a memory ceiling the host imposes on top of
  whatever the module declares.
- Decoder hardening: every section count bounded against the bytes
  backing it, LEB128 overflow rejection, and caps on function locals
  and table entries — a forged header can't drive a giant allocation.
- Unimplemented instructions fail with `error.UnsupportedOp` when
  reached, never a silent miscomputation.

**Development**

- `zig build test` — unit tests.
- `zig build bench` — four hand-assembled wasm workloads reporting
  instruction counts and MIPS.
- `zig build fuzz` — decode and execute fuzz targets.
- `zig build spec` — the official WebAssembly spec test suite
  scoreboard, populated by `scripts/fetch-spec-tests.sh`.
- `zig build example` — builds the example plugin to wasm and runs
  the host that loads it.

### Known gaps

SIMD, threads, multi-memory, reference types beyond funcref tables,
and WASI are out of scope for now; modules using them fail with a
typed error rather than running incorrectly.

[Unreleased]: https://github.com/ooyeku/wick/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ooyeku/wick/releases/tag/v0.1.0

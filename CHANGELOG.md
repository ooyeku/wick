# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Typed guest calls (roadmap Phase 3).** `wick.guest.func` resolves
  an export against a Zig function type and returns a handle callable
  with native values — the mirror image of `wick.bind`. Signatures
  are checked at resolve time, so a missing export fails with
  `error.ExportNotFound` and a mismatched one with
  `error.SignatureMismatch` before any guest code runs.
- `wick.Plugin`: decode + instantiate + limits in one call, with
  `func`, `call`, and `hasFunc` on top and the layered API still
  reachable via `plugin.module` / `plugin.instance`.
- Guest memory helpers on `Instance`: `writeBytes`, `read`/`write`
  for little-endian scalars, and `readStruct`/`writeStruct` for
  `extern struct`s. Zig-layout structs and big-endian hosts are
  compile errors rather than silent misreads.
- `wick.GuestAllocator`: a bridge to whatever allocation exports a
  guest provides (named by the host — wasm has no allocation ABI to
  assume), with `alloc`, `dupe`, and `free`.
- `examples/`: a real Zig plugin compiled to `wasm32-freestanding`
  plus a host that drives it — typed calls, host callbacks,
  guest-side allocation, direct memory reads, and fuel containment of
  a runaway export. `zig build example` builds and runs both.
- `error.ExportNotFound` and `error.SignatureMismatch` (additive).

### Fixed

- A module's `start` function was decoded but never invoked, so a
  plugin's initializer silently never ran. It now runs as the last
  step of instantiation, as the spec requires; a trap there fails
  instantiation. Spec suite `start`: 9 → 16 passing, no regressions.

### Changed

- **Hot-loop overhaul (roadmap Phase 2).** Threaded dispatch via
  labeled switch-continue (each opcode jumps directly to the next);
  the value stack and frame array are preallocated per instance from
  `Limits` and reused, with locals living in the value stack so a
  call is a pointer bump rather than an allocation; fuel is charged
  once per basic block; and memory accesses use a comptime-known
  width, making an 8-byte load a single unaligned load. Nothing
  inside the interpreter loop allocates. Measured against the
  Phase 0 baseline: 2.9× (fib), 3.8× (memsum), 3.1× (pingpong),
  4.3× (strcount) — roughly 300 → 800–1550 MIPS, and host calls from
  39M/s to 123M/s. The spec scoreboard is unchanged (27,965 passing,
  no regressions), and fuel accounting still matches the exact
  instruction count.
- `Limits.max_value_stack` now sizes one stack shared by every
  frame's locals *and* operands (it previously bounded operands
  alone), and that stack is allocated on the first `invoke` rather
  than grown on demand. A very deep call chain of local-heavy
  functions reaches the ceiling marginally sooner.
- `Limits.fuel` is charged per basic block instead of per
  instruction. Totals are identical for normal execution; a trap
  partway through a block may consume that block's remaining cost.

- **Pre-decoded IR core (roadmap Phase 1).** Function bodies are now
  translated once at decode time into flat instruction arrays:
  LEB128 immediates fully unpacked, branch targets resolved to
  direct indices with precomputed stack unwinds, `block`/`loop`/
  `end` compiled away, and stack heights validated per block. The
  executor is a tight fetch/dispatch loop with no byte parsing, no
  runtime label stack, and no forward scanning. All benchmarks
  improved (up to 1.45×; the dispatch-loop and stack-allocation
  overhauls are Phase 2), and the spec-suite score rose by 461
  assertions because invalid modules are now rejected at decode.
- Validation moved decode-ward: modules with stack-invalid bodies,
  out-of-range local/global/function indices, or malformed control
  nesting now fail `decode` with `error.InvalidModule` instead of
  trapping mid-execution. Unsupported opcodes keep their run-time
  semantics: a function containing one loads fine and errors with
  `UnsupportedOp` only when the instruction is actually reached.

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

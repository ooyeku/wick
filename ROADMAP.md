# Roadmap

Two goals drive everything here: **extremely fast** and **simple to
use** — in that order of risk, and deliberately interleaved so the
speed work never costs the simplicity.

Today wick interprets raw wasm bytes directly. Every instruction pays
for a dispatch function call, LEB128 decoding of immediates, runtime
scanning to locate branch targets, allocator-backed stack pushes, and
a heap allocation of locals per function call. That is enormous
headroom: the phases below aim for a 20–50× throughput improvement
with no JIT, no codegen, and no new dependencies — the executor stays
pure Zig, allocator-only.

Constants across every phase: zero dependencies, the sandbox
guarantees (imports are the only doorway; fuel, depth, stack, and
memory budgets always enforced), decoder hardening against hostile
input, and gaps surfacing as typed errors — never wrong answers.

## Phase 0 — Measurement first

You can't claim fast without numbers, and a working core shouldn't be
rewritten blind.

- [x] `zig build bench`: four workloads (call-heavy fib, linear-memory
      loops, host-call ping-pong, byte-wise string scanning) as
      hand-assembled comptime wasm — no external tooling. Reports
      instruction counts (via fuel metering) and MIPS.
      **Baseline: ~280–430 MIPS** depending on workload.
- [x] Official WebAssembly spec test suite: `scripts/fetch-spec-tests.sh`
      (git + wabt) converts the upstream suite; `zig build spec` runs
      the scoreboard. **Baseline: 27,503 assertions pass**; the
      remainder is dominated by post-1.0 proposals (SIMD, memory64,
      reference types, multi-value) that wick doesn't target.
      Setting this up immediately caught and fixed three real bugs:
      a panic decoding 5-byte negative i32 constants, valid 10-byte
      i64 constants being rejected, and multi-value block parameters
      corrupting the value stack instead of failing typed.
- [x] `zig build fuzz`: two targets (decode arbitrary bytes;
      instantiate + invoke decoded modules under tiny limits),
      leak-checked. Note: coverage-guided mode (`--fuzz`) currently
      trips a bug in Zig 0.16's own test runner; the smoke pass runs
      in CI-style until upstream fixes it.

## Phase 1 — Pre-decoded IR (the single biggest win)

Stop interpreting raw bytes. At decode time, translate each function
body once into an internal instruction array:

- [x] Immediates fully decoded — LEB128 disappears from the hot path
      (translate.zig; fixed 16-byte instructions, constants carried
      as ready-to-push bit patterns).
- [x] Branch targets resolved to direct indices — `br` is
      `pc = target` plus a precomputed stack unwind ({height, keep}
      packed in the immediate); `if`/`else` compile to conditional
      jumps; `block`/`loop`/`end` compile to nothing. No runtime
      label stack at all.
- [x] Validation performed once, at translation — stack heights
      checked per block, local/global/call indices bounds-checked,
      dead code elided. The executor runs pre-validated IR; the
      decoder keeps every hostile-input check. Unsupported opcodes
      still fail loudly *when reached*: a function containing one
      translates to its valid prefix plus a typed-error instruction.

Measured after landing: all four bench workloads faster (fib 9.1→7.8
ms, memsum 27.3→22.2 ms, pingpong 7.6→6.4 ms, strcount 65.8→45.2 ms)
with the big dispatch/stack wins deliberately left for Phase 2 — and
the spec scoreboard *rose* to 27,964 passing (+461 over the Phase 0
baseline, no per-file regressions) because translation-time
validation now rejects invalid modules the old core accepted.

## Phase 2 — Kill the hot-loop overhead

- [x] One flat dispatch loop via Zig's labeled switch-continue
      (threaded dispatch): every arm ends by handing the next opcode
      straight to the dispatch label, so each opcode gets its own
      indirect jump and its own branch-predictor history instead of
      funnelling through one shared branch.
- [x] Preallocated stacks sized from `Limits` up front, allocated
      once per instance and reused across invocations; locals live
      in the value stack alongside operands. A call is now a pointer
      bump — the caller's arguments already sit where the callee's
      parameters go — so nothing inside the loop allocates and the
      early-exit cleanup machinery is gone.
- [x] Fuel charged per basic block, cost computed at translation.
      Because a block has no internal branches, the total charged
      still equals the exact instruction count (verified: benchmark
      instruction counts are unchanged to the digit).
- [x] Single bounds check per memory access with a comptime-known
      width, so an 8-byte load is one unaligned load instead of a
      byte-at-a-time loop.

Measured against the Phase 0 baseline on the benchmark suite:

| workload | before | after | speedup |
|---|---|---|---|
| fib | 9.06 ms | 3.15 ms | 2.9× |
| memsum | 27.26 ms | 7.19 ms | 3.8× |
| pingpong | 7.61 ms | 2.44 ms | 3.1× |
| strcount | 65.77 ms | 15.13 ms | 4.3× |

In interpreter terms that is roughly 300 → 800–1550 MIPS, and host
calls went from 39M/s to 123M/s. The spec scoreboard is unchanged
across the whole phase (27,965 passing, zero regressions in all 157
files).

The original 20–50× target for Phases 1–2 was set before any
measurement existed; with the numbers in hand, 3–4× is what this
architecture yields, and the remaining headroom is in Phase 4's
superinstructions rather than in more loop plumbing.

## Phase 3 — Simple to use

The speed work above changes nothing user-facing. This phase is where
the second goal gets its own features:

- [x] Typed guest calls — the mirror image of `wick.bind`. Calling an
      export no longer means hand-packing `u64` bit patterns:

      ```zig
      const add = try plugin.func("add", fn (i32, i32) i32);
      const sum = try add.call(.{ 2, 3 });
      ```

      The signature is checked against the module's at resolve time,
      so a missing export (`error.ExportNotFound`) or a mismatched
      one (`error.SignatureMismatch`) fails before any guest code
      runs, and repeated calls skip the export-table lookup.
- [x] Guest memory helpers on `Instance`: `writeBytes`, `read`/
      `write` for little-endian scalars, and `readStruct`/
      `writeStruct` for `extern struct`s (Zig-layout structs and
      big-endian hosts are compile errors, not silent misreads).
      Guest-side allocation is `wick.GuestAllocator`, pointed at
      whatever export names the guest actually provides — wick
      doesn't invent an ABI wasm doesn't have.
- [x] A `wick.Plugin` convenience wrapper: decode + instantiate +
      limits + entry lookup in one call, with `plugin.module` and
      `plugin.instance` still exposing the layered API.
- [x] An `examples/` directory: a real Zig plugin compiled to
      `wasm32-freestanding` and a host that drives it — typed calls,
      a host callback, guest-side allocation, direct memory reads,
      and a runaway `spin()` contained by the fuel budget.
      `zig build example` builds and runs both.

Also fixed here, because `Plugin`'s whole promise is "instantiate
correctly in one call": the module `start` function was decoded but
never invoked, so a plugin's initializer silently never ran. It now
runs as the last step of instantiation, as the spec requires
(spec suite `start`: 9 → 16 passing, no regressions).

## Phase 4 — Superinstructions and polish

Deliberately last, because these are diminishing returns that only
make sense guided by Phase 0's numbers:

- [ ] Fuse hot sequences during translation (e.g. `local.get
      local.get i32.add` as one op).
- [ ] Keep top-of-stack in a register.
- [ ] Tune whatever opcodes the benchmarks say actually matter.

## Horizon (explicitly not now)

- **Wasm→Zig ahead-of-time translation** — a build tool that turns a
  `.wasm` file into generated Zig source: native speed, still zero
  runtime dependencies. Genuinely interesting, genuinely a separate
  project.
- **WASI-lite, SIMD, threads** — only if a real embedding needs them.
  Every "no" here protects the simplicity goal.

## Sequencing logic

Correctness net first (Phase 0), then the two phases that transform
performance (1–2), then ergonomics (3) — the typed-call API is what
people actually touch, and it shouldn't be designed twice. The two
goals reinforce each other: the pre-decoded IR is both the fastest
and the cleanest architecture wick can have.

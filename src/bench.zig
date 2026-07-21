//! wick benchmark suite — `zig build bench`.
//!
//! Four workloads chosen to stress different interpreter paths:
//!
//!   fib      — call-heavy recursion (frame push/pop, branches)
//!   memsum   — linear-memory loads/stores in a tight loop
//!   pingpong — guest→host call boundary crossings
//!   strcount — byte-wise string scanning (load8, compare, branch)
//!
//! Each module is hand-assembled at comptime (the WAT source is in
//! the comments), so the suite needs no external tooling. Instruction
//! counts come from a metered run (fuel consumed); timings from
//! unmetered runs, best of N samples.

const std = @import("std");
const wick = @import("wick");

// ---------------------------------------------------------------------------
// Comptime wasm assembly helpers
// ---------------------------------------------------------------------------

fn uleb(comptime v: u64) []const u8 {
    if (v < 0x80) return &[_]u8{@intCast(v)};
    return &[_]u8{@as(u8, @intCast((v & 0x7F) | 0x80))} ++ uleb(v >> 7);
}

fn section(comptime id: u8, comptime payload: []const u8) []const u8 {
    return &[_]u8{id} ++ uleb(payload.len) ++ payload;
}

fn body(comptime locals: []const u8, comptime code: []const u8) []const u8 {
    const b = locals ++ code;
    return uleb(b.len) ++ b;
}

const HEADER = [_]u8{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 };

// ---------------------------------------------------------------------------
// Workload modules
// ---------------------------------------------------------------------------

// (module (func $fib (export "fib") (param i32) (result i32)
//   (if (result i32) (i32.lt_s (local.get 0) (i32.const 2))
//     (then (local.get 0))
//     (else (i32.add (call $fib (i32.sub (local.get 0) (i32.const 1)))
//                    (call $fib (i32.sub (local.get 0) (i32.const 2))))))))
const FIB_WASM = HEADER ++
    section(1, uleb(1) ++ &[_]u8{ 0x60, 0x01, 0x7F, 0x01, 0x7F }) ++ // type (i32)->i32
    section(3, uleb(1) ++ uleb(0)) ++ // 1 func, type 0
    section(7, uleb(1) ++ uleb(3) ++ "fib" ++ &[_]u8{ 0x00, 0x00 }) ++
    section(10, uleb(1) ++ body(uleb(0), &[_]u8{
        0x20, 0x00, // local.get 0
        0x41, 0x02, // i32.const 2
        0x48, // i32.lt_s
        0x04, 0x7F, // if (result i32)
        0x20, 0x00, //   local.get 0
        0x05, // else
        0x20, 0x00, 0x41, 0x01, 0x6B, //   n - 1
        0x10, 0x00, //   call $fib
        0x20, 0x00, 0x41, 0x02, 0x6B, //   n - 2
        0x10, 0x00, //   call $fib
        0x6A, //   i32.add
        0x0B, // end if
        0x0B, // end func
    }));

// (module (memory 1) (func (export "run") (param $iters i32) (result i32)
//   (local $i i32) (local $acc i32)
//   outer loop over $iters; inner loop over the full 64 KiB page:
//     acc += load(i); store(i, acc); i += 4
const MEMSUM_WASM = HEADER ++
    section(1, uleb(1) ++ &[_]u8{ 0x60, 0x01, 0x7F, 0x01, 0x7F }) ++
    section(3, uleb(1) ++ uleb(0)) ++
    section(5, uleb(1) ++ &[_]u8{ 0x00, 0x01 }) ++ // memory: min 1 page
    section(7, uleb(1) ++ uleb(3) ++ "run" ++ &[_]u8{ 0x00, 0x00 }) ++
    section(10, uleb(1) ++ body(uleb(1) ++ &[_]u8{ 0x02, 0x7F }, &[_]u8{ // 2 i32 locals
        0x02, 0x40, // block $outer_done
        0x03, 0x40, // loop $outer
        0x20, 0x00, 0x45, 0x0D, 0x01, // br_if $outer_done (iters == 0)
        0x41, 0x00, 0x21, 0x01, // i = 0
        0x02, 0x40, // block $inner_done
        0x03, 0x40, // loop $inner
        0x20, 0x01, 0x41, 0x80, 0x80, 0x04, 0x4F, 0x0D, 0x01, // br_if (i >= 65536)
        0x20, 0x02, 0x20, 0x01, 0x28, 0x02, 0x00, 0x6A, 0x21, 0x02, // acc += load(i)
        0x20, 0x01, 0x20, 0x02, 0x36, 0x02, 0x00, // store(i, acc)
        0x20, 0x01, 0x41, 0x04, 0x6A, 0x21, 0x01, // i += 4
        0x0C, 0x00, // br $inner
        0x0B, 0x0B, // end loop, end block
        0x20, 0x00, 0x41, 0x01, 0x6B, 0x21, 0x00, // iters -= 1
        0x0C, 0x00, // br $outer
        0x0B, 0x0B, // end loop, end block
        0x20, 0x02, // local.get $acc
        0x0B,
    }));

// (module (import "env" "pong" (func $pong (param i32) (result i32)))
//   (func (export "run") (param $n i32) (result i32) (local $acc i32)
//     loop $n times: acc = pong(acc)
const PINGPONG_WASM = HEADER ++
    section(1, uleb(1) ++ &[_]u8{ 0x60, 0x01, 0x7F, 0x01, 0x7F }) ++
    section(2, uleb(1) ++ uleb(3) ++ "env" ++ uleb(4) ++ "pong" ++ &[_]u8{ 0x00, 0x00 }) ++
    section(3, uleb(1) ++ uleb(0)) ++
    section(7, uleb(1) ++ uleb(3) ++ "run" ++ &[_]u8{ 0x00, 0x01 }) ++ // func index 1
    section(10, uleb(1) ++ body(uleb(1) ++ &[_]u8{ 0x01, 0x7F }, &[_]u8{
        0x02, 0x40, // block
        0x03, 0x40, // loop
        0x20, 0x00, 0x45, 0x0D, 0x01, // br_if (n == 0)
        0x20, 0x01, 0x10, 0x00, 0x21, 0x01, // acc = pong(acc)
        0x20, 0x00, 0x41, 0x01, 0x6B, 0x21, 0x00, // n -= 1
        0x0C, 0x00, // br loop
        0x0B, 0x0B,
        0x20, 0x01, // local.get $acc
        0x0B,
    }));

// (module (memory 1) (data (i32.const 0) <4096 bytes>)
//   (func (export "run") (param $n i32) (result i32)
//     (local $i i32) (local $count i32)
//     $n passes over the 4096-byte string counting 'e' bytes
const STR_LEN = 4096;
const STR_DATA = blk: {
    @setEvalBranchQuota(40_000);
    var buf: [STR_LEN]u8 = undefined;
    const text = "the quick brown fox jumps over the lazy interpreter, every cycle counted; ";
    for (&buf, 0..) |*c, i| c.* = text[i % text.len];
    break :blk buf;
};
const STRCOUNT_WASM = HEADER ++
    section(1, uleb(1) ++ &[_]u8{ 0x60, 0x01, 0x7F, 0x01, 0x7F }) ++
    section(3, uleb(1) ++ uleb(0)) ++
    section(5, uleb(1) ++ &[_]u8{ 0x00, 0x01 }) ++
    section(7, uleb(1) ++ uleb(3) ++ "run" ++ &[_]u8{ 0x00, 0x00 }) ++
    section(10, uleb(1) ++ body(uleb(1) ++ &[_]u8{ 0x02, 0x7F }, &[_]u8{
        0x02, 0x40, // block
        0x03, 0x40, // loop (outer)
        0x20, 0x00, 0x45, 0x0D, 0x01, // br_if (n == 0)
        0x41, 0x00, 0x21, 0x01, // i = 0
        0x02, 0x40, // block
        0x03, 0x40, // loop (inner)
        0x20, 0x01, 0x41, 0x80, 0x20, 0x4F, 0x0D, 0x01, // br_if (i >= 4096)
        0x20, 0x01, 0x2D, 0x00, 0x00, // i32.load8_u (i)
        0x41, 0xE5, 0x00, // i32.const 101 ('e')
        0x46, // i32.eq
        0x04, 0x40, // if
        0x20, 0x02, 0x41, 0x01, 0x6A, 0x21, 0x02, //   count += 1
        0x0B,
        0x20, 0x01, 0x41, 0x01, 0x6A, 0x21, 0x01, // i += 1
        0x0C, 0x00,
        0x0B, 0x0B,
        0x20, 0x00, 0x41, 0x01, 0x6B, 0x21, 0x00, // n -= 1
        0x0C, 0x00,
        0x0B, 0x0B,
        0x20, 0x02, // local.get $count
        0x0B,
    })) ++
    section(11, uleb(1) ++ &[_]u8{ 0x00, 0x41, 0x00, 0x0B } ++ uleb(STR_LEN) ++ &STR_DATA);

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

const Pong = struct {
    calls: u64 = 0,

    fn pong(inst: *wick.Instance, args: []const u64, result: *u64) wick.Error!void {
        const self: *@This() = @ptrCast(@alignCast(inst.user_data.?));
        self.calls += 1;
        result.* = args[0] +% 1;
    }
};

const Benchmark = struct {
    name: []const u8,
    wasm: []const u8,
    entry: []const u8,
    /// Workload-scaling argument passed to the entry point.
    arg: u32,
    /// Expected i32 result, as a sanity check that the workload ran.
    expect: u32,
    host_calls: bool = false,
};

const BENCHMARKS = [_]Benchmark{
    .{ .name = "fib", .wasm = FIB_WASM, .entry = "fib", .arg = 25, .expect = 75025 },
    .{ .name = "memsum", .wasm = MEMSUM_WASM, .entry = "run", .arg = 40, .expect = expected_memsum },
    .{ .name = "pingpong", .wasm = PINGPONG_WASM, .entry = "run", .arg = 300_000, .expect = 300_000, .host_calls = true },
    .{ .name = "strcount", .wasm = STRCOUNT_WASM, .entry = "run", .arg = 400, .expect = expected_strcount },
};

const expected_strcount: u32 = blk: {
    @setEvalBranchQuota(40_000);
    var n: u32 = 0;
    for (STR_DATA) |c| n += @intFromBool(c == 'e');
    break :blk n * 400;
};

// memsum's result depends on its own store-back feedback; compute it
// by simulating the same loop.
const expected_memsum: u32 = blk: {
    @setEvalBranchQuota(4_000_000);
    var mem = [_]u32{0} ** (65536 / 4);
    var acc: u32 = 0;
    for (0..40) |_| {
        for (&mem) |*w| {
            acc +%= w.*;
            w.* = acc;
        }
    }
    break :blk acc;
};

const SAMPLES = 5;

fn nowNs(io: std.Io) i96 {
    return std.Io.Clock.now(.awake, io).nanoseconds;
}

fn runOne(allocator: std.mem.Allocator, io: std.Io, bench: Benchmark) !void {
    var module = try wick.decode(allocator, bench.wasm);
    defer module.deinit();
    const entry = module.findExport(bench.entry, .func) orelse return error.NoEntry;

    var pong: Pong = .{};
    const imports = [_]wick.HostImport{
        .{ .module_name = "env", .field_name = "pong", .func = Pong.pong },
    };
    const args = [_]u64{bench.arg};
    var results = [_]u64{0};

    // Metered run: count executed instructions via fuel consumption.
    const fuel_budget: u64 = 1 << 40;
    var metered = try wick.instantiateWithLimits(allocator, &module, &imports, &pong, .{ .fuel = fuel_budget });
    defer metered.deinit();
    _ = try wick.invoke(&metered, entry, &args, &results);
    const instrs = fuel_budget - metered.fuel_remaining.?;
    if (@as(u32, @truncate(results[0])) != bench.expect) {
        std.debug.print("{s}: BAD RESULT {d} (expected {d})\n", .{ bench.name, results[0], bench.expect });
        return error.BadResult;
    }

    // Timed runs: fresh unmetered instance, one warmup, best of N.
    var inst = try wick.instantiate(allocator, &module, &imports, &pong);
    defer inst.deinit();
    _ = try wick.invoke(&inst, entry, &args, &results);
    var best_ns: u64 = std.math.maxInt(u64);
    for (0..SAMPLES) |_| {
        const t0 = nowNs(io);
        _ = try wick.invoke(&inst, entry, &args, &results);
        const elapsed: u64 = @intCast(nowNs(io) - t0);
        best_ns = @min(best_ns, elapsed);
    }

    const mips = @as(f64, @floatFromInt(instrs)) / @as(f64, @floatFromInt(best_ns)) * 1000.0;
    std.debug.print("{s:<10} {d:>12} {d:>10.2} {d:>10.1}", .{
        bench.name,
        instrs,
        @as(f64, @floatFromInt(best_ns)) / 1e6,
        mips,
    });
    if (bench.host_calls) {
        const cps = @as(f64, @floatFromInt(bench.arg)) / @as(f64, @floatFromInt(best_ns)) * 1e9;
        std.debug.print("   ({d:.2}M host calls/s)", .{cps / 1e6});
    }
    std.debug.print("\n", .{});
}

pub fn main() !void {
    const allocator = std.heap.smp_allocator;
    var threaded: std.Io.Threaded = .init(allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    std.debug.print("wick bench — best of {d} runs, instruction counts via fuel metering\n\n", .{SAMPLES});
    std.debug.print("{s:<10} {s:>12} {s:>10} {s:>10}\n", .{ "workload", "instrs", "ms", "MIPS" });
    std.debug.print("{s:<10} {s:>12} {s:>10} {s:>10}\n", .{ "--------", "------", "--", "----" });
    for (BENCHMARKS) |bench| try runOne(allocator, io, bench);
}

test "bench modules decode, run, and produce expected results" {
    // Guards the hand-assembled bytes: every workload must decode and
    // compute its known answer (with a tiny arg so tests stay fast).
    const cases = [_]struct { wasm: []const u8, entry: []const u8, arg: u32, expect: u32 }{
        .{ .wasm = FIB_WASM, .entry = "fib", .arg = 10, .expect = 55 },
        .{ .wasm = PINGPONG_WASM, .entry = "run", .arg = 7, .expect = 7 },
        .{ .wasm = STRCOUNT_WASM, .entry = "run", .arg = 1, .expect = expected_strcount / 400 },
        .{ .wasm = MEMSUM_WASM, .entry = "run", .arg = 0, .expect = 0 },
    };
    for (cases) |case| {
        var module = try wick.decode(std.testing.allocator, case.wasm);
        defer module.deinit();
        var pong: Pong = .{};
        const imports = [_]wick.HostImport{
            .{ .module_name = "env", .field_name = "pong", .func = Pong.pong },
        };
        var inst = try wick.instantiate(std.testing.allocator, &module, &imports, &pong);
        defer inst.deinit();
        const entry = module.findExport(case.entry, .func).?;
        var results = [_]u64{0};
        _ = try wick.invoke(&inst, entry, &[_]u64{case.arg}, &results);
        try std.testing.expectEqual(case.expect, @as(u32, @truncate(results[0])));
    }
}

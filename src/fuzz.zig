//! Fuzz targets — `zig build fuzz` (smoke pass) or
//! `zig build fuzz --fuzz` (coverage-guided).
//!
//! Note: as of Zig 0.16.0, `--fuzz` fails to compile the fuzzer
//! instrumentation due to a StackTrace type mismatch inside Zig's own
//! compiler/test_runner.zig; the smoke pass still exercises both
//! targets. Retry `--fuzz` after the next toolchain update.
//!
//! Two properties, matching wick's hardening claims:
//!
//!   1. `decode` never crashes, hangs, or leaks on arbitrary bytes —
//!      it either produces a Module or returns a typed error.
//!   2. A module that decodes can be instantiated and invoked under a
//!      tiny fuel budget without crashing or leaking, whatever its
//!      contents.

const std = @import("std");
const wick = @import("wick");

// A minimal valid module (one exported func returning i32.const 7)
// seeds the corpus so mutation starts from well-formed input.
const SEED_MODULE = [_]u8{
    0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F, // type () -> i32
    0x03, 0x02, 0x01, 0x00, // 1 func, type 0
    0x05, 0x03, 0x01, 0x00, 0x01, // memory 1 page
    0x07, 0x07, 0x01, 0x03, 0x72, 0x75, 0x6E, 0x00, 0x00, // export "run"
    0x0A, 0x06, 0x01, 0x04, 0x00, 0x41, 0x07, 0x0B, // body: i32.const 7
};

const MAX_INPUT = 64 * 1024;

fn decodeNeverCrashes(_: void, smith: *std.testing.Smith) anyerror!void {
    var buf: [MAX_INPUT]u8 = undefined;
    const input = buf[0..smith.sliceWithHash(&buf, 0)];
    var module = wick.decode(std.testing.allocator, input) catch return;
    module.deinit();
}

fn executeNeverCrashes(_: void, smith: *std.testing.Smith) anyerror!void {
    var buf: [MAX_INPUT]u8 = undefined;
    const input = buf[0..smith.sliceWithHash(&buf, 0)];
    var module = wick.decode(std.testing.allocator, input) catch return;
    defer module.deinit();

    var instance = wick.instantiateWithLimits(std.testing.allocator, &module, &.{}, null, .{
        .fuel = 10_000,
        .max_memory_pages = 16,
        .max_call_depth = 64,
    }) catch return;
    defer instance.deinit();

    // Invoke every exported function with zeroed args; any typed
    // error is fine, crashing or leaking is not.
    for (module.exports) |exp| {
        if (exp.kind != .func) continue;
        const args = [_]u64{0} ** 8;
        var results = [_]u64{0} ** 8;
        const ft = instance.funcType(exp.index) orelse continue;
        if (ft.params.len > args.len or ft.results.len > results.len) continue;
        _ = wick.invoke(&instance, exp.index, args[0..ft.params.len], results[0..ft.results.len]) catch continue;
    }
}

test "fuzz: decode arbitrary bytes" {
    try std.testing.fuzz({}, decodeNeverCrashes, .{ .corpus = &.{&SEED_MODULE} });
}

test "fuzz: instantiate and invoke decoded modules under tiny limits" {
    try std.testing.fuzz({}, executeNeverCrashes, .{ .corpus = &.{&SEED_MODULE} });
}

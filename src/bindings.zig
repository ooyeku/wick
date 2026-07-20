//! Typed host bindings.
//!
//! The interpreter's raw `HostFn` contract is deliberately minimal:
//! `fn (*Instance, args: []const u64, result: *u64) Error!void`.
//! Writing host APIs against it means hand-unpacking argument slots
//! and pointer/length pairs for every function — boilerplate that
//! scales linearly with the size of your host API surface.
//!
//! `bind` generates that unpacking at comptime from a native Zig
//! signature. A host function is declared as:
//!
//!     const Host = struct {
//!         hits: u32 = 0,
//!
//!         // env.log(level: i32, ptr: i32, len: i32)
//!         fn log(call: wick.bindings.Ctx(Host), level: u32, msg: []const u8) void {
//!             call.host.hits += 1;
//!             std.log.info("[{d}] {s}", .{ level, msg });
//!         }
//!     };
//!
//!     const imports = [_]wick.HostImport{
//!         .{ .module_name = "env", .field_name = "log", .func = wick.bind(Host, Host.log) },
//!     };
//!     var instance = try wick.instantiate(alloc, &module, &imports, &host);
//!
//! Parameter marshalling, in wasm argument-slot order:
//!   - `u32`/`i32`   one i32 slot
//!   - `u64`/`i64`   one i64 slot
//!   - `f32`/`f64`   one float slot (bit pattern)
//!   - `[]const u8`  TWO i32 slots: (ptr, len), resolved through the
//!                   caller's linear memory with bounds checks. The
//!                   slice borrows guest memory: valid only for the
//!                   duration of the call, and must not be held past
//!                   a `memory.grow`.
//!
//! Return types: `void` or any one of the scalars above, optionally
//! wrapped in an error union whose error set coerces into
//! `interpreter.Error` (use `error.Trap` to fail the guest).

const std = @import("std");
const interp = @import("interpreter.zig");

/// Per-call context, always the first parameter of a bound host
/// function. `host` is the `user_data` pointer registered at
/// instantiate time, already cast back to its concrete type.
pub fn Ctx(comptime T: type) type {
    return struct {
        host: *T,
        instance: *interp.Instance,
    };
}

/// How many wasm argument slots a Zig parameter type consumes.
fn slotCount(comptime P: type) usize {
    return if (P == []const u8) 2 else 1;
}

/// Generate an `interpreter.HostFn` from a native Zig function whose
/// first parameter is `Ctx(T)`. See the module doc for the parameter
/// and return-type contract. Argument-count mismatches at runtime
/// fail with `error.UnknownImport` (matching the convention of
/// hand-written host functions); malformed guest pointers fail with
/// `error.OutOfBounds` from the memory bounds check.
pub fn bind(comptime T: type, comptime func: anytype) interp.HostFn {
    const Fn = @TypeOf(func);
    const info = @typeInfo(Fn).@"fn";

    comptime {
        if (info.params.len == 0 or info.params[0].type != Ctx(T)) {
            @compileError("bound host fn must take wick.bindings.Ctx(" ++ @typeName(T) ++ ") as its first parameter");
        }
    }

    const needed_slots = comptime blk: {
        var n: usize = 0;
        for (info.params[1..]) |p| n += slotCount(p.type.?);
        break :blk n;
    };

    const Wrapper = struct {
        fn call(instance: *interp.Instance, args: []const u64, result: *u64) interp.Error!void {
            if (args.len < needed_slots) return error.UnknownImport;
            const host: *T = @ptrCast(@alignCast(instance.user_data orelse return error.UnknownImport));

            var tuple: std.meta.ArgsTuple(Fn) = undefined;
            tuple[0] = .{ .host = host, .instance = instance };

            comptime var slot: usize = 0;
            inline for (info.params[1..], 1..) |p, ti| {
                const P = p.type.?;
                if (P == u32) {
                    tuple[ti] = @truncate(args[slot]);
                } else if (P == i32) {
                    tuple[ti] = @bitCast(@as(u32, @truncate(args[slot])));
                } else if (P == u64) {
                    tuple[ti] = args[slot];
                } else if (P == i64) {
                    tuple[ti] = @bitCast(args[slot]);
                } else if (P == f32) {
                    tuple[ti] = @bitCast(@as(u32, @truncate(args[slot])));
                } else if (P == f64) {
                    tuple[ti] = @bitCast(args[slot]);
                } else if (P == []const u8) {
                    const ptr: u32 = @truncate(args[slot]);
                    const len: u32 = @truncate(args[slot + 1]);
                    tuple[ti] = try instance.slice(ptr, len);
                } else {
                    @compileError("unsupported host fn parameter type: " ++ @typeName(P));
                }
                slot += comptime slotCount(P);
            }

            const RT = info.return_type.?;
            if (@typeInfo(RT) == .error_union) {
                // Coerce the fn's error set into interpreter.Error at
                // comptime — a host fn using foreign errors is a
                // compile error, not a runtime surprise.
                const Payload = @typeInfo(RT).error_union.payload;
                const r: interp.Error!Payload = @call(.auto, func, tuple);
                storeResult(Payload, try r, result);
            } else {
                storeResult(RT, @call(.auto, func, tuple), result);
            }
        }

        fn storeResult(comptime R: type, v: R, result: *u64) void {
            if (R == void) return;
            if (R == u32) {
                result.* = @as(u64, v);
            } else if (R == i32) {
                result.* = @as(u64, @as(u32, @bitCast(v)));
            } else if (R == u64) {
                result.* = v;
            } else if (R == i64) {
                result.* = @bitCast(v);
            } else if (R == f32) {
                result.* = @as(u64, @as(u32, @bitCast(v)));
            } else if (R == f64) {
                result.* = @bitCast(v);
            } else {
                @compileError("unsupported host fn return type: " ++ @typeName(R));
            }
        }
    };

    return Wrapper.call;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const EMPTY_MODULE = [_]u8{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 };

const TestHost = struct {
    sum: u64 = 0,
    last_msg: [32]u8 = @splat(0),
    last_msg_len: usize = 0,

    fn addInts(call: Ctx(TestHost), a: u32, b: i64) void {
        call.host.sum += a;
        call.host.sum +%= @bitCast(b);
    }

    fn takeString(call: Ctx(TestHost), msg: []const u8) u32 {
        const n = @min(msg.len, call.host.last_msg.len);
        @memcpy(call.host.last_msg[0..n], msg[0..n]);
        call.host.last_msg_len = n;
        return @intCast(n);
    }

    fn failing(call: Ctx(TestHost), code: u32) interp.Error!u32 {
        _ = call;
        if (code == 7) return error.Trap;
        return code * 2;
    }
};

fn testInstance(a: std.mem.Allocator, module: *interp.Module, host: *TestHost) !interp.Instance {
    return interp.instantiate(a, module, &.{}, host);
}

test "bind: integer params and accumulation" {
    const a = std.testing.allocator;
    var module = try interp.decode(a, &EMPTY_MODULE);
    defer module.deinit();
    var host: TestHost = .{};
    var inst = try testInstance(a, &module, &host);
    defer inst.deinit();

    const f = bind(TestHost, TestHost.addInts);
    var result: u64 = 0;
    try f(&inst, &.{ 40, @bitCast(@as(i64, 2)) }, &result);
    try std.testing.expectEqual(@as(u64, 42), host.sum);
}

test "bind: string param resolves through guest memory, returns u32" {
    const a = std.testing.allocator;
    var module = try interp.decode(a, &EMPTY_MODULE);
    defer module.deinit();
    var host: TestHost = .{};
    var inst = try testInstance(a, &module, &host);
    defer inst.deinit();

    // Hand the instance a memory with a known string in it.
    inst.memory = try a.alloc(u8, 64);
    @memset(inst.memory, 0);
    @memcpy(inst.memory[8..13], "hello");

    const f = bind(TestHost, TestHost.takeString);
    var result: u64 = 0;
    try f(&inst, &.{ 8, 5 }, &result);
    try std.testing.expectEqual(@as(u64, 5), result);
    try std.testing.expectEqualStrings("hello", host.last_msg[0..host.last_msg_len]);

    // Out-of-bounds guest pointer -> OutOfBounds, not a wild read.
    try std.testing.expectError(error.OutOfBounds, f(&inst, &.{ 60, 10 }, &result));
    // Too few argument slots -> UnknownImport.
    try std.testing.expectError(error.UnknownImport, f(&inst, &.{8}, &result));
}

test "bind: error union return coerces into interpreter.Error" {
    const a = std.testing.allocator;
    var module = try interp.decode(a, &EMPTY_MODULE);
    defer module.deinit();
    var host: TestHost = .{};
    var inst = try testInstance(a, &module, &host);
    defer inst.deinit();

    const f = bind(TestHost, TestHost.failing);
    var result: u64 = 0;
    try f(&inst, &.{21}, &result);
    try std.testing.expectEqual(@as(u64, 42), result);
    try std.testing.expectError(error.Trap, f(&inst, &.{7}, &result));
}

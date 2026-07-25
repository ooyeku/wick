//! The guest side of the example: a plugin, compiled to wasm.
//!
//! Built by `zig build example` for `wasm32-freestanding` and loaded
//! by examples/host.zig. Nothing here is wick-specific — it's an
//! ordinary freestanding Zig module. That's the point: any toolchain
//! that emits wasm 1.0 core produces something wick can run.
//!
//! The host↔guest contract is just wasm's: scalars cross as i32/i64/
//! f32/f64, and anything larger is a `(ptr, len)` pair into this
//! module's linear memory.

const std = @import("std");

/// Imported from the host. wick resolves this by module and field
/// name at instantiate time; see `env.log` in host.zig.
extern "env" fn log(ptr: [*]const u8, len: u32) void;

// ---------------------------------------------------------------------------
// Plain scalar exports
// ---------------------------------------------------------------------------

export fn add(a: i32, b: i32) i32 {
    return a +% b;
}

export fn fib(n: u32) u64 {
    var a: u64 = 0;
    var b: u64 = 1;
    for (0..n) |_| {
        const next = a +% b;
        a = b;
        b = next;
    }
    return a;
}

// ---------------------------------------------------------------------------
// A guest-side allocator
// ---------------------------------------------------------------------------
//
// Wasm has no allocation ABI, so a guest that wants to receive
// strings exports its own. This is the shape wick.GuestAllocator
// expects: take a length, return an offset (0 means failure).

var arena: [8 * 1024]u8 = undefined;
var used: u32 = 0;

export fn alloc(len: u32) u32 {
    if (len > arena.len - used) return 0;
    const offset: u32 = @intCast(@intFromPtr(&arena) + used);
    used += len;
    return offset;
}

export fn free(ptr: u32, len: u32) void {
    // A bump allocator can only reclaim the most recent allocation;
    // anything else is left to `reset`. Real plugins usually wire
    // these to their language's allocator instead.
    if (ptr + len == @as(u32, @intCast(@intFromPtr(&arena))) + used) used -= len;
}

export fn reset() void {
    used = 0;
}

// ---------------------------------------------------------------------------
// Working with host-provided bytes
// ---------------------------------------------------------------------------

var scratch: [512]u8 = undefined;

/// Takes a (ptr, len) string, calls back into the host to log a
/// greeting, and returns how many bytes it wrote.
export fn greet(ptr: u32, len: u32) u32 {
    const name = @as([*]const u8, @ptrFromInt(ptr))[0..len];
    const msg = std.fmt.bufPrint(&scratch, "hello, {s}!", .{name}) catch return 0;
    log(msg.ptr, @intCast(msg.len));
    return @intCast(msg.len);
}

/// Counts occurrences of `byte` in a (ptr, len) buffer — a stand-in
/// for the "host hands the guest a chunk of data to chew on" case.
export fn countByte(ptr: u32, len: u32, byte: u32) u32 {
    const data = @as([*]const u8, @ptrFromInt(ptr))[0..len];
    var n: u32 = 0;
    for (data) |c| n += @intFromBool(c == @as(u8, @truncate(byte)));
    return n;
}

/// Deliberately never returns. The host runs this under a fuel budget
/// to show that a runaway plugin fails with `error.OutOfFuel` instead
/// of hanging its host.
export fn spin() void {
    while (true) {
        @import("std").mem.doNotOptimizeAway(used);
    }
}

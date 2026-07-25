//! Typed guest calls — the mirror image of `wick.bind`.
//!
//! `interpreter.invoke` is the raw contract: look an export up by
//! index, hand it a `[]const u64` of bit patterns, read results back
//! out of another `[]u64`. That's the right primitive, and the wrong
//! thing to write by hand at every call site.
//!
//! `func` resolves an export once, checks its wasm signature against
//! the Zig function type you declared for it, and hands back a
//! callable that speaks native Zig types:
//!
//!     const add = try wick.guest.func(&instance, "add", fn (i32, i32) i32);
//!     const sum = try add.call(.{ 2, 3 });
//!
//! A missing export fails with `error.ExportNotFound`; one whose
//! parameters or results don't match fails with
//! `error.SignatureMismatch` — both at resolve time, before any guest
//! code runs. Resolving once and calling many times also skips the
//! export-name lookup per call.
//!
//! Parameter and result types: `u32`/`i32`, `u64`/`i64`, `f32`,
//! `f64`, and `void` results. These are exactly wasm's scalar types;
//! anything else is a compile error. Pointers and slices don't cross
//! as values — a guest function that takes a string takes a
//! `(ptr, len)` pair of i32s, and the host puts the bytes in guest
//! memory first (see `Instance.writeBytes` and `Allocator` below).

const std = @import("std");
const interp = @import("interpreter.zig");

/// The wasm value type a Zig type crosses the boundary as.
fn valueTypeOf(comptime T: type) interp.ValueType {
    return switch (T) {
        u32, i32 => .i32,
        u64, i64 => .i64,
        f32 => .f32,
        f64 => .f64,
        else => @compileError("guest call type must be u32/i32/u64/i64/f32/f64, not " ++ @typeName(T)),
    };
}

/// Native Zig value → the u64 bit pattern the interpreter expects.
fn toRaw(comptime T: type, v: T) u64 {
    return switch (T) {
        u32 => @as(u64, v),
        i32 => @as(u64, @as(u32, @bitCast(v))),
        u64 => v,
        i64 => @bitCast(v),
        f32 => @as(u64, @as(u32, @bitCast(v))),
        f64 => @bitCast(v),
        else => @compileError("unreachable: checked by valueTypeOf"),
    };
}

/// u64 bit pattern → native Zig value.
fn fromRaw(comptime T: type, raw: u64) T {
    return switch (T) {
        u32 => @truncate(raw),
        i32 => @bitCast(@as(u32, @truncate(raw))),
        u64 => raw,
        i64 => @bitCast(raw),
        f32 => @bitCast(@as(u32, @truncate(raw))),
        f64 => @bitCast(raw),
        else => @compileError("unreachable: checked by valueTypeOf"),
    };
}

/// A resolved guest export, callable with native Zig types. Create
/// one with `func`.
///
/// The handle borrows its instance, and an index is only meaningful
/// for the module that instance was created from — don't outlive
/// either.
pub fn Func(comptime Sig: type) type {
    const info = @typeInfo(Sig).@"fn";
    const Ret = info.return_type.?;
    comptime {
        if (Ret != void) _ = valueTypeOf(Ret);
        for (info.params) |p| _ = valueTypeOf(p.type.?);
    }

    return struct {
        const Self = @This();

        instance: *interp.Instance,
        /// Index in the function index space — resolved once, at
        /// `func`, so calling doesn't re-walk the export table.
        index: u32,

        /// Argument tuple type for `call`, e.g. `struct { i32, i32 }`
        /// for `fn (i32, i32) i32`.
        pub const Args = std.meta.ArgsTuple(Sig);
        pub const Result = Ret;

        pub fn call(self: Self, args: Args) interp.Error!Ret {
            var raw_args: [info.params.len]u64 = undefined;
            inline for (info.params, 0..) |p, i| {
                raw_args[i] = toRaw(p.type.?, args[i]);
            }
            var raw_results: [if (Ret == void) 0 else 1]u64 = undefined;
            _ = try interp.invoke(self.instance, self.index, &raw_args, &raw_results);
            if (Ret == void) return;
            return fromRaw(Ret, raw_results[0]);
        }
    };
}

/// Resolve an exported function and check it against `Sig`.
///
/// Fails with `error.ExportNotFound` if the module doesn't export
/// `name` as a function, or `error.SignatureMismatch` if it does but
/// with different parameter or result types.
pub fn func(
    instance: *interp.Instance,
    name: []const u8,
    comptime Sig: type,
) interp.Error!Func(Sig) {
    const info = @typeInfo(Sig).@"fn";
    const Ret = info.return_type.?;

    const index = instance.module.findExport(name, .func) orelse return error.ExportNotFound;
    const ft = instance.funcType(index) orelse return error.InvalidModule;

    if (ft.params.len != info.params.len) return error.SignatureMismatch;
    inline for (info.params, 0..) |p, i| {
        if (ft.params[i] != comptime valueTypeOf(p.type.?)) return error.SignatureMismatch;
    }
    const want_results: usize = if (Ret == void) 0 else 1;
    if (ft.results.len != want_results) return error.SignatureMismatch;
    if (Ret != void and ft.results[0] != comptime valueTypeOf(Ret)) return error.SignatureMismatch;

    return .{ .instance = instance, .index = index };
}

/// Resolve and call in one step. Convenient for a function called
/// once; prefer `func` when calling the same export repeatedly.
pub fn call(
    instance: *interp.Instance,
    name: []const u8,
    comptime Sig: type,
    args: Func(Sig).Args,
) interp.Error!@typeInfo(Sig).@"fn".return_type.? {
    const f = try func(instance, name, Sig);
    return f.call(args);
}

// ---------------------------------------------------------------------------
// Guest-side allocation
// ---------------------------------------------------------------------------

/// Bridge to a guest's own allocator, for handing it data larger than
/// a scalar.
///
/// Wasm has no standard allocation ABI, so wick doesn't invent one:
/// you name the exports your guest actually provides. The usual shape
/// from a Zig or Rust guest is an allocating function taking a byte
/// count and returning an offset, plus an optional matching free:
///
///     var ga = try wick.guest.Allocator.init(&instance, "alloc", "free");
///     const ptr = try ga.dupe("hello, plugin");
///     defer ga.free(ptr, 13) catch {};
///     _ = try greet.call(.{ @as(i32, @intCast(ptr)), 13 });
///
/// A returned offset of 0 is treated as allocation failure
/// (`error.OutOfMemory`), matching the convention every guest
/// allocator in this shape already uses.
pub const Allocator = struct {
    alloc_fn: Func(fn (u32) u32),
    free_fn: ?Func(fn (u32, u32) void),

    /// Resolve the guest's allocator exports. `free_name` may be
    /// null for guests that never reclaim (arena-style plugins).
    pub fn init(
        instance: *interp.Instance,
        alloc_name: []const u8,
        free_name: ?[]const u8,
    ) interp.Error!Allocator {
        return .{
            .alloc_fn = try func(instance, alloc_name, fn (u32) u32),
            .free_fn = if (free_name) |n| try func(instance, n, fn (u32, u32) void) else null,
        };
    }

    /// Allocate `len` bytes inside guest memory; returns the offset.
    pub fn alloc(self: Allocator, len: u32) interp.Error!u32 {
        const ptr = try self.alloc_fn.call(.{len});
        if (ptr == 0) return error.OutOfMemory;
        return ptr;
    }

    /// Allocate guest memory and copy `bytes` into it.
    pub fn dupe(self: Allocator, bytes: []const u8) interp.Error!u32 {
        const ptr = try self.alloc(@intCast(bytes.len));
        // The guest allocator may have grown memory, which
        // invalidates any slice taken before the call — so resolve
        // the destination only now.
        try self.alloc_fn.instance.writeBytes(ptr, bytes);
        return ptr;
    }

    /// Release a previous allocation. A no-op when the host declared
    /// no free function.
    pub fn free(self: Allocator, ptr: u32, len: u32) interp.Error!void {
        if (self.free_fn) |f| try f.call(.{ ptr, len });
    }
};

// ---------------------------------------------------------------------------
// One-call setup
// ---------------------------------------------------------------------------

/// A decoded module and a live instance of it, owned together.
///
/// The layered API stays underneath and is reachable through the
/// `module` and `instance` fields — `Plugin` just removes the
/// four-step dance (decode, instantiate, keep the module alive, look
/// up an entry point) from the common case:
///
///     var plugin = try wick.Plugin.init(allocator, wasm_bytes, .{
///         .imports = &imports,
///         .user_data = &host,
///         .limits = .{ .fuel = 10_000_000, .max_memory_pages = 64 },
///     });
///     defer plugin.deinit();
///     _ = try plugin.call("activate", fn () void, .{});
///
/// Heap-allocated because `Instance` holds a pointer to its `Module`:
/// returning the pair by value would leave that pointer dangling at
/// the caller's copy.
pub const Plugin = struct {
    allocator: std.mem.Allocator,
    module: interp.Module,
    instance: interp.Instance,

    pub const Options = struct {
        /// Host functions the guest may import. Any import the guest
        /// declares that isn't resolved here fails `init` with
        /// `error.UnknownImport`.
        imports: []const interp.HostImport = &.{},
        /// Opaque pointer handed to every host function via
        /// `Instance.user_data` (or `Ctx(T).host` when using `bind`).
        user_data: ?*anyopaque = null,
        /// Resource ceilings. The default is unmetered; a host
        /// running untrusted guests should set at least `fuel` and
        /// `max_memory_pages`.
        limits: interp.Limits = .{},
    };

    pub fn init(
        allocator: std.mem.Allocator,
        wasm_bytes: []const u8,
        options: Options,
    ) interp.Error!*Plugin {
        const self = try allocator.create(Plugin);
        errdefer allocator.destroy(self);
        self.allocator = allocator;
        self.module = try interp.decode(allocator, wasm_bytes);
        errdefer self.module.deinit();
        self.instance = try interp.instantiateWithLimits(
            allocator,
            &self.module,
            options.imports,
            options.user_data,
            options.limits,
        );
        return self;
    }

    pub fn deinit(self: *Plugin) void {
        self.instance.deinit();
        self.module.deinit();
        self.allocator.destroy(self);
    }

    /// Resolve an export against a Zig signature. See `func`.
    pub fn func(self: *Plugin, name: []const u8, comptime Sig: type) interp.Error!Func(Sig) {
        return @import("guest.zig").func(&self.instance, name, Sig);
    }

    /// Resolve and call in one step. See `call`.
    pub fn call(
        self: *Plugin,
        name: []const u8,
        comptime Sig: type,
        args: Func(Sig).Args,
    ) interp.Error!@typeInfo(Sig).@"fn".return_type.? {
        const f = try self.func(name, Sig);
        return f.call(args);
    }

    /// Whether the guest exports `name` as a function. Useful for
    /// optional entry points (`on_unload` and friends) that a plugin
    /// may or may not implement.
    pub fn hasFunc(self: *const Plugin, name: []const u8) bool {
        return self.module.findExport(name, .func) != null;
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// (module
//   (memory 1)
//   (func (export "add") (param i32 i32) (result i32)
//     local.get 0  local.get 1  i32.add)
//   (func (export "noop"))
//   (func (export "wide") (param i64) (result f64)
//     local.get 0  f64.convert_i64_s))
const TEST_MODULE = [_]u8{
    0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
    // types: 0:(i32,i32)->i32  1:()->()  2:(i64)->f64
    0x01, 0x0F, 0x03,
    0x60, 0x02, 0x7F, 0x7F, 0x01, 0x7F,
    0x60, 0x00, 0x00,
    0x60, 0x01, 0x7E, 0x01, 0x7C,
    // functions: 3, types 0,1,2
    0x03, 0x04, 0x03, 0x00, 0x01, 0x02,
    // memory: 1 page
    0x05, 0x03, 0x01, 0x00, 0x01,
    // exports: add=0, noop=1, wide=2
    0x07, 0x15, 0x03,
    0x03, 0x61, 0x64, 0x64, 0x00, 0x00,
    0x04, 0x6E, 0x6F, 0x6F, 0x70, 0x00, 0x01,
    0x04, 0x77, 0x69, 0x64, 0x65, 0x00, 0x02,
    // code
    0x0A, 0x12, 0x03,
    0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6A, 0x0B,
    0x02, 0x00, 0x0B,
    0x05, 0x00, 0x20, 0x00, 0xB9, 0x0B,
};

const testing = std.testing;

fn testInstance(a: std.mem.Allocator, module: *interp.Module) !interp.Instance {
    return interp.instantiate(a, module, &.{}, null);
}

test "func: typed call with native Zig types" {
    const a = testing.allocator;
    var module = try interp.decode(a, &TEST_MODULE);
    defer module.deinit();
    var inst = try testInstance(a, &module);
    defer inst.deinit();

    const add = try func(&inst, "add", fn (i32, i32) i32);
    try testing.expectEqual(@as(i32, 5), try add.call(.{ 2, 3 }));
    try testing.expectEqual(@as(i32, -1), try add.call(.{ 2, -3 }));

    // void results, and i64 params with an f64 result.
    const noop = try func(&inst, "noop", fn () void);
    try noop.call(.{});
    const wide = try func(&inst, "wide", fn (i64) f64);
    try testing.expectEqual(@as(f64, -42.0), try wide.call(.{-42}));
}

test "func: signature and export mismatches fail at resolve time" {
    const a = testing.allocator;
    var module = try interp.decode(a, &TEST_MODULE);
    defer module.deinit();
    var inst = try testInstance(a, &module);
    defer inst.deinit();

    try testing.expectError(error.ExportNotFound, func(&inst, "nope", fn () void));
    // Right name, wrong arity / param types / result type.
    try testing.expectError(error.SignatureMismatch, func(&inst, "add", fn (i32) i32));
    try testing.expectError(error.SignatureMismatch, func(&inst, "add", fn (i64, i64) i64));
    try testing.expectError(error.SignatureMismatch, func(&inst, "add", fn (i32, i32) void));
    try testing.expectError(error.SignatureMismatch, func(&inst, "noop", fn () i32));
}

test "Plugin: one-call setup, typed calls, optional exports" {
    const a = testing.allocator;
    var plugin = try Plugin.init(a, &TEST_MODULE, .{ .limits = .{ .fuel = 1_000_000 } });
    defer plugin.deinit();

    try testing.expectEqual(@as(i32, 9), try plugin.call("add", fn (i32, i32) i32, .{ 4, 5 }));

    // A resolved handle survives repeated calls.
    const add = try plugin.func("add", fn (i32, i32) i32);
    try testing.expectEqual(@as(i32, 3), try add.call(.{ 1, 2 }));
    try testing.expectEqual(@as(i32, 30), try add.call(.{ 10, 20 }));

    try testing.expect(plugin.hasFunc("noop"));
    try testing.expect(!plugin.hasFunc("on_unload"));

    // The layered API is still right there.
    try testing.expect(plugin.instance.memory.len == interp.PAGE_SIZE);
    try testing.expect(plugin.module.findExport("wide", .func) != null);
}

test "Plugin: a guest importing something the host didn't supply fails init" {
    const a = testing.allocator;
    // Same module shape, but importing env.missing.
    const importing = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type: ()->()
        0x02, 0x0F, 0x01, 0x03, 0x65, 0x6E, 0x76, // import env.missing
        0x07, 0x6D, 0x69, 0x73, 0x73, 0x69, 0x6E, 0x67, 0x00, 0x00,
    };
    try testing.expectError(error.UnknownImport, Plugin.init(a, &importing, .{}));
}

test "call: one-shot resolve and invoke" {
    const a = testing.allocator;
    var module = try interp.decode(a, &TEST_MODULE);
    defer module.deinit();
    var inst = try testInstance(a, &module);
    defer inst.deinit();

    try testing.expectEqual(@as(i32, 7), try call(&inst, "add", fn (i32, i32) i32, .{ 3, 4 }));
}

test "memory helpers: bytes, scalars, and extern structs" {
    const a = testing.allocator;
    var module = try interp.decode(a, &TEST_MODULE);
    defer module.deinit();
    var inst = try testInstance(a, &module);
    defer inst.deinit();

    try inst.writeBytes(16, "hello");
    try testing.expectEqualStrings("hello", try inst.slice(16, 5));

    try inst.write(u32, 64, 0xDEADBEEF);
    try testing.expectEqual(@as(u32, 0xDEADBEEF), try inst.read(u32, 64));
    try inst.write(f64, 72, 3.5);
    try testing.expectEqual(@as(f64, 3.5), try inst.read(f64, 72));
    // Little-endian on the wire, whatever the host.
    try testing.expectEqual(@as(u8, 0xEF), try inst.read(u8, 64));

    const Point = extern struct { x: i32, y: i32 };
    try inst.writeStruct(Point, 128, .{ .x = 3, .y = -4 });
    const p = try inst.readStruct(Point, 128);
    try testing.expectEqual(@as(i32, 3), p.x);
    try testing.expectEqual(@as(i32, -4), p.y);
    try testing.expectEqual(@as(i32, -4), try inst.read(i32, 132));

    // Every helper is bounds-checked against guest memory.
    try testing.expectError(error.OutOfBounds, inst.writeBytes(interp.PAGE_SIZE - 2, "hello"));
    try testing.expectError(error.OutOfBounds, inst.read(u64, interp.PAGE_SIZE - 4));
    try testing.expectError(error.OutOfBounds, inst.readStruct(Point, interp.PAGE_SIZE - 1));
}

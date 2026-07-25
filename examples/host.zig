//! The host side of the example: load a plugin, call into it, let it
//! call back, and hold it to a budget.
//!
//! Run with `zig build example`. The guest is examples/plugin.zig,
//! compiled to wasm by the build script and embedded here.

const std = @import("std");
const wick = @import("wick");

/// The wasm the build script produced from examples/plugin.zig.
const PLUGIN_WASM = @embedFile("plugin_wasm");

// ---------------------------------------------------------------------------
// The host API the plugin may call
// ---------------------------------------------------------------------------

/// Host state. Every bound host function receives a pointer to this,
/// already cast back to its concrete type — no `@ptrCast` at the top
/// of each function.
const Host = struct {
    log_calls: u32 = 0,

    /// Implements the guest's `extern "env" fn log(ptr, len)`.
    ///
    /// The `[]const u8` parameter is the interesting part: wick
    /// unpacks the guest's (ptr, len) pair and bounds-checks it
    /// against linear memory before this function body runs. A
    /// malformed pointer from the guest fails the call with
    /// `error.OutOfBounds` — it never reaches here as a wild slice.
    fn log(call: wick.bindings.Ctx(Host), msg: []const u8) void {
        call.host.log_calls += 1;
        std.debug.print("  [plugin] {s}\n", .{msg});
    }
};

/// Render "ok" or the error name, for the calls below that are meant
/// to fail. `{t}` formats a plain error but not an error union.
fn outcome(result: anytype) []const u8 {
    return if (result) |_| "ok" else |err| @errorName(err);
}

pub fn main() !void {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    var host: Host = .{};
    const imports = [_]wick.HostImport{
        .{ .module_name = "env", .field_name = "log", .func = wick.bind(Host, Host.log) },
    };

    // Decode + instantiate + apply limits, in one call. Everything
    // the plugin can reach is either declared here or nothing.
    var plugin = try wick.Plugin.init(allocator, PLUGIN_WASM, .{
        .imports = &imports,
        .user_data = &host,
        .limits = .{
            .fuel = 10_000_000, // ~instructions per call
            .max_memory_pages = 64, // 4 MiB ceiling
        },
    });
    defer plugin.deinit();

    // --- Typed calls -------------------------------------------------------
    // Resolve once against a Zig signature; a missing export or a
    // mismatched one fails here, before any guest code runs.
    std.debug.print("typed calls:\n", .{});
    const add = try plugin.func("add", fn (i32, i32) i32);
    std.debug.print("  add(2, 3)        = {d}\n", .{try add.call(.{ 2, 3 })});
    std.debug.print("  add(-9, 4)       = {d}\n", .{try add.call(.{ -9, 4 })});

    const fib = try plugin.func("fib", fn (u32) u64);
    std.debug.print("  fib(80)          = {d}\n", .{try fib.call(.{80})});

    // Catching the mistakes at resolve time rather than as garbage
    // results is the whole point of declaring the signature.
    std.debug.print("  add as fn(i64)   -> {s}\n", .{outcome(plugin.func("add", fn (i64, i64) i64))});
    std.debug.print("  missing export   -> {s}\n", .{outcome(plugin.func("nope", fn () void))});

    // --- Passing bytes to the guest ---------------------------------------
    // Anything bigger than a scalar goes through guest memory. The
    // guest exports its own allocator; we name it and use it.
    std.debug.print("\nhost -> guest bytes:\n", .{});
    var guest_alloc = try wick.GuestAllocator.init(&plugin.instance, "alloc", "free");

    const name = "wick";
    const name_ptr = try guest_alloc.dupe(name);
    defer guest_alloc.free(name_ptr, name.len) catch {};

    const greet = try plugin.func("greet", fn (u32, u32) u32);
    const written = try greet.call(.{ name_ptr, @as(u32, name.len) });
    std.debug.print("  greet wrote {d} bytes, host logged {d} message(s)\n", .{ written, host.log_calls });

    // The same pattern for a bulk buffer.
    const haystack = "the quick brown fox jumps over the lazy dog";
    const buf_ptr = try guest_alloc.dupe(haystack);
    const count_byte = try plugin.func("countByte", fn (u32, u32, u32) u32);
    const os = try count_byte.call(.{ buf_ptr, @as(u32, haystack.len), 'o' });
    std.debug.print("  countByte('o')   = {d}\n", .{os});

    // --- Reading guest memory directly ------------------------------------
    // The host can read linear memory whenever it knows the layout.
    // Every accessor is bounds-checked against the guest's memory.
    std.debug.print("\nreading guest memory:\n", .{});
    std.debug.print("  the string we wrote back out: \"{s}\"\n", .{
        try plugin.instance.slice(name_ptr, @intCast(name.len)),
    });
    std.debug.print("  as a little-endian u32: 0x{X}\n", .{try plugin.instance.read(u32, name_ptr)});

    // --- Budgets ----------------------------------------------------------
    // A plugin that never returns is contained by the fuel budget:
    // the call fails, the host keeps running, and the instance stays
    // usable afterwards.
    std.debug.print("\nresource limits:\n", .{});
    const spin = try plugin.func("spin", fn () void);
    std.debug.print("  spin()           -> {s}\n", .{outcome(spin.call(.{}))});
    std.debug.print("  add still works  = {d}\n", .{try add.call(.{ 20, 22 })});
}

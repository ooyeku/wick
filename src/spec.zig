//! WebAssembly spec test suite runner — `zig build spec`.
//!
//! Consumes the JSON+wasm form produced by wast2json (run
//! `scripts/fetch-spec-tests.sh` first to populate spec-tests/) and
//! reports a scoreboard. This is Phase 0 instrumentation: the point
//! is an honest, repeatable baseline of where wick stands against the
//! spec, not a gate. Exit code is always 0.
//!
//! Categories:
//!   pass    — wick did what the spec test expects
//!   fail    — wick decoded/ran but produced the wrong outcome
//!   unsup   — wick refused loudly (error.UnsupportedOp)
//!   skip    — test form wick doesn't attempt (text-format asserts,
//!             register/get actions, non-scalar value types)
//!   blocked — action had no live module (its module failed to load)

const std = @import("std");
const wick = @import("wick");

const Stats = struct {
    pass: u32 = 0,
    fail: u32 = 0,
    unsup: u32 = 0,
    skip: u32 = 0,
    blocked: u32 = 0,

    fn add(self: *Stats, other: Stats) void {
        self.pass += other.pass;
        self.fail += other.fail;
        self.unsup += other.unsup;
        self.skip += other.skip;
        self.blocked += other.blocked;
    }

    fn total(self: Stats) u32 {
        return self.pass + self.fail + self.unsup + self.skip + self.blocked;
    }
};

fn nopPrint(_: *wick.Instance, _: []const u64, _: *u64) wick.Error!void {}

// The suite's shared "spectest" host module. wick resolves function
// imports only; spectest's global/memory/table imports fail
// instantiation and the affected module counts as blocked.
const SPECTEST_IMPORTS = [_]wick.HostImport{
    .{ .module_name = "spectest", .field_name = "print", .func = nopPrint },
    .{ .module_name = "spectest", .field_name = "print_i32", .func = nopPrint },
    .{ .module_name = "spectest", .field_name = "print_i64", .func = nopPrint },
    .{ .module_name = "spectest", .field_name = "print_f32", .func = nopPrint },
    .{ .module_name = "spectest", .field_name = "print_f64", .func = nopPrint },
    .{ .module_name = "spectest", .field_name = "print_i32_f32", .func = nopPrint },
    .{ .module_name = "spectest", .field_name = "print_f64_f64", .func = nopPrint },
};

// Heap-allocated so the Module never moves: Instance keeps a pointer
// to its Module, so returning a Module by value would dangle it.
const LiveModule = struct {
    module: wick.Module,
    instance: wick.Instance,

    fn destroy(self: *LiveModule, gpa: std.mem.Allocator) void {
        self.instance.deinit();
        self.module.deinit();
        gpa.destroy(self);
    }
};

const Runner = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    current: ?*LiveModule = null,

    fn deinit(self: *Runner) void {
        if (self.current) |live| live.destroy(self.gpa);
        self.current = null;
    }

    fn loadWasm(self: *Runner, filename: []const u8) ![]u8 {
        return self.dir.readFileAlloc(self.io, filename, self.gpa, .unlimited);
    }

    fn instantiateFile(self: *Runner, filename: []const u8) !*LiveModule {
        const bytes = try self.loadWasm(filename);
        defer self.gpa.free(bytes);
        const live = try self.gpa.create(LiveModule);
        errdefer self.gpa.destroy(live);
        live.module = try wick.decode(self.gpa, bytes);
        errdefer live.module.deinit();
        live.instance = try wick.instantiateWithLimits(self.gpa, &live.module, &SPECTEST_IMPORTS, null, .{
            .fuel = 100_000_000,
        });
        return live;
    }
};

// A scalar crossing the boundary, or a reason we can't represent it.
const Val = union(enum) {
    bits: u64,
    nan_canonical_32,
    nan_arithmetic_32,
    nan_canonical_64,
    nan_arithmetic_64,
    unrepresentable,
};

fn parseVal(entry: std.json.Value) Val {
    const obj = entry.object;
    const ty = obj.get("type").?.string;
    const value_json = obj.get("value") orelse return .unrepresentable;
    // v128 lane values arrive as a JSON array, not a string.
    if (value_json != .string) return .unrepresentable;
    const value = value_json.string;
    const is32 = std.mem.eql(u8, ty, "i32") or std.mem.eql(u8, ty, "f32");
    const is_scalar = is32 or std.mem.eql(u8, ty, "i64") or std.mem.eql(u8, ty, "f64");
    if (!is_scalar) return .unrepresentable; // v128, externref, funcref, ...
    if (std.mem.eql(u8, value, "nan:canonical"))
        return if (is32) .nan_canonical_32 else .nan_canonical_64;
    if (std.mem.eql(u8, value, "nan:arithmetic"))
        return if (is32) .nan_arithmetic_32 else .nan_arithmetic_64;
    const bits = std.fmt.parseInt(u64, value, 10) catch return .unrepresentable;
    return .{ .bits = bits };
}

fn matches(expected: Val, got: u64) bool {
    return switch (expected) {
        .bits => |b| b == got,
        .nan_canonical_32 => (@as(u32, @truncate(got)) & 0x7FFF_FFFF) == 0x7FC0_0000,
        .nan_arithmetic_32 => (@as(u32, @truncate(got)) & 0x7FC0_0000) == 0x7FC0_0000,
        .nan_canonical_64 => (got & 0x7FFF_FFFF_FFFF_FFFF) == 0x7FF8_0000_0000_0000,
        .nan_arithmetic_64 => (got & 0x7FF8_0000_0000_0000) == 0x7FF8_0000_0000_0000,
        .unrepresentable => false,
    };
}

const Vals = struct {
    buf: [16]u64 = undefined,
    len: usize = 0,

    fn append(self: *Vals, v: u64) !void {
        if (self.len == self.buf.len) return error.Overflow;
        self.buf[self.len] = v;
        self.len += 1;
    }

    fn slice(self: *Vals) []u64 {
        return self.buf[0..self.len];
    }
};

const ActionOutcome = union(enum) {
    results: Vals,
    trapped: wick.Error,
    unsupported,
    skip,
    blocked,
};

fn runAction(runner: *Runner, action: std.json.Value) ActionOutcome {
    const obj = action.object;
    const action_type = obj.get("type").?.string;
    if (!std.mem.eql(u8, action_type, "invoke")) return .skip; // "get" etc.
    const live = runner.current orelse return .blocked;

    const field = obj.get("field").?.string;
    const func_idx = live.module.findExport(field, .func) orelse return .blocked;
    const ft = live.instance.funcType(func_idx) orelse return .blocked;

    var args = Vals{};
    if (obj.get("args")) |args_json| {
        for (args_json.array.items) |arg| {
            switch (parseVal(arg)) {
                .bits => |b| args.append(b) catch return .skip,
                else => return .skip,
            }
        }
    }
    if (args.len != ft.params.len or ft.results.len > 16) return .skip;

    var results = Vals{};
    results.len = ft.results.len;
    _ = wick.invoke(&live.instance, func_idx, args.slice(), results.slice()) catch |err| {
        if (err == error.UnsupportedOp) return .unsupported;
        return .{ .trapped = err };
    };
    return .{ .results = results };
}

fn runFile(runner: *Runner, gpa: std.mem.Allocator, json_bytes: []const u8) !Stats {
    var stats: Stats = .{};
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{});
    defer parsed.deinit();

    defer runner.deinit();
    for (parsed.value.object.get("commands").?.array.items) |cmd_val| {
        const cmd = cmd_val.object;
        const cmd_type = cmd.get("type").?.string;

        if (std.mem.eql(u8, cmd_type, "module")) {
            if (runner.current) |live| live.destroy(runner.gpa);
            runner.current = null;
            const filename = cmd.get("filename").?.string;
            if (runner.instantiateFile(filename)) |live| {
                runner.current = live;
                stats.pass += 1;
            } else |err| {
                if (err == error.UnsupportedOp) stats.unsup += 1 else stats.fail += 1;
            }
        } else if (std.mem.eql(u8, cmd_type, "assert_return") or std.mem.eql(u8, cmd_type, "action")) {
            switch (runAction(runner, cmd.get("action").?)) {
                .results => |results| {
                    var res = results;
                    const expected = cmd.get("expected").?.array.items;
                    var ok = expected.len == res.len;
                    if (ok) for (expected, res.slice()) |exp, got| {
                        // i32/f32 results occupy the low 32 bits.
                        const ty = exp.object.get("type").?.string;
                        const is32 = std.mem.eql(u8, ty, "i32") or std.mem.eql(u8, ty, "f32");
                        const got_bits = if (is32) @as(u64, @as(u32, @truncate(got))) else got;
                        if (!matches(parseVal(exp), got_bits)) {
                            ok = false;
                            break;
                        }
                    };
                    if (ok) stats.pass += 1 else stats.fail += 1;
                },
                .trapped => stats.fail += 1,
                .unsupported => stats.unsup += 1,
                .skip => stats.skip += 1,
                .blocked => stats.blocked += 1,
            }
        } else if (std.mem.eql(u8, cmd_type, "assert_trap") or std.mem.eql(u8, cmd_type, "assert_exhaustion")) {
            switch (runAction(runner, cmd.get("action").?)) {
                .results => stats.fail += 1, // expected a trap, got a value
                .trapped => stats.pass += 1,
                .unsupported => stats.unsup += 1,
                .skip => stats.skip += 1,
                .blocked => stats.blocked += 1,
            }
        } else if (std.mem.eql(u8, cmd_type, "assert_malformed") or std.mem.eql(u8, cmd_type, "assert_invalid")) {
            const module_type = cmd.get("module_type").?.string;
            if (!std.mem.eql(u8, module_type, "binary")) {
                stats.skip += 1;
                continue;
            }
            const filename = cmd.get("filename").?.string;
            const bytes = runner.loadWasm(filename) catch {
                stats.blocked += 1;
                continue;
            };
            defer gpa.free(bytes);
            if (wick.decode(gpa, bytes)) |m| {
                var module = m;
                module.deinit();
                stats.fail += 1; // should have been rejected
            } else |_| stats.pass += 1;
        } else if (std.mem.eql(u8, cmd_type, "assert_unlinkable") or std.mem.eql(u8, cmd_type, "assert_uninstantiable")) {
            const filename = cmd.get("filename").?.string;
            if (runner.instantiateFile(filename)) |live| {
                live.destroy(runner.gpa);
                stats.fail += 1; // should have failed to link/instantiate
            } else |_| stats.pass += 1;
        } else {
            // register, and anything the format grows later
            stats.skip += 1;
        }
    }
    return stats;
}

pub fn main() !void {
    const gpa = std.heap.smp_allocator;
    var threaded: std.Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const dir_path: []const u8 = "spec-tests";

    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch {
        std.debug.print(
            "spec-tests/ not found — run scripts/fetch-spec-tests.sh first (needs git + wabt)\n",
            .{},
        );
        return;
    };
    defer dir.close(io);

    // Collect and sort the .json files for stable output.
    var names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (names.items) |n| gpa.free(n);
        names.deinit(gpa);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".json")) continue;
        try names.append(gpa, try gpa.dupe(u8, entry.name));
    }
    std.mem.sort([]u8, names.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);

    std.debug.print("{s:<28} {s:>6} {s:>6} {s:>6} {s:>6} {s:>8}\n", .{ "file", "pass", "fail", "unsup", "skip", "blocked" });
    var totals: Stats = .{};
    for (names.items) |name| {
        const json_bytes = try dir.readFileAlloc(io, name, gpa, .unlimited);
        defer gpa.free(json_bytes);
        var runner: Runner = .{ .gpa = gpa, .io = io, .dir = dir };
        const stats = runFile(&runner, gpa, json_bytes) catch |err| {
            std.debug.print("{s:<28} runner error: {t}\n", .{ name, err });
            continue;
        };
        totals.add(stats);
        std.debug.print("{s:<28} {d:>6} {d:>6} {d:>6} {d:>6} {d:>8}\n", .{
            name[0 .. name.len - 5], stats.pass, stats.fail, stats.unsup, stats.skip, stats.blocked,
        });
    }

    const t = totals.total();
    std.debug.print(
        "\ntotal: {d} tests — {d} pass ({d:.1}%), {d} fail, {d} unsupported, {d} skipped, {d} blocked\n",
        .{
            t,                                                                       totals.pass,
            @as(f64, @floatFromInt(totals.pass)) * 100.0 / @as(f64, @floatFromInt(@max(t, 1))), totals.fail,
            totals.unsup,                                                            totals.skip,
            totals.blocked,
        },
    );
}

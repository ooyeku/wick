//! Pure-Zig WebAssembly interpreter — the wick core.
//!
//! Scope: the wasm 1.0 core spec as emitted by real toolchains
//! (Zig `wasm32-freestanding`, LLVM-based compilers), by direct
//! interpretation. SIMD, reference types beyond funcref tables,
//! multi-memory, and threads are out of scope. They can be added
//! incrementally if a real embedder needs them.
//!
//! What IS implemented:
//!   - Module decoding (sections: type, import, function, table,
//!     memory, global, export, element, start, code, data).
//!   - Linear memory (one instance, growth capped by the module's
//!     declared limits and the host's `Limits`).
//!   - Globals (mutable + immutable, i32/i64/f32/f64 const init).
//!   - Function calls: imported host functions, wasm-defined
//!     functions, and `call_indirect` through a funcref table with
//!     runtime type checks.
//!   - Block / loop / if / else / end / br / br_if / br_table /
//!     return — full control flow with the canonical "label stack"
//!     model.
//!   - i32 / i64 / f32 / f64 arithmetic, comparisons, conversions
//!     (including trapping and saturating float→int truncations),
//!     loads/stores.
//!   - drop, select, local.get/set/tee, global.get/set, consts,
//!     memory.size, memory.grow, memory.copy/fill/init, data.drop.
//!   - Resource limits: instruction fuel, call-depth cap, value-stack
//!     cap, memory ceiling — see `Limits`.
//!
//! On hitting an instruction we don't implement, execution aborts
//! with `error.UnsupportedOp` and the opcode is logged — that's
//! deliberately load-bearing: it surfaces gaps as module failures
//! rather than silent miscompiles.
//!
//! Design notes:
//!   - Value stack is `std.ArrayListUnmanaged(u64)`. We store all
//!     scalar values as u64 bit patterns (f32 occupies the low 32
//!     bits); the wasm validator's type discipline means the
//!     executing opcode always knows the type.
//!   - Control stack tracks open blocks/loops/ifs so `br` can pop
//!     N labels and rewind the value stack.
//!   - Memory is a single owned slice. Growth uses
//!     `allocator.realloc` capped at the declared maximum (default 64
//!     pages = 4 MiB) and the host's `Limits.max_memory_pages`.
//!   - Host imports are bound by name at instantiate-time.
//!   - No JIT, no codegen, no libc: `std.mem.Allocator` is the only
//!     thing wick asks of its host.

const std = @import("std");
const log = std.log.scoped(.wick);

pub const Error = error{
    InvalidModule,
    InvalidSection,
    UnsupportedOp,
    StackUnderflow,
    OutOfBounds,
    UnknownImport,
    Trap,
    DivideByZero,
    IntegerOverflow,
    /// The instruction budget set via `Limits.fuel` was exhausted.
    OutOfFuel,
    /// Wasm call nesting exceeded `Limits.max_call_depth`.
    CallDepthExceeded,
} || std.mem.Allocator.Error;

pub const PAGE_SIZE: u32 = 64 * 1024;
pub const DEFAULT_MAX_PAGES: u32 = 64; // 4 MiB cap

/// Resource ceilings for one instance. The defaults are permissive
/// (bounded stacks, module-declared memory limit, no fuel metering);
/// a host that wants hard budgets opts in per field.
pub const Limits = struct {
    /// Instruction budget per `invoke` call. Every executed opcode
    /// costs 1. `null` = unmetered. When the budget hits zero the
    /// invoke fails with `error.OutOfFuel`; the instance stays valid
    /// and a later invoke gets a fresh budget.
    fuel: ?u64 = null,
    /// Maximum wasm call nesting. Exceeding it fails the invoke with
    /// `error.CallDepthExceeded`.
    max_call_depth: u32 = 512,
    /// Maximum value-stack entries. Exceeding it traps.
    max_value_stack: u32 = 16 * 1024,
    /// Hard ceiling on linear memory, in 64 KiB pages, applied on
    /// top of the module's own declared maximum (whichever is
    /// smaller wins). `null` = module's declaration alone governs.
    max_memory_pages: ?u32 = null,
};

// ---------------------------------------------------------------------------
// Value types & wire-format constants
// ---------------------------------------------------------------------------

pub const ValueType = enum(u8) {
    i32 = 0x7F,
    i64 = 0x7E,
    f32 = 0x7D,
    f64 = 0x7C,
    _,
};

const SECTION_CUSTOM: u8 = 0;
const SECTION_TYPE: u8 = 1;
const SECTION_IMPORT: u8 = 2;
const SECTION_FUNCTION: u8 = 3;
const SECTION_TABLE: u8 = 4;
const SECTION_MEMORY: u8 = 5;
const SECTION_GLOBAL: u8 = 6;
const SECTION_EXPORT: u8 = 7;
const SECTION_START: u8 = 8;
const SECTION_ELEMENT: u8 = 9;
const SECTION_CODE: u8 = 10;
const SECTION_DATA: u8 = 11;
const SECTION_DATA_COUNT: u8 = 12;

// ---------------------------------------------------------------------------
// Decoded module
// ---------------------------------------------------------------------------

pub const FuncType = struct {
    params: []ValueType,
    results: []ValueType,
};

pub const ImportKind = enum { func, table, memory, global };

pub const Import = struct {
    module_name: []const u8,
    field_name: []const u8,
    kind: ImportKind,
    /// For func imports: the type index. For others: ignored.
    type_index: u32 = 0,
};

pub const MemoryLimits = struct {
    min_pages: u32,
    max_pages: u32,
};

pub const TableLimits = struct {
    min_entries: u32,
    max_entries: u32,
};

/// Active element segment: at instantiate time, `func_indices` are
/// copied into the instance's funcref table starting at `offset`.
pub const ElementSegment = struct {
    offset: u32,
    func_indices: []u32,
};

pub const Global = struct {
    value_type: ValueType,
    mutable: bool,
    /// Decoded init expression result. Only i32/i64 const supported.
    init_value: u64,
};

pub const ExportKind = enum { func, table, memory, global };

pub const Export = struct {
    name: []const u8,
    kind: ExportKind,
    index: u32,
};

pub const FunctionBody = struct {
    /// Local declarations after the function's params, flattened.
    /// For now we track *count and type* only; the interpreter widens
    /// every local to u64 so the runtime layout is uniform.
    locals: []ValueType,
    /// Raw bytecode body, excluding the size prefix but including the
    /// terminating `end` byte.
    body: []const u8,
};

pub const DataSegment = struct {
    memory_index: u32,
    offset: u32,
    bytes: []const u8,
    /// Passive data segments aren't copied into linear memory at
    /// instance init — they sit dormant until a `memory.init` op
    /// pulls bytes from them. `data.drop` then marks them
    /// unreachable.
    passive: bool = false,
};

pub const Module = struct {
    /// Heap-allocated so its address (and therefore the allocator
    /// pointer captured by `aa = arena.allocator()`) is stable
    /// across the value-return of `decode()`. Moving the arena by
    /// value would invalidate the captured state pointer and leak
    /// every allocation made into it.
    arena: *std.heap.ArenaAllocator,
    types: []FuncType = &.{},
    imports: []Import = &.{},
    /// One entry per non-imported function; value is its type index.
    function_types: []u32 = &.{},
    memory: ?MemoryLimits = null,
    /// First (and only, in wasm 1.0) module-defined funcref table.
    table: ?TableLimits = null,
    globals: []Global = &.{},
    exports: []Export = &.{},
    start_func: ?u32 = null,
    code: []FunctionBody = &.{},
    data_segments: []DataSegment = &.{},
    element_segments: []ElementSegment = &.{},
    /// Cached count of imported functions — they occupy the low
    /// indices of the function index space.
    imported_func_count: u32 = 0,

    pub fn deinit(self: *Module) void {
        const child = self.arena.child_allocator;
        self.arena.deinit();
        child.destroy(self.arena);
    }

    pub fn findExport(self: *const Module, name: []const u8, kind: ExportKind) ?u32 {
        for (self.exports) |e| {
            if (e.kind == kind and std.mem.eql(u8, e.name, name)) return e.index;
        }
        return null;
    }
};

// ---------------------------------------------------------------------------
// LEB128 helpers
// ---------------------------------------------------------------------------

pub const Cursor = struct {
    bytes: []const u8,
    pos: usize = 0,

    pub fn remaining(self: Cursor) usize {
        return self.bytes.len - self.pos;
    }

    pub fn readByte(self: *Cursor) !u8 {
        if (self.pos >= self.bytes.len) return error.InvalidModule;
        const b = self.bytes[self.pos];
        self.pos += 1;
        return b;
    }

    pub fn readSlice(self: *Cursor, n: usize) ![]const u8 {
        if (self.pos + n > self.bytes.len) return error.InvalidModule;
        const s = self.bytes[self.pos .. self.pos + n];
        self.pos += n;
        return s;
    }

    pub fn readU32(self: *Cursor) !u32 {
        var result: u32 = 0;
        var shift: u5 = 0;
        while (true) {
            const byte = try self.readByte();
            // At the final group (shift 28) only the low 4 bits fit in a
            // u32; bits 4-6 would shift past bit 31 and trip the left-
            // shift-overflow safety check (a panic / DoS on malformed
            // input). Reject the bad LEB128 with a typed error instead.
            if (shift == 28 and (byte & 0x70) != 0) return error.InvalidModule;
            result |= (@as(u32, byte & 0x7F)) << shift;
            if ((byte & 0x80) == 0) return result;
            if (shift >= 28) return error.InvalidModule;
            shift += 7;
        }
    }

    pub fn readI32(self: *Cursor) !i32 {
        var result: i32 = 0;
        var shift: u5 = 0;
        var byte: u8 = 0;
        while (true) {
            byte = try self.readByte();
            if (shift == 28) {
                // Final byte of a 5-byte encoding: bits 4-6 lie past
                // bit 31 and must sign-extend bit 3, or the value
                // doesn't fit in i32 (malformed per spec).
                const sign_bits: u8 = if ((byte & 0x08) != 0) 0x70 else 0x00;
                if ((byte & 0x70) != sign_bits) return error.InvalidModule;
            }
            result |= @as(i32, @intCast(byte & 0x7F)) << shift;
            if ((byte & 0x80) == 0) break;
            if (shift >= 28) return error.InvalidModule;
            shift += 7;
        }
        // Sign-extend. At shift 28 all 32 result bits were assigned,
        // and shift + 7 would overflow both u5 and the shift range.
        if (shift < 28 and (byte & 0x40) != 0) {
            result |= @as(i32, -1) << (shift + 7);
        }
        return result;
    }

    pub fn readI64(self: *Cursor) !i64 {
        var result: i64 = 0;
        var shift: u6 = 0;
        var byte: u8 = 0;
        while (true) {
            byte = try self.readByte();
            if (shift == 63) {
                // Final byte of a 10-byte encoding: bits 1-6 lie past
                // bit 63 and must sign-extend bit 0.
                const sign_bits: u8 = if ((byte & 0x01) != 0) 0x7E else 0x00;
                if ((byte & 0x7E) != sign_bits) return error.InvalidModule;
            }
            result |= @as(i64, @intCast(byte & 0x7F)) << shift;
            if ((byte & 0x80) == 0) break;
            if (shift >= 63) return error.InvalidModule;
            shift += 7;
        }
        if (shift < 57 and (byte & 0x40) != 0) {
            const ext_shift: u6 = @intCast(@as(u8, shift) + 7);
            result |= @as(i64, -1) << ext_shift;
        }
        return result;
    }

    pub fn readName(self: *Cursor) ![]const u8 {
        const len = try self.readU32();
        return try self.readSlice(len);
    }

    pub fn readValueType(self: *Cursor) !ValueType {
        const b = try self.readByte();
        return @enumFromInt(b);
    }
};

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

pub fn decode(allocator: std.mem.Allocator, bytes: []const u8) !Module {
    if (bytes.len < 8) return error.InvalidModule;
    if (!std.mem.eql(u8, bytes[0..4], &[_]u8{ 0x00, 0x61, 0x73, 0x6D })) return error.InvalidModule;
    const version = std.mem.readInt(u32, bytes[4..8], .little);
    if (version != 1) return error.InvalidModule;

    const arena = try allocator.create(std.heap.ArenaAllocator);
    arena.* = std.heap.ArenaAllocator.init(allocator);
    errdefer {
        arena.deinit();
        allocator.destroy(arena);
    }
    const aa = arena.allocator();

    var module: Module = .{ .arena = arena };

    var cursor: Cursor = .{ .bytes = bytes, .pos = 8 };
    while (cursor.remaining() > 0) {
        const section_id = try cursor.readByte();
        const section_size = try cursor.readU32();
        if (cursor.pos + section_size > bytes.len) return error.InvalidSection;
        const section_bytes = bytes[cursor.pos .. cursor.pos + section_size];
        cursor.pos += section_size;

        var sc: Cursor = .{ .bytes = section_bytes };
        switch (section_id) {
            SECTION_CUSTOM => {}, // skip custom sections (name, producers, etc.)
            SECTION_TYPE => try decodeTypeSection(aa, &sc, &module),
            SECTION_IMPORT => try decodeImportSection(aa, &sc, &module),
            SECTION_FUNCTION => try decodeFunctionSection(aa, &sc, &module),
            SECTION_TABLE => try decodeTableSection(&sc, &module),
            SECTION_MEMORY => try decodeMemorySection(&sc, &module),
            SECTION_GLOBAL => try decodeGlobalSection(aa, &sc, &module),
            SECTION_EXPORT => try decodeExportSection(aa, &sc, &module),
            SECTION_START => {
                module.start_func = try sc.readU32();
            },
            SECTION_ELEMENT => try decodeElementSection(aa, &sc, &module),
            SECTION_CODE => try decodeCodeSection(aa, &sc, &module),
            SECTION_DATA => try decodeDataSection(aa, &sc, &module),
            SECTION_DATA_COUNT => {},
            else => return error.InvalidSection,
        }
    }
    return module;
}

/// Read a LEB128 element count and reject it if it exceeds the bytes
/// left in the section. Every element costs at least one byte, so a
/// count larger than `remaining()` is necessarily malformed. This is
/// the guard that stops a forged count (e.g. 0xFFFFFFFF) from driving a
/// multi-gigabyte `alloc` before a single element is read — without it
/// a hostile plugin `.wasm` OOM-kills the host at load time.
fn readBoundedCount(sc: *Cursor) !u32 {
    const count = try sc.readU32();
    if (count > sc.remaining()) return error.InvalidSection;
    return count;
}

/// Upper bound on a single function's flattened local count. A local
/// declaration is `(count, type)`, where `count` is a virtual LEB128
/// value *not* backed by section bytes — so one entry can claim
/// billions. Far beyond any real function; exists only to bound that
/// allocation. See `decodeCodeSection`.
const MAX_FUNCTION_LOCALS: u32 = 1 << 20;

fn decodeTypeSection(aa: std.mem.Allocator, sc: *Cursor, module: *Module) !void {
    const count = try readBoundedCount(sc);
    const types = try aa.alloc(FuncType, count);
    for (types) |*ft| {
        const form = try sc.readByte();
        if (form != 0x60) return error.InvalidModule;
        const n_params = try readBoundedCount(sc);
        const params = try aa.alloc(ValueType, n_params);
        for (params) |*p| p.* = try sc.readValueType();
        const n_results = try readBoundedCount(sc);
        const results = try aa.alloc(ValueType, n_results);
        for (results) |*r| r.* = try sc.readValueType();
        ft.* = .{ .params = params, .results = results };
    }
    module.types = types;
}

fn decodeImportSection(aa: std.mem.Allocator, sc: *Cursor, module: *Module) !void {
    const count = try readBoundedCount(sc);
    const imports = try aa.alloc(Import, count);
    var func_imports: u32 = 0;
    for (imports) |*imp| {
        const mod_name = try sc.readName();
        const field_name = try sc.readName();
        const kind_byte = try sc.readByte();
        const mod_dup = try aa.dupe(u8, mod_name);
        const field_dup = try aa.dupe(u8, field_name);
        switch (kind_byte) {
            0x00 => {
                const type_idx = try sc.readU32();
                imp.* = .{
                    .module_name = mod_dup,
                    .field_name = field_dup,
                    .kind = .func,
                    .type_index = type_idx,
                };
                func_imports += 1;
            },
            0x01 => {
                // table: skip element_type + limits
                _ = try sc.readByte();
                try skipLimits(sc);
                imp.* = .{ .module_name = mod_dup, .field_name = field_dup, .kind = .table };
            },
            0x02 => {
                try skipLimits(sc);
                imp.* = .{ .module_name = mod_dup, .field_name = field_dup, .kind = .memory };
            },
            0x03 => {
                _ = try sc.readByte(); // value type
                _ = try sc.readByte(); // mutability
                imp.* = .{ .module_name = mod_dup, .field_name = field_dup, .kind = .global };
            },
            else => return error.InvalidModule,
        }
    }
    module.imports = imports;
    module.imported_func_count = func_imports;
}

fn skipLimits(sc: *Cursor) !void {
    const flag = try sc.readByte();
    _ = try sc.readU32();
    if (flag == 0x01) _ = try sc.readU32();
}

/// Upper bound on a table's entry count. Like `MAX_FUNCTION_LOCALS`,
/// this exists only to stop a forged `min_entries` from driving a
/// giant allocation at instantiate time — no real module built by a
/// toolchain approaches it.
const MAX_TABLE_ENTRIES: u32 = 1 << 20;

fn decodeTableSection(sc: *Cursor, module: *Module) !void {
    const count = try readBoundedCount(sc);
    if (count == 0) return;
    // Read the first table; wasm 1.0 allows at most one.
    const elem_type = try sc.readByte();
    if (elem_type != 0x70) return error.UnsupportedOp; // funcref only
    const flag = try sc.readByte();
    const min_entries = try sc.readU32();
    const max_entries: u32 = if (flag == 0x01) try sc.readU32() else min_entries;
    if (min_entries > MAX_TABLE_ENTRIES) return error.InvalidModule;
    module.table = .{ .min_entries = min_entries, .max_entries = max_entries };
    // Skip extras (invalid in 1.0, tolerated like extra memories).
    var i: u32 = 1;
    while (i < count) : (i += 1) {
        _ = try sc.readByte();
        try skipLimits(sc);
    }
}

fn decodeElementSection(aa: std.mem.Allocator, sc: *Cursor, module: *Module) !void {
    const count = try readBoundedCount(sc);
    const segs = try aa.alloc(ElementSegment, count);
    for (segs) |*es| {
        const flag = try sc.readU32();
        // Flag 0 is the MVP encoding LLVM-family toolchains emit:
        // active segment, table 0, i32.const offset, funcref indices.
        // Passive/declared segments (flags 1-7) surface as
        // UnsupportedOp so the gap is visible, not silent.
        if (flag != 0) return error.UnsupportedOp;
        const op = try sc.readByte();
        if (op != 0x41) return error.UnsupportedOp; // i32.const
        const off = try sc.readI32();
        if ((try sc.readByte()) != 0x0B) return error.InvalidModule;
        const n = try readBoundedCount(sc);
        const idxs = try aa.alloc(u32, n);
        for (idxs) |*fi| fi.* = try sc.readU32();
        es.* = .{ .offset = @bitCast(off), .func_indices = idxs };
    }
    module.element_segments = segs;
}

fn decodeFunctionSection(aa: std.mem.Allocator, sc: *Cursor, module: *Module) !void {
    const count = try readBoundedCount(sc);
    const ft = try aa.alloc(u32, count);
    for (ft) |*idx| idx.* = try sc.readU32();
    module.function_types = ft;
}

fn decodeMemorySection(sc: *Cursor, module: *Module) !void {
    const count = try readBoundedCount(sc);
    if (count == 0) return;
    // Read the first; ignore extras.
    const flag = try sc.readByte();
    const min_pages = try sc.readU32();
    const max_pages: u32 = if (flag == 0x01) try sc.readU32() else DEFAULT_MAX_PAGES;
    module.memory = .{ .min_pages = min_pages, .max_pages = max_pages };
    // Skip the rest (should be 0 for wasm 1.0).
    var i: u32 = 1;
    while (i < count) : (i += 1) {
        const f = try sc.readByte();
        _ = try sc.readU32();
        if (f == 0x01) _ = try sc.readU32();
    }
}

fn decodeGlobalSection(aa: std.mem.Allocator, sc: *Cursor, module: *Module) !void {
    const count = try readBoundedCount(sc);
    const gs = try aa.alloc(Global, count);
    for (gs) |*g| {
        const vt = try sc.readValueType();
        const mut = try sc.readByte();
        // init expression: <const> end
        const op = try sc.readByte();
        var init_val: u64 = 0;
        switch (op) {
            0x41 => { // i32.const
                const v = try sc.readI32();
                init_val = @as(u64, @bitCast(@as(i64, v)));
            },
            0x42 => { // i64.const
                const v = try sc.readI64();
                init_val = @as(u64, @bitCast(v));
            },
            0x43 => { // f32.const — store the bit pattern
                const raw = try sc.readSlice(4);
                init_val = @as(u64, std.mem.readInt(u32, raw[0..4], .little));
            },
            0x44 => { // f64.const
                const raw = try sc.readSlice(8);
                init_val = std.mem.readInt(u64, raw[0..8], .little);
            },
            else => return error.UnsupportedOp,
        }
        const terminator = try sc.readByte();
        if (terminator != 0x0B) return error.InvalidModule;
        g.* = .{ .value_type = vt, .mutable = mut == 1, .init_value = init_val };
    }
    module.globals = gs;
}

fn decodeExportSection(aa: std.mem.Allocator, sc: *Cursor, module: *Module) !void {
    const count = try readBoundedCount(sc);
    const exports = try aa.alloc(Export, count);
    for (exports) |*e| {
        const name = try sc.readName();
        const kind = try sc.readByte();
        const idx = try sc.readU32();
        const k: ExportKind = switch (kind) {
            0x00 => .func,
            0x01 => .table,
            0x02 => .memory,
            0x03 => .global,
            else => return error.InvalidModule,
        };
        e.* = .{ .name = try aa.dupe(u8, name), .kind = k, .index = idx };
    }
    module.exports = exports;
}

fn decodeCodeSection(aa: std.mem.Allocator, sc: *Cursor, module: *Module) !void {
    const count = try readBoundedCount(sc);
    const bodies = try aa.alloc(FunctionBody, count);
    for (bodies) |*body| {
        const body_size = try sc.readU32();
        const body_start = sc.pos;
        const body_end = body_start + body_size;
        if (body_end > sc.bytes.len) return error.InvalidModule;

        const n_locals = try readBoundedCount(sc);
        // Each local entry is (count, type). Flatten so the interpreter
        // can just index by local position. `count` is a virtual LEB128
        // value, so the running total is checked for overflow and capped
        // — otherwise one entry claiming billions drives a giant alloc.
        var total_locals: u32 = 0;
        const save_pos = sc.pos;
        var i: u32 = 0;
        while (i < n_locals) : (i += 1) {
            const c = try sc.readU32();
            _ = try sc.readByte();
            total_locals = std.math.add(u32, total_locals, c) catch return error.InvalidModule;
            if (total_locals > MAX_FUNCTION_LOCALS) return error.InvalidModule;
        }
        sc.pos = save_pos;
        const locals_flat = try aa.alloc(ValueType, total_locals);
        var li: usize = 0;
        i = 0;
        while (i < n_locals) : (i += 1) {
            const c = try sc.readU32();
            const t = try sc.readValueType();
            var j: u32 = 0;
            while (j < c) : (j += 1) {
                locals_flat[li] = t;
                li += 1;
            }
        }

        const raw_body = sc.bytes[sc.pos..body_end];
        // Dupe into the module's arena so the body outlives the input
        // byte slice the caller passed to `decode`.
        body.* = .{ .locals = locals_flat, .body = try aa.dupe(u8, raw_body) };
        sc.pos = body_end;
    }
    module.code = bodies;
}

fn decodeDataSection(aa: std.mem.Allocator, sc: *Cursor, module: *Module) !void {
    const count = try readBoundedCount(sc);
    const segs = try aa.alloc(DataSegment, count);
    for (segs) |*ds| {
        const flag = try sc.readU32();
        var mem_idx: u32 = 0;
        if (flag == 0x02) mem_idx = try sc.readU32();
        const active = flag != 0x01;
        var offset: u32 = 0;
        if (active) {
            // Init expression for offset: i32.const N end
            const op = try sc.readByte();
            if (op != 0x41) return error.UnsupportedOp;
            offset = @bitCast(try sc.readI32());
            const terminator = try sc.readByte();
            if (terminator != 0x0B) return error.InvalidModule;
        }
        const len = try sc.readU32();
        const data = try sc.readSlice(len);
        ds.* = .{
            .memory_index = mem_idx,
            .offset = offset,
            .bytes = try aa.dupe(u8, data),
            .passive = !active,
        };
    }
    module.data_segments = segs;
}

// ---------------------------------------------------------------------------
// Host import binding
// ---------------------------------------------------------------------------

/// Host function signature. `instance` lets the host poke at memory.
/// `args` are the wasm operands popped right-to-left and presented
/// left-to-right (i.e. the first wasm parameter is `args[0]`).
/// Return one or zero u64 values via `result`.
pub const HostFn = *const fn (instance: *Instance, args: []const u64, result: *u64) Error!void;

pub const HostImport = struct {
    module_name: []const u8,
    field_name: []const u8,
    func: HostFn,
};

// ---------------------------------------------------------------------------
// Instance (runtime state)
// ---------------------------------------------------------------------------

/// Sentinel for an uninitialized funcref table slot. `call_indirect`
/// through such a slot traps, per spec.
pub const NO_FUNC: u32 = std.math.maxInt(u32);

pub const Instance = struct {
    allocator: std.mem.Allocator,
    module: *const Module,
    /// Linear memory bytes. Owned.
    memory: []u8 = &.{},
    memory_pages: u32 = 0,
    memory_max_pages: u32 = DEFAULT_MAX_PAGES,
    /// Mutable globals + host-bound imported globals.
    globals: []u64 = &.{},
    /// Funcref table: function indices, `NO_FUNC` where uninitialized.
    /// Owned. Empty when the module declares no table.
    table: []u32 = &.{},
    /// Resolved host functions in import order — one per imported func.
    host_funcs: []?HostFn = &.{},
    /// User pointer passed through to host functions (we make it
    /// accessible via `Instance` to keep the HostFn signature small).
    user_data: ?*anyopaque = null,
    /// Resource ceilings for this instance. See `Limits`.
    limits: Limits = .{},
    /// Remaining instruction budget for the invoke in flight; reset
    /// from `limits.fuel` at each `invoke`. `null` = unmetered.
    fuel_remaining: ?u64 = null,

    /// Per-segment "dropped" flag — one bool per `module.data_segments`
    /// entry. `data.drop` flips a segment's entry to true; further
    /// `memory.init` against a dropped segment traps. Per-instance
    /// rather than on `Module` because two instances of the same
    /// module track drops independently.
    dropped_data: []bool = &.{},

    pub fn deinit(self: *Instance) void {
        if (self.memory.len > 0) self.allocator.free(self.memory);
        if (self.globals.len > 0) self.allocator.free(self.globals);
        if (self.table.len > 0) self.allocator.free(self.table);
        if (self.host_funcs.len > 0) self.allocator.free(self.host_funcs);
        if (self.dropped_data.len > 0) self.allocator.free(self.dropped_data);
    }

    /// Copy `len` bytes at wasm linear-memory offset `off` into a
    /// host-side slice. Caller owns.
    pub fn readBytes(self: *Instance, allocator: std.mem.Allocator, off: u32, len: u32) ![]u8 {
        if (@as(u64, off) + len > self.memory.len) return error.OutOfBounds;
        return allocator.dupe(u8, self.memory[off .. off + len]);
    }

    /// Borrow a slice of wasm linear memory. Valid until the next
    /// `memory.grow`.
    pub fn slice(self: *Instance, off: u32, len: u32) ![]u8 {
        if (@as(u64, off) + len > self.memory.len) return error.OutOfBounds;
        return self.memory[off .. off + len];
    }

    /// Look up the type signature of a defined function by index in
    /// the function index space (imports + locals).
    pub fn funcType(self: *Instance, func_idx: u32) ?*const FuncType {
        const m = self.module;
        if (func_idx < m.imported_func_count) {
            // Imported func: find its type via the imports list.
            var idx: u32 = 0;
            for (m.imports) |imp| {
                if (imp.kind == .func) {
                    if (idx == func_idx) {
                        if (imp.type_index >= m.types.len) return null;
                        return &m.types[imp.type_index];
                    }
                    idx += 1;
                }
            }
            return null;
        }
        const local_idx = func_idx - m.imported_func_count;
        if (local_idx >= m.function_types.len) return null;
        const t_idx = m.function_types[local_idx];
        if (t_idx >= m.types.len) return null;
        return &m.types[t_idx];
    }
};

pub fn instantiate(
    allocator: std.mem.Allocator,
    module: *const Module,
    host_imports: []const HostImport,
    user_data: ?*anyopaque,
) !Instance {
    return instantiateWithLimits(allocator, module, host_imports, user_data, .{});
}

pub fn instantiateWithLimits(
    allocator: std.mem.Allocator,
    module: *const Module,
    host_imports: []const HostImport,
    user_data: ?*anyopaque,
    limits: Limits,
) !Instance {
    var inst: Instance = .{
        .allocator = allocator,
        .module = module,
        .user_data = user_data,
        .limits = limits,
    };
    errdefer inst.deinit();

    // Memory. The effective page ceiling is the smaller of what the
    // module declares and what the host allows.
    if (module.memory) |mem_def| {
        inst.memory_max_pages = mem_def.max_pages;
        if (limits.max_memory_pages) |cap| {
            inst.memory_max_pages = @min(inst.memory_max_pages, cap);
        }
        if (mem_def.min_pages > inst.memory_max_pages) return error.OutOfBounds;
        inst.memory_pages = mem_def.min_pages;
        inst.memory = try allocator.alloc(u8, @as(usize, mem_def.min_pages) * PAGE_SIZE);
        @memset(inst.memory, 0);
    }

    // Funcref table + active element segments.
    if (module.table) |table_def| {
        inst.table = try allocator.alloc(u32, table_def.min_entries);
        @memset(inst.table, NO_FUNC);
    }
    for (module.element_segments) |es| {
        if (@as(u64, es.offset) + es.func_indices.len > inst.table.len) return error.OutOfBounds;
        for (es.func_indices, 0..) |fi, k| inst.table[es.offset + k] = fi;
    }

    // Per-instance "is this segment unreachable?" bitmap. Active
    // segments are pre-marked as dropped: per the bulk-memory spec,
    // active segments are implicitly dropped right after their
    // initialisation copy, so any `memory.init` referencing them
    // post-instantiation must trap. Passive segments start alive and
    // flip true when `data.drop` runs against them.
    inst.dropped_data = try allocator.alloc(bool, module.data_segments.len);
    for (module.data_segments, 0..) |ds, i| {
        inst.dropped_data[i] = !ds.passive;
    }

    // Apply active data segments at their declared offsets. Passive
    // segments stay dormant until a `memory.init` op references them
    // (or `data.drop` marks them unreachable).
    for (module.data_segments) |ds| {
        if (ds.passive) continue;
        if (ds.offset + ds.bytes.len > inst.memory.len) return error.OutOfBounds;
        @memcpy(inst.memory[ds.offset .. ds.offset + ds.bytes.len], ds.bytes);
    }

    // Globals.
    inst.globals = try allocator.alloc(u64, module.globals.len);
    for (module.globals, 0..) |g, i| inst.globals[i] = g.init_value;

    // Resolve imports.
    inst.host_funcs = try allocator.alloc(?HostFn, module.imported_func_count);
    @memset(inst.host_funcs, null);
    var imp_func_idx: u32 = 0;
    for (module.imports) |imp| {
        if (imp.kind != .func) continue;
        var resolved = false;
        for (host_imports) |h| {
            if (std.mem.eql(u8, h.module_name, imp.module_name) and
                std.mem.eql(u8, h.field_name, imp.field_name))
            {
                inst.host_funcs[imp_func_idx] = h.func;
                resolved = true;
                break;
            }
        }
        if (!resolved) {
            log.warn("unresolved import: {s}.{s}", .{ imp.module_name, imp.field_name });
            return error.UnknownImport;
        }
        imp_func_idx += 1;
    }

    return inst;
}

// ---------------------------------------------------------------------------
// Interpreter
// ---------------------------------------------------------------------------

const Frame = struct {
    func_idx: u32,
    body: []const u8,
    pc: usize,
    /// Locals = params + declared locals, flattened to u64.
    locals: []u64,
    /// Number of values on the value stack at entry — used to
    /// determine how many results to return.
    value_stack_base: usize,
    /// Number of control entries on the control stack at entry.
    control_base: usize,
    /// Number of result values this function returns.
    result_count: u32,
};

const Label = struct {
    kind: enum { block, loop, @"if" },
    /// PC of the matching `end` (block/if) or the loop's start (loop).
    /// Resolved lazily on first encounter.
    branch_target: ?usize = null,
    /// Number of values to pop after a `br` to this label.
    arity: u32,
    /// Value stack height when this label was opened.
    stack_height: usize,
    /// For `if`, the position of the `else` byte, if any.
    else_pc: ?usize = null,
    /// PC immediately after the matching `end`.
    end_pc: ?usize = null,
};

pub fn invoke(
    inst: *Instance,
    func_idx: u32,
    args: []const u64,
    results: []u64,
) Error!u32 {
    // Fresh instruction budget per invoke; a fuel-exhausted call
    // doesn't poison the instance for subsequent calls.
    inst.fuel_remaining = inst.limits.fuel;

    var value_stack: std.ArrayListUnmanaged(u64) = .empty;
    defer value_stack.deinit(inst.allocator);
    try value_stack.ensureTotalCapacity(inst.allocator, 256);

    var frames: std.ArrayListUnmanaged(Frame) = .empty;
    defer {
        // On a clean return every frame was popped (and its locals
        // freed) by popFrame; this loop only fires when invoke exits
        // early via an error (trap, OutOfFuel, UnsupportedOp, ...),
        // where the still-active frames would otherwise leak.
        for (frames.items) |fr| inst.allocator.free(fr.locals);
        frames.deinit(inst.allocator);
    }

    var labels: std.ArrayListUnmanaged(Label) = .empty;
    defer labels.deinit(inst.allocator);

    // Push the initial call.
    try pushCall(inst, &value_stack, &frames, &labels, func_idx, args);

    while (frames.items.len > 0) {
        try step(inst, &value_stack, &frames, &labels);
    }

    // Copy out top-of-stack results (already in the right order — pushes happened in order).
    if (value_stack.items.len < results.len) return error.StackUnderflow;
    const start = value_stack.items.len - results.len;
    @memcpy(results, value_stack.items[start..]);
    return @intCast(results.len);
}

fn pushCall(
    inst: *Instance,
    vs: *std.ArrayListUnmanaged(u64),
    frames: *std.ArrayListUnmanaged(Frame),
    labels: *std.ArrayListUnmanaged(Label),
    func_idx: u32,
    args: []const u64,
) !void {
    if (frames.items.len >= inst.limits.max_call_depth) return error.CallDepthExceeded;
    const m = inst.module;
    if (func_idx < m.imported_func_count) {
        // Host call.
        const host = inst.host_funcs[func_idx] orelse return error.UnknownImport;
        var result: u64 = 0;
        try host(inst, args, &result);
        // Determine if the host fn returns a value (per type).
        const ft = inst.funcType(func_idx) orelse return error.InvalidModule;
        if (ft.results.len > 0) try vs.append(inst.allocator, result);
        return;
    }
    const local_idx = func_idx - m.imported_func_count;
    if (local_idx >= m.code.len) return error.InvalidModule;
    const body = m.code[local_idx];
    const t_idx = m.function_types[local_idx];
    const ft = m.types[t_idx];

    // Build the locals array: params + declared locals (zero-init).
    const total_locals = ft.params.len + body.locals.len;
    const locals = try inst.allocator.alloc(u64, total_locals);
    @memcpy(locals[0..args.len], args);
    if (args.len < ft.params.len) {
        // Missing args: zero-fill.
        @memset(locals[args.len..ft.params.len], 0);
    }
    @memset(locals[ft.params.len..], 0);

    try frames.append(inst.allocator, .{
        .func_idx = func_idx,
        .body = body.body,
        .pc = 0,
        .locals = locals,
        .value_stack_base = vs.items.len,
        .control_base = labels.items.len,
        .result_count = @intCast(ft.results.len),
    });
}

fn popFrame(
    inst: *Instance,
    vs: *std.ArrayListUnmanaged(u64),
    frames: *std.ArrayListUnmanaged(Frame),
    labels: *std.ArrayListUnmanaged(Label),
) !void {
    const frame = frames.pop() orelse return error.StackUnderflow;
    defer inst.allocator.free(frame.locals);
    // Move result_count values from the top to value_stack_base.
    const rc = frame.result_count;
    if (vs.items.len < frame.value_stack_base + rc) return error.StackUnderflow;
    if (rc > 0) {
        const top_start = vs.items.len - rc;
        // Slide results down to value_stack_base.
        std.mem.copyForwards(u64, vs.items[frame.value_stack_base .. frame.value_stack_base + rc], vs.items[top_start .. top_start + rc]);
    }
    vs.shrinkRetainingCapacity(frame.value_stack_base + rc);
    // Clear any labels left dangling.
    while (labels.items.len > frame.control_base) _ = labels.pop();
}

fn step(
    inst: *Instance,
    vs: *std.ArrayListUnmanaged(u64),
    frames: *std.ArrayListUnmanaged(Frame),
    labels: *std.ArrayListUnmanaged(Label),
) !void {
    var frame = &frames.items[frames.items.len - 1];
    if (frame.pc >= frame.body.len) {
        // Implicit function end — return.
        try popFrame(inst, vs, frames, labels);
        return;
    }
    // Fuel: every executed instruction costs 1. Checked before the
    // fetch so a zero budget can't execute anything at all.
    if (inst.fuel_remaining) |*fuel| {
        if (fuel.* == 0) return error.OutOfFuel;
        fuel.* -= 1;
    }
    const opcode = frame.body[frame.pc];
    frame.pc += 1;

    switch (opcode) {
        0x00 => return error.Trap, // unreachable
        0x01 => {}, // nop
        0x02 => { // block
            const bt = try readBlockType(frame);
            try requireNoBlockParams(inst, bt);
            try labels.append(inst.allocator, .{
                .kind = .block,
                .arity = blockArity(inst, bt),
                .stack_height = vs.items.len,
            });
        },
        0x03 => { // loop
            const bt = try readBlockType(frame);
            try requireNoBlockParams(inst, bt); // loop branches go to start, no result arity
            try labels.append(inst.allocator, .{
                .kind = .loop,
                .branch_target = frame.pc,
                .arity = 0,
                .stack_height = vs.items.len,
            });
        },
        0x04 => { // if
            const bt = try readBlockType(frame);
            try requireNoBlockParams(inst, bt);
            const cond = try pop(vs);
            try labels.append(inst.allocator, .{
                .kind = .@"if",
                .arity = blockArity(inst, bt),
                .stack_height = vs.items.len,
            });
            if (@as(i32, @bitCast(@as(u32, @truncate(cond)))) == 0) {
                // Skip to `else` or matching `end`.
                try skipToElseOrEnd(frame, labels);
            }
        },
        0x05 => { // else
            // Skip from else to matching end.
            try skipToEnd(frame, labels);
        },
        0x0B => { // end
            if (labels.items.len > frame.control_base) {
                _ = labels.pop();
            } else {
                // End of function body.
                try popFrame(inst, vs, frames, labels);
            }
        },
        0x0C => { // br
            const depth = try readU32Body(frame);
            try doBranch(inst, vs, frames, labels, depth);
        },
        0x0D => { // br_if
            const depth = try readU32Body(frame);
            const cond = try pop(vs);
            if (@as(i32, @bitCast(@as(u32, @truncate(cond)))) != 0) {
                try doBranch(inst, vs, frames, labels, depth);
            }
        },
        0x0E => { // br_table
            const n = try readU32Body(frame);
            const targets = try inst.allocator.alloc(u32, n);
            defer inst.allocator.free(targets);
            var i: u32 = 0;
            while (i < n) : (i += 1) targets[i] = try readU32Body(frame);
            const default = try readU32Body(frame);
            const idx_v: i32 = @bitCast(@as(u32, @truncate(try pop(vs))));
            const chosen: u32 = if (idx_v >= 0 and @as(u32, @bitCast(idx_v)) < n)
                targets[@as(u32, @bitCast(idx_v))]
            else
                default;
            try doBranch(inst, vs, frames, labels, chosen);
        },
        0x0F => { // return
            // Truncate to outer frame results.
            try popFrame(inst, vs, frames, labels);
        },
        0x10 => { // call
            const callee = try readU32Body(frame);
            try callFunction(inst, vs, frames, labels, callee);
        },
        0x11 => { // call_indirect
            const type_idx = try readU32Body(frame);
            _ = try readU32Body(frame); // table index — 0 in wasm 1.0
            const elem_idx: u32 = @truncate(try pop(vs));
            if (elem_idx >= inst.table.len) return error.Trap;
            const callee = inst.table[elem_idx];
            if (callee == NO_FUNC) return error.Trap;
            if (type_idx >= inst.module.types.len) return error.InvalidModule;
            const expected = &inst.module.types[type_idx];
            const actual = inst.funcType(callee) orelse return error.InvalidModule;
            if (!funcTypeEql(expected, actual)) return error.Trap;
            try callFunction(inst, vs, frames, labels, callee);
        },
        0x1A => _ = try pop(vs), // drop
        0x1B => { // select
            const c = try pop(vs);
            const b = try pop(vs);
            const a = try pop(vs);
            try push(inst, vs, if (@as(i32, @bitCast(@as(u32, @truncate(c)))) != 0) a else b);
        },
        0x20 => { // local.get
            const idx = try readU32Body(frame);
            if (idx >= frame.locals.len) return error.InvalidModule;
            try push(inst, vs, frame.locals[idx]);
        },
        0x21 => { // local.set
            const idx = try readU32Body(frame);
            if (idx >= frame.locals.len) return error.InvalidModule;
            frame.locals[idx] = try pop(vs);
        },
        0x22 => { // local.tee
            const idx = try readU32Body(frame);
            if (idx >= frame.locals.len) return error.InvalidModule;
            const v = vs.items[vs.items.len - 1];
            frame.locals[idx] = v;
        },
        0x23 => { // global.get
            const idx = try readU32Body(frame);
            if (idx >= inst.globals.len) return error.InvalidModule;
            try push(inst, vs, inst.globals[idx]);
        },
        0x24 => { // global.set
            const idx = try readU32Body(frame);
            if (idx >= inst.globals.len) return error.InvalidModule;
            inst.globals[idx] = try pop(vs);
        },

        // Memory loads. The format is `align imm | offset imm`.
        0x28 => try memLoad(inst, vs, frame, 4, .i32, false), // i32.load
        0x29 => try memLoad(inst, vs, frame, 8, .i64, false), // i64.load
        0x2A => try memLoad(inst, vs, frame, 4, .i32, false), // f32.load (raw bits)
        0x2B => try memLoad(inst, vs, frame, 8, .i64, false), // f64.load (raw bits)
        0x2C => try memLoad(inst, vs, frame, 1, .i32, true), // i32.load8_s
        0x2D => try memLoad(inst, vs, frame, 1, .i32, false), // i32.load8_u
        0x2E => try memLoad(inst, vs, frame, 2, .i32, true), // i32.load16_s
        0x2F => try memLoad(inst, vs, frame, 2, .i32, false), // i32.load16_u
        0x30 => try memLoad(inst, vs, frame, 1, .i64, true), // i64.load8_s
        0x31 => try memLoad(inst, vs, frame, 1, .i64, false), // i64.load8_u
        0x32 => try memLoad(inst, vs, frame, 2, .i64, true), // i64.load16_s
        0x33 => try memLoad(inst, vs, frame, 2, .i64, false), // i64.load16_u
        0x34 => try memLoad(inst, vs, frame, 4, .i64, true), // i64.load32_s
        0x35 => try memLoad(inst, vs, frame, 4, .i64, false), // i64.load32_u

        0x36 => try memStore(inst, vs, frame, 4), // i32.store
        0x37 => try memStore(inst, vs, frame, 8), // i64.store
        0x38 => try memStore(inst, vs, frame, 4), // f32.store (raw bits)
        0x39 => try memStore(inst, vs, frame, 8), // f64.store (raw bits)
        0x3A => try memStore(inst, vs, frame, 1), // i32.store8
        0x3B => try memStore(inst, vs, frame, 2), // i32.store16
        0x3C => try memStore(inst, vs, frame, 1), // i64.store8
        0x3D => try memStore(inst, vs, frame, 2), // i64.store16
        0x3E => try memStore(inst, vs, frame, 4), // i64.store32

        0x3F => { // memory.size
            _ = try readByteBody(frame);
            try push(inst, vs, @as(u64, inst.memory_pages));
        },
        0x40 => { // memory.grow
            _ = try readByteBody(frame);
            const delta: u32 = @truncate(try pop(vs));
            const old = inst.memory_pages;
            const want = old + delta;
            if (want > inst.memory_max_pages) {
                try push(inst, vs, @as(u64, @bitCast(@as(i64, -1))));
            } else {
                const new_bytes = inst.allocator.realloc(inst.memory, @as(usize, want) * PAGE_SIZE) catch {
                    try push(inst, vs, @as(u64, @bitCast(@as(i64, -1))));
                    return;
                };
                @memset(new_bytes[inst.memory.len..], 0);
                inst.memory = new_bytes;
                inst.memory_pages = want;
                try push(inst, vs, @as(u64, old));
            }
        },

        0x41 => { // i32.const
            const v = try readI32Body(frame);
            try push(inst, vs, @as(u64, @as(u32, @bitCast(v))));
        },
        0x42 => { // i64.const
            const v = try readI64Body(frame);
            try push(inst, vs, @as(u64, @bitCast(v)));
        },
        0x43 => { // f32.const — 4 raw little-endian bytes
            const raw = try readRawBody(frame, 4);
            try push(inst, vs, @as(u64, std.mem.readInt(u32, raw[0..4], .little)));
        },
        0x44 => { // f64.const — 8 raw little-endian bytes
            const raw = try readRawBody(frame, 8);
            try push(inst, vs, std.mem.readInt(u64, raw[0..8], .little));
        },

        // i32 unary/comparisons
        0x45 => { // i32.eqz
            const a: u32 = @truncate(try pop(vs));
            try push(inst, vs, if (a == 0) 1 else 0);
        },
        0x46 => try i32Cmp(inst, vs, .eq),
        0x47 => try i32Cmp(inst, vs, .ne),
        0x48 => try i32Cmp(inst, vs, .lt_s),
        0x49 => try i32Cmp(inst, vs, .lt_u),
        0x4A => try i32Cmp(inst, vs, .gt_s),
        0x4B => try i32Cmp(inst, vs, .gt_u),
        0x4C => try i32Cmp(inst, vs, .le_s),
        0x4D => try i32Cmp(inst, vs, .le_u),
        0x4E => try i32Cmp(inst, vs, .ge_s),
        0x4F => try i32Cmp(inst, vs, .ge_u),

        0x50 => { // i64.eqz
            const a = try pop(vs);
            try push(inst, vs, if (a == 0) 1 else 0);
        },
        0x51 => try i64Cmp(inst, vs, .eq),
        0x52 => try i64Cmp(inst, vs, .ne),
        0x53 => try i64Cmp(inst, vs, .lt_s),
        0x54 => try i64Cmp(inst, vs, .lt_u),
        0x55 => try i64Cmp(inst, vs, .gt_s),
        0x56 => try i64Cmp(inst, vs, .gt_u),
        0x57 => try i64Cmp(inst, vs, .le_s),
        0x58 => try i64Cmp(inst, vs, .le_u),
        0x59 => try i64Cmp(inst, vs, .ge_s),
        0x5A => try i64Cmp(inst, vs, .ge_u),

        // f32 comparisons
        0x5B => try fCmp(f32, inst, vs, .eq),
        0x5C => try fCmp(f32, inst, vs, .ne),
        0x5D => try fCmp(f32, inst, vs, .lt),
        0x5E => try fCmp(f32, inst, vs, .gt),
        0x5F => try fCmp(f32, inst, vs, .le),
        0x60 => try fCmp(f32, inst, vs, .ge),
        // f64 comparisons
        0x61 => try fCmp(f64, inst, vs, .eq),
        0x62 => try fCmp(f64, inst, vs, .ne),
        0x63 => try fCmp(f64, inst, vs, .lt),
        0x64 => try fCmp(f64, inst, vs, .gt),
        0x65 => try fCmp(f64, inst, vs, .le),
        0x66 => try fCmp(f64, inst, vs, .ge),

        // i32 bit/arith ops
        0x67 => try i32Clz(inst, vs),
        0x68 => try i32Ctz(inst, vs),
        0x69 => try i32Popcnt(inst, vs),
        0x6A => try i32Binop(inst, vs, .add),
        0x6B => try i32Binop(inst, vs, .sub),
        0x6C => try i32Binop(inst, vs, .mul),
        0x6D => try i32Binop(inst, vs, .div_s),
        0x6E => try i32Binop(inst, vs, .div_u),
        0x6F => try i32Binop(inst, vs, .rem_s),
        0x70 => try i32Binop(inst, vs, .rem_u),
        0x71 => try i32Binop(inst, vs, .@"and"),
        0x72 => try i32Binop(inst, vs, .@"or"),
        0x73 => try i32Binop(inst, vs, .xor),
        0x74 => try i32Binop(inst, vs, .shl),
        0x75 => try i32Binop(inst, vs, .shr_s),
        0x76 => try i32Binop(inst, vs, .shr_u),
        0x77 => try i32Binop(inst, vs, .rotl),
        0x78 => try i32Binop(inst, vs, .rotr),

        // i64 arith
        0x7C => try i64Binop(inst, vs, .add),
        0x7D => try i64Binop(inst, vs, .sub),
        0x7E => try i64Binop(inst, vs, .mul),
        0x7F => try i64Binop(inst, vs, .div_s),
        0x80 => try i64Binop(inst, vs, .div_u),
        0x81 => try i64Binop(inst, vs, .rem_s),
        0x82 => try i64Binop(inst, vs, .rem_u),
        0x83 => try i64Binop(inst, vs, .@"and"),
        0x84 => try i64Binop(inst, vs, .@"or"),
        0x85 => try i64Binop(inst, vs, .xor),
        0x86 => try i64Binop(inst, vs, .shl),
        0x87 => try i64Binop(inst, vs, .shr_s),
        0x88 => try i64Binop(inst, vs, .shr_u),

        // f32 unary
        0x8B => try fUnop(f32, inst, vs, .abs),
        0x8C => try fUnop(f32, inst, vs, .neg),
        0x8D => try fUnop(f32, inst, vs, .ceil),
        0x8E => try fUnop(f32, inst, vs, .floor),
        0x8F => try fUnop(f32, inst, vs, .trunc),
        0x90 => try fUnop(f32, inst, vs, .nearest),
        0x91 => try fUnop(f32, inst, vs, .sqrt),
        // f32 binary
        0x92 => try fBinop(f32, inst, vs, .add),
        0x93 => try fBinop(f32, inst, vs, .sub),
        0x94 => try fBinop(f32, inst, vs, .mul),
        0x95 => try fBinop(f32, inst, vs, .div),
        0x96 => try fBinop(f32, inst, vs, .min),
        0x97 => try fBinop(f32, inst, vs, .max),
        0x98 => try fBinop(f32, inst, vs, .copysign),
        // f64 unary
        0x99 => try fUnop(f64, inst, vs, .abs),
        0x9A => try fUnop(f64, inst, vs, .neg),
        0x9B => try fUnop(f64, inst, vs, .ceil),
        0x9C => try fUnop(f64, inst, vs, .floor),
        0x9D => try fUnop(f64, inst, vs, .trunc),
        0x9E => try fUnop(f64, inst, vs, .nearest),
        0x9F => try fUnop(f64, inst, vs, .sqrt),
        // f64 binary
        0xA0 => try fBinop(f64, inst, vs, .add),
        0xA1 => try fBinop(f64, inst, vs, .sub),
        0xA2 => try fBinop(f64, inst, vs, .mul),
        0xA3 => try fBinop(f64, inst, vs, .div),
        0xA4 => try fBinop(f64, inst, vs, .min),
        0xA5 => try fBinop(f64, inst, vs, .max),
        0xA6 => try fBinop(f64, inst, vs, .copysign),

        // Conversions
        0xA7 => { // i32.wrap_i64
            const v = try pop(vs);
            try push(inst, vs, @as(u64, @as(u32, @truncate(v))));
        },
        // Trapping float→int truncations. NaN and out-of-range trap.
        0xA8 => try push(inst, vs, u32From(i32, try truncChecked(i32, popF32(try pop(vs))))), // i32.trunc_f32_s
        0xA9 => try push(inst, vs, @as(u64, try truncChecked(u32, popF32(try pop(vs))))), // i32.trunc_f32_u
        0xAA => try push(inst, vs, u32From(i32, try truncChecked(i32, popF64(try pop(vs))))), // i32.trunc_f64_s
        0xAB => try push(inst, vs, @as(u64, try truncChecked(u32, popF64(try pop(vs))))), // i32.trunc_f64_u
        0xAC => { // i64.extend_i32_s
            const v: i32 = @bitCast(@as(u32, @truncate(try pop(vs))));
            try push(inst, vs, @as(u64, @bitCast(@as(i64, v))));
        },
        0xAD => { // i64.extend_i32_u
            const v: u32 = @truncate(try pop(vs));
            try push(inst, vs, @as(u64, v));
        },
        0xAE => try push(inst, vs, @as(u64, @bitCast(@as(i64, try truncChecked(i64, popF32(try pop(vs))))))), // i64.trunc_f32_s
        0xAF => try push(inst, vs, try truncChecked(u64, popF32(try pop(vs)))), // i64.trunc_f32_u
        0xB0 => try push(inst, vs, @as(u64, @bitCast(@as(i64, try truncChecked(i64, popF64(try pop(vs))))))), // i64.trunc_f64_s
        0xB1 => try push(inst, vs, try truncChecked(u64, popF64(try pop(vs)))), // i64.trunc_f64_u

        // int→float conversions, demote/promote.
        0xB2 => try pushF32(inst, vs, @floatFromInt(@as(i32, @bitCast(@as(u32, @truncate(try pop(vs))))))), // f32.convert_i32_s
        0xB3 => try pushF32(inst, vs, @floatFromInt(@as(u32, @truncate(try pop(vs))))), // f32.convert_i32_u
        0xB4 => try pushF32(inst, vs, @floatFromInt(@as(i64, @bitCast(try pop(vs))))), // f32.convert_i64_s
        0xB5 => try pushF32(inst, vs, @floatFromInt(try pop(vs))), // f32.convert_i64_u
        0xB6 => try pushF32(inst, vs, @floatCast(popF64(try pop(vs)))), // f32.demote_f64
        0xB7 => try pushF64(inst, vs, @floatFromInt(@as(i32, @bitCast(@as(u32, @truncate(try pop(vs))))))), // f64.convert_i32_s
        0xB8 => try pushF64(inst, vs, @floatFromInt(@as(u32, @truncate(try pop(vs))))), // f64.convert_i32_u
        0xB9 => try pushF64(inst, vs, @floatFromInt(@as(i64, @bitCast(try pop(vs))))), // f64.convert_i64_s
        0xBA => try pushF64(inst, vs, @floatFromInt(try pop(vs))), // f64.convert_i64_u
        0xBB => try pushF64(inst, vs, popF32(try pop(vs))), // f64.promote_f32

        // Reinterprets are no-ops on the value stack (we already
        // store IEEE bit patterns), except i32/f32 which must mask
        // to the low 32 bits.
        0xBC => try push(inst, vs, @as(u64, @as(u32, @truncate(try pop(vs))))), // i32.reinterpret_f32
        0xBD => try push(inst, vs, try pop(vs)), // i64.reinterpret_f64
        0xBE => try push(inst, vs, @as(u64, @as(u32, @truncate(try pop(vs))))), // f32.reinterpret_i32
        0xBF => try push(inst, vs, try pop(vs)), // f64.reinterpret_i64

        // Sign-extension ops (post-MVP, but Zig emits them freely).
        0xC0 => { // i32.extend8_s
            const v: i8 = @bitCast(@as(u8, @truncate(try pop(vs))));
            try push(inst, vs, @as(u64, @as(u32, @bitCast(@as(i32, v)))));
        },
        0xC1 => { // i32.extend16_s
            const v: i16 = @bitCast(@as(u16, @truncate(try pop(vs))));
            try push(inst, vs, @as(u64, @as(u32, @bitCast(@as(i32, v)))));
        },
        0xC2 => { // i64.extend8_s
            const v: i8 = @bitCast(@as(u8, @truncate(try pop(vs))));
            try push(inst, vs, @as(u64, @bitCast(@as(i64, v))));
        },
        0xC3 => { // i64.extend16_s
            const v: i16 = @bitCast(@as(u16, @truncate(try pop(vs))));
            try push(inst, vs, @as(u64, @bitCast(@as(i64, v))));
        },
        0xC4 => { // i64.extend32_s
            const v: i32 = @bitCast(@as(u32, @truncate(try pop(vs))));
            try push(inst, vs, @as(u64, @bitCast(@as(i64, v))));
        },

        // 0xfc-prefixed family: bulk memory + saturating truncations.
        // The next byte is the sub-opcode; we only implement the
        // subops Zig actually emits for our plugins (`memory.copy`
        // and `memory.fill`).
        0xFC => try stepFC(inst, vs, frame),

        else => {
            log.warn("unsupported opcode 0x{x:0>2} at pc={d}", .{ opcode, frame.pc - 1 });
            return error.UnsupportedOp;
        },
    }
}

fn stepFC(inst: *Instance, vs: *std.ArrayListUnmanaged(u64), frame: *Frame) !void {
    const sub = try readU32Body(frame);
    switch (sub) {
        // Saturating float→int truncations: NaN → 0, out-of-range
        // clamps to the integer type's min/max. No traps.
        0x00 => try push(inst, vs, u32From(i32, truncSat(i32, popF32(try pop(vs))))), // i32.trunc_sat_f32_s
        0x01 => try push(inst, vs, @as(u64, truncSat(u32, popF32(try pop(vs))))), // i32.trunc_sat_f32_u
        0x02 => try push(inst, vs, u32From(i32, truncSat(i32, popF64(try pop(vs))))), // i32.trunc_sat_f64_s
        0x03 => try push(inst, vs, @as(u64, truncSat(u32, popF64(try pop(vs))))), // i32.trunc_sat_f64_u
        0x04 => try push(inst, vs, @as(u64, @bitCast(@as(i64, truncSat(i64, popF32(try pop(vs))))))), // i64.trunc_sat_f32_s
        0x05 => try push(inst, vs, truncSat(u64, popF32(try pop(vs)))), // i64.trunc_sat_f32_u
        0x06 => try push(inst, vs, @as(u64, @bitCast(@as(i64, truncSat(i64, popF64(try pop(vs))))))), // i64.trunc_sat_f64_s
        0x07 => try push(inst, vs, truncSat(u64, popF64(try pop(vs)))), // i64.trunc_sat_f64_u
        // memory.init: copy from a passive data segment into linear
        // memory. Immediates: `data_idx` (u32), `mem_idx` (u8). Pops
        // n, src_offset, dst (i32 each).
        0x08 => {
            const data_idx = try readU32Body(frame);
            _ = try readByteBody(frame); // memory index — only 0 in MVP
            const n: u32 = @truncate(try pop(vs));
            const src: u32 = @truncate(try pop(vs));
            const dst: u32 = @truncate(try pop(vs));
            if (data_idx >= inst.module.data_segments.len) return error.Trap;
            if (data_idx >= inst.dropped_data.len or inst.dropped_data[data_idx]) return error.Trap;
            const ds = inst.module.data_segments[data_idx];
            const end_src = @as(u64, src) + n;
            const end_dst = @as(u64, dst) + n;
            if (end_src > ds.bytes.len or end_dst > inst.memory.len) return error.Trap;
            if (n == 0) return;
            @memcpy(inst.memory[dst .. dst + n], ds.bytes[src .. src + n]);
        },
        // data.drop: mark a passive data segment as no longer
        // available. Further `memory.init` against it traps.
        0x09 => {
            const data_idx = try readU32Body(frame);
            if (data_idx < inst.dropped_data.len) {
                inst.dropped_data[data_idx] = true;
            }
        },
        // memory.copy: immediates are two memory indices (both 0 in
        // the MVP). Pops n, src, dst (i32 each), then copies n bytes
        // from `memory[src..]` to `memory[dst..]`. Handles overlap by
        // direction-sensitive copy.
        0x0A => {
            _ = try readByteBody(frame); // dst memory index
            _ = try readByteBody(frame); // src memory index
            const n: u32 = @truncate(try pop(vs));
            const src: u32 = @truncate(try pop(vs));
            const dst: u32 = @truncate(try pop(vs));
            if (n == 0) return;
            const end_src = @as(u64, src) + n;
            const end_dst = @as(u64, dst) + n;
            if (end_src > inst.memory.len or end_dst > inst.memory.len) return error.Trap;
            // Forward-or-backward to handle overlap correctly.
            if (dst <= src) {
                std.mem.copyForwards(u8, inst.memory[dst .. dst + n], inst.memory[src .. src + n]);
            } else {
                std.mem.copyBackwards(u8, inst.memory[dst .. dst + n], inst.memory[src .. src + n]);
            }
        },
        // memory.fill: immediate is one memory index. Pops n, value,
        // dst — fills `memory[dst..dst+n]` with `value & 0xff`.
        0x0B => {
            _ = try readByteBody(frame); // memory index
            const n: u32 = @truncate(try pop(vs));
            const value: u8 = @truncate(try pop(vs));
            const dst: u32 = @truncate(try pop(vs));
            if (n == 0) return;
            const end_dst = @as(u64, dst) + n;
            if (end_dst > inst.memory.len) return error.Trap;
            @memset(inst.memory[dst .. dst + n], value);
        },
        else => {
            log.warn("unsupported 0xfc subop 0x{x:0>2} at pc={d}", .{ sub, frame.pc - 1 });
            return error.UnsupportedOp;
        },
    }
}

// ---------------------------------------------------------------------------
// Body-cursor helpers (read directly from frame.body @ frame.pc)
// ---------------------------------------------------------------------------

const FrameBodyExt = struct {};

fn readByteBody(frame: *Frame) !u8 {
    if (frame.pc >= frame.body.len) return error.InvalidModule;
    const b = frame.body[frame.pc];
    frame.pc += 1;
    return b;
}

/// Borrow `n` raw bytes at the current pc (f32/f64 const payloads).
fn readRawBody(frame: *Frame, n: usize) ![]const u8 {
    if (frame.pc + n > frame.body.len) return error.InvalidModule;
    const s = frame.body[frame.pc .. frame.pc + n];
    frame.pc += n;
    return s;
}

fn readU32Body(frame: *Frame) !u32 {
    var result: u32 = 0;
    var shift: u5 = 0;
    while (true) {
        const byte = try readByteBody(frame);
        result |= (@as(u32, byte & 0x7F)) << shift;
        if ((byte & 0x80) == 0) return result;
        if (shift >= 28) return error.InvalidModule;
        shift += 7;
    }
}

fn readI32Body(frame: *Frame) !i32 {
    var c: Cursor = .{ .bytes = frame.body, .pos = frame.pc };
    const v = try c.readI32();
    frame.pc = c.pos;
    return v;
}

fn readI64Body(frame: *Frame) !i64 {
    var c: Cursor = .{ .bytes = frame.body, .pos = frame.pc };
    const v = try c.readI64();
    frame.pc = c.pos;
    return v;
}

// ---------------------------------------------------------------------------
// Block / branch helpers
// ---------------------------------------------------------------------------

const BlockType = union(enum) {
    empty,
    value: ValueType,
    type_idx: u32,
};

fn readBlockType(frame: *Frame) !BlockType {
    const b = try readByteBody(frame);
    if (b == 0x40) return .empty;
    if (b == 0x7F or b == 0x7E or b == 0x7D or b == 0x7C) return .{ .value = @enumFromInt(b) };
    // SLEB128 type index — we put back the byte and re-read.
    frame.pc -= 1;
    const idx = try readI32Body(frame);
    if (idx < 0) return error.InvalidModule;
    return .{ .type_idx = @intCast(idx) };
}

fn blockArity(inst: *Instance, bt: BlockType) u32 {
    return switch (bt) {
        .empty => 0,
        .value => 1,
        .type_idx => |i| if (i < inst.module.types.len) @intCast(inst.module.types[i].results.len) else 0,
    };
}

/// Blocks with parameters (the multi-value proposal) shift where a
/// label's stack base sits; the label bookkeeping here doesn't model
/// that, so executing one would corrupt the value stack. Refuse
/// loudly instead — wick targets wasm 1.0 core.
fn requireNoBlockParams(inst: *Instance, bt: BlockType) Error!void {
    switch (bt) {
        .type_idx => |i| {
            if (i < inst.module.types.len and inst.module.types[i].params.len > 0) {
                log.warn("block parameters (multi-value proposal) unsupported", .{});
                return error.UnsupportedOp;
            }
        },
        else => {},
    }
}

fn doBranch(
    inst: *Instance,
    vs: *std.ArrayListUnmanaged(u64),
    frames: *std.ArrayListUnmanaged(Frame),
    labels: *std.ArrayListUnmanaged(Label),
    depth: u32,
) !void {
    const frame = &frames.items[frames.items.len - 1];
    const frame_label_count = labels.items.len - frame.control_base;
    if (depth >= frame_label_count) {
        // Branch to the implicit function-level label = return.
        try popFrame(inst, vs, frames, labels);
        return;
    }
    const label_idx = labels.items.len - 1 - depth;
    const label = labels.items[label_idx];
    switch (label.kind) {
        .loop => {
            frame.pc = label.branch_target.?;
            vs.shrinkRetainingCapacity(label.stack_height);
            while (labels.items.len > label_idx + 1) _ = labels.pop();
        },
        .block, .@"if" => {
            // For `br depth=N` to a block/if, control jumps to just
            // past that label's `end` byte. We're currently inside
            // it AND inside `depth` more nested labels — so we need
            // to consume (depth + 1) end bytes in total. Each
            // scanToEnd call advances past exactly one matching end;
            // the next call starts inside the next-outer label and
            // walks to that one's end.
            const skips = labels.items.len - label_idx;
            var k: usize = 0;
            while (k < skips) : (k += 1) {
                try scanToEnd(frame, label_idx, labels);
            }
            while (labels.items.len > label_idx) _ = labels.pop();
            if (label.arity > 0 and vs.items.len >= label.arity) {
                const keep_from = vs.items.len - label.arity;
                std.mem.copyForwards(u64, vs.items[label.stack_height .. label.stack_height + label.arity], vs.items[keep_from .. keep_from + label.arity]);
                vs.shrinkRetainingCapacity(label.stack_height + label.arity);
            } else {
                vs.shrinkRetainingCapacity(label.stack_height);
            }
        },
    }
}

/// Forward-scan the body to find the matching `end` for the
/// currently-pending label and advance `frame.pc` past it.
fn scanToEnd(frame: *Frame, _: usize, _: *std.ArrayListUnmanaged(Label)) !void {
    var depth: u32 = 0;
    while (frame.pc < frame.body.len) {
        const op = frame.body[frame.pc];
        frame.pc += 1;
        switch (op) {
            0x02, 0x03, 0x04 => { // block, loop, if
                _ = try readBlockType(frame);
                depth += 1;
            },
            0x0B => { // end
                if (depth == 0) return;
                depth -= 1;
            },
            // Skip args of opcodes that have immediates.
            0x0C, 0x0D, 0x10, 0x20, 0x21, 0x22, 0x23, 0x24, 0x3F, 0x40, 0x41 => {
                _ = try readU32Body(frame);
            },
            0x42 => _ = try readI64Body(frame),
            0x44 => frame.pc += 8, // f64.const
            0x43 => frame.pc += 4, // f32.const
            0x0E => { // br_table
                const n = try readU32Body(frame);
                var i: u32 = 0;
                while (i < n) : (i += 1) _ = try readU32Body(frame);
                _ = try readU32Body(frame); // default
            },
            0x11 => { // call_indirect
                _ = try readU32Body(frame);
                _ = try readU32Body(frame);
            },
            // Memory ops: align imm, offset imm
            0x28...0x3E => {
                _ = try readU32Body(frame);
                _ = try readU32Body(frame);
            },
            // 0xfc family: sub-opcode + variable immediates.
            0xFC => try skipFCImmediates(frame),
            else => {},
        }
    }
    return error.InvalidModule;
}

fn skipToElseOrEnd(frame: *Frame, labels: *std.ArrayListUnmanaged(Label)) !void {
    var depth: u32 = 0;
    while (frame.pc < frame.body.len) {
        const op = frame.body[frame.pc];
        frame.pc += 1;
        switch (op) {
            0x02, 0x03, 0x04 => {
                _ = try readBlockType(frame);
                depth += 1;
            },
            0x05 => { // else
                if (depth == 0) return;
            },
            0x0B => { // end
                if (depth == 0) {
                    // Pop the if-label since we consumed its end.
                    _ = labels.pop();
                    return;
                }
                depth -= 1;
            },
            0x0C, 0x0D, 0x10, 0x20, 0x21, 0x22, 0x23, 0x24, 0x3F, 0x40, 0x41 => _ = try readU32Body(frame),
            0x42 => _ = try readI64Body(frame),
            0x44 => frame.pc += 8,
            0x43 => frame.pc += 4,
            0x0E => {
                const n = try readU32Body(frame);
                var i: u32 = 0;
                while (i < n) : (i += 1) _ = try readU32Body(frame);
                _ = try readU32Body(frame);
            },
            0x11 => {
                _ = try readU32Body(frame);
                _ = try readU32Body(frame);
            },
            0x28...0x3E => {
                _ = try readU32Body(frame);
                _ = try readU32Body(frame);
            },
            0xFC => try skipFCImmediates(frame),
            else => {},
        }
    }
    return error.InvalidModule;
}

/// Skip past the immediates of a 0xfc-prefixed instruction when
/// fast-forwarding through unreachable code (br, if/else, etc).
/// Only the subops we actually decode in `stepFC` need a precise
/// arity here.
fn skipFCImmediates(frame: *Frame) !void {
    const sub = try readU32Body(frame);
    switch (sub) {
        0x00...0x07 => {}, // saturating truncations: no immediates
        0x08 => { // memory.init: data_idx (u32), mem_idx (byte)
            _ = try readU32Body(frame);
            _ = try readByteBody(frame);
        },
        0x09 => _ = try readU32Body(frame), // data.drop: data_idx
        0x0A => { // memory.copy: two memory indices
            _ = try readByteBody(frame);
            _ = try readByteBody(frame);
        },
        0x0B => _ = try readByteBody(frame), // memory.fill: mem_idx
        else => return error.UnsupportedOp,
    }
}

fn skipToEnd(frame: *Frame, labels: *std.ArrayListUnmanaged(Label)) !void {
    var depth: u32 = 0;
    while (frame.pc < frame.body.len) {
        const op = frame.body[frame.pc];
        frame.pc += 1;
        switch (op) {
            0x02, 0x03, 0x04 => {
                _ = try readBlockType(frame);
                depth += 1;
            },
            0x0B => {
                if (depth == 0) {
                    _ = labels.pop();
                    return;
                }
                depth -= 1;
            },
            0x0C, 0x0D, 0x10, 0x20, 0x21, 0x22, 0x23, 0x24, 0x3F, 0x40, 0x41 => _ = try readU32Body(frame),
            0x42 => _ = try readI64Body(frame),
            0x44 => frame.pc += 8,
            0x43 => frame.pc += 4,
            0x0E => {
                const n = try readU32Body(frame);
                var i: u32 = 0;
                while (i < n) : (i += 1) _ = try readU32Body(frame);
                _ = try readU32Body(frame);
            },
            0x11 => {
                _ = try readU32Body(frame);
                _ = try readU32Body(frame);
            },
            0x28...0x3E => {
                _ = try readU32Body(frame);
                _ = try readU32Body(frame);
            },
            0xFC => try skipFCImmediates(frame),
            else => {},
        }
    }
    return error.InvalidModule;
}

// ---------------------------------------------------------------------------
// Call / value-stack helpers
// ---------------------------------------------------------------------------

fn callFunction(
    inst: *Instance,
    vs: *std.ArrayListUnmanaged(u64),
    frames: *std.ArrayListUnmanaged(Frame),
    labels: *std.ArrayListUnmanaged(Label),
    func_idx: u32,
) !void {
    const ft = inst.funcType(func_idx) orelse return error.InvalidModule;
    const n_params = ft.params.len;
    if (vs.items.len < n_params) return error.StackUnderflow;
    const args_start = vs.items.len - n_params;
    // Take a copy — pushCall expects an owned slice we don't mutate.
    var arg_buf: [32]u64 = undefined;
    if (n_params > arg_buf.len) return error.UnsupportedOp;
    @memcpy(arg_buf[0..n_params], vs.items[args_start..]);
    vs.shrinkRetainingCapacity(args_start);
    try pushCall(inst, vs, frames, labels, func_idx, arg_buf[0..n_params]);
}

fn push(inst: *Instance, vs: *std.ArrayListUnmanaged(u64), v: u64) !void {
    if (vs.items.len >= inst.limits.max_value_stack) return error.Trap;
    try vs.append(inst.allocator, v);
}

fn pop(vs: *std.ArrayListUnmanaged(u64)) !u64 {
    if (vs.items.len == 0) return error.StackUnderflow;
    return vs.pop() orelse return error.StackUnderflow;
}

// ---------------------------------------------------------------------------
// Memory ops
// ---------------------------------------------------------------------------

fn memLoad(
    inst: *Instance,
    vs: *std.ArrayListUnmanaged(u64),
    frame: *Frame,
    width: u32,
    target: enum { i32, i64 },
    signed: bool,
) !void {
    _ = try readU32Body(frame); // align
    const offset = try readU32Body(frame);
    const base: u32 = @truncate(try pop(vs));
    const addr = @as(u64, base) + @as(u64, offset);
    if (addr + width > inst.memory.len) return error.OutOfBounds;
    var raw: u64 = 0;
    var i: usize = 0;
    while (i < width) : (i += 1) raw |= @as(u64, inst.memory[addr + i]) << @as(u6, @intCast(i * 8));

    if (signed) {
        // Sign-extend from the `width` bytes worth of bits.
        const bit_width: u6 = @intCast(width * 8);
        const sign_bit_mask: u64 = @as(u64, 1) << (bit_width - 1);
        if ((raw & sign_bit_mask) != 0) {
            const high_mask: u64 = (~@as(u64, 0)) << bit_width;
            raw |= high_mask;
        }
        if (target == .i32) raw = @as(u64, @as(u32, @bitCast(@as(i32, @truncate(@as(i64, @bitCast(raw)))))));
    }
    try push(inst, vs, raw);
}

fn memStore(
    inst: *Instance,
    vs: *std.ArrayListUnmanaged(u64),
    frame: *Frame,
    width: u32,
) !void {
    _ = try readU32Body(frame); // align
    const offset = try readU32Body(frame);
    const val = try pop(vs);
    const base: u32 = @truncate(try pop(vs));
    const addr = @as(u64, base) + @as(u64, offset);
    if (addr + width > inst.memory.len) return error.OutOfBounds;
    var i: usize = 0;
    while (i < width) : (i += 1) inst.memory[addr + i] = @truncate(val >> @as(u6, @intCast(i * 8)));
}

// ---------------------------------------------------------------------------
// i32 / i64 ALU helpers
// ---------------------------------------------------------------------------

const CmpOp = enum { eq, ne, lt_s, lt_u, gt_s, gt_u, le_s, le_u, ge_s, ge_u };
const BinOp = enum {
    add,
    sub,
    mul,
    div_s,
    div_u,
    rem_s,
    rem_u,
    @"and",
    @"or",
    xor,
    shl,
    shr_s,
    shr_u,
    rotl,
    rotr,
};

fn i32Cmp(inst: *Instance, vs: *std.ArrayListUnmanaged(u64), op: CmpOp) !void {
    const b: u32 = @truncate(try pop(vs));
    const a: u32 = @truncate(try pop(vs));
    const ai: i32 = @bitCast(a);
    const bi: i32 = @bitCast(b);
    const r: u32 = switch (op) {
        .eq => @intFromBool(a == b),
        .ne => @intFromBool(a != b),
        .lt_s => @intFromBool(ai < bi),
        .lt_u => @intFromBool(a < b),
        .gt_s => @intFromBool(ai > bi),
        .gt_u => @intFromBool(a > b),
        .le_s => @intFromBool(ai <= bi),
        .le_u => @intFromBool(a <= b),
        .ge_s => @intFromBool(ai >= bi),
        .ge_u => @intFromBool(a >= b),
    };
    try push(inst, vs, @as(u64, r));
}

fn i64Cmp(inst: *Instance, vs: *std.ArrayListUnmanaged(u64), op: CmpOp) !void {
    const b = try pop(vs);
    const a = try pop(vs);
    const ai: i64 = @bitCast(a);
    const bi: i64 = @bitCast(b);
    const r: u32 = switch (op) {
        .eq => @intFromBool(a == b),
        .ne => @intFromBool(a != b),
        .lt_s => @intFromBool(ai < bi),
        .lt_u => @intFromBool(a < b),
        .gt_s => @intFromBool(ai > bi),
        .gt_u => @intFromBool(a > b),
        .le_s => @intFromBool(ai <= bi),
        .le_u => @intFromBool(a <= b),
        .ge_s => @intFromBool(ai >= bi),
        .ge_u => @intFromBool(a >= b),
    };
    try push(inst, vs, @as(u64, r));
}

fn i32Binop(inst: *Instance, vs: *std.ArrayListUnmanaged(u64), op: BinOp) !void {
    const b_raw: u32 = @truncate(try pop(vs));
    const a_raw: u32 = @truncate(try pop(vs));
    const a: i32 = @bitCast(a_raw);
    const b: i32 = @bitCast(b_raw);
    const r: u32 = switch (op) {
        .add => a_raw +% b_raw,
        .sub => a_raw -% b_raw,
        .mul => a_raw *% b_raw,
        .div_s => blk: {
            if (b == 0) return error.DivideByZero;
            if (a == std.math.minInt(i32) and b == -1) return error.IntegerOverflow;
            break :blk @bitCast(@divTrunc(a, b));
        },
        .div_u => blk: {
            if (b_raw == 0) return error.DivideByZero;
            break :blk a_raw / b_raw;
        },
        .rem_s => blk: {
            if (b == 0) return error.DivideByZero;
            if (a == std.math.minInt(i32) and b == -1) break :blk 0;
            break :blk @bitCast(@rem(a, b));
        },
        .rem_u => blk: {
            if (b_raw == 0) return error.DivideByZero;
            break :blk a_raw % b_raw;
        },
        .@"and" => a_raw & b_raw,
        .@"or" => a_raw | b_raw,
        .xor => a_raw ^ b_raw,
        .shl => a_raw << @as(u5, @intCast(b_raw & 0x1F)),
        .shr_s => @bitCast(a >> @as(u5, @intCast(b_raw & 0x1F))),
        .shr_u => a_raw >> @as(u5, @intCast(b_raw & 0x1F)),
        .rotl => std.math.rotl(u32, a_raw, b_raw & 0x1F),
        .rotr => std.math.rotr(u32, a_raw, b_raw & 0x1F),
    };
    try push(inst, vs, @as(u64, r));
}

fn i64Binop(inst: *Instance, vs: *std.ArrayListUnmanaged(u64), op: BinOp) !void {
    const b_raw = try pop(vs);
    const a_raw = try pop(vs);
    const a: i64 = @bitCast(a_raw);
    const b: i64 = @bitCast(b_raw);
    const r: u64 = switch (op) {
        .add => a_raw +% b_raw,
        .sub => a_raw -% b_raw,
        .mul => a_raw *% b_raw,
        .div_s => blk: {
            if (b == 0) return error.DivideByZero;
            if (a == std.math.minInt(i64) and b == -1) return error.IntegerOverflow;
            break :blk @bitCast(@divTrunc(a, b));
        },
        .div_u => blk: {
            if (b_raw == 0) return error.DivideByZero;
            break :blk a_raw / b_raw;
        },
        .rem_s => blk: {
            if (b == 0) return error.DivideByZero;
            if (a == std.math.minInt(i64) and b == -1) break :blk 0;
            break :blk @bitCast(@rem(a, b));
        },
        .rem_u => blk: {
            if (b_raw == 0) return error.DivideByZero;
            break :blk a_raw % b_raw;
        },
        .@"and" => a_raw & b_raw,
        .@"or" => a_raw | b_raw,
        .xor => a_raw ^ b_raw,
        .shl => a_raw << @as(u6, @intCast(b_raw & 0x3F)),
        .shr_s => @bitCast(a >> @as(u6, @intCast(b_raw & 0x3F))),
        .shr_u => a_raw >> @as(u6, @intCast(b_raw & 0x3F)),
        .rotl => std.math.rotl(u64, a_raw, b_raw & 0x3F),
        .rotr => std.math.rotr(u64, a_raw, b_raw & 0x3F),
    };
    try push(inst, vs, r);
}

fn i32Clz(inst: *Instance, vs: *std.ArrayListUnmanaged(u64)) !void {
    const v: u32 = @truncate(try pop(vs));
    try push(inst, vs, @as(u64, @clz(v)));
}
fn i32Ctz(inst: *Instance, vs: *std.ArrayListUnmanaged(u64)) !void {
    const v: u32 = @truncate(try pop(vs));
    try push(inst, vs, @as(u64, @ctz(v)));
}
fn i32Popcnt(inst: *Instance, vs: *std.ArrayListUnmanaged(u64)) !void {
    const v: u32 = @truncate(try pop(vs));
    try push(inst, vs, @as(u64, @popCount(v)));
}

// ---------------------------------------------------------------------------
// f32 / f64 helpers
//
// Floats live on the value stack as their IEEE-754 bit patterns:
// f32 in the low 32 bits of the u64 slot, f64 as the full slot.
// ---------------------------------------------------------------------------

fn popF32(raw: u64) f32 {
    return @bitCast(@as(u32, @truncate(raw)));
}

fn popF64(raw: u64) f64 {
    return @bitCast(raw);
}

fn pushF32(inst: *Instance, vs: *std.ArrayListUnmanaged(u64), v: f32) !void {
    try push(inst, vs, @as(u64, @as(u32, @bitCast(v))));
}

fn pushF64(inst: *Instance, vs: *std.ArrayListUnmanaged(u64), v: f64) !void {
    try push(inst, vs, @as(u64, @bitCast(v)));
}

/// Widen a signed 32-bit result to the canonical stack representation
/// (zero-extended 32-bit pattern, matching the i32 ops).
fn u32From(comptime T: type, v: T) u64 {
    return @as(u64, @as(u32, @bitCast(v)));
}

const FCmpOp = enum { eq, ne, lt, gt, le, ge };
const FUnOp = enum { abs, neg, ceil, floor, trunc, nearest, sqrt };
const FBinOp = enum { add, sub, mul, div, min, max, copysign };

fn fCmp(comptime T: type, inst: *Instance, vs: *std.ArrayListUnmanaged(u64), op: FCmpOp) !void {
    const b = if (T == f32) popF32(try pop(vs)) else popF64(try pop(vs));
    const a = if (T == f32) popF32(try pop(vs)) else popF64(try pop(vs));
    // IEEE semantics fall out of Zig's float comparisons: any
    // comparison with NaN is false, so `ne` (the negation) is true.
    const r: u32 = switch (op) {
        .eq => @intFromBool(a == b),
        .ne => @intFromBool(a != b),
        .lt => @intFromBool(a < b),
        .gt => @intFromBool(a > b),
        .le => @intFromBool(a <= b),
        .ge => @intFromBool(a >= b),
    };
    try push(inst, vs, @as(u64, r));
}

fn fUnop(comptime T: type, inst: *Instance, vs: *std.ArrayListUnmanaged(u64), op: FUnOp) !void {
    const a: T = if (T == f32) popF32(try pop(vs)) else popF64(try pop(vs));
    const r: T = switch (op) {
        .abs => @abs(a),
        .neg => -a,
        .ceil => @ceil(a),
        .floor => @floor(a),
        .trunc => @trunc(a),
        .nearest => nearest(T, a),
        .sqrt => @sqrt(a),
    };
    if (T == f32) try pushF32(inst, vs, r) else try pushF64(inst, vs, r);
}

fn fBinop(comptime T: type, inst: *Instance, vs: *std.ArrayListUnmanaged(u64), op: FBinOp) !void {
    const b: T = if (T == f32) popF32(try pop(vs)) else popF64(try pop(vs));
    const a: T = if (T == f32) popF32(try pop(vs)) else popF64(try pop(vs));
    const r: T = switch (op) {
        .add => a + b,
        .sub => a - b,
        .mul => a * b,
        .div => a / b, // wasm float division never traps: ±inf / NaN
        .min => wasmMin(T, a, b),
        .max => wasmMax(T, a, b),
        .copysign => std.math.copysign(a, b),
    };
    if (T == f32) try pushF32(inst, vs, r) else try pushF64(inst, vs, r);
}

/// Round-ties-to-even (wasm `nearest`). Zig's @round rounds ties away
/// from zero, so this is hand-rolled.
fn nearest(comptime T: type, x: T) T {
    if (std.math.isNan(x) or std.math.isInf(x)) return x;
    const f = @floor(x);
    const diff = x - f;
    var r: T = undefined;
    if (diff < 0.5) {
        r = f;
    } else if (diff > 0.5) {
        r = f + 1;
    } else {
        // Exact tie: pick the even neighbor.
        r = if (@mod(f, 2) == 0) f else f + 1;
    }
    // Preserve the sign of zero (e.g. nearest(-0.3) must be -0.0).
    if (r == 0 and std.math.signbit(x)) return -r;
    return r;
}

/// wasm min: NaN if either operand is NaN; min(-0, +0) = -0.
fn wasmMin(comptime T: type, a: T, b: T) T {
    if (std.math.isNan(a) or std.math.isNan(b)) return std.math.nan(T);
    if (a == b) return if (std.math.signbit(a)) a else b;
    return if (a < b) a else b;
}

/// wasm max: NaN if either operand is NaN; max(-0, +0) = +0.
fn wasmMax(comptime T: type, a: T, b: T) T {
    if (std.math.isNan(a) or std.math.isNan(b)) return std.math.nan(T);
    if (a == b) return if (std.math.signbit(a)) b else a;
    return if (a > b) a else b;
}

/// Exclusive upper bound of integer type `I` in float type `F`.
/// maxInt+1 is always a power of two, so the float value is exact.
fn floatUpperBound(comptime I: type, comptime F: type) F {
    const bits = @typeInfo(I).int.bits;
    const exp: comptime_int = if (@typeInfo(I).int.signedness == .signed) bits - 1 else bits;
    return comptime @as(F, @floatFromInt(1 << exp));
}

/// Trapping float→int truncation (i32.trunc_f64_s and friends).
/// NaN traps; a truncated value outside I's range traps.
fn truncChecked(comptime I: type, x: anytype) Error!I {
    const F = @TypeOf(x);
    if (std.math.isNan(x)) return error.Trap;
    const t = @trunc(x);
    const lower: F = @floatFromInt(std.math.minInt(I)); // power of two or 0: exact
    const upper_excl: F = floatUpperBound(I, F);
    if (t < lower or t >= upper_excl) return error.IntegerOverflow;
    return @intFromFloat(t);
}

/// Saturating float→int truncation (the 0xFC subops). NaN → 0,
/// out-of-range clamps.
fn truncSat(comptime I: type, x: anytype) I {
    const F = @TypeOf(x);
    if (std.math.isNan(x)) return 0;
    const t = @trunc(x);
    const lower: F = @floatFromInt(std.math.minInt(I));
    const upper_excl: F = floatUpperBound(I, F);
    if (t < lower) return std.math.minInt(I);
    if (t >= upper_excl) return std.math.maxInt(I);
    return @intFromFloat(t);
}

/// Structural function-type equality for call_indirect's runtime check.
fn funcTypeEql(a: *const FuncType, b: *const FuncType) bool {
    if (a.params.len != b.params.len or a.results.len != b.results.len) return false;
    for (a.params, b.params) |x, y| if (x != y) return false;
    for (a.results, b.results) |x, y| if (x != y) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "decode: empty module header" {
    const a = std.testing.allocator;
    // Magic + version, no sections.
    const bytes = [_]u8{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 };
    var m = try decode(a, &bytes);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 0), m.types.len);
}

test "decode: rejects bad magic" {
    const a = std.testing.allocator;
    const bytes = [_]u8{ 0xFF, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 };
    try std.testing.expectError(error.InvalidModule, decode(a, &bytes));
}

test "LEB128 u32 round-trip via Cursor" {
    var c: Cursor = .{ .bytes = &[_]u8{ 0xE5, 0x8E, 0x26 } };
    try std.testing.expectEqual(@as(u32, 624485), try c.readU32());
}

test "LEB128 i32 signed round-trip" {
    var c: Cursor = .{ .bytes = &[_]u8{ 0xC0, 0xBB, 0x78 } };
    try std.testing.expectEqual(@as(i32, -123456), try c.readI32());
}

test "br depth>0 walks past multiple end bytes (regression)" {
    // Minimal hand-rolled wasm module that reproduces the pattern
    // we hit while running git-wasm's `handle_command`: an outer
    // block containing a loop with `br_if 1` to the outer block.
    // Before the fix, scanToEnd consumed only the loop's `end` byte
    // and the next `end` (the outer block's) was mistaken for the
    // function-implicit end — leaving stale state on the value
    // stack and tripping `popFrame`'s underflow check.
    //
    // The function returns i32: 42 if the br_if path executed
    // cleanly, anything else if not.
    const a = std.testing.allocator;
    const bytes = [_]u8{
        // ---- header ----
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        // ---- type section: one type, () -> i32 ----
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F,
        // ---- function section: 1 function, type 0 ----
        0x03,
        0x02, 0x01, 0x00,
        // ---- export section: one func "f" idx 0 ----
        0x07, 0x05, 0x01, 0x01, 0x66,
        0x00, 0x00,
        // ---- code section ----
        // section size = 1 (count) + 1 (body-size LEB) + body bytes (14)
        0x0A, 0x10,
        0x01, // 1 body
        0x0E, // body size = 14 bytes that follow:
        0x00, // 0 local decls
        // (block
        0x02,
        0x40,
        //   (loop
        0x03,
        0x40,
        //     i32.const 1
        0x41,
        0x01,
        //     br_if 1  -- target = outer block
        0x0D,
        0x01,
        //   end loop)  -- never reached after the branch
        0x0B,
        // end block)
        0x0B,
        // i32.const 42
        0x41,
        0x2A,
        // end function
        0x0B,
    };

    var module = try decode(a, &bytes);
    defer module.deinit();
    var instance = try instantiate(a, &module, &.{}, null);
    defer instance.deinit();

    var results: [1]u64 = undefined;
    const n = try invoke(&instance, 0, &.{}, &results);
    try std.testing.expectEqual(@as(u32, 1), n);
    try std.testing.expectEqual(@as(u64, 42), results[0]);
}

test "f32 arithmetic: 1.5 + 2.25 = 3.75" {
    const a = std.testing.allocator;
    const bytes = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        // type: () -> f32
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7D,
        // function: 1 func, type 0
        0x03,
        0x02, 0x01, 0x00,
        // export "f" = func 0
        0x07, 0x05, 0x01, 0x01, 0x66,
        0x00, 0x00,
        // code: f32.const 1.5, f32.const 2.25, f32.add
        0x0A, 0x0F, 0x01, 0x0D, 0x00,
        0x43, 0x00, 0x00, 0xC0, 0x3F, // 1.5
        0x43, 0x00, 0x00, 0x10, 0x40, // 2.25
        0x92, 0x0B,
    };
    var module = try decode(a, &bytes);
    defer module.deinit();
    var instance = try instantiate(a, &module, &.{}, null);
    defer instance.deinit();

    var results: [1]u64 = undefined;
    _ = try invoke(&instance, 0, &.{}, &results);
    const r: f32 = @bitCast(@as(u32, @truncate(results[0])));
    try std.testing.expectEqual(@as(f32, 3.75), r);
}

test "float->int truncation: NaN traps, saturating variant returns 0" {
    const a = std.testing.allocator;
    const bytes = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        // type: () -> i32
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F,
        // functions: 2 funcs, both type 0
        0x03,
        0x03, 0x02, 0x00, 0x00,
        // exports: "a" = func 0, "b" = func 1
        0x07, 0x09, 0x02, 0x01,
        0x61, 0x00, 0x00, 0x01, 0x62, 0x00, 0x01,
        // code
        0x0A,
        0x14, 0x02,
        // a: f32.const NaN; i32.trunc_f32_s -> trap
        0x08, 0x00, 0x43, 0x00, 0x00, 0xC0,
        0x7F, 0xA8, 0x0B,
        // b: f32.const NaN; i32.trunc_sat_f32_s -> 0
        0x09, 0x00, 0x43, 0x00, 0x00,
        0xC0, 0x7F, 0xFC, 0x00, 0x0B,
    };
    var module = try decode(a, &bytes);
    defer module.deinit();
    var instance = try instantiate(a, &module, &.{}, null);
    defer instance.deinit();

    var results: [1]u64 = undefined;
    try std.testing.expectError(error.Trap, invoke(&instance, 0, &.{}, &results));
    _ = try invoke(&instance, 1, &.{}, &results);
    try std.testing.expectEqual(@as(u64, 0), results[0]);
}

test "call_indirect dispatches through table, traps out of bounds" {
    const a = std.testing.allocator;
    const bytes = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        // types: 0: () -> i32; 1: (i32) -> i32
        0x01, 0x0A, 0x02, 0x60, 0x00, 0x01, 0x7F, 0x60,
        0x01, 0x7F, 0x01, 0x7F,
        // functions: f0,f1 type 0; f2 type 1
        0x03, 0x04, 0x03, 0x00,
        0x00, 0x01,
        // table: funcref, min 2
        0x04, 0x04, 0x01, 0x70, 0x00, 0x02,
        // export "m" = func 2
        0x07, 0x05, 0x01, 0x01, 0x6D, 0x00, 0x02,
        // element: table 0 @ 0 -> [f0, f1]
        0x09,
        0x08, 0x01, 0x00, 0x41, 0x00, 0x0B, 0x02, 0x00,
        0x01,
        // code
        0x0A, 0x13, 0x03,
        // f0: return 11
        0x04, 0x00, 0x41, 0x0B,
        0x0B,
        // f1: return 22
        0x04, 0x00, 0x41, 0x16, 0x0B,
        // f2(i): call_indirect type 0 on table[i]
        0x07, 0x00,
        0x20, 0x00, 0x11, 0x00, 0x00, 0x0B,
    };
    var module = try decode(a, &bytes);
    defer module.deinit();
    var instance = try instantiate(a, &module, &.{}, null);
    defer instance.deinit();

    const m_idx = module.findExport("m", .func) orelse return error.TestUnexpectedResult;
    var results: [1]u64 = undefined;
    _ = try invoke(&instance, m_idx, &.{0}, &results);
    try std.testing.expectEqual(@as(u64, 11), results[0]);
    _ = try invoke(&instance, m_idx, &.{1}, &results);
    try std.testing.expectEqual(@as(u64, 22), results[0]);
    // Index past the table end traps rather than reading wild memory.
    try std.testing.expectError(error.Trap, invoke(&instance, m_idx, &.{5}, &results));
}

test "fuel: infinite loop is stopped by the instruction budget" {
    const a = std.testing.allocator;
    const bytes = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        // type: () -> ()
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        // function: 1 func, type 0
        0x03, 0x02,
        0x01, 0x00,
        // export "l" = func 0
        0x07, 0x05, 0x01, 0x01, 0x6C, 0x00,
        0x00,
        // code: loop { br 0 }
        0x0A, 0x09, 0x01, 0x07, 0x00, 0x03, 0x40,
        0x0C, 0x00, 0x0B, 0x0B,
    };
    var module = try decode(a, &bytes);
    defer module.deinit();
    var instance = try instantiateWithLimits(a, &module, &.{}, null, .{ .fuel = 10_000 });
    defer instance.deinit();

    var results: [0]u64 = undefined;
    try std.testing.expectError(error.OutOfFuel, invoke(&instance, 0, &.{}, &results));
    // The instance survives fuel exhaustion; the next invoke gets a
    // fresh budget and fails the same way rather than compounding.
    try std.testing.expectError(error.OutOfFuel, invoke(&instance, 0, &.{}, &results));
}

test "sleb128 boundary decoding: full-width i32/i64 constants" {
    // i32.min is a 5-byte sLEB (final byte uses the shift-28 group);
    // i64.min is a 10-byte sLEB (final byte carries only bit 63).
    // Both used to fail: i32 with a u5 overflow panic in the
    // sign-extension, i64 with a spurious error.InvalidModule.
    var c32: Cursor = .{ .bytes = &.{ 0x80, 0x80, 0x80, 0x80, 0x78 } };
    try std.testing.expectEqual(@as(i32, std.math.minInt(i32)), try c32.readI32());
    var c64: Cursor = .{ .bytes = &.{ 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x7F } };
    try std.testing.expectEqual(@as(i64, std.math.minInt(i64)), try c64.readI64());

    // Malformed: final-byte payload bits that don't sign-extend.
    var bad32: Cursor = .{ .bytes = &.{ 0x80, 0x80, 0x80, 0x80, 0x4F } };
    try std.testing.expectError(error.InvalidModule, bad32.readI32());
    var bad64: Cursor = .{ .bytes = &.{ 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x7E } };
    try std.testing.expectError(error.InvalidModule, bad64.readI64());
}

test "plugin-host usage pattern: import binding, user_data, guest string" {
    // The full integration pattern a plugin host uses: a raw
    // HostImport bound by name, host state through `user_data`, a
    // guest string read via `slice`, entry resolved with `findExport`
    // and called with `invoke`. If this test compiles and passes,
    // the host-facing integration points hold.
    const a = std.testing.allocator;
    const bytes = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        // types: 0: (i32,i32,i32) -> (); 1: () -> ()
        0x01, 0x0A, 0x02, 0x60, 0x03, 0x7F, 0x7F, 0x7F,
        0x00, 0x60, 0x00, 0x00,
        // import: env.host_log type 0
        0x02, 0x10, 0x01, 0x03,
        0x65, 0x6E, 0x76, 0x08, 0x68, 0x6F, 0x73, 0x74,
        0x5F, 0x6C, 0x6F, 0x67, 0x00, 0x00,
        // function: 1 wasm func, type 1
        0x03, 0x02,
        0x01, 0x01,
        // memory: min 1 page
        0x05, 0x03, 0x01, 0x00, 0x01,
        // export "activate" = func 1 (index space: import is 0)
        0x07,
        0x0C, 0x01, 0x08, 0x61, 0x63, 0x74, 0x69, 0x76,
        0x61, 0x74, 0x65, 0x00, 0x01,
        // code: host_log(0, ptr=16, len=2)
        0x0A, 0x0C, 0x01,
        0x0A, 0x00, 0x41, 0x00, 0x41, 0x10, 0x41, 0x02,
        0x10, 0x00, 0x0B,
        // data: "hi" @ 16
        0x0B, 0x08, 0x01, 0x00, 0x41,
        0x10, 0x0B, 0x02, 0x68, 0x69,
    };

    const Host = struct {
        buf: [16]u8 = @splat(0),
        len: usize = 0,

        fn onLog(instance: *Instance, args: []const u64, _: *u64) Error!void {
            if (args.len < 3) return error.UnknownImport;
            const self: *@This() = @ptrCast(@alignCast(instance.user_data.?));
            const ptr: u32 = @truncate(args[1]);
            const len: u32 = @truncate(args[2]);
            const msg = try instance.slice(ptr, len);
            const n = @min(msg.len, self.buf.len);
            @memcpy(self.buf[0..n], msg[0..n]);
            self.len = n;
        }
    };

    var module = try decode(a, &bytes);
    defer module.deinit();

    var host: Host = .{};
    const host_imports = [_]HostImport{
        .{ .module_name = "env", .field_name = "host_log", .func = Host.onLog },
    };
    var instance = try instantiate(a, &module, &host_imports, @ptrCast(&host));
    defer instance.deinit();

    const activate = module.findExport("activate", .func) orelse return error.TestUnexpectedResult;
    var results: [0]u64 = undefined;
    _ = try invoke(&instance, activate, &.{}, &results);
    try std.testing.expectEqualStrings("hi", host.buf[0..host.len]);
}

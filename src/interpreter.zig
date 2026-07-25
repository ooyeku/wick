//! Pure-Zig WebAssembly interpreter — the wick core.
//!
//! Scope: the wasm 1.0 core spec as emitted by real toolchains
//! (Zig `wasm32-freestanding`, LLVM-based compilers). SIMD,
//! reference types beyond funcref tables, multi-memory, and threads
//! are out of scope. They can be added incrementally if a real
//! embedder needs them.
//!
//! Execution model: function bodies are translated once at decode
//! time into pre-decoded IR (see translate.zig) — immediates
//! unpacked, branch targets resolved to direct indices, stack
//! heights validated — and the executor is a threaded-dispatch loop
//! over that IR, where each opcode jumps directly to the next. Raw
//! wasm bytes are never interpreted at run time, and nothing inside
//! the loop allocates: the value stack (holding every frame's
//! locals and operands) and the frame array are sized from `Limits`
//! and reused across invocations.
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
//!   - One contiguous value stack of u64 bit patterns (f32 occupies
//!     the low 32 bits); the wasm validator's type discipline means
//!     the executing opcode always knows the type. A frame's locals
//!     live at the bottom of its own region, so a call is a pointer
//!     bump: the caller's argument values are already sitting where
//!     the callee's parameters need to be.
//!   - No runtime label stack: branches carry their resolved target
//!     and stack unwind info from translation.
//!   - Memory is a single owned slice. Growth uses
//!     `allocator.realloc` capped at the declared maximum (default 64
//!     pages = 4 MiB) and the host's `Limits.max_memory_pages`.
//!   - Host imports are bound by name at instantiate-time.
//!   - No JIT, no codegen, no libc: `std.mem.Allocator` is the only
//!     thing wick asks of its host.

const std = @import("std");
const log = std.log.scoped(.wick);
const translate = @import("translate.zig");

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
    /// A named export the host asked for isn't in the module.
    ExportNotFound,
    /// An export exists but its wasm signature doesn't match the Zig
    /// function type the host declared for it. See `guest.func`.
    SignatureMismatch,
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
    ///
    /// Charged once per basic block rather than once per instruction:
    /// a block has no internal branches, so entering it means running
    /// all of it and the total charged matches the exact instruction
    /// count. A trap partway through a block may consume the block's
    /// remaining cost, which can only end a doomed execution sooner.
    fuel: ?u64 = null,
    /// Maximum wasm call nesting. Exceeding it fails the invoke with
    /// `error.CallDepthExceeded`. One frame record is preallocated
    /// per level on the first `invoke`.
    max_call_depth: u32 = 512,
    /// Size of the value stack, in u64 slots, allocated once per
    /// instance and shared by every frame's locals *and* operands.
    /// Exhausting it traps. (Before the stack was preallocated this
    /// counted operands alone; locals now draw from the same pool,
    /// so a very deep call chain of local-heavy functions reaches
    /// the ceiling marginally sooner.)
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
    /// Pre-decoded IR, one entry per `code` body — what the executor
    /// actually runs. Built by `translate.translateModule` at decode
    /// time; lives in the module arena.
    code_ir: []translate.TFunc = &.{},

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

    /// Type signature of a function by index in the function index
    /// space (imports first, then local functions).
    pub fn funcTypeOf(self: *const Module, func_idx: u32) ?*const FuncType {
        if (func_idx < self.imported_func_count) {
            var idx: u32 = 0;
            for (self.imports) |imp| {
                if (imp.kind == .func) {
                    if (idx == func_idx) {
                        if (imp.type_index >= self.types.len) return null;
                        return &self.types[imp.type_index];
                    }
                    idx += 1;
                }
            }
            return null;
        }
        const local_idx = func_idx - self.imported_func_count;
        if (local_idx >= self.function_types.len) return null;
        const t_idx = self.function_types[local_idx];
        if (t_idx >= self.types.len) return null;
        return &self.types[t_idx];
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

    // Phase 1: translate every function body into pre-decoded IR —
    // immediates unpacked, branch targets resolved, stack heights
    // validated. The executor never touches the raw bytes again.
    if (module.code.len != module.function_types.len) return error.InvalidModule;
    try translate.translateModule(allocator, aa, &module);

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

    /// Execution scratch, allocated on the first `invoke` and reused
    /// by every later one: the shared value stack (locals + operands
    /// for all frames) and the frame array. Sized from `Limits`, so
    /// nothing inside the interpreter loop ever allocates.
    exec_values: []u64 = &.{},
    exec_frames: []Frame = &.{},
    /// Set while an `invoke` is using the cached scratch above. A
    /// re-entrant invoke (host function calling back into the guest)
    /// sees this and allocates its own temporary set instead.
    exec_busy: bool = false,

    pub fn deinit(self: *Instance) void {
        if (self.memory.len > 0) self.allocator.free(self.memory);
        if (self.globals.len > 0) self.allocator.free(self.globals);
        if (self.table.len > 0) self.allocator.free(self.table);
        if (self.host_funcs.len > 0) self.allocator.free(self.host_funcs);
        if (self.dropped_data.len > 0) self.allocator.free(self.dropped_data);
        if (self.exec_values.len > 0) self.allocator.free(self.exec_values);
        if (self.exec_frames.len > 0) self.allocator.free(self.exec_frames);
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

    /// Copy host bytes into guest memory at `off`.
    pub fn writeBytes(self: *Instance, off: u32, bytes: []const u8) Error!void {
        const dest = try self.slice(off, @intCast(bytes.len));
        @memcpy(dest, bytes);
    }

    /// Read one little-endian scalar out of guest memory. `T` may be
    /// any sized integer or `f32`/`f64`.
    pub fn read(self: *Instance, comptime T: type, off: u32) Error!T {
        const n = @sizeOf(T);
        const src = try self.slice(off, n);
        return switch (@typeInfo(T)) {
            .int => std.mem.readInt(T, src[0..n], .little),
            .float => @bitCast(std.mem.readInt(std.meta.Int(.unsigned, @bitSizeOf(T)), src[0..n], .little)),
            else => @compileError("Instance.read supports integers and floats, not " ++ @typeName(T)),
        };
    }

    /// Write one little-endian scalar into guest memory.
    pub fn write(self: *Instance, comptime T: type, off: u32, value: T) Error!void {
        const n = @sizeOf(T);
        const dest = try self.slice(off, n);
        switch (@typeInfo(T)) {
            .int => std.mem.writeInt(T, dest[0..n], value, .little),
            .float => std.mem.writeInt(
                std.meta.Int(.unsigned, @bitSizeOf(T)),
                dest[0..n],
                @bitCast(value),
                .little,
            ),
            else => @compileError("Instance.write supports integers and floats, not " ++ @typeName(T)),
        }
    }

    /// Read an `extern struct` out of guest memory by raw layout.
    ///
    /// `T` must be an `extern` (C-layout) struct so its field offsets
    /// match what the guest's toolchain emitted; a Zig-layout struct
    /// has no guaranteed ordering and is rejected at compile time.
    /// Wasm memory is little-endian, so this is a straight copy on a
    /// little-endian host and unsupported on a big-endian one.
    pub fn readStruct(self: *Instance, comptime T: type, off: u32) Error!T {
        comptime assertGuestStruct(T);
        var value: T = undefined;
        const src = try self.slice(off, @sizeOf(T));
        @memcpy(std.mem.asBytes(&value), src);
        return value;
    }

    /// Write an `extern struct` into guest memory by raw layout. See
    /// `readStruct` for the layout requirements.
    pub fn writeStruct(self: *Instance, comptime T: type, off: u32, value: T) Error!void {
        comptime assertGuestStruct(T);
        const dest = try self.slice(off, @sizeOf(T));
        @memcpy(dest, std.mem.asBytes(&value));
    }

    /// Look up the type signature of a defined function by index in
    /// the function index space (imports + locals).
    pub fn funcType(self: *Instance, func_idx: u32) ?*const FuncType {
        return self.module.funcTypeOf(func_idx);
    }
};

/// Layout requirements for a struct crossing the host/guest boundary
/// by raw bytes. Enforced at comptime so a mismatch is a build error
/// rather than silently misread guest data.
fn assertGuestStruct(comptime T: type) void {
    const info = @typeInfo(T);
    if (info != .@"struct" or info.@"struct".layout != .@"extern") {
        @compileError("guest struct " ++ @typeName(T) ++
            " must be an `extern struct` so its field layout matches the guest's");
    }
    if (@import("builtin").cpu.arch.endian() != .little) {
        @compileError("readStruct/writeStruct copy raw wasm (little-endian) layout; " ++
            "use the scalar read/write helpers on a big-endian host");
    }
}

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

    // The start function, if the module declares one, runs as the
    // last step of instantiation — per spec, before any export is
    // callable. A trap here fails instantiation.
    if (module.start_func) |start| {
        const ft = inst.funcType(start) orelse return error.InvalidModule;
        if (ft.params.len != 0 or ft.results.len != 0) return error.InvalidModule;
        _ = try invoke(&inst, start, &.{}, &.{});
    }

    return inst;
}

// ---------------------------------------------------------------------------
// Interpreter
// ---------------------------------------------------------------------------

/// One call frame. Locals and operands both live in the shared
/// value stack, so entering a function is a pointer bump: the
/// caller's argument values are already sitting where the callee's
/// parameters need to be.
///
///   stack: [ ... caller operands ][ params | declared locals ][ operands ... ]
///                                 ^locals_base                ^stack_base
const Frame = struct {
    /// Pre-decoded IR (see translate.zig) — never raw wasm bytes.
    code: []const translate.Instr,
    /// br_table entry pool for this function.
    extras: []const u64,
    /// Saved program counter while a callee is running.
    pc: usize,
    /// Stack index where this frame's locals begin. Results are
    /// written back here on return, discarding locals and operands.
    locals_base: u32,
    /// Stack index where this frame's operands begin. Branch unwind
    /// heights are relative to this.
    stack_base: u32,
    /// Number of result values this function returns.
    result_count: u32,
};

/// The execution machine: one contiguous value stack shared by every
/// frame's locals and operands, and one frame array. Both are sized
/// from `Limits` up front, so nothing in the interpreter loop
/// allocates.
const Exec = struct {
    stack: []u64,
    sp: usize,
    frames: []Frame,
    fp: usize,

    inline fn push(self: *Exec, v: u64) Error!void {
        if (self.sp >= self.stack.len) return error.Trap;
        self.stack[self.sp] = v;
        self.sp += 1;
    }

    inline fn pop(self: *Exec) Error!u64 {
        if (self.sp == 0) return error.StackUnderflow;
        self.sp -= 1;
        return self.stack[self.sp];
    }
};

/// Execution scratch. Normally the instance's cached buffers; a
/// re-entrant `invoke` (a host function calling back into the guest)
/// gets its own temporary set so the outer execution's stack stays
/// intact.
const Stacks = struct {
    values: []u64,
    frames: []Frame,
    temporary: bool,
};

fn acquireStacks(inst: *Instance) Error!Stacks {
    if (inst.exec_busy) {
        const values = try inst.allocator.alloc(u64, inst.limits.max_value_stack);
        errdefer inst.allocator.free(values);
        const frames = try inst.allocator.alloc(Frame, inst.limits.max_call_depth);
        return .{ .values = values, .frames = frames, .temporary = true };
    }
    if (inst.exec_values.len == 0) {
        // First invoke on this instance: allocate once, reuse forever.
        const values = try inst.allocator.alloc(u64, inst.limits.max_value_stack);
        errdefer inst.allocator.free(values);
        const frames = try inst.allocator.alloc(Frame, inst.limits.max_call_depth);
        inst.exec_values = values;
        inst.exec_frames = frames;
    }
    inst.exec_busy = true;
    return .{ .values = inst.exec_values, .frames = inst.exec_frames, .temporary = false };
}

fn releaseStacks(inst: *Instance, s: Stacks) void {
    if (s.temporary) {
        inst.allocator.free(s.values);
        inst.allocator.free(s.frames);
    } else {
        inst.exec_busy = false;
    }
}

pub fn invoke(
    inst: *Instance,
    func_idx: u32,
    args: []const u64,
    results: []u64,
) Error!u32 {
    const stacks = try acquireStacks(inst);
    defer releaseStacks(inst, stacks);

    var m: Exec = .{ .stack = stacks.values, .sp = 0, .frames = stacks.frames, .fp = 0 };

    // Arguments go on the stack where the callee's parameters live.
    const ft = inst.funcType(func_idx) orelse return error.InvalidModule;
    if (args.len > ft.params.len) return error.InvalidModule;
    if (ft.params.len > m.stack.len) return error.Trap;
    @memcpy(m.stack[0..args.len], args);
    @memset(m.stack[args.len..ft.params.len], 0); // missing args zero-fill
    m.sp = ft.params.len;

    // Fresh instruction budget per invoke; a fuel-exhausted call
    // doesn't poison the instance for subsequent calls.
    inst.fuel_remaining = inst.limits.fuel;

    try pushCall(inst, &m, func_idx);
    // A host-function target ran inline and pushed no frame.
    if (m.fp > 0) {
        if (inst.limits.fuel != null) try exec(true, inst, &m) else try exec(false, inst, &m);
    }

    // Copy out top-of-stack results (already in the right order — pushes happened in order).
    if (m.sp < results.len) return error.StackUnderflow;
    @memcpy(results, m.stack[m.sp - results.len .. m.sp]);
    return @intCast(results.len);
}

/// Enter `func_idx` with its arguments already on top of the stack.
/// Host functions run inline; wasm functions get a frame whose
/// locals region starts at those arguments.
fn pushCall(inst: *Instance, m: *Exec, func_idx: u32) Error!void {
    const mod = inst.module;
    const ft = inst.funcType(func_idx) orelse return error.InvalidModule;
    const n_params = ft.params.len;
    if (m.sp < n_params) return error.StackUnderflow;
    const base = m.sp - n_params;

    if (func_idx < mod.imported_func_count) {
        const host = inst.host_funcs[func_idx] orelse return error.UnknownImport;
        var result: u64 = 0;
        try host(inst, m.stack[base..m.sp], &result);
        m.sp = base;
        if (ft.results.len > 0) try m.push(result);
        return;
    }

    if (m.fp >= m.frames.len) return error.CallDepthExceeded;
    const local_idx = func_idx - mod.imported_func_count;
    if (local_idx >= mod.code_ir.len) return error.InvalidModule;

    // Params are already in place; only the declared locals need
    // zeroing. No allocation, no copy.
    const n_locals = mod.code[local_idx].locals.len;
    const stack_base = base + n_params + n_locals;
    if (stack_base > m.stack.len) return error.Trap;
    @memset(m.stack[m.sp..stack_base], 0);
    m.sp = stack_base;

    m.frames[m.fp] = .{
        .code = mod.code_ir[local_idx].code,
        .extras = mod.code_ir[local_idx].extras,
        .pc = 0,
        .locals_base = @intCast(base),
        .stack_base = @intCast(stack_base),
        .result_count = @intCast(ft.results.len),
    };
    m.fp += 1;
}

/// Return from the innermost frame: results slide down over the
/// locals region, discarding the whole frame in one move.
inline fn popFrame(m: *Exec) Error!void {
    m.fp -= 1;
    const f = &m.frames[m.fp];
    const rc = f.result_count;
    const dest = f.locals_base;
    if (m.sp < dest + rc) return error.StackUnderflow;
    const from = m.sp - rc;
    if (rc > 0 and from != dest) {
        std.mem.copyForwards(u64, m.stack[dest .. dest + rc], m.stack[from .. from + rc]);
    }
    m.sp = dest + rc;
}

/// Take a resolved branch: unwind the value stack to the branch's
/// recorded height (carrying `keep` values) and return the target pc.
/// Heights were validated at translation, so no runtime checks.
inline fn takeBranch(m: *Exec, stack_base: u32, imm: u64) usize {
    const keep = translate.brKeep(imm);
    const dest = stack_base + translate.brHeight(imm);
    if (keep > 0) {
        const from = m.sp - keep;
        if (from != dest) {
            std.mem.copyForwards(u64, m.stack[dest .. dest + keep], m.stack[from .. from + keep]);
        }
    }
    m.sp = dest + keep;
    return translate.brTarget(imm);
}

/// Fetch the instruction at `pc`, charge its block's fuel if it
/// leads one, and hand the opcode back for dispatch. Inlined at
/// every `continue :dispatch` site, which is what turns the switch
/// into threaded dispatch: each opcode gets its own indirect jump
/// (and its own branch-predictor history) instead of all of them
/// funnelling through one shared branch.
inline fn nextOp(
    comptime metered: bool,
    code: []const translate.Instr,
    pc: usize,
    fuel: *u64,
    in: *translate.Instr,
) Error!u8 {
    in.* = code[pc];
    if (metered and in.block_cost != 0) {
        if (fuel.* < in.block_cost) return error.OutOfFuel;
        fuel.* -= in.block_cost;
    }
    return in.op;
}

/// The interpreter core: a flat fetch/dispatch loop over pre-decoded
/// IR with the hot frame state (code, pc, bases) held in locals. No
/// byte parsing, no label stack, no per-instruction allocation —
/// control flow is direct pc assignment.
///
/// `metered` is comptime: an instance without a fuel budget compiles
/// to a loop with no fuel accounting at all.
fn exec(comptime metered: bool, inst: *Instance, m: *Exec) Error!void {
    var frame = &m.frames[m.fp - 1];
    var code = frame.code;
    var pc = frame.pc;
    var locals_base = frame.locals_base;
    var stack_base = frame.stack_base;

    var fuel: u64 = if (metered) (inst.fuel_remaining orelse 0) else 0;
    defer if (metered) {
        inst.fuel_remaining = fuel;
    };

    // `pc` addresses the instruction being executed; each arm ends by
    // handing the next opcode straight to the dispatch label. Fuel is
    // charged once per basic block, on its leader (see
    // translate.Instr.block_cost), inside nextOp.
    var in: translate.Instr = undefined;
    dispatch: switch (try nextOp(metered, code, pc, &fuel, &in)) {
        0x00 => return error.Trap, // unreachable
        translate.OP_UNSUPPORTED => {
            log.warn("unsupported opcode 0x{x} reached", .{in.imm});
            return error.UnsupportedOp;
        },
        translate.OP_BR_IF_Z => { // compiled `if`: branch when condition is zero
            const cond = try m.pop();
            pc = if (@as(u32, @truncate(cond)) == 0) takeBranch(m, stack_base, in.imm) else pc + 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x0C => { // br (resolved)
            pc = takeBranch(m, stack_base, in.imm);
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x0D => { // br_if (resolved; target may be the function label)
            const cond = try m.pop();
            if (@as(u32, @truncate(cond)) == 0) {
                pc += 1;
            } else if (translate.brTarget(in.imm) == translate.RET_TARGET) {
                try popFrame(m);
                if (m.fp == 0) return;
                frame = &m.frames[m.fp - 1];
                code = frame.code;
                pc = frame.pc;
                locals_base = frame.locals_base;
                stack_base = frame.stack_base;
            } else {
                pc = takeBranch(m, stack_base, in.imm);
            }
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x0E => { // br_table (entries pre-resolved in frame.extras)
            const base: u32 = @truncate(in.imm);
            const n: u32 = @truncate(in.imm >> 32);
            const idx: u32 = @truncate(try m.pop());
            const entry = frame.extras[base + @min(idx, n)];
            if (translate.brTarget(entry) == translate.RET_TARGET) {
                try popFrame(m);
                if (m.fp == 0) return;
                frame = &m.frames[m.fp - 1];
                code = frame.code;
                pc = frame.pc;
                locals_base = frame.locals_base;
                stack_base = frame.stack_base;
            } else {
                pc = takeBranch(m, stack_base, entry);
            }
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        translate.OP_RET => { // return / function end / br to function label
            try popFrame(m);
            if (m.fp == 0) return;
            frame = &m.frames[m.fp - 1];
            code = frame.code;
            pc = frame.pc;
            locals_base = frame.locals_base;
            stack_base = frame.stack_base;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x10 => { // call
            frame.pc = pc + 1;
            try pushCall(inst, m, @truncate(in.imm));
            frame = &m.frames[m.fp - 1];
            code = frame.code;
            pc = frame.pc;
            locals_base = frame.locals_base;
            stack_base = frame.stack_base;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x11 => { // call_indirect (type index validated at translation)
            const type_idx: u32 = @truncate(in.imm);
            const elem_idx: u32 = @truncate(try m.pop());
            if (elem_idx >= inst.table.len) return error.Trap;
            const callee = inst.table[elem_idx];
            if (callee == NO_FUNC) return error.Trap;
            const expected = &inst.module.types[type_idx];
            const actual = inst.funcType(callee) orelse return error.InvalidModule;
            if (!funcTypeEql(expected, actual)) return error.Trap;
            frame.pc = pc + 1;
            try pushCall(inst, m, callee);
            frame = &m.frames[m.fp - 1];
            code = frame.code;
            pc = frame.pc;
            locals_base = frame.locals_base;
            stack_base = frame.stack_base;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x1A => { // drop
            _ = try m.pop();
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x1B => { // select
            const c = try m.pop();
            const b = try m.pop();
            const a = try m.pop();
            try m.push(if (@as(u32, @truncate(c)) != 0) a else b);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x20 => { // local.get (index validated)
            try m.push(m.stack[locals_base + in.imm]);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x21 => { // local.set
            m.stack[locals_base + in.imm] = try m.pop();
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x22 => { // local.tee
            m.stack[locals_base + in.imm] = m.stack[m.sp - 1];
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x23 => { // global.get
            try m.push(inst.globals[in.imm]);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x24 => { // global.set
            inst.globals[in.imm] = try m.pop();
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },

        // Memory loads. imm = static offset (align was dropped at
        // translation — it's a hint, not a semantic). Width is
        // comptime, so each becomes a single unaligned load.
        0x28 => { // i32.load
            try memLoad(4, .i32, false, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x29 => { // i64.load
            try memLoad(8, .i64, false, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x2A => { // f32.load (raw bits)
            try memLoad(4, .i32, false, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x2B => { // f64.load (raw bits)
            try memLoad(8, .i64, false, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x2C => { // i32.load8_s
            try memLoad(1, .i32, true, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x2D => { // i32.load8_u
            try memLoad(1, .i32, false, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x2E => { // i32.load16_s
            try memLoad(2, .i32, true, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x2F => { // i32.load16_u
            try memLoad(2, .i32, false, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x30 => { // i64.load8_s
            try memLoad(1, .i64, true, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x31 => { // i64.load8_u
            try memLoad(1, .i64, false, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x32 => { // i64.load16_s
            try memLoad(2, .i64, true, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x33 => { // i64.load16_u
            try memLoad(2, .i64, false, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x34 => { // i64.load32_s
            try memLoad(4, .i64, true, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x35 => { // i64.load32_u
            try memLoad(4, .i64, false, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },

        0x36 => { // i32.store
            try memStore(4, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x37 => { // i64.store
            try memStore(8, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x38 => { // f32.store (raw bits)
            try memStore(4, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x39 => { // f64.store (raw bits)
            try memStore(8, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x3A => { // i32.store8
            try memStore(1, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x3B => { // i32.store16
            try memStore(2, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x3C => { // i64.store8
            try memStore(1, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x3D => { // i64.store16
            try memStore(2, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x3E => { // i64.store32
            try memStore(4, inst, m, in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },

        0x3F => { // memory.size
            try m.push(@as(u64, inst.memory_pages));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x40 => { // memory.grow — returns the old size, or -1 on refusal
            const delta: u32 = @truncate(try m.pop());
            const old = inst.memory_pages;
            const want = old + delta;
            const grown: ?[]u8 = if (want > inst.memory_max_pages)
                null
            else
                inst.allocator.realloc(inst.memory, @as(usize, want) * PAGE_SIZE) catch null;
            if (grown) |new_bytes| {
                @memset(new_bytes[inst.memory.len..], 0);
                inst.memory = new_bytes;
                inst.memory_pages = want;
                try m.push(@as(u64, old));
            } else {
                try m.push(@as(u64, @bitCast(@as(i64, -1))));
            }
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },

        // Constants: the immediate already holds the value's u64
        // bit pattern (i32/f32 zero-extended).
        0x41, 0x42, 0x43, 0x44 => {

            // i32 unary/comparisons
            try m.push(in.imm);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x45 => { // i32.eqz
            const a: u32 = @truncate(try m.pop());
            try m.push(if (a == 0) 1 else 0);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x46 => {

            // f32 comparisons
            try i32Cmp(m, .eq);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x47 => {
            try i32Cmp(m, .ne);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x48 => {
            try i32Cmp(m, .lt_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x49 => {
            try i32Cmp(m, .lt_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x4A => {
            try i32Cmp(m, .gt_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x4B => {
            try i32Cmp(m, .gt_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x4C => {
            try i32Cmp(m, .le_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x4D => {
            try i32Cmp(m, .le_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x4E => {
            try i32Cmp(m, .ge_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x4F => {
            try i32Cmp(m, .ge_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },

        0x50 => { // i64.eqz
            const a = try m.pop();
            try m.push(if (a == 0) 1 else 0);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x51 => {
            try i64Cmp(m, .eq);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x52 => {
            try i64Cmp(m, .ne);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x53 => {
            try i64Cmp(m, .lt_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x54 => {
            try i64Cmp(m, .lt_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x55 => {
            try i64Cmp(m, .gt_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x56 => {
            try i64Cmp(m, .gt_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x57 => {
            try i64Cmp(m, .le_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x58 => {
            try i64Cmp(m, .le_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x59 => {
            try i64Cmp(m, .ge_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x5A => {
            try i64Cmp(m, .ge_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x5B => {
            // f64 comparisons
            try fCmp(f32, m, .eq);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x5C => {
            try fCmp(f32, m, .ne);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x5D => {
            try fCmp(f32, m, .lt);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x5E => {
            try fCmp(f32, m, .gt);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x5F => {
            try fCmp(f32, m, .le);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x60 => {
            try fCmp(f32, m, .ge);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x61 => {

            // i32 bit/arith ops
            try fCmp(f64, m, .eq);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x62 => {
            try fCmp(f64, m, .ne);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x63 => {
            try fCmp(f64, m, .lt);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x64 => {
            try fCmp(f64, m, .gt);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x65 => {
            try fCmp(f64, m, .le);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x66 => {
            try fCmp(f64, m, .ge);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x67 => {

            // i64 arith
            try i32Clz(m);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x68 => {
            try i32Ctz(m);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x69 => {
            try i32Popcnt(m);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x6A => {
            try i32Binop(m, .add);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x6B => {
            try i32Binop(m, .sub);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x6C => {
            try i32Binop(m, .mul);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x6D => {
            try i32Binop(m, .div_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x6E => {
            try i32Binop(m, .div_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x6F => {
            try i32Binop(m, .rem_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x70 => {
            try i32Binop(m, .rem_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x71 => {
            try i32Binop(m, .@"and");
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x72 => {
            try i32Binop(m, .@"or");
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x73 => {
            try i32Binop(m, .xor);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x74 => {
            try i32Binop(m, .shl);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x75 => {
            try i32Binop(m, .shr_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x76 => {
            try i32Binop(m, .shr_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x77 => {
            try i32Binop(m, .rotl);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x78 => {
            try i32Binop(m, .rotr);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x7C => {

            // f32 unary
            try i64Binop(m, .add);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x7D => {
            try i64Binop(m, .sub);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x7E => {
            try i64Binop(m, .mul);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x7F => {
            try i64Binop(m, .div_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x80 => {
            try i64Binop(m, .div_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x81 => {
            try i64Binop(m, .rem_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x82 => {
            try i64Binop(m, .rem_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x83 => {
            try i64Binop(m, .@"and");
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x84 => {
            try i64Binop(m, .@"or");
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x85 => {
            try i64Binop(m, .xor);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x86 => {
            try i64Binop(m, .shl);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x87 => {
            try i64Binop(m, .shr_s);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x88 => {
            try i64Binop(m, .shr_u);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x8B => {
            // f32 binary
            try fUnop(f32, m, .abs);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x8C => {
            try fUnop(f32, m, .neg);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x8D => {
            try fUnop(f32, m, .ceil);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x8E => {
            try fUnop(f32, m, .floor);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x8F => {
            try fUnop(f32, m, .trunc);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x90 => {
            try fUnop(f32, m, .nearest);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x91 => {
            try fUnop(f32, m, .sqrt);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x92 => {
            // f64 unary
            try fBinop(f32, m, .add);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x93 => {
            try fBinop(f32, m, .sub);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x94 => {
            try fBinop(f32, m, .mul);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x95 => {
            try fBinop(f32, m, .div);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x96 => {
            try fBinop(f32, m, .min);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x97 => {
            try fBinop(f32, m, .max);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x98 => {
            try fBinop(f32, m, .copysign);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x99 => {
            // f64 binary
            try fUnop(f64, m, .abs);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x9A => {
            try fUnop(f64, m, .neg);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x9B => {
            try fUnop(f64, m, .ceil);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x9C => {
            try fUnop(f64, m, .floor);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x9D => {
            try fUnop(f64, m, .trunc);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x9E => {
            try fUnop(f64, m, .nearest);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x9F => {
            try fUnop(f64, m, .sqrt);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xA0 => {

            // Conversions
            try fBinop(f64, m, .add);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xA1 => {
            try fBinop(f64, m, .sub);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xA2 => {
            try fBinop(f64, m, .mul);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xA3 => {
            try fBinop(f64, m, .div);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xA4 => {
            try fBinop(f64, m, .min);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xA5 => {
            try fBinop(f64, m, .max);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xA6 => {
            try fBinop(f64, m, .copysign);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xA7 => { // i32.wrap_i64
            const v = try m.pop();
            try m.push(@as(u64, @as(u32, @truncate(v))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        // Trapping float→int truncations. NaN and out-of-range trap.
        0xA8 => { // i32.trunc_f32_s
            try m.push(u32From(i32, try truncChecked(i32, popF32(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xA9 => { // i32.trunc_f32_u
            try m.push(@as(u64, try truncChecked(u32, popF32(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xAA => { // i32.trunc_f64_s
            try m.push(u32From(i32, try truncChecked(i32, popF64(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xAB => { // i32.trunc_f64_u
            try m.push(@as(u64, try truncChecked(u32, popF64(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xAC => { // i64.extend_i32_s
            const v: i32 = @bitCast(@as(u32, @truncate(try m.pop())));
            try m.push(@as(u64, @bitCast(@as(i64, v))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xAD => { // i64.extend_i32_u
            const v: u32 = @truncate(try m.pop());
            try m.push(@as(u64, v));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xAE => { // i64.trunc_f32_s
            try m.push(@as(u64, @bitCast(@as(i64, try truncChecked(i64, popF32(try m.pop()))))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xAF => { // i64.trunc_f32_u
            try m.push(try truncChecked(u64, popF32(try m.pop())));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xB0 => { // i64.trunc_f64_s
            try m.push(@as(u64, @bitCast(@as(i64, try truncChecked(i64, popF64(try m.pop()))))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xB1 => { // i64.trunc_f64_u
            try m.push(try truncChecked(u64, popF64(try m.pop())));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },

        // int→float conversions, demote/promote.
        0xB2 => { // f32.convert_i32_s
            try pushF32(m, @floatFromInt(@as(i32, @bitCast(@as(u32, @truncate(try m.pop()))))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xB3 => { // f32.convert_i32_u
            try pushF32(m, @floatFromInt(@as(u32, @truncate(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xB4 => { // f32.convert_i64_s
            try pushF32(m, @floatFromInt(@as(i64, @bitCast(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xB5 => { // f32.convert_i64_u
            try pushF32(m, @floatFromInt(try m.pop()));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xB6 => { // f32.demote_f64
            try pushF32(m, @floatCast(popF64(try m.pop())));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xB7 => { // f64.convert_i32_s
            try pushF64(m, @floatFromInt(@as(i32, @bitCast(@as(u32, @truncate(try m.pop()))))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xB8 => { // f64.convert_i32_u
            try pushF64(m, @floatFromInt(@as(u32, @truncate(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xB9 => { // f64.convert_i64_s
            try pushF64(m, @floatFromInt(@as(i64, @bitCast(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xBA => { // f64.convert_i64_u
            try pushF64(m, @floatFromInt(try m.pop()));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xBB => { // f64.promote_f32
            try pushF64(m, popF32(try m.pop()));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },

        // Reinterprets are no-ops on the value stack (we already
        // store IEEE bit patterns), except i32/f32 which must mask
        // to the low 32 bits.
        0xBC => { // i32.reinterpret_f32
            try m.push(@as(u64, @as(u32, @truncate(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xBD => { // i64.reinterpret_f64
            try m.push(try m.pop());
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xBE => { // f32.reinterpret_i32
            try m.push(@as(u64, @as(u32, @truncate(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xBF => { // f64.reinterpret_i64
            try m.push(try m.pop());
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },

        // Sign-extension ops (post-MVP, but Zig emits them freely).
        0xC0 => { // i32.extend8_s
            const v: i8 = @bitCast(@as(u8, @truncate(try m.pop())));
            try m.push(@as(u64, @as(u32, @bitCast(@as(i32, v)))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xC1 => { // i32.extend16_s
            const v: i16 = @bitCast(@as(u16, @truncate(try m.pop())));
            try m.push(@as(u64, @as(u32, @bitCast(@as(i32, v)))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xC2 => { // i64.extend8_s
            const v: i8 = @bitCast(@as(u8, @truncate(try m.pop())));
            try m.push(@as(u64, @bitCast(@as(i64, v))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xC3 => { // i64.extend16_s
            const v: i16 = @bitCast(@as(u16, @truncate(try m.pop())));
            try m.push(@as(u64, @bitCast(@as(i64, v))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0xC4 => { // i64.extend32_s
            const v: i32 = @bitCast(@as(u32, @truncate(try m.pop())));
            try m.push(@as(u64, @bitCast(@as(i64, v))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },

        // Saturating float→int truncations (0xFC 0..7 remapped at
        // translation): NaN → 0, out-of-range clamps. No traps.
        0x12 => { // i32.trunc_sat_f32_s
            try m.push(u32From(i32, truncSat(i32, popF32(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x13 => { // i32.trunc_sat_f32_u
            try m.push(@as(u64, truncSat(u32, popF32(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x14 => { // i32.trunc_sat_f64_s
            try m.push(u32From(i32, truncSat(i32, popF64(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x15 => { // i32.trunc_sat_f64_u
            try m.push(@as(u64, truncSat(u32, popF64(try m.pop()))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x16 => { // i64.trunc_sat_f32_s
            try m.push(@as(u64, @bitCast(@as(i64, truncSat(i64, popF32(try m.pop()))))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x17 => { // i64.trunc_sat_f32_u
            try m.push(truncSat(u64, popF32(try m.pop())));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x18 => { // i64.trunc_sat_f64_s
            try m.push(@as(u64, @bitCast(@as(i64, truncSat(i64, popF64(try m.pop()))))));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x19 => { // i64.trunc_sat_f64_u
            try m.push(truncSat(u64, popF64(try m.pop())));
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },

        // memory.init (0xFC 8): imm = data segment index. Pops n,
        // src_offset, dst (i32 each).
        0x1C => {
            // data.drop (0xFC 9): mark a passive data segment as no
            const data_idx: u32 = @truncate(in.imm);
            const n: u32 = @truncate(try m.pop());
            const src: u32 = @truncate(try m.pop());
            const dst: u32 = @truncate(try m.pop());
            if (data_idx >= inst.module.data_segments.len) return error.Trap;
            if (data_idx >= inst.dropped_data.len or inst.dropped_data[data_idx]) return error.Trap;
            const ds = inst.module.data_segments[data_idx];
            const end_src = @as(u64, src) + n;
            const end_dst = @as(u64, dst) + n;
            if (end_src > ds.bytes.len or end_dst > inst.memory.len) return error.Trap;
            if (n != 0) @memcpy(inst.memory[dst .. dst + n], ds.bytes[src .. src + n]);
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        // longer available. Further `memory.init` against it traps.
        0x1D => {
            // memory.copy (0xFC 10): pops n, src, dst; overlap-safe.
            const data_idx: u32 = @truncate(in.imm);
            if (data_idx < inst.dropped_data.len) {
                inst.dropped_data[data_idx] = true;
            }
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x1E => {
            // memory.fill (0xFC 11): pops n, value, dst.
            const n: u32 = @truncate(try m.pop());
            const src: u32 = @truncate(try m.pop());
            const dst: u32 = @truncate(try m.pop());
            if (n != 0) {
                const end_src = @as(u64, src) + n;
                const end_dst = @as(u64, dst) + n;
                if (end_src > inst.memory.len or end_dst > inst.memory.len) return error.Trap;
                // Forward-or-backward to handle overlap correctly.
                if (dst <= src) {
                    std.mem.copyForwards(u8, inst.memory[dst .. dst + n], inst.memory[src .. src + n]);
                } else {
                    std.mem.copyBackwards(u8, inst.memory[dst .. dst + n], inst.memory[src .. src + n]);
                }
            }
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },
        0x1F => {
            const n: u32 = @truncate(try m.pop());
            const value: u8 = @truncate(try m.pop());
            const dst: u32 = @truncate(try m.pop());
            if (n != 0) {
                const end_dst = @as(u64, dst) + n;
                if (end_dst > inst.memory.len) return error.Trap;
                @memset(inst.memory[dst .. dst + n], value);
            }
            pc += 1;
            continue :dispatch try nextOp(metered, code, pc, &fuel, &in);
        },

        else => {
            // The translator only emits the ops above; anything
            // else is a wick bug, not guest behavior.
            log.warn("invalid IR opcode 0x{x:0>2}", .{in.op});
            return error.UnsupportedOp;
        },
    }
}

// ---------------------------------------------------------------------------
// Call / value-stack helpers
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Memory ops
// ---------------------------------------------------------------------------

/// Width is comptime, so the whole access is one bounds check plus a
/// single (possibly unaligned) load — not a byte-at-a-time loop.
inline fn memLoad(
    comptime width: u32,
    comptime target: enum { i32, i64 },
    comptime signed: bool,
    inst: *Instance,
    m: *Exec,
    offset: u64,
) Error!void {
    const base: u32 = @truncate(try m.pop());
    const addr = @as(u64, base) + offset;
    if (addr + width > inst.memory.len) return error.OutOfBounds;
    const p: [*]const u8 = inst.memory.ptr + @as(usize, @intCast(addr));
    var raw: u64 = switch (width) {
        1 => p[0],
        2 => std.mem.readInt(u16, p[0..2], .little),
        4 => std.mem.readInt(u32, p[0..4], .little),
        8 => std.mem.readInt(u64, p[0..8], .little),
        else => @compileError("bad load width"),
    };
    if (signed) {
        const I = switch (width) {
            1 => i8,
            2 => i16,
            4 => i32,
            else => @compileError("bad signed load width"),
        };
        const narrow: I = @bitCast(@as(std.meta.Int(.unsigned, @bitSizeOf(I)), @truncate(raw)));
        raw = switch (target) {
            .i32 => @as(u64, @as(u32, @bitCast(@as(i32, narrow)))),
            .i64 => @bitCast(@as(i64, narrow)),
        };
    }
    try m.push(raw);
}

inline fn memStore(comptime width: u32, inst: *Instance, m: *Exec, offset: u64) Error!void {
    const val = try m.pop();
    const base: u32 = @truncate(try m.pop());
    const addr = @as(u64, base) + offset;
    if (addr + width > inst.memory.len) return error.OutOfBounds;
    const p: [*]u8 = inst.memory.ptr + @as(usize, @intCast(addr));
    switch (width) {
        1 => p[0] = @truncate(val),
        2 => std.mem.writeInt(u16, p[0..2], @truncate(val), .little),
        4 => std.mem.writeInt(u32, p[0..4], @truncate(val), .little),
        8 => std.mem.writeInt(u64, p[0..8], val, .little),
        else => @compileError("bad store width"),
    }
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

fn i32Cmp(m: *Exec, op: CmpOp) !void {
    const b: u32 = @truncate(try m.pop());
    const a: u32 = @truncate(try m.pop());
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
    try m.push(@as(u64, r));
}

fn i64Cmp(m: *Exec, op: CmpOp) !void {
    const b = try m.pop();
    const a = try m.pop();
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
    try m.push(@as(u64, r));
}

fn i32Binop(m: *Exec, op: BinOp) !void {
    const b_raw: u32 = @truncate(try m.pop());
    const a_raw: u32 = @truncate(try m.pop());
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
    try m.push(@as(u64, r));
}

fn i64Binop(m: *Exec, op: BinOp) !void {
    const b_raw = try m.pop();
    const a_raw = try m.pop();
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
    try m.push(r);
}

fn i32Clz(m: *Exec) !void {
    const v: u32 = @truncate(try m.pop());
    try m.push(@as(u64, @clz(v)));
}
fn i32Ctz(m: *Exec) !void {
    const v: u32 = @truncate(try m.pop());
    try m.push(@as(u64, @ctz(v)));
}
fn i32Popcnt(m: *Exec) !void {
    const v: u32 = @truncate(try m.pop());
    try m.push(@as(u64, @popCount(v)));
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

fn pushF32(m: *Exec, v: f32) !void {
    try m.push(@as(u64, @as(u32, @bitCast(v))));
}

fn pushF64(m: *Exec, v: f64) !void {
    try m.push(@as(u64, @bitCast(v)));
}

/// Widen a signed 32-bit result to the canonical stack representation
/// (zero-extended 32-bit pattern, matching the i32 ops).
fn u32From(comptime T: type, v: T) u64 {
    return @as(u64, @as(u32, @bitCast(v)));
}

const FCmpOp = enum { eq, ne, lt, gt, le, ge };
const FUnOp = enum { abs, neg, ceil, floor, trunc, nearest, sqrt };
const FBinOp = enum { add, sub, mul, div, min, max, copysign };

fn fCmp(comptime T: type, m: *Exec, op: FCmpOp) !void {
    const b = if (T == f32) popF32(try m.pop()) else popF64(try m.pop());
    const a = if (T == f32) popF32(try m.pop()) else popF64(try m.pop());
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
    try m.push(@as(u64, r));
}

fn fUnop(comptime T: type, m: *Exec, op: FUnOp) !void {
    const a: T = if (T == f32) popF32(try m.pop()) else popF64(try m.pop());
    const r: T = switch (op) {
        .abs => @abs(a),
        .neg => -a,
        .ceil => @ceil(a),
        .floor => @floor(a),
        .trunc => @trunc(a),
        .nearest => nearest(T, a),
        .sqrt => @sqrt(a),
    };
    if (T == f32) try pushF32(m, r) else try pushF64(m, r);
}

fn fBinop(comptime T: type, m: *Exec, op: FBinOp) !void {
    const b: T = if (T == f32) popF32(try m.pop()) else popF64(try m.pop());
    const a: T = if (T == f32) popF32(try m.pop()) else popF64(try m.pop());
    const r: T = switch (op) {
        .add => a + b,
        .sub => a - b,
        .mul => a * b,
        .div => a / b, // wasm float division never traps: ±inf / NaN
        .min => wasmMin(T, a, b),
        .max => wasmMax(T, a, b),
        .copysign => std.math.copysign(a, b),
    };
    if (T == f32) try pushF32(m, r) else try pushF64(m, r);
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

test "re-entrant invoke: host function calls back into the guest" {
    // The instance caches one execution stack and reuses it across
    // invokes. A host function that calls back into the guest is the
    // case where that cache is already in use, so the nested invoke
    // must run on its own scratch instead of trampling the suspended
    // outer frames.
    const a = std.testing.allocator;
    const bytes = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        // type 0: () -> i32
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F,
        // import env.callback : type 0  (func 0)
        0x02,
        0x10, 0x01, 0x03, 0x65, 0x6E, 0x76, 0x08, 0x63,
        0x61, 0x6C, 0x6C, 0x62, 0x61, 0x63, 0x6B, 0x00,
        0x00,
        // 2 local functions, both type 0
        0x03, 0x03, 0x02, 0x00, 0x00,
        // exports: "outer" = func 1, "inner" = func 2
        0x07, 0x11,
        0x02, 0x05, 0x6F, 0x75, 0x74, 0x65, 0x72, 0x00,
        0x01, 0x05, 0x69, 0x6E, 0x6E, 0x65, 0x72, 0x00,
        0x02,
        // code: outer = call 0 (the host); inner = i32.const 42
        0x0A, 0x0B, 0x02, 0x04, 0x00, 0x10, 0x00,
        0x0B, 0x04, 0x00, 0x41, 0x2A, 0x0B,
    };

    const Host = struct {
        depth: u32 = 0,

        fn callback(instance: *Instance, _: []const u64, result: *u64) Error!void {
            const self: *@This() = @ptrCast(@alignCast(instance.user_data.?));
            self.depth += 1;
            const inner = instance.module.findExport("inner", .func) orelse return error.UnknownImport;
            var nested: [1]u64 = undefined;
            _ = try invoke(instance, inner, &.{}, &nested);
            result.* = nested[0] + 1;
        }
    };

    var module = try decode(a, &bytes);
    defer module.deinit();
    var host: Host = .{};
    const imports = [_]HostImport{
        .{ .module_name = "env", .field_name = "callback", .func = Host.callback },
    };
    var instance = try instantiate(a, &module, &imports, @ptrCast(&host));
    defer instance.deinit();

    const outer = module.findExport("outer", .func) orelse return error.TestUnexpectedResult;
    var results: [1]u64 = undefined;
    _ = try invoke(&instance, outer, &.{}, &results);
    try std.testing.expectEqual(@as(u64, 43), results[0]);
    try std.testing.expectEqual(@as(u32, 1), host.depth);

    // The cached scratch must be free again for the next call.
    try std.testing.expect(!instance.exec_busy);
    _ = try invoke(&instance, outer, &.{}, &results);
    try std.testing.expectEqual(@as(u64, 43), results[0]);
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

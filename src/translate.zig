//! wasm → IR translation (the Phase 1 pre-decoded core).
//!
//! At decode time every function body is translated once into a flat
//! array of fixed-size instructions: LEB128 immediates are fully
//! decoded, branch targets are resolved to direct instruction
//! indices, and stack heights are validated — so the executor is a
//! tight loop with no byte parsing, no runtime label stack, and no
//! forward scanning for `end`.
//!
//! IR opcode space: non-control ops keep their wasm opcode byte
//! (the executor switch stays recognizable); control flow is
//! rewritten and the 0xFC family is flattened into free single-byte
//! slots:
//!
//!   0x02 OP_UNSUPPORTED   imm = original opcode (errors when reached)
//!   0x06 OP_BR_IF_Z       branch if top-of-stack == 0 (compiled `if`)
//!   0x0C br / 0x0D br_if  imm = packed {target, height, keep}
//!   0x0E br_table         imm = {extras base, entry count}
//!   0x0F ret              function end / return / br to function label
//!   0x12..0x19            i32/i64.trunc_sat_f32/f64_s/u (0xFC 0..7)
//!   0x1C..0x1F            memory.init / data.drop / memory.copy /
//!                         memory.fill (0xFC 8..11)
//!
//! `block`, `loop`, `end`, and `nop` compile to nothing.
//!
//! Branch immediate packing (also used for br_table entries in
//! `extras`): low 32 bits = target instruction index (RET_TARGET
//! means return), bits 32..55 = the value-stack height (relative to
//! the frame base) the branch unwinds to, bits 56..63 = how many
//! values it carries.
//!
//! A function containing an opcode wick doesn't implement translates
//! to its valid prefix plus one OP_UNSUPPORTED instruction (all
//! unresolved forward branches are patched to it), preserving the
//! contract that gaps fail loudly *when reached* — a cold unsupported
//! op doesn't stop the module from loading or its other functions
//! from running.

const std = @import("std");
const interp = @import("interpreter.zig");

const Cursor = interp.Cursor;
const Module = interp.Module;
const log = std.log.scoped(.wick);

pub const OP_UNSUPPORTED: u8 = 0x02;
pub const OP_BR_IF_Z: u8 = 0x06;
pub const OP_RET: u8 = 0x0F;

/// Branch target value meaning "return from the function".
pub const RET_TARGET: u32 = std.math.maxInt(u32);

pub const Instr = struct {
    op: u8,
    /// Nonzero only on a basic-block leader, where it holds the
    /// number of instructions in that block. The executor charges
    /// fuel once per block instead of once per instruction; since a
    /// basic block has no internal branches, entering it means
    /// running all of it, so the total charged equals the exact
    /// instruction count (a trap mid-block may over-charge the
    /// remainder, which only ever ends execution sooner).
    ///
    /// Packs into the padding after `op`, so `Instr` stays 16 bytes.
    block_cost: u32 = 0,
    imm: u64 = 0,
};

/// One translated function.
pub const TFunc = struct {
    code: []const Instr,
    /// br_table entries: packed branch immediates, groups addressed
    /// by the br_table instruction's imm.
    extras: []const u64,
};

pub fn packBr(target: u32, height: u32, keep: u8) u64 {
    return @as(u64, target) | (@as(u64, height & 0xFF_FFFF) << 32) | (@as(u64, keep) << 56);
}

pub inline fn brTarget(imm: u64) u32 {
    return @truncate(imm);
}

pub inline fn brHeight(imm: u64) u32 {
    return @truncate((imm >> 32) & 0xFF_FFFF);
}

pub inline fn brKeep(imm: u64) u32 {
    return @truncate(imm >> 56);
}

const FixupTag = enum { instr, extra };
const Fixup = struct { tag: FixupTag, index: u32 };

const Ctrl = struct {
    kind: enum { block, loop, if_ },
    /// Value-stack height (relative to frame base) at entry.
    entry_height: u32,
    /// Values a `br` to this label carries (0 for loop labels).
    br_arity: u8,
    /// Values on the stack past entry_height after the construct.
    result_arity: u8,
    /// Whether the surrounding code was already dead at entry.
    entered_dead: bool,
    /// IR index of the loop start (loop labels branch backwards).
    loop_start: u32 = 0,
    /// Branch sites to patch to this label's end.
    fixups: std.ArrayListUnmanaged(Fixup) = .empty,
    /// The `if`'s OP_BR_IF_Z awaiting its else/end target.
    else_fixup: ?u32 = null,
};

const Translator = struct {
    gpa: std.mem.Allocator,
    module: *const Module,
    sc: Cursor,
    out: std.ArrayListUnmanaged(Instr) = .empty,
    extras: std.ArrayListUnmanaged(u64) = .empty,
    ctrls: std.ArrayListUnmanaged(Ctrl) = .empty,
    height: u32 = 0,
    dead: bool = false,
    n_locals: u32,

    fn deinit(self: *Translator) void {
        for (self.ctrls.items) |*c| c.fixups.deinit(self.gpa);
        self.ctrls.deinit(self.gpa);
        self.out.deinit(self.gpa);
        self.extras.deinit(self.gpa);
    }

    fn emit(self: *Translator, op: u8, imm: u64) !u32 {
        const idx: u32 = @intCast(self.out.items.len);
        try self.out.append(self.gpa, .{ .op = op, .imm = imm });
        return idx;
    }

    /// Account for a plain op popping `pops` and pushing `pushes`.
    /// Popping below the current block's entry height is invalid.
    fn effect(self: *Translator, pops: u32, pushes: u32) !void {
        const cur = &self.ctrls.items[self.ctrls.items.len - 1];
        if (self.height < pops or self.height - pops < cur.entry_height) return error.InvalidModule;
        self.height = self.height - pops + pushes;
    }

    fn patch(self: *Translator, fixup: Fixup, target: u32) void {
        switch (fixup.tag) {
            .instr => {
                const in = &self.out.items[fixup.index];
                in.imm = (in.imm & ~@as(u64, 0xFFFF_FFFF)) | target;
            },
            .extra => {
                const e = &self.extras.items[fixup.index];
                e.* = (e.* & ~@as(u64, 0xFFFF_FFFF)) | target;
            },
        }
    }

    /// Resolve a branch depth to its packed immediate. Returns null
    /// for a branch to the function-level label (compile to ret).
    /// For forward targets the target field is patched later via the
    /// ctrl's fixup list.
    fn resolveBranch(self: *Translator, depth: u32) !?struct { imm: u64, ctrl: *Ctrl } {
        if (depth >= self.ctrls.items.len) return error.InvalidModule;
        const idx = self.ctrls.items.len - 1 - depth;
        if (idx == 0) return null; // function label — a plain return
        const ctrl = &self.ctrls.items[idx];
        const keep = ctrl.br_arity;
        if (!self.dead) {
            if (self.height < keep or self.height - keep < ctrl.entry_height) return error.InvalidModule;
        }
        const target: u32 = if (ctrl.kind == .loop) ctrl.loop_start else 0; // 0 = patched later
        return .{ .imm = packBr(target, ctrl.entry_height, keep), .ctrl = ctrl };
    }

    /// Unknown/unimplemented opcode: patch every pending forward
    /// branch to land on a single OP_UNSUPPORTED instruction and stop
    /// translating. Execution reaching any of this errors loudly;
    /// everything before it runs normally.
    fn bailUnsupported(self: *Translator, opcode: u32) !void {
        const target: u32 = @intCast(self.out.items.len);
        for (self.ctrls.items) |*c| {
            for (c.fixups.items) |f| self.patch(f, target);
            c.fixups.clearRetainingCapacity();
            if (c.else_fixup) |ef| {
                self.patch(.{ .tag = .instr, .index = ef }, target);
                c.else_fixup = null;
            }
        }
        _ = try self.emit(OP_UNSUPPORTED, opcode);
    }
};

/// Pop/push counts for the uniform (non-control, non-immediate-
/// dependent) opcodes. Null = the opcode needs special handling or
/// is unsupported.
fn simpleEffect(op: u8) ?[2]u8 {
    return switch (op) {
        0x1A => .{ 1, 0 }, // drop
        0x1B => .{ 3, 1 }, // select
        0x28...0x35 => .{ 1, 1 }, // loads
        0x36...0x3E => .{ 2, 0 }, // stores
        0x41...0x44 => .{ 0, 1 }, // consts
        0x45 => .{ 1, 1 }, // i32.eqz
        0x46...0x4F => .{ 2, 1 }, // i32 cmps
        0x50 => .{ 1, 1 }, // i64.eqz
        0x51...0x66 => .{ 2, 1 }, // i64/f32/f64 cmps
        0x67...0x69 => .{ 1, 1 }, // i32 clz/ctz/popcnt
        0x6A...0x78 => .{ 2, 1 }, // i32 binops
        0x7C...0x88 => .{ 2, 1 }, // i64 binops
        0x8B...0x91 => .{ 1, 1 }, // f32 unops
        0x92...0x98 => .{ 2, 1 }, // f32 binops
        0x99...0x9F => .{ 1, 1 }, // f64 unops
        0xA0...0xA6 => .{ 2, 1 }, // f64 binops
        0xA7...0xC4 => .{ 1, 1 }, // conversions, reinterprets, extends
        else => null,
    };
}

const BlockInfo = struct { params: u32, results: u32 };

fn readBlockInfo(module: *const Module, sc: *Cursor) !?BlockInfo {
    const b = try sc.readByte();
    if (b == 0x40) return .{ .params = 0, .results = 0 };
    if (b == 0x7F or b == 0x7E or b == 0x7D or b == 0x7C) return .{ .params = 0, .results = 1 };
    sc.pos -= 1;
    const idx = try sc.readI32();
    // Negative = an unknown shorthand value type (v128 etc.) — treat
    // as unsupported rather than malformed, like any unknown opcode.
    if (idx < 0) return null;
    const i: u32 = @intCast(idx);
    if (i >= module.types.len) return error.InvalidModule;
    const ft = &module.types[i];
    if (ft.params.len > 0) return null; // multi-value block params: unsupported
    if (ft.results.len > 255) return error.InvalidModule;
    return .{ .params = 0, .results = @intCast(ft.results.len) };
}

pub fn translateFunction(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    module: *const Module,
    local_idx: usize,
) !TFunc {
    const body = module.code[local_idx];
    const t_idx = module.function_types[local_idx];
    if (t_idx >= module.types.len) return error.InvalidModule;
    const ft = &module.types[t_idx];
    if (ft.results.len > 255) return error.InvalidModule;
    const total_funcs: u32 = module.imported_func_count + @as(u32, @intCast(module.function_types.len));

    var t: Translator = .{
        .gpa = gpa,
        .module = module,
        .sc = .{ .bytes = body.body },
        .n_locals = @intCast(ft.params.len + body.locals.len),
    };
    defer t.deinit();

    // The implicit function-level label.
    try t.ctrls.append(gpa, .{
        .kind = .block,
        .entry_height = 0,
        .br_arity = @intCast(ft.results.len),
        .result_arity = @intCast(ft.results.len),
        .entered_dead = false,
    });

    translation: while (t.ctrls.items.len > 0) {
        if (t.sc.remaining() == 0) return error.InvalidModule; // ran out before final end
        const op = try t.sc.readByte();

        // Uniform value ops first.
        if (simpleEffect(op)) |eff| {
            var imm: u64 = 0;
            switch (op) {
                0x28...0x3E => { // loads/stores: align + offset immediates
                    _ = try t.sc.readU32();
                    imm = try t.sc.readU32();
                },
                0x41 => imm = @as(u32, @bitCast(try t.sc.readI32())),
                0x42 => imm = @as(u64, @bitCast(try t.sc.readI64())),
                0x43 => {
                    const raw = try t.sc.readSlice(4);
                    imm = std.mem.readInt(u32, raw[0..4], .little);
                },
                0x44 => {
                    const raw = try t.sc.readSlice(8);
                    imm = std.mem.readInt(u64, raw[0..8], .little);
                },
                else => {},
            }
            if (!t.dead) {
                try t.effect(eff[0], eff[1]);
                _ = try t.emit(op, imm);
            }
            continue;
        }

        switch (op) {
            0x00 => { // unreachable
                if (!t.dead) {
                    _ = try t.emit(0x00, 0);
                    t.dead = true;
                }
            },
            0x01 => {}, // nop
            0x02, 0x03, 0x04 => { // block / loop / if
                const info = (try readBlockInfo(module, &t.sc)) orelse {
                    try t.bailUnsupported(op);
                    break :translation;
                };
                if (op == 0x04 and !t.dead) try t.effect(1, 0); // if pops its condition
                var ctrl: Ctrl = .{
                    .kind = switch (op) {
                        0x02 => .block,
                        0x03 => .loop,
                        else => .if_,
                    },
                    .entry_height = t.height,
                    .br_arity = if (op == 0x03) 0 else @intCast(info.results),
                    .result_arity = @intCast(info.results),
                    .entered_dead = t.dead,
                    .loop_start = @intCast(t.out.items.len),
                };
                if (op == 0x04 and !t.dead) {
                    ctrl.else_fixup = try t.emit(OP_BR_IF_Z, packBr(0, t.height, 0));
                }
                try t.ctrls.append(gpa, ctrl);
            },
            0x05 => { // else
                const cur = &t.ctrls.items[t.ctrls.items.len - 1];
                if (cur.kind != .if_) return error.InvalidModule;
                if (!t.dead) {
                    if (t.height != cur.entry_height + cur.result_arity) return error.InvalidModule;
                    // End of the then-branch: jump over the else to end.
                    const idx = try t.emit(0x0C, packBr(0, cur.entry_height, cur.result_arity));
                    try cur.fixups.append(gpa, .{ .tag = .instr, .index = idx });
                }
                if (cur.else_fixup) |ef| {
                    t.patch(.{ .tag = .instr, .index = ef }, @intCast(t.out.items.len));
                    cur.else_fixup = null;
                }
                t.height = cur.entry_height;
                t.dead = cur.entered_dead;
            },
            0x0B => { // end
                var cur = t.ctrls.pop() orelse return error.InvalidModule;
                defer cur.fixups.deinit(gpa);
                if (!t.dead and t.height != cur.entry_height + cur.result_arity) return error.InvalidModule;
                // An `if` without an else: the false path of its
                // br_if_z lands on this end, which both makes the end
                // reachable and requires zero arity (the two paths
                // would otherwise disagree on stack height).
                const has_false_path = cur.else_fixup != null;
                if (cur.else_fixup) |ef| {
                    if (cur.result_arity != 0) return error.InvalidModule;
                    t.patch(.{ .tag = .instr, .index = ef }, @intCast(t.out.items.len));
                }
                for (cur.fixups.items) |f| t.patch(f, @intCast(t.out.items.len));
                const end_reachable = !t.dead or
                    (cur.kind != .loop and (cur.fixups.items.len > 0 or has_false_path));
                t.dead = !end_reachable;
                t.height = cur.entry_height + cur.result_arity;
                if (t.ctrls.items.len == 0) {
                    _ = try t.emit(OP_RET, 0);
                    if (t.sc.remaining() != 0) return error.InvalidModule;
                }
            },
            0x0C => { // br
                const depth = try t.sc.readU32();
                if (!t.dead) {
                    if (try t.resolveBranch(depth)) |r| {
                        const idx = try t.emit(0x0C, r.imm);
                        if (r.ctrl.kind != .loop) try r.ctrl.fixups.append(gpa, .{ .tag = .instr, .index = idx });
                    } else {
                        _ = try t.emit(OP_RET, 0);
                    }
                    t.dead = true;
                }
            },
            0x0D => { // br_if
                const depth = try t.sc.readU32();
                if (!t.dead) {
                    try t.effect(1, 0); // condition
                    if (try t.resolveBranch(depth)) |r| {
                        const idx = try t.emit(0x0D, r.imm);
                        if (r.ctrl.kind != .loop) try r.ctrl.fixups.append(gpa, .{ .tag = .instr, .index = idx });
                    } else {
                        _ = try t.emit(0x0D, packBr(RET_TARGET, 0, 0));
                    }
                }
            },
            0x0E => { // br_table
                const n = try t.sc.readU32();
                if (n > t.sc.remaining()) return error.InvalidModule;
                if (!t.dead) try t.effect(1, 0); // index
                const base: u32 = @intCast(t.extras.items.len);
                var i: u32 = 0;
                while (i <= n) : (i += 1) { // n targets + default
                    const depth = try t.sc.readU32();
                    if (t.dead) continue;
                    if (try t.resolveBranch(depth)) |r| {
                        try t.extras.append(gpa, r.imm);
                        if (r.ctrl.kind != .loop) {
                            try r.ctrl.fixups.append(gpa, .{ .tag = .extra, .index = @intCast(t.extras.items.len - 1) });
                        }
                    } else {
                        try t.extras.append(gpa, packBr(RET_TARGET, 0, 0));
                    }
                }
                if (!t.dead) {
                    _ = try t.emit(0x0E, @as(u64, base) | (@as(u64, n) << 32));
                    t.dead = true;
                }
            },
            0x0F => { // return
                if (!t.dead) {
                    _ = try t.emit(OP_RET, 0);
                    t.dead = true;
                }
            },
            0x10 => { // call
                const callee = try t.sc.readU32();
                if (callee >= total_funcs) return error.InvalidModule;
                if (!t.dead) {
                    const cft = module.funcTypeOf(callee) orelse return error.InvalidModule;
                    try t.effect(@intCast(cft.params.len), @intCast(cft.results.len));
                    _ = try t.emit(0x10, callee);
                }
            },
            0x11 => { // call_indirect
                const type_idx = try t.sc.readU32();
                _ = try t.sc.readU32(); // table index (0 in wasm 1.0)
                if (type_idx >= module.types.len) return error.InvalidModule;
                if (!t.dead) {
                    const cft = &module.types[type_idx];
                    try t.effect(@intCast(cft.params.len + 1), @intCast(cft.results.len));
                    _ = try t.emit(0x11, type_idx);
                }
            },
            0x20, 0x21, 0x22 => { // local.get/set/tee
                const idx = try t.sc.readU32();
                if (idx >= t.n_locals) return error.InvalidModule;
                if (!t.dead) {
                    switch (op) {
                        0x20 => try t.effect(0, 1),
                        0x21 => try t.effect(1, 0),
                        else => try t.effect(1, 1),
                    }
                    _ = try t.emit(op, idx);
                }
            },
            0x23, 0x24 => { // global.get/set
                const idx = try t.sc.readU32();
                if (idx >= module.globals.len) return error.InvalidModule;
                if (!t.dead) {
                    try t.effect(if (op == 0x23) 0 else 1, if (op == 0x23) 1 else 0);
                    _ = try t.emit(op, idx);
                }
            },
            0x3F, 0x40 => { // memory.size / memory.grow
                _ = try t.sc.readByte(); // memory index
                if (!t.dead) {
                    try t.effect(if (op == 0x40) 1 else 0, 1);
                    _ = try t.emit(op, 0);
                }
            },
            0xFC => {
                const sub = try t.sc.readU32();
                switch (sub) {
                    0x00...0x07 => {
                        if (!t.dead) {
                            try t.effect(1, 1);
                            _ = try t.emit(@intCast(0x12 + sub), 0);
                        }
                    },
                    0x08 => { // memory.init
                        const data_idx = try t.sc.readU32();
                        _ = try t.sc.readByte(); // memory index
                        if (!t.dead) {
                            try t.effect(3, 0);
                            _ = try t.emit(0x1C, data_idx);
                        }
                    },
                    0x09 => { // data.drop
                        const data_idx = try t.sc.readU32();
                        if (!t.dead) {
                            _ = try t.emit(0x1D, data_idx);
                        }
                    },
                    0x0A => { // memory.copy
                        _ = try t.sc.readByte();
                        _ = try t.sc.readByte();
                        if (!t.dead) {
                            try t.effect(3, 0);
                            _ = try t.emit(0x1E, 0);
                        }
                    },
                    0x0B => { // memory.fill
                        _ = try t.sc.readByte();
                        if (!t.dead) {
                            try t.effect(3, 0);
                            _ = try t.emit(0x1F, 0);
                        }
                    },
                    else => {
                        try t.bailUnsupported(0xFC00 | (sub & 0xFF));
                        break :translation;
                    },
                }
            },
            else => {
                try t.bailUnsupported(op);
                break :translation;
            },
        }
    }

    const code = try arena.dupe(Instr, t.out.items);
    try computeBlockCosts(gpa, code, t.extras.items);
    return .{
        .code = code,
        .extras = try arena.dupe(u64, t.extras.items),
    };
}

/// Mark basic-block leaders and record each block's instruction
/// count, so the executor can charge fuel once per block. A leader
/// is the first instruction, any branch target, or the fall-through
/// of a conditional branch.
fn computeBlockCosts(gpa: std.mem.Allocator, code: []Instr, extras: []const u64) !void {
    if (code.len == 0) return;
    const leader = try gpa.alloc(bool, code.len);
    defer gpa.free(leader);
    @memset(leader, false);
    leader[0] = true;

    for (code, 0..) |in, i| {
        switch (in.op) {
            0x0C => { // br (never targets the function label — that compiles to OP_RET)
                const tgt = brTarget(in.imm);
                if (tgt != RET_TARGET) leader[tgt] = true;
            },
            0x0D, OP_BR_IF_Z => { // conditional: target and fall-through
                const tgt = brTarget(in.imm);
                if (tgt != RET_TARGET) leader[tgt] = true;
                if (i + 1 < code.len) leader[i + 1] = true;
            },
            0x0E => { // br_table: every entry in its group
                const base: u32 = @truncate(in.imm);
                const n: u32 = @truncate(in.imm >> 32);
                for (extras[base .. base + n + 1]) |e| {
                    const tgt = brTarget(e);
                    if (tgt != RET_TARGET) leader[tgt] = true;
                }
            },
            else => {},
        }
    }

    // Walk backwards so each leader picks up the run length to the
    // next one.
    var run: u32 = 0;
    var i: usize = code.len;
    while (i > 0) {
        i -= 1;
        run += 1;
        if (leader[i]) {
            code[i].block_cost = run;
            run = 0;
        }
    }
}

/// Translate every local function of `module` into `module.code_ir`.
/// Called by `decode` once the sections are parsed.
pub fn translateModule(gpa: std.mem.Allocator, arena: std.mem.Allocator, module: *Module) !void {
    const tfuncs = try arena.alloc(TFunc, module.code.len);
    for (tfuncs, 0..) |*tf, i| {
        tf.* = try translateFunction(gpa, arena, module, i);
    }
    module.code_ir = tfuncs;
}

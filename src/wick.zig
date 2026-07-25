//! wick — a small, dependency-free WebAssembly interpreter for
//! embedding plugin systems in Zig applications.
//!
//! wick executes wasm 1.0 core modules by direct interpretation: no
//! JIT, no codegen, no libc, no OS assumptions beyond an allocator.
//! It exists for hosts that want to run third-party code with strict
//! control over what that code can touch (host imports are the only
//! doorway) and how much it can consume (memory ceilings, call-depth
//! caps, and instruction-fuel metering).
//!
//! The `interpreter` namespace is the stable core; `bind` is the
//! ergonomic layer for declaring host functions with native Zig
//! signatures.
//!
//! Quick start:
//!
//!   const wick = @import("wick");
//!
//!   var module = try wick.decode(allocator, wasm_bytes);
//!   defer module.deinit();
//!
//!   const imports = [_]wick.HostImport{
//!       .{ .module_name = "env", .field_name = "log", .func = wick.bind(Host, Host.log) },
//!   };
//!   var instance = try wick.instantiate(allocator, &module, &imports, &host);
//!   defer instance.deinit();
//!
//!   const fn_idx = module.findExport("run", .func) orelse return error.NoEntry;
//!   var results: [1]u64 = undefined;
//!   _ = try wick.invoke(&instance, fn_idx, &.{}, &results);

const interp = @import("interpreter.zig");

pub const interpreter = interp;
pub const bindings = @import("bindings.zig");
pub const guest = @import("guest.zig");

// ---------------------------------------------------------------------------
// Stable core API
// ---------------------------------------------------------------------------

pub const Error = interp.Error;
pub const PAGE_SIZE = interp.PAGE_SIZE;
pub const DEFAULT_MAX_PAGES = interp.DEFAULT_MAX_PAGES;

pub const ValueType = interp.ValueType;
pub const FuncType = interp.FuncType;
pub const ImportKind = interp.ImportKind;
pub const Import = interp.Import;
pub const MemoryLimits = interp.MemoryLimits;
pub const TableLimits = interp.TableLimits;
pub const Global = interp.Global;
pub const ExportKind = interp.ExportKind;
pub const Export = interp.Export;
pub const FunctionBody = interp.FunctionBody;
pub const DataSegment = interp.DataSegment;
pub const ElementSegment = interp.ElementSegment;
pub const Module = interp.Module;
pub const Cursor = interp.Cursor;

pub const HostFn = interp.HostFn;
pub const HostImport = interp.HostImport;
pub const Instance = interp.Instance;
pub const Limits = interp.Limits;

pub const decode = interp.decode;
pub const instantiate = interp.instantiate;
pub const instantiateWithLimits = interp.instantiateWithLimits;
pub const invoke = interp.invoke;

// ---------------------------------------------------------------------------
// Typed host bindings
// ---------------------------------------------------------------------------

pub const bind = bindings.bind;

// ---------------------------------------------------------------------------
// Typed guest calls
// ---------------------------------------------------------------------------

pub const Func = guest.Func;
pub const Plugin = guest.Plugin;
pub const GuestAllocator = guest.Allocator;

test {
    _ = interpreter;
    _ = bindings;
    _ = guest;
}

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const wick_mod = b.addModule("wick", .{
        .root_source_file = b.path("src/wick.zig"),
        .target = target,
        .optimize = optimize,
    });

    const unit_tests = b.addTest(.{
        .root_module = wick_mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_unit_tests.step);

    // Benchmarks always build ReleaseFast: the numbers exist to track
    // interpreter speed, not debug-build speed.
    const wick_fast = b.createModule(.{
        .root_source_file = b.path("src/wick.zig"),
        .target = target,
        .optimize = .ReleaseFast,
    });
    const bench_mod = b.createModule(.{
        .root_source_file = b.path("src/bench.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "wick", .module = wick_fast }},
    });
    const bench_exe = b.addExecutable(.{
        .name = "wick-bench",
        .root_module = bench_mod,
    });
    const run_bench = b.addRunArtifact(bench_exe);
    const bench_step = b.step("bench", "Run the benchmark suite (ReleaseFast)");
    bench_step.dependOn(&run_bench.step);

    // The bench modules' hand-assembled wasm is itself guarded by tests.
    const bench_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "wick", .module = wick_mod }},
        }),
    });
    test_step.dependOn(&b.addRunArtifact(bench_tests).step);

    // Fuzzing: `zig build fuzz` runs one smoke pass over the corpus;
    // `zig build fuzz --fuzz` runs the actual coverage-guided fuzzer.
    const fuzz_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/fuzz.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "wick", .module = wick_mod }},
        }),
    });
    const run_fuzz = b.addRunArtifact(fuzz_tests);
    const fuzz_step = b.step("fuzz", "Run fuzz targets (add --fuzz for coverage-guided fuzzing)");
    fuzz_step.dependOn(&run_fuzz.step);

    // Spec suite: `scripts/fetch-spec-tests.sh` populates spec-tests/,
    // then `zig build spec` runs the scoreboard.
    const spec_mod = b.createModule(.{
        .root_source_file = b.path("src/spec.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "wick", .module = wick_mod }},
    });
    const spec_exe = b.addExecutable(.{
        .name = "wick-spec",
        .root_module = spec_mod,
    });
    const run_spec = b.addRunArtifact(spec_exe);
    if (b.args) |args| run_spec.addArgs(args);
    run_spec.setCwd(b.path("."));
    const spec_step = b.step("spec", "Run the wasm spec test suite (needs spec-tests/, see scripts/)");
    spec_step.dependOn(&run_spec.step);
}

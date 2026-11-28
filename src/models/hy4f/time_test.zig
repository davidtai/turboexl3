//! Hy4-flash kernel timing, MUL1 against MCG (TURBOEXL3_GPU=1 TURBOEXL3_HY4F_TIME=1, else skipped). Steering only: it
//! asserts nothing; only the standard ABBA decides. The coordinator's order of 2026-11-27 (the decode-gap lane): every
//! turboexl3 family the turboderp repack changed, timed against the code it replaces, at Hy4's shapes, under the quant
//! plugin's served configuration (turboexl3_hy4f `open`: form 9 at 4 output tiles, the chain at 2, the routed GEMVs'
//! 32-bit tile index, the lean chunks on the matrix units, the routed prompt GEMMs' 32-bit offsets, pg2's Hy4 tiles with
//! split K).
//! - dense: `root.linear` at every Hy4 trunk shape, one forward's count of each (q_a 42, q_b 12 + 30, kv_a 42,
//!   linear_gate 12 + 30, o_proj 12 + 30, the 3072 -> 1536 latent down and shared gate / up 123, the 1536 -> 3072 latent
//!   up and shared down 82; layer 0's dense MLP and the head at K4 in both packs), each copy its own trellis in device
//!   memory (a forward's weights stream from DRAM as a verify's do), x bf16, at rows 1, 6 (the DFly2 verify), 3125 and
//!   3584 (the prompt's tail and chunk; there the first `pf_copies` copies). Arms (TURBOEXL3_HY4F_TIME_ARMS): mcg4
//!   (control-37's 2.08bpw pack: MCG, trunk K4), mul1_6 (CONTROL-T1's sc_2.00bpw pack: MUL1, trunk K6), and the crosses
//!   mul1_4 and mcg6 (the codebook apart from the rate).
//! - routed: `root.moeSwiglu` at 512 experts of 1536 x 1536, top-16, limit 10 `silu_out`, K2 in both packs (the same
//!   trellis words decoded under each codebook), over 41 layers' calls cycling `banks` device banks, x bf16. Routing from
//!   real calls when TURBOEXL3_HY4F_ROUTES names hy4f's HY4F_ROUTE_DUMP folder (verify<n>-l<L>.u32 [6, 16]: rows 1 and
//!   6; prompt<n>-r<rows>-l<L>.u32: the prompt's 3584 and 3125 rows), else a seeded routing (`routing=synthetic`). Arms
//!   mcg2 and mul1_2 (the served texts: MUL1 on the subnormal byte sums, `Config.decode_t1s`).
//! Per (family, arm, rows): `batch_us` = one evaluation of every copy's call, divided by the calls (the GPU overlaps
//! independent launches: a throughput bound), and `serial_us` = the median of each call evaluated alone (as hy4f's
//! HY4F_PROFILE stages run, the evaluation floor `floor_us` included and printed), min over `rounds`; the call's bytes
//! (trellis words, suh and svh; routed: the call's distinct experts' three matrices), its FLOPs, the floor at 530 GB/s or
//! 61 TFLOPS, which binds, and the achieved GB/s and share of the floor at `batch_us`. Lines: TURBOEXL3_HY4F_TIME,
//! TURBOEXL3_HY4F_TIME_FLOOR, TURBOEXL3_HY4F_TIME_ROUTES. TURBOEXL3_HY4F_TIME_ROWS, _FAMILIES (dense, routed) narrow.
const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const support = @import("../../core/test_support.zig");
const G = support.Graph;
const format = @import("../../core/format.zig");
const root = @import("../../root.zig");
const config = @import("../../core/config.zig");
const prefill = @import("../../core/prefill.zig");

const testing = std.testing;

const width: u32 = 1536;
const experts: u32 = 512;
const top_k: u32 = 16;
const limit: u32 = 10;
/// M5 Max (eigen): streaming bandwidth and the matrix units' f16 rate the lane's floors use
const bw_gbs: f64 = 530;
const tflops: f64 = 61;
const rounds: usize = 5;
/// prompt rows: copies a family's chain takes (the rest are the decode rows' count)
const pf_copies: u32 = 4;

const Shape = struct { name: []const u8, in: u32, out: u32, copies: u32, fixed_k: u32 = 0 };
const shapes = [_]Shape{
    .{ .name = "q_a", .in = 3072, .out = 1024, .copies = 42 },
    .{ .name = "q_b.indexed", .in = 1024, .out = 8192, .copies = 12 },
    .{ .name = "q_b.sliding", .in = 1024, .out = 16384, .copies = 30 },
    .{ .name = "kv_a", .in = 3072, .out = 640, .copies = 42 },
    .{ .name = "linear_gate.indexed", .in = 3072, .out = 8192, .copies = 12 },
    .{ .name = "linear_gate.sliding", .in = 3072, .out = 16384, .copies = 30 },
    .{ .name = "o_proj.indexed", .in = 8192, .out = 3072, .copies = 12 },
    .{ .name = "o_proj.sliding", .in = 16384, .out = 3072, .copies = 30 },
    .{ .name = "latent_down+shared_gate_up", .in = 3072, .out = 1536, .copies = 123 },
    .{ .name = "latent_up+shared_down", .in = 1536, .out = 3072, .copies = 82 },
    .{ .name = "dense.gate_up", .in = 3072, .out = 13824, .copies = 2, .fixed_k = 4 },
    .{ .name = "dense.down", .in = 13824, .out = 3072, .copies = 1, .fixed_k = 4 },
    .{ .name = "lm_head", .in = 3072, .out = 120832, .copies = 1, .fixed_k = 4 },
};

const Arm = struct { name: []const u8, dec: format.Decode, k: u32, t1s: u8 = 0 };
const arms = [_]Arm{
    .{ .name = "mcg4", .dec = .mcg, .k = 4 },
    .{ .name = "mul1_6", .dec = .mul1, .k = 6 },
    .{ .name = "mul1_4", .dec = .mul1, .k = 4 },
    .{ .name = "mcg6", .dec = .mcg, .k = 6 },
};

extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;
extern "c" fn fread(ptr: *anyopaque, size: usize, n: usize, f: *anyopaque) usize;
extern "c" fn fclose(f: *anyopaque) c_int;

fn ci(x: anytype) c_int {
    return @intCast(x);
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn envList(name: [*:0]const u8, default: []const u32, buf: []u32) []const u32 {
    const v = std.c.getenv(name) orelse return default;
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, std.mem.span(v), ',');
    while (it.next()) |tok| {
        if (n == buf.len) break;
        buf[n] = std.fmt.parseInt(u32, std.mem.trim(u8, tok, " "), 10) catch continue;
        n += 1;
    }
    return if (n == 0) default else buf[0..n];
}

/// Whether the comma list in env `name` holds `word` (unset: every word)
fn envNames(name: [*:0]const u8, word: []const u8) bool {
    const v = std.c.getenv(name) orelse return true;
    var it = std.mem.splitScalar(u8, std.mem.span(v), ',');
    while (it.next()) |tok| if (std.mem.eql(u8, std.mem.trim(u8, tok, " "), word)) return true;
    return false;
}

/// `words` u16 from `pool` starting at `off` (wrapping), into `out`
fn fillFrom(pool: []const u16, off0: usize, out: []u16) void {
    var off = off0 % pool.len;
    var done: usize = 0;
    while (done < out.len) {
        const take = @min(out.len - done, pool.len - off);
        @memcpy(out[done..][0..take], pool[off..][0..take]);
        done += take;
        off = 0;
    }
}

fn scales(a: std.mem.Allocator, rnd: std.Random, n: usize, div: f32) ![]u16 {
    const v = try a.alloc(u16, n);
    for (v) |*x| x.* = format.f32ToF16Bits((0.5 + rnd.float(f32)) / div);
    return v;
}

fn projOf(g: *G, a: std.mem.Allocator, rnd: std.Random, pool: []const u16, off: usize, in: u32, out: u32, n: u32) !root.Proj {
    const tw = try a.alloc(u16, @as(usize, in / 16) * @as(usize, out / 16) * @as(usize, n));
    defer a.free(tw);
    fillFrom(pool, off, tw);
    const su = try scales(a, rnd, in, 1);
    defer a.free(su);
    const sv = try scales(a, rnd, out, @sqrt(@as(f32, @floatFromInt(in))));
    defer a.free(sv);
    const p: root.Proj = .{
        .trellis = try g.hostArray(std.mem.sliceAsBytes(tw), &.{ ci(in / 16), ci(out / 16), ci(n) }, .int16),
        .suh = try g.hostArray(std.mem.sliceAsBytes(su), &.{ci(in)}, .float16),
        .svh = try g.hostArray(std.mem.sliceAsBytes(sv), &.{ci(out)}, .float16),
    };
    try g.evalAll(&.{ p.trellis, p.suh, p.svh });
    return p;
}

const Times = struct { batch_us: f64, serial_us: f64 };

/// One family's calls: `batch_us` (all of them in one evaluation, per call) and `serial_us` (each alone, the median),
/// min over `rounds` after one warm round. `build(i)` makes call i's output in `g`.
fn timeCalls(g: *G, a: std.mem.Allocator, n: usize, ctx: anytype, comptime build: fn (@TypeOf(ctx), *G, usize) anyerror!mlx.mlx_array) !Times {
    var best_batch: f64 = std.math.inf(f64);
    var best_serial: f64 = std.math.inf(f64);
    const each = try a.alloc(f64, n);
    defer a.free(each);
    const outs = try a.alloc(mlx.mlx_array, n);
    defer a.free(outs);
    for (0..rounds + 1) |round| {
        {
            const m = g.mark();
            defer g.resetTo(m);
            for (0..n) |i| outs[i] = try build(ctx, g, i);
            const t0 = nowNs();
            try g.evalAll(outs);
            const us = @as(f64, @floatFromInt(nowNs() - t0)) / 1e3 / @as(f64, @floatFromInt(n));
            if (round > 0) best_batch = @min(best_batch, us);
        }
        for (0..n) |i| {
            const m = g.mark();
            defer g.resetTo(m);
            const y = try build(ctx, g, i);
            const t0 = nowNs();
            try g.evalAll(&.{y});
            each[i] = @as(f64, @floatFromInt(nowNs() - t0)) / 1e3;
        }
        std.mem.sort(f64, each, {}, std.sort.asc(f64));
        if (round > 0) best_serial = @min(best_serial, each[n / 2]);
    }
    return .{ .batch_us = best_batch, .serial_us = best_serial };
}

/// The evaluation floor: one tiny op evaluated alone, the median of 64
fn floorUs(g: *G, s: mlx.mlx_stream) !f64 {
    var v: [64]f64 = undefined;
    const m = g.mark();
    defer g.resetTo(m);
    _ = s;
    const one = [_]f32{1};
    const x = try g.hostArray(std.mem.sliceAsBytes(&one), &.{1}, .float32);
    try g.evalAll(&.{x});
    for (&v) |*t| {
        const mm = g.mark();
        defer g.resetTo(mm);
        const yy = try g.astype(x, .bfloat16);
        const t0 = nowNs();
        try g.evalAll(&.{yy});
        t.* = @as(f64, @floatFromInt(nowNs() - t0)) / 1e3;
    }
    std.mem.sort(f64, &v, {}, std.sort.asc(f64));
    return v[32];
}

fn report(family: []const u8, arm: []const u8, k: u32, rows: u32, calls: usize, t: Times, bytes: f64, flops: f64, floor_us: f64, extra: []const u8) void {
    const mem_us = bytes / (bw_gbs * 1e3);
    const fl_us = flops / (tflops * 1e6);
    const fl = @max(mem_us, fl_us);
    std.debug.print("TURBOEXL3_HY4F_TIME family={s} arm={s} K={d} rows={d} calls={d} batch_us={d:.2} serial_us={d:.2} serial_net_us={d:.2} bytes={d:.0} flops={d:.0} floor_us={d:.2} binds={s} achieved_gbs={d:.1} of_floor={d:.2}{s}\n", .{
        family, arm, k, rows, calls, t.batch_us, t.serial_us, t.serial_us - floor_us, bytes, flops, fl, if (mem_us >= fl_us) "memory" else "compute", bytes / (t.batch_us * 1e3), fl / t.batch_us, extra,
    });
}

const DenseCtx = struct { s: mlx.mlx_stream, x: mlx.mlx_array, ps: []const root.Proj, dec: format.Decode };

fn denseCall(c: DenseCtx, g: *G, i: usize) anyerror!mlx.mlx_array {
    const p = c.ps[i];
    return g.adopt(try root.linear(c.s, c.x, p.trellis, p.suh, p.svh, c.dec));
}

fn served(base: config.Config) config.Config {
    var cfg = base;
    cfg.decode_bt9 = 4;
    cfg.chain_bt = 2;
    cfg.decode_iop = true;
    cfg.dense_mma = true;
    cfg.pf_occ = 1;
    return cfg;
}

test "turboexl3 gpu hy4f time: MUL1 against MCG at every Hy4 trunk shape and the routed experts, rows 1, 6, 3125 and 3584, under the quant plugin's served configuration (TURBOEXL3_HY4F_TIME=1; steering only)" {
    _ = std.c.getenv("TURBOEXL3_GPU") orelse return error.SkipZigTest;
    _ = std.c.getenv("TURBOEXL3_HY4F_TIME") orelse return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const a = std.heap.page_allocator;
    var g = try G.init(a, s);
    defer g.deinit();
    defer _ = mlx.mlx_clear_cache();
    const base = config.get().*;
    defer {
        config.configure(base) catch unreachable;
        root.hy4f_pg2.unserve();
        root.releaseEngines();
    }
    try config.configure(served(base));
    root.hy4f_pg2.serve(true);
    var prng = std.Random.DefaultPrng.init(0x7E4F);
    const rnd = prng.random();
    // a pool of random words each trellis copies from (every pattern a codeword; the timing does not depend on them)
    const pool = try a.alloc(u16, 64 << 20);
    defer a.free(pool);
    rnd.bytes(std.mem.sliceAsBytes(pool));
    const floor_us = try floorUs(&g, s);
    std.debug.print("TURBOEXL3_HY4F_TIME_FLOOR eval_floor_us={d:.2} cfg=served(decode_bt9 4, chain_bt 2, decode_iop, dense_mma, pf_occ 1, pg2 split K) nax={}\n", .{ floor_us, config.get().nax });
    var rbuf: [8]u32 = undefined;
    const rows_l = envList("TURBOEXL3_HY4F_TIME_ROWS", &.{ 1, 6, 3125, 3584 }, &rbuf);
    if (envNames("TURBOEXL3_HY4F_TIME_FAMILIES", "dense")) try timeDense(&g, a, s, rnd, pool, rows_l, floor_us);
    if (envNames("TURBOEXL3_HY4F_TIME_FAMILIES", "routed")) try timeRouted(&g, a, s, rnd, pool, rows_l, floor_us, base);
}

fn timeDense(g: *G, a: std.mem.Allocator, s: mlx.mlx_stream, rnd: std.Random, pool: []const u16, rows_l: []const u32, floor_us: f64) !void {
    for (arms) |arm| {
        if (!envNames("TURBOEXL3_HY4F_TIME_ARMS", arm.name)) continue;
        for (shapes) |sh| {
            if (!envNames("TURBOEXL3_HY4F_TIME_SHAPES", sh.name)) continue;
            root.releaseEngines();
            defer _ = mlx.mlx_clear_cache();
            const k = if (sh.fixed_k != 0) sh.fixed_k else arm.k;
            const n = 16 * k;
            const m = g.mark();
            defer g.resetTo(m);
            const ps = try a.alloc(root.Proj, sh.copies);
            defer a.free(ps);
            for (ps, 0..) |*p, i| p.* = try projOf(g, a, rnd, pool, i * 1_000_003 + @as(usize, sh.in * 7 + sh.out), sh.in, sh.out, n);
            const tbytes: f64 = @floatFromInt(@as(u64, sh.in / 16) * @as(u64, sh.out / 16) * @as(u64, n) * 2 + 2 * @as(u64, sh.in + sh.out));
            for (rows_l) |rows| {
                const rm = g.mark();
                defer g.resetTo(rm);
                const calls: usize = if (rows > 64) @min(sh.copies, pf_copies) else sh.copies;
                const xh = try a.alloc(f32, @as(usize, rows) * @as(usize, sh.in));
                defer a.free(xh);
                for (xh) |*v| v.* = rnd.floatNorm(f32);
                const x = try g.astype(try g.hostArray(std.mem.sliceAsBytes(xh), &.{ 1, ci(rows), ci(sh.in) }, .float32), .bfloat16);
                try g.evalAll(&.{x});
                const t = try timeCalls(g, a, calls, DenseCtx{ .s = s, .x = x, .ps = ps[0..calls], .dec = arm.dec }, denseCall);
                const io: f64 = @floatFromInt(@as(u64, rows) * @as(u64, sh.in + sh.out) * 2);
                report(sh.name, arm.name, k, rows, calls, t, tbytes + io, 2.0 * @as(f64, @floatFromInt(rows)) * @as(f64, @floatFromInt(sh.in)) * @as(f64, @floatFromInt(sh.out)), floor_us, "");
            }
        }
    }
}

const RoutedCtx = struct { s: mlx.mlx_stream, x: mlx.mlx_array, banks: []const root.Bank, inds: []const mlx.mlx_array, sc: mlx.mlx_array, dec: format.Decode };

/// The routed arms: the served texts under each codebook, and MUL1 with the prefill GEMMs' subnormal byte sums
/// (`Config.pf_t1s` 1 and 2; prompt rows only, so their decode rows are mul1_2's)
const routed_arms = [_]Arm{
    .{ .name = "mcg2", .dec = .mcg, .k = 2 },
    .{ .name = "mul1_2", .dec = .mul1, .k = 2 },
    .{ .name = "mul1_2s1", .dec = .mul1, .k = 2, .t1s = 1 },
    .{ .name = "mul1_2s2", .dec = .mul1, .k = 2, .t1s = 2 },
};

/// The prefill chain's stages, cumulatively (TURBOEXL3_HY4F_TIME_PF_STAGES): a call's arrays through stage `stage` (1 route,
/// 2 the prepare, 3 gate|up, 4 mid, 5 down, 6 finish) on `pf`, every array adopted by `g`
const stage_names = [_][]const u8{ "route", "prep", "gate_up", "mid", "down", "finish" };
const StageCtx = struct { s: mlx.mlx_stream, pf: *prefill.Prefill, x: mlx.mlx_array, banks: []const root.Bank, inds: []const mlx.mlx_array, sc: mlx.mlx_array, rows: u32, stage: usize };

fn stageCall(c: StageCtx, g: *G, i: usize) anyerror!mlx.mlx_array {
    const bank = c.banks[i % c.banks.len];
    const ops: prefill.Operands = .{ .gate_t = bank.gate.trellis, .gate_suh = bank.gate.suh, .gate_svh = bank.gate.svh, .up_t = bank.up.trellis, .up_suh = bank.up.suh, .up_svh = bank.up.svh, .down_t = bank.down.trellis, .down_suh = bank.down.suh, .down_svh = bank.down.svh };
    const S: u32 = c.rows * top_k;
    const inds = try g.reshape(c.inds[i], &.{ci(S)});
    const rt = try c.pf.routeT128(c.s, inds, S);
    for ([_]mlx.mlx_array{ rt.order, rt.tiles, rt.tiles128, rt.xbase }) |r| _ = try g.adopt(r);
    if (c.stage == 1) return g.concat(&.{ try g.astype(rt.order, .float32), try g.astype(try g.reshape(rt.tiles, &.{-1}), .float32), try g.astype(try g.reshape(rt.tiles128, &.{-1}), .float32), try g.astype(rt.xbase, .float32) }, 0);
    const x2 = try g.reshape(c.x, &.{ ci(c.rows), ci(width) });
    const po = try c.pf.prep(c.s, x2, inds, rt.order, ops, S);
    for (po) |p| _ = try g.adopt(p);
    if (c.stage == 2) return lastOf(g, &.{ po[0], po[1], po[3], po[4] });
    const zgu = try c.pf.gemmGUT128(c.s, rt, po[0], po[1], po[3], po[4], ops, S);
    for (zgu.m[0..zgu.n]) |m| _ = try g.adopt(m);
    for (zgu.t[0..zgu.n]) |t| _ = try g.adopt(t);
    if (c.stage == 3) return lastOf(g, &.{ zgu.m[0], zgu.m[1], zgu.t[0], zgu.t[1] });
    const xd = try c.pf.midT128(c.s, zgu, rt, inds, ops, S);
    for (xd) |p| _ = try g.adopt(p);
    if (c.stage == 4) return lastOf(g, &.{ xd[0], xd[1] });
    const zd = try c.pf.gemmDT128(c.s, rt, xd[0], xd[1], ops, S);
    for (zd.m[0..zd.n]) |m| _ = try g.adopt(m);
    for (zd.t[0..zd.n]) |t| _ = try g.adopt(t);
    if (c.stage == 5) return lastOf(g, &.{ zd.m[0], zd.t[0] });
    const sc = try g.reshape(c.sc, &.{ci(S)});
    return g.adopt(try c.pf.finishT128(c.s, zd, rt.xbase, inds, po[2], sc, ops, c.rows, .bfloat16));
}

/// One array that depends on every one of `xs` (each one's first element, summed), so evaluating it runs each launch
fn lastOf(g: *G, xs: []const mlx.mlx_array) !mlx.mlx_array {
    var acc: ?mlx.mlx_array = null;
    for (xs) |x| {
        const one = try g.astype(try g.slice(try g.reshape(x, &.{-1}), &.{0}, &.{1}, &.{1}), .float32);
        acc = if (acc) |a| try g.add(a, one) else one;
    }
    return acc.?;
}

fn routedCall(c: RoutedCtx, g: *G, i: usize) anyerror!mlx.mlx_array {
    return g.adopt(try root.moeSwiglu(c.s, c.x, c.banks[i % c.banks.len], c.inds[i], c.sc, c.dec, limit, .silu_out));
}

/// Layer `l`'s picks for a `rows`-row call: from `<dir>/<file>` (`rows_in` rows of 16; the first `rows` taken), else seeded.
fn picksOf(a: std.mem.Allocator, rnd: std.Random, dir: ?[]const u8, comptime fmt: []const u8, args: anytype, rows_in: u32, rows: u32, real: *bool) ![]u32 {
    const out = try a.alloc(u32, @as(usize, rows) * @as(usize, top_k));
    if (dir) |d| blk: {
        var nb: [512]u8 = undefined;
        const head = std.fmt.bufPrint(&nb, "{s}/", .{d}) catch break :blk;
        const tail = std.fmt.bufPrint(nb[head.len..], fmt ++ "\x00", args) catch break :blk;
        const path: [*:0]const u8 = @ptrCast(&nb);
        _ = tail;
        const f = fopen(path, "rb") orelse break :blk;
        defer _ = fclose(f);
        const want = @as(usize, rows_in) * @as(usize, top_k);
        const buf = try a.alloc(u32, want);
        defer a.free(buf);
        if (fread(buf.ptr, @sizeOf(u32), want, f) != want) break :blk;
        @memcpy(out, buf[0..out.len]);
        for (out) |e| if (e >= experts) break :blk;
        return out;
    }
    real.* = false;
    for (0..rows) |r| {
        const sl = out[r * top_k ..][0..top_k];
        for (sl, 0..) |*e, i| while (true) {
            e.* = rnd.uintLessThan(u32, experts);
            if (std.mem.indexOfScalar(u32, sl[0..i], e.*) == null) break;
        };
    }
    return out;
}

fn distinct(picks: []const u32) usize {
    var seen: [experts]bool = @splat(false);
    var d: usize = 0;
    for (picks) |e| if (!seen[e]) {
        seen[e] = true;
        d += 1;
    };
    return d;
}

fn timeRouted(g: *G, a: std.mem.Allocator, s: mlx.mlx_stream, rnd: std.Random, pool: []const u16, rows_l: []const u32, floor_us: f64, base: config.Config) !void {
    const k: u32 = 2;
    const n = 16 * k;
    var bbuf: [1]u32 = undefined;
    const nbanks = envList("TURBOEXL3_HY4F_TIME_BANKS", &.{4}, &bbuf)[0];
    const dir: ?[]const u8 = if (std.c.getenv("TURBOEXL3_HY4F_ROUTES")) |p| std.mem.span(p) else null;
    var vbuf: [1]u32 = undefined;
    const verify_n = envList("TURBOEXL3_HY4F_TIME_VERIFY", &.{96}, &vbuf)[0];
    var pbuf: [2]u32 = undefined;
    // the prompt forwards the dump numbered: the 3584-row chunk and the 3125-row tail (HY4F_ROUTE_DUMP's order)
    const prompt_n = envList("TURBOEXL3_HY4F_TIME_PROMPT", &.{ 2, 6 }, &pbuf);
    const m = g.mark();
    defer g.resetTo(m);
    const banks = try a.alloc(root.Bank, nbanks);
    defer a.free(banks);
    const per = @as(usize, experts) * @as(usize, width / 16) * @as(usize, width / 16) * @as(usize, n);
    const tw = try a.alloc(u16, per);
    defer a.free(tw);
    for (banks, 0..) |*b, bi| {
        var parts: [3]root.Proj = undefined;
        for (&parts, 0..) |*p, j| {
            fillFrom(pool, bi * 3_000_017 + j * 1_000_003, tw);
            const su = try scales(a, rnd, @as(usize, experts) * @as(usize, width), 1);
            defer a.free(su);
            const sv = try scales(a, rnd, @as(usize, experts) * @as(usize, width), @sqrt(@as(f32, @floatFromInt(width))));
            defer a.free(sv);
            p.* = .{
                .trellis = try g.hostArray(std.mem.sliceAsBytes(tw), &.{ ci(experts), ci(width / 16), ci(width / 16), ci(n) }, .uint16),
                .suh = try g.hostArray(std.mem.sliceAsBytes(su), &.{ ci(experts), ci(width) }, .float16),
                .svh = try g.hostArray(std.mem.sliceAsBytes(sv), &.{ ci(experts), ci(width) }, .float16),
            };
            try g.evalAll(&.{ p.trellis, p.suh, p.svh });
        }
        b.* = .{ .gate = parts[0], .up = parts[1], .down = parts[2] };
    }
    const expert_bytes: f64 = @floatFromInt(3 * (@as(u64, width / 16) * @as(u64, width / 16) * @as(u64, n) * 2 + 2 * 2 * @as(u64, width)));
    for (rows_l) |rows| {
        const rm = g.mark();
        defer g.resetTo(rm);
        const layers: u32 = if (rows > 64) pf_copies else 41;
        var real = true;
        const inds = try a.alloc(mlx.mlx_array, layers);
        defer a.free(inds);
        var dsum: usize = 0;
        for (0..layers) |li| {
            const l: u32 = @intCast(li + 1);
            const pk = if (rows <= 6)
                try picksOf(a, rnd, dir, "verify{d}-l{d}.u32", .{ verify_n, l }, 6, rows, &real)
            else
                try picksOf(a, rnd, dir, "prompt{d}-r{d}-l{d}.u32", .{ if (rows == 3125) prompt_n[prompt_n.len - 1] else prompt_n[0], rows, l }, rows, rows, &real);
            defer a.free(pk);
            dsum += distinct(pk);
            inds[li] = try g.hostArray(std.mem.sliceAsBytes(pk), &.{ 1, ci(rows), ci(top_k) }, .uint32);
        }
        const xh = try a.alloc(f32, @as(usize, rows) * @as(usize, width));
        defer a.free(xh);
        for (xh) |*v| v.* = rnd.floatNorm(f32);
        const x = try g.astype(try g.hostArray(std.mem.sliceAsBytes(xh), &.{ 1, ci(rows), ci(width) }, .float32), .bfloat16);
        const sch = try a.alloc(f32, @as(usize, rows) * @as(usize, top_k));
        defer a.free(sch);
        for (sch) |*v| v.* = 3.998 / 16.0;
        const sc = try g.astype(try g.hostArray(std.mem.sliceAsBytes(sch), &.{ 1, ci(rows), ci(top_k) }, .float32), .bfloat16);
        try g.evalAll(inds);
        try g.evalAll(&.{ x, sc });
        const dmean = @as(f64, @floatFromInt(dsum)) / @as(f64, @floatFromInt(layers));
        std.debug.print("TURBOEXL3_HY4F_TIME_ROUTES rows={d} layers={d} routing={s} distinct_mean={d:.2}\n", .{ rows, layers, if (real) "real" else "synthetic", dmean });
        for (routed_arms) |arm| {
            if (!envNames("TURBOEXL3_HY4F_TIME_ARMS", arm.name)) continue;
            // t1s acts at prompt rows only: at decode rows its arms are mul1_2's
            if (arm.t1s != 0 and rows <= 64) continue;
            root.releaseEngines();
            var cfg = served(base);
            cfg.pf_t1s = arm.t1s;
            try config.configure(cfg);
            defer config.configure(served(base)) catch unreachable;
            const t = try timeCalls(g, a, layers, RoutedCtx{ .s = s, .x = x, .banks = banks, .inds = inds, .sc = sc, .dec = arm.dec }, routedCall);
            var eb: [64]u8 = undefined;
            const extra = std.fmt.bufPrint(&eb, " distinct_mean={d:.2} routing={s}", .{ dmean, if (real) "real" else "synthetic" }) catch "";
            const wf: f64 = @floatFromInt(width);
            report("routed", arm.name, k, rows, layers, t, dmean * expert_bytes, 2.0 * 3.0 * @as(f64, @floatFromInt(rows * top_k)) * wf * wf, floor_us, extra);
            // the served engine's chain stage by stage and its GEMM probes (`prefill.Options.probe`: 1 no trellis read or
            // decode, 4 no A loads, 8 no B loads; outputs wrong), the same calls evaluated together (batch, per call)
            if (rows > 64 and arm.dec.codebook == .mul1 and std.c.getenv("TURBOEXL3_HY4F_TIME_PF_STAGES") != null) {
                const geo: prefill.Geometry = .{ .hidden = width, .inter = width, .topk = top_k, .experts = experts, .rate = format.Rate.fromN(n).?, .dec = arm.dec, .limit = limit, .clamp = .silu_out };
                var prev: f64 = 0;
                for ([_]u8{ 0, 1, 4, 8 }) |probe| {
                    var o = root.pfOptionsFor(geo);
                    o.probe = probe;
                    var pf = try prefill.Prefill.init(geo, o);
                    defer pf.deinit();
                    const first: usize = if (probe == 0) 1 else stage_names.len;
                    for (first..stage_names.len + 1) |st| {
                        const ts = try timeCalls(g, a, layers, StageCtx{ .s = s, .pf = &pf, .x = x, .banks = banks, .inds = inds, .sc = sc, .rows = rows, .stage = st }, stageCall);
                        if (probe == 0) {
                            std.debug.print("TURBOEXL3_HY4F_TIME_STAGE arm={s} rows={d} through={s} batch_us={d:.2} stage_us={d:.2} serial_us={d:.2}\n", .{ arm.name, rows, stage_names[st - 1], ts.batch_us, ts.batch_us - prev, ts.serial_us });
                            prev = ts.batch_us;
                        } else std.debug.print("TURBOEXL3_HY4F_TIME_PROBE arm={s} rows={d} probe={d} batch_us={d:.2} served_batch_us={d:.2} removes_us={d:.2}\n", .{ arm.name, rows, probe, ts.batch_us, prev, prev - ts.batch_us });
                    }
                }
            }
        }
    }
}

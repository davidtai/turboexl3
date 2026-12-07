//! Hy4-flash's int8 prefill (TURBOEXL3_HY4F_PF_INT8 in the quant plugin turboexl3_hy4f and the model plugin hy4f;
//! lossy, off by default) at Hy4's shapes on MCG and MUL1 weights, each int8 path held to the exact path the control serves:
//! CPU (always): the MCG int8 texts are the MUL1 ones with only the codeword's int8 and the epilogue line replaced (the
//! weight stage statement for statement i8_helpers.metal's), int8's silu_out mids are `text_mid_t128co`'s up to the down
//! input's values, then int8's store.
//! GPU (TURBOEXL3_GPU=1, else skipped):
//! - routed (`Config.pf_int8` 1 and 2 through `root.moeSwiglu`, Hy4's served routed prefill: bm 64 mixed, the 128-row
//!   tiles, `Config.pf_occ` 1, limit 10 at silu_out), once per pack of hy4f_test.zig's `packs` (TURBOEXL3_HY4F_CB
//!   narrows; cb= in every line): 512 experts, 1536 x 1536, top-16, weights summing to 3.998, x ~ N(0, 8^2) bf16
//!   (hy4f_test.zig's call), the pack's routed rates (MCG K1 to K4, MUL1 K2; TURBOEXL3_HY4F_N narrows), a 3584-row and a
//!   3125-row prompt chunk: int8 moved words (it ran) and agrees with the exact chain (cosine >= 0.999, the error's rms <=
//!   `routed_bar` of the chain's, every value finite). MCG at its one center; RED: scheme 1 with the planted fault
//!   (`Config.pf_int8_fault`: the epilogue's scale 127 / 120 off) must miss that bar. MUL1 (the deferred map's int8, MUL1's
//!   own GEMMs) at both weight centers 510 and 509.5 (`Config.pf_int8_c2` 1020, 1019), 509.5's error rms below 510's; RED:
//!   scheme 1 at 509.5 against the chain decoded under the other codebook must miss. Lines: TURBOEXL3_HY4F_PF_INT8_AGREE,
//!   TURBOEXL3_HY4F_PF_INT8_CENTER, TURBOEXL3_HY4F_PF_INT8_RED.
//! - trunk (`Config.pf_trunk_int8` at each `hy4f_pg2.trunk` shape, K4 as the 2.08 pack's trunk, pg2 served): trunk_q8_test's
//!   battery on MCG (OFF, AGREE at `trunk_bar`, RED, SPLIT, INNER, INNER_OFF) at 100, 2048 and 4100 rows. Lines:
//!   TURBOEXL3_HY4F_TRUNK_INT8_*.
//! The bars come from the rounding: an MCG weight's int8 error is 0.72 % of the weights' rms (int8_mcg.zig), an
//! activation's 128-block at amax / 127 about 0.7 % of its rms, so one GEMM's z is off by about 1 %; the routed chain
//! (gate|up, the SwiGLU, mid's int8 store, down) about 2 %, trunk int8's one scale a row over K to 16384 about 1.2 %.
//! The fault's 5.8 % a GEMM is past both bars.
const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const support = @import("../../core/test_support.zig");
const G = support.Graph;
const format = @import("../../core/format.zig");
const prefill = @import("../../core/prefill.zig");
const trunk_q8 = @import("../../core/trunk_q8.zig");
const config = @import("../../core/config.zig");
const ref = @import("../../core/ref.zig");
const t8 = @import("../../core/trunk_q8_test.zig");
const root = @import("../../root.zig");
const pg2 = @import("pg2.zig");
const h = @import("hy4f_test.zig");

const testing = std.testing;

/// The routed chain's int8 bar: the error's rms over the chain's (about 2 % expected; the fault gives far more)
const routed_bar: f64 = 0.05;
/// Trunk int8's bar (about 1.2 % expected at K 16384)
const trunk_bar: f64 = 0.03;

test "turboexl3 hy4f int8 texts: MCG's int8 GEMMs are MUL1's with the codeword's int8 and the epilogue line replaced, the weight stage statement for statement; int8's silu_out mids are text_mid_t128co's to the down input's values, then int8's store" {
    // the stage: i8m_helpers' from its first stage line on is i8_helpers'
    const mark = "// one 128-deep K block";
    const a = prefill.i8_helpers[std.mem.indexOf(u8, prefill.i8_helpers, mark).?..];
    const b = prefill.i8m_helpers[std.mem.indexOf(u8, prefill.i8m_helpers, mark).?..];
    try testing.expectEqualStrings(a, b);
    // each header: the same prefix, its own helpers
    const base_len = prefill.header_i8.len - prefill.i8_helpers.len;
    try testing.expectEqualStrings(prefill.header_i8[0..base_len], prefill.header_i8m[0 .. prefill.header_i8m.len - prefill.i8m_helpers.len]);
    // the routed GEMMs: gemm_i8_2_2 (MUL1's epilogue line) replaced by gemm_i8_epm, nothing else
    try testing.expectEqualStrings(prefill.text_gemm_i8m, prefill.gemm_i8_1 ++ prefill.gemm_i8_sel2 ++ prefill.gemm_i8_2_1 ++ prefill.gemm_i8_epm ++ prefill.gemm_i8_2_3);
    try testing.expectEqualStrings(prefill.text_gemm_i8, prefill.gemm_i8_1 ++ prefill.gemm_i8_sel2 ++ prefill.gemm_i8_2_1 ++ prefill.gemm_i8_2_2 ++ prefill.gemm_i8_2_3);
    try testing.expectEqualStrings(prefill.text_gemm_i8dm, prefill.gemm_i8_1 ++ prefill.gemm_i8_sel1 ++ prefill.gemm_i8_2_1 ++ prefill.gemm_i8_epm ++ prefill.gemm_i8_2_3);
    // trunk int8: gemm_1_2 replaced by gemm_1_epm
    try testing.expectEqualStrings(trunk_q8.text_gemm_m[0..trunk_q8.text_gemm_m.len], trunk_q8.gemm_1_1 ++ trunk_q8.gemm_1_epm ++ trunk_q8.gemm_1_3 ++ @import("../../core/pgemm.zig").fused_2);
    try testing.expectEqualStrings(trunk_q8.text_inner_m, trunk_q8.gemm_1_1 ++ trunk_q8.gemm_1_epm ++ trunk_q8.gemm_1_3 ++ trunk_q8.inner_2);
    // the silu_out mids: text_mid_t128co without its mid_5, then mid_5_1 and int8's store
    const co = prefill.text_mid_t128co[0 .. prefill.text_mid_t128co.len - prefill.mid_5.len];
    try testing.expectEqualStrings(prefill.text_mid_t128_i8co, co ++ prefill.mid_5_1 ++ prefill.mid_i8);
    try testing.expectEqualStrings(prefill.text_mid_t128_i8tco, co ++ prefill.mid_5_1 ++ prefill.mid_i8t);
    try testing.expect(std.mem.indexOf(u8, prefill.text_mid_t128_i8co, prefill.mid_swiglu_clamp_out) != null);
    // the engine admits int8 at Hy4's routed geometry (MCG, silu_out) and refuses another center there
    const geo: prefill.Geometry = .{ .hidden = h.width, .inter = h.width, .topk = h.top_k, .experts = h.experts, .rate = format.Rate.fromN(32).?, .dec = .mcg, .limit = 10, .clamp = .silu_out };
    var o: prefill.Options = .{ .bm = 64, .small = .mixed, .dbuf = true, .unroll = true, .fragb = true, .intr = true, .ncb = 4, .sintr = true, .froute = true, .t128 = true, .int8 = 1 };
    try testing.expect(o.valid());
    o.int8_fault = true;
    try testing.expect(o.valid());
    o.int8 = 0;
    try testing.expect(!o.valid());
    _ = geo;
}

/// `root.moeSwiglu` at the served routed prefill with int8 scheme `scheme` (0 the exact chain) at the weights' center `c2`,
/// the fault `fault`, under hy4f_test.zig's `dec`
fn routedRows(g: *G, s: mlx.mlx_stream, rb: root.Bank, c: *const h.Call, rows: u32, base: config.Config, scheme: u8, c2: u16, fault: bool, out: []f32) !void {
    var cfg = base;
    cfg.pf_int8 = scheme;
    cfg.pf_int8_c2 = c2;
    cfg.pf_int8_fault = fault;
    try config.configure(cfg);
    root.releaseEngines();
    try h.moeRows(g, s, rb, c, rows, .bfloat16, out);
}

test "turboexl3 gpu hy4f int8 routed: the routed prompt GEMMs on int8 (Config.pf_int8 1 and 2) at Hy4's routed geometry (512 experts, 1536 x 1536, top-16, limit 10 silu_out; MCG K1 to K4, MUL1 K2 at both weight centers) agree with the exact chain at a 3584-row and a 3125-row chunk; MUL1's 509.5 center below 510's error; red: MCG's planted fault, MUL1 against the other codebook's chain, miss the bar (TURBOEXL3_GPU=1)" {
    try h.eachPack(gpuRoutedInt8);
}

/// The routed int8 checks at the pack hy4f_test.zig's `eachPack` set (`h.pack`, `h.dec`): its routed rates, each scheme
/// against the exact chain; MCG at its one center (1020) with the planted fault as the red check; MUL1 at both centers
/// (1020 and 1019, trunk_q8_test.routedAgree's pair), 509.5's error rms below 510's (TURBOEXL3_HY4F_PF_INT8_CENTER), and
/// as the red check scheme 1 at 1019 against the chain decoded under the other codebook (hy4f_test.zig's red form).
fn gpuRoutedInt8() anyerror!void {
    _ = std.c.getenv("TURBOEXL3_GPU") orelse return error.SkipZigTest;
    root.releaseEngines();
    defer root.releaseEngines();
    const s = mlx.mlx_default_gpu_stream_new();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const a = std.heap.page_allocator;
    var g = try G.init(a, s);
    defer g.deinit();
    const saved = config.get().*;
    defer config.configure(saved) catch unreachable;
    // the quant plugin's routed prefill: the routed GEMMs' 32-bit offsets
    var base = saved;
    base.pf_occ = 1;
    const mul1 = h.dec.codebook == .mul1;
    const cb = h.pack.name;
    const centers: []const u16 = if (mul1) &.{ 1020, 1019 } else &.{1020};
    var failed: usize = 0;
    var nbuf: [8]u32 = undefined;
    const rates = h.envList("TURBOEXL3_HY4F_N", h.pack.routed_n, &nbuf);
    for (rates) |n| {
        defer _ = mlx.mlx_clear_cache();
        const rate = format.Rate.fromN(n) orelse return error.Exl3RateUnsupported;
        const mark = g.mark();
        defer g.resetTo(mark);
        var prng = std.Random.DefaultPrng.init(0x1848 ^ @as(u64, n));
        const rnd = prng.random();
        var bank = try ref.synthBank(a, rnd, h.experts, h.width, h.width, rate);
        defer bank.deinit(a);
        const rb = try h.rootBank(&g, &bank);
        for ([_]u32{ 3584, 3125 }) |rows| {
            var c = try h.Call.make(a, rnd, rows);
            defer c.deinit(a);
            const words = rows * h.width;
            const want = try a.alloc(f32, words);
            defer a.free(want);
            const got = try a.alloc(f32, words);
            defer a.free(got);
            try routedRows(&g, s, rb, &c, rows, base, 0, 1020, false, want);
            for ([_]u8{ 1, 2 }) |scheme| {
                var rms: [2]f64 = .{ 0, 0 };
                for (centers, 0..) |c2, i| {
                    try routedRows(&g, s, rb, &c, rows, base, scheme, c2, false, got);
                    const moved = h.wordsApart(got, want);
                    const ag = t8.agreeOf(got, want);
                    rms[i] = ag.rms;
                    const ok = moved != 0 and ag.nonfinite == 0 and ag.cos >= 0.999 and ag.rms <= routed_bar;
                    std.debug.print("TURBOEXL3_HY4F_PF_INT8_AGREE cb={s} n={d} rows={d} int8={d} c2={d} differing={d}/{d} cos={d:.6} rms_ratio={d:.5} bar={d:.3} nonfinite={d} {s}\n", .{ cb, n, rows, scheme, c2, moved, words, ag.cos, ag.rms, routed_bar, ag.nonfinite, if (ok) "PASS" else "FAIL" });
                    failed += @intFromBool(!ok);
                }
                if (mul1) {
                    const center_ok = rms[1] < rms[0];
                    std.debug.print("TURBOEXL3_HY4F_PF_INT8_CENTER cb={s} n={d} rows={d} int8={d} rms_ratio_510={d:.5} rms_ratio_509.5={d:.5} {s}\n", .{ cb, n, rows, scheme, rms[0], rms[1], if (center_ok) "PASS" else "FAIL" });
                    failed += @intFromBool(!center_ok);
                }
            }
            if (mul1) {
                // red: scheme 1 at the served center against the exact chain decoded under the other codebook
                try routedRows(&g, s, rb, &c, rows, base, 1, 1019, false, got);
                const keep = h.dec;
                h.dec = h.otherDec();
                defer h.dec = keep;
                try routedRows(&g, s, rb, &c, rows, base, 0, 1020, false, want);
                const af = t8.agreeOf(got, want);
                const red_ok = !(af.nonfinite == 0 and af.cos >= 0.999 and af.rms <= routed_bar);
                std.debug.print("TURBOEXL3_HY4F_PF_INT8_RED cb={s} n={d} rows={d} int8=1 c2=1019 against=the other codebook's chain cos={d:.6} rms_ratio={d:.5} bar={d:.3} (must miss) {s}\n", .{ cb, n, rows, af.cos, af.rms, routed_bar, if (red_ok) "PASS" else "FAIL" });
                failed += @intFromBool(!red_ok);
            } else {
                try routedRows(&g, s, rb, &c, rows, base, 1, 1020, true, got);
                const af = t8.agreeOf(got, want);
                const red_ok = !(af.nonfinite == 0 and af.cos >= 0.999 and af.rms <= routed_bar);
                std.debug.print("TURBOEXL3_HY4F_PF_INT8_RED cb={s} n={d} rows={d} int8=1 fault=scale_127_120 cos={d:.6} rms_ratio={d:.5} bar={d:.3} (must miss) {s}\n", .{ cb, n, rows, af.cos, af.rms, routed_bar, if (red_ok) "PASS" else "FAIL" });
                failed += @intFromBool(!red_ok);
            }
        }
    }
    try testing.expectEqual(@as(usize, 0), failed);
}

/// The rows of trunk int8's checks (a short call, a chunk's worth, past one 4096-row GEMM tile run)
const rows_list = [_]u32{ 100, 2048, 4100 };

test "turboexl3 gpu hy4f int8 trunk: every Hy4-flash trunk linear on trunk int8 (MCG K4) agrees with the chain at 100 to 4100 rows; the switch off is the chain word for word; a call's rows split over two calls give its words; the inner products a host splits off give linear's int8 words, and the chain's with the inner switch off; the planted fault misses the bar (TURBOEXL3_GPU=1)" {
    _ = std.c.getenv("TURBOEXL3_GPU") orelse return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const a = std.heap.page_allocator;
    var g = try G.init(a, s);
    defer g.deinit();
    defer _ = mlx.mlx_clear_cache();
    defer root.releaseEngines();
    // the quant plugin's trunk: pg2 at Hy4's table, split K in registers
    pg2.serve(true);
    defer pg2.unserve();
    var prng = std.Random.DefaultPrng.init(0x1848_7A);
    const rnd = prng.random();
    var pool: [8191]f32 = undefined;
    t8.normalPool(rnd, &pool);
    var max_words: usize = 0;
    for (pg2.trunk) |l| max_words = @max(max_words, @as(usize, rows_list[rows_list.len - 1]) * l.n);
    const bufs = try t8.Bufs.init(a, max_words);
    defer bufs.deinit(a);
    var ok = true;
    for (pg2.trunk) |l| {
        defer root.releaseEngines();
        const mark = g.mark();
        defer g.resetTo(mark);
        const p = try t8.synthProj(&g, a, rnd, l.k, l.n, 64);
        ok = (try t8.linearBatteryDec(&g, a, s, "TURBOEXL3_HY4F_TRUNK_INT8", l.name, p, l.k, l.n, &rows_list, &pool, 1020, bufs, .mcg, trunk_bar)) and ok;
    }
    try testing.expect(ok);
}

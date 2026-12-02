//! turboexl3: EXL3 trellis routed experts on Metal, every admitted rate (even n in [16, 128]: K1..K8, fractional
//! included), both codebooks (MUL1, MCG), every codeword window (8..16), any geometry whose widths are multiples of 128.
//! Its API is the `sushi_exl3` module's (lib/sushi, MIT) so a host switches engines by import: `Spec`, `parseExpertQuant`,
//! `admitTopK`, `trellisAdmitted`, `Bank{gate,up,down: Proj{trellis,suh,svh}}`, `moe`, `moeWithShared`,
//! `moeClamped`, `format.Decode`, `kernels.DECODE_ROWS_MAX`. The reference every kernel is held to is `format.project`.
//!
//! Status: `moe` serves decode rows (<= DECODE_ROWS_MAX) through the form `Config.decode_form` names: forms 3, 7, 8 and 9
//! run form 3's split-K chain (`decode.Kernels3`; 9, the default, in four or five launches), forms 5 and 6 the same bytes
//! in three or two launches with expert-grouped row-slots (`decode.Kernels5`); prefill rows run the fused GEMM chain
//! (`prefill.zig`). `moeClamped` (DeepSeek-V4's and GLM's clamped SwiGLU) runs the same chains with the clamp in fin7's
//! and the prefill mid's variants; `moeClampedBanked` runs its decode launches over an expert streamer's three slot banks,
//! each row-slot one routed pair at weight 1. A consumer's choices are one `Config` (`configure`); the library reads no
//! environment.
const std = @import("std");
/// A module global, the host's `Shared` where the consumer's `sdk` brings one (`global.zig`).
pub const Global = @import("core/global.zig").Global;
const mlx = @import("sdk").mlx;
pub const config = @import("core/config.zig");
pub const Config = config.Config;
pub const configure = config.configure;
pub const format = @import("core/format.zig");
pub const spec = @import("core/spec.zig");
pub const lane = @import("core/lane.zig");
pub const decode = @import("core/decode.zig");
pub const ref = @import("core/ref.zig");
pub const unfused = @import("core/unfused.zig");
pub const dense = @import("core/dense.zig");
/// pg2: a dense linear's prefill matmul and finish as one launch at this machine's tiles (pgemm.zig); the host sets `pgemm.mode`.
pub const pgemm = @import("core/pgemm.zig");
/// Trunk int8: a dense linear's prefill matmul path on int8 at the host's shapes (trunk_q8.zig; `Config.pf_trunk_int8`).
pub const trunk_q8 = @import("core/trunk_q8.zig");
pub const prefill = @import("core/prefill.zig");
/// The kernel texts a consumer may splice into its own Metal (MLX-free; `sources.zig`).
pub const sources = @import("core/sources.zig");
/// The GDN layer's tail in one launch (`gdnOutPrep`).
pub const gdn_out = @import("models/qwen38/gdn_out.zig");
/// The grouped linear's decode rows (`linearGrouped`).
pub const grouped = @import("models/deepseek_v41/grouped.zig");
/// The banked decode over an expert streamer's slot banks (`moeClampedBanked`): DeepSeek-V4.1's, beside a geometry's
/// `decode.Kernels3`.
pub const banked = @import("models/deepseek_v41/banked.zig");
/// Qwen3.8's gated shared expert and router inside the routed decode launches (`moeFusedShared`)
pub const shared_heads = @import("models/qwen38/shared.zig");
/// F3, DeepSeek-V4.1's shared expert at decode rows in three launches fewer (`sharedSwiglu`).
pub const f3 = @import("models/deepseek_v41/f3.zig");
/// Ricursive Ripple-65B: two linears of one input in one launch, the value residual and the clamped SwiGLU in the
/// prepares (`models/ricursive/ricursive.zig`)
pub const ricursive = @import("models/ricursive/ricursive.zig");
/// The model entry points (root re-exports each under its own name)
pub const qwen38 = @import("models/qwen38/api.zig");
pub const deepseek_v41 = @import("models/deepseek_v41/api.zig");
/// Ling-3.1-flash's entry points
pub const ling = @import("models/ling/api.zig");
/// Inkling 2's entry points: the routed experts with its softcapped SwiGLU
pub const inkling2 = @import("models/inkling2/api.zig");
/// GLM-5.3-Flash's trunk linears at prefill rows and the pg2 table a host builds from their tile codes
pub const glm53f = @import("models/glm53f/api.zig");
/// Hy4-flash's attention output gate in its linear's finish: o times MLX's sigmoid of the gate's `linear`, at a prompt's
/// rows (models/hy4f/gate.zig)
pub const hy4f_gate = @import("models/hy4f/gate.zig");
pub const linearGateMul = hy4f_gate.linearGateMul;
pub const linearGateMulAt = hy4f_gate.linearGateMulAt;
pub const linearGateMulPrep = hy4f_gate.linearGateMulPrep;
pub const GateOLayout = hy4f_gate.OLayout;
/// Hy4-flash's shared-expert and dense-MLP SwiGLU in the up linear's finish: (g * sigmoid(g)) * up of the gate's y and
/// up's `linear`, at a prompt's rows (models/hy4f/swiglu.zig)
pub const hy4f_swiglu = @import("models/hy4f/swiglu.zig");
pub const linearSwigluMul = hy4f_swiglu.linearSwigluMul;
/// Hy4-flash's q_b with its prompt rope in the finish: f32 q with each head's rope dims roped as MLX's fast::rope, at a
/// prompt's rows (models/hy4f/qrope.zig)
pub const hy4f_qrope = @import("models/hy4f/qrope.zig");
pub const linearQRope = hy4f_qrope.linearQRope;
/// Hy4-flash's pg2 tiles and the host's switch for them: the trunk linears' matmul and finish as one launch, split K
/// in registers, and the arms' finishes in pg2's launch (models/hy4f/pg2.zig)
pub const hy4f_pg2 = @import("models/hy4f/pg2.zig");
/// Hy4-flash's int8 prefill levels (TURBOEXL3_HY4F_PF_INT8): the trunk int8 shapes of each (models/hy4f/int8.zig)
pub const hy4f_int8 = @import("models/hy4f/int8.zig");
pub const linearQRopePrepared = hy4f_qrope.linearQRopePrepared;
/// Hy4-flash's RMSNorms and the next linear's prepare in a linear's prompt finish: o_proj and the dense down with the
/// post-norm, the shared down with the add and the MLP post-norm, q_a with the q norm and q_b's prepare, kv_a with the
/// kv norm and k_pe's rope, the SwiGLU finish with the down linear's prepare (models/hy4f/rms.zig)
pub const hy4f_rms = @import("models/hy4f/rms.zig");
pub const RmsSrc = hy4f_rms.Src;
pub const linearRms = hy4f_rms.linearRms;
pub const linearRmsPrep = hy4f_rms.linearRmsPrep;
pub const linearKv = hy4f_rms.linearKv;
pub const linearSwigluPrep = hy4f_rms.linearSwigluPrep;
/// DeepSeek-V4.1's shared expert's fused SwiGLU (models/deepseek_v41/api.zig)
pub const sharedSwigluTakes = deepseek_v41.sharedSwigluTakes;
pub const sharedSwiglu = deepseek_v41.sharedSwiglu;

pub const Spec = spec.Spec;
pub const parseExpertQuant = spec.parseExpertQuant;
pub const admitTopK = spec.admitTopK;
pub const trellisAdmitted = spec.trellisAdmitted;

/// The dispatch constants a host reads (Sushi's `kernels` namespace names).
pub const kernels = struct {
    pub const DECODE_ROWS_MAX = spec.DECODE_ROWS_MAX;
    pub const REDUCE_MAX_TOPK = spec.REDUCE_MAX_TOPK;
    pub const usesPrefillArm = spec.usesPrefillArm;
    pub const rowsOfShape = spec.rowsOfShape;
};

/// One projection's bank, expert e on axis 0: `trellis` U16 [E, in/16, out/16, n], `suh` F16 [E, in], `svh` F16 [E, out].
pub const Proj = struct { trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array };
pub const Bank = struct { gate: Proj, up: Proj, down: Proj };

/// What a bank's shapes say: expert count, hidden and intermediate widths, the gate/up rate and the down rate.
pub const Geometry = struct {
    experts: c_int,
    hidden: c_int,
    width: c_int,
    gate_up: format.Rate,
    down: format.Rate,
};

/// A projection's shapes and dtypes against the geometry: the refusals Sushi's loader makes, by the same names.
pub fn validateClampedProjection(p: Proj, experts: c_int, input: c_int, output: c_int) !void {
    return validateProjectionAs(p, experts, input, output, .uint16);
}

/// `validateClampedProjection` with the trellis in `trellis_dtype` (the banked decode also takes an expert streamer's I16
/// code arrays: the kernels read the trellis words, whatever their sign).
fn validateProjectionAs(p: Proj, experts: c_int, input: c_int, output: c_int, trellis_dtype: mlx.mlx_dtype) !void {
    const sh = mlx.getShape(p.trellis);
    if (input <= 0 or output <= 0 or @mod(input, 128) != 0 or @mod(output, 128) != 0 or
        sh.len != 4 or sh[0] != experts or sh[1] != @divExact(input, 16) or sh[2] != @divExact(output, 16) or sh[3] < 0 or
        format.kFromPackedDim(@intCast(sh[3])) == null or
        !std.mem.eql(c_int, &.{ experts, input }, mlx.getShape(p.suh)) or
        !std.mem.eql(c_int, &.{ experts, output }, mlx.getShape(p.svh))) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(p.trellis) != trellis_dtype or mlx.mlx_array_dtype(p.suh) != .float16 or mlx.mlx_array_dtype(p.svh) != .float16) return error.BadExl3Dtype;
}

/// The bank's geometry from its shapes, every projection validated; gate and up must share a rate.
pub fn bankGeometry(bank: Bank, hidden: c_int) !Geometry {
    return bankGeometryAs(bank, hidden, .uint16);
}

/// `bankGeometry` with every trellis in `trellis_dtype` (`validateProjectionAs`).
pub fn bankGeometryAs(bank: Bank, hidden: c_int, trellis_dtype: mlx.mlx_dtype) !Geometry {
    const gs = mlx.getShape(bank.gate.trellis);
    if (gs.len != 4 or gs[0] <= 0 or gs[2] <= 0 or gs[2] > std.math.maxInt(c_int) / 16) return error.BadExl3Shape;
    const width = gs[2] * 16;
    try validateProjectionAs(bank.gate, gs[0], hidden, width, trellis_dtype);
    try validateProjectionAs(bank.up, gs[0], hidden, width, trellis_dtype);
    try validateProjectionAs(bank.down, gs[0], width, hidden, trellis_dtype);
    const us = mlx.getShape(bank.up.trellis);
    if (us[3] != gs[3]) return error.Exl3GateUpRateMismatch;
    const ds = mlx.getShape(bank.down.trellis);
    return .{
        .experts = gs[0],
        .hidden = hidden,
        .width = width,
        .gate_up = format.kFromPackedDim(@intCast(gs[3])).?,
        .down = format.kFromPackedDim(@intCast(ds[3])).?,
    };
}

pub fn validateCall(x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array) !Geometry {
    const sh = mlx.getShape(x);
    const ix = mlx.getShape(inds);
    if (sh.len != 3 or ix.len != 3 or sh[0] <= 0 or sh[1] <= 0 or sh[0] != ix[0] or sh[1] != ix[1] or ix[2] <= 0 or ix[2] > kernels.REDUCE_MAX_TOPK) return error.BadExl3Shape;
    if (sh[2] <= 0 or @mod(sh[2], 128) != 0 or !std.mem.eql(c_int, ix, mlx.getShape(scores))) return error.BadExl3Shape;
    const xd = mlx.mlx_array_dtype(x);
    const id = mlx.mlx_array_dtype(inds);
    const sd = mlx.mlx_array_dtype(scores);
    if ((xd != .bfloat16 and xd != .float32 and xd != .float16) or
        (id != .uint32 and id != .int32) or
        (sd != .float32 and sd != .bfloat16 and sd != .float16)) return error.BadExl3Dtype;
    _ = std.math.mul(c_int, std.math.mul(c_int, sh[0], sh[1]) catch return error.BadExl3Shape, ix[2]) catch return error.BadExl3Shape;
    return bankGeometry(bank, sh[2]);
}

/// The slots of each engine cache: a geometry's kernels are compiled at its first call and kept for the process, and a call
/// at a geometry past a full cache fails with error.Exl3EngineCacheFull. One served model needs a handful of each:
/// GLM-5.3-Flash's SC packs (models/glm53f) 20 dense (in, out, K) per activation dtype of the 64, at most 4 decode
/// geometries of the 16 and 5 prefill geometries of the 16 (glm53f_test.zig's per-pack count holds each pack to them).
/// A test that runs more geometries in one process frees them between its cases (`releaseEngines`). The decode caches
/// hold 32: the Ling GPU tests make 17 routed geometries in one process (ling_test.zig's kernel cache test).
pub const engine_cache_slots = 32;
pub const dense_cache_slots = 64;
pub const prefill_cache_slots = 16;

/// The compiled kernels of every geometry this process has served (a handful per model).
/// a spinlock: the cache fills once per geometry and is read thereafter
const cache_lock = Global(std.atomic.Value(u32), "root_cache_lock", std.atomic.Value(u32).init(0));
const cache = Global([engine_cache_slots]?decode.Kernels3, "root_cache", @splat(null));

pub fn kernelsFor(geo: decode.Geometry, out_dtype: mlx.mlx_dtype) !*decode.Kernels3 {
    while (cache_lock.get().*.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
    defer cache_lock.get().*.store(0, .release);
    var free_slot: ?usize = null;
    for (&cache.get().*, 0..) |*slot, i| {
        if (slot.*) |*k| {
            const g = k.geo;
            if (g.hidden == geo.hidden and g.inter == geo.inter and g.topk == geo.topk and g.rate.n == geo.rate.n and
                g.dec.codebook == geo.dec.codebook and g.dec.window == geo.dec.window and g.limit == geo.limit and (g.limit == 0 or g.clamp == geo.clamp) and k.out_dtype == out_dtype) return k;
        } else if (free_slot == null) free_slot = i;
    }
    const i = free_slot orelse return error.Exl3EngineCacheFull;
    // form 3 at 1 output tile per threadgroup (2 f32 accumulators per lane, 4 grouped) and a K partition of 4 slices, expert-grouped
    // row-slots (2 per lead): the fastest at 4 and 8 rows on the M5 Max, a tie at 1 row
    var k3 = try decode.Kernels3.initWith(geo, 1, 4, 2);
    k3.out_dtype = out_dtype;
    // form 9's launch shape from two rows where the configuration names one (`Config.decode_bt9`; launch shape only)
    const cfg = config.get();
    if (cfg.decode_bt9 != 0) k3.bt9 = cfg.decode_bt9;
    // the x texts (`Config.decode_iop`): gu3's and down3's bytes; the 32-bit tile index only where an expert's tile words
    // fit it
    if (cfg.decode_iop and decode.iopFits(geo)) {
        if (cfg.decode_t1s and geo.dec.codebook == .mul1) {
            // the routed MUL1 decode's subnormal byte sums (`Config.decode_t1s`): the x texts and form 9's one-row
            // gate|up launch on EXL3_T1V 16; the same bytes
            const x = try decode.newT1sKernels(false);
            decode.freeKernel(k3.gu);
            decode.freeKernel(k3.down);
            decode.freeKernel(k3.gu8);
            k3.gu = x.gu;
            k3.down = x.down;
            k3.gu8 = x.gu8;
            std.debug.print("[turboexl3] routed MUL1 decode engaged (Config.decode_t1s): gu8 and the x texts' GEMVs on the subnormal byte sums (EXL3_T1V 16), {d} x {d} at K{d}\n", .{ geo.hidden, geo.inter, geo.rate.n / 16 });
        } else {
            const x = try decode.newXKernels();
            decode.freeKernel(k3.gu);
            decode.freeKernel(k3.down);
            k3.gu = x.gu;
            k3.down = x.down;
        }
    }
    cache.get().*[i] = k3;
    return &cache.get().*[i].?;
}

/// A routing diagnostic's host copy of a call's routes: `routes` as a row-major contiguous array, evaluated (the caller
/// frees it). A router's top-k is a column slice of its argpartition, a strided view whose raw buffer is not row-major.
fn hostRoutes(s: mlx.mlx_stream, routes: mlx.mlx_array) !mlx.mlx_array {
    var c = mlx.mlx_array_new();
    errdefer freeArr(c);
    try mlx.check(mlx.mlx_contiguous(&c, routes, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    return c;
}

/// `Config.slot_stats`: a diagnostic that reads every decode call's routing back to the host (a sync per layer, so never on in
/// a timed run) and prints, every 480 calls, how the row-slots of a call repeat experts: the multiplicity histogram that
/// sizes the grouping (GROUP 2 covers pairs; 3 and 4 would want wider groups) and the decode work a perfect grouping would
/// save.
pub const SlotStats = struct {
    const calls = Global(u64, "root_SlotStats_calls", 0);
    const calls_rows = Global([17]u64, "root_SlotStats_calls_rows", @splat(0));
    const slots_total = Global([17]u64, "root_SlotStats_slots_total", @splat(0));
    const distinct_total = Global([17]u64, "root_SlotStats_distinct_total", @splat(0));
    const mult = Global([17][6]u64, "root_SlotStats_mult", @splat(@splat(0))); // [rows][multiplicity 1..4, 5+]

    pub fn enabled() bool {
        return config.get().slot_stats;
    }

    fn record(s: mlx.mlx_stream, routes: mlx.mlx_array, rows: usize, K: usize) !void {
        const n = rows * K;
        var buf: [16 * 64]u32 = undefined;
        if (rows > 16 or n > buf.len) return;
        const inds = try hostRoutes(s, routes);
        defer freeArr(inds);
        if (mlx.mlx_array_dtype(inds) == .int32) {
            const p = mlx.mlx_array_data_int32(inds) orelse return error.NullData;
            for (0..n) |i| buf[i] = @intCast(p[i]);
        } else {
            const p = mlx.mlx_array_data_uint32(inds) orelse return error.NullData;
            for (0..n) |i| buf[i] = p[i];
        }
        var distinct: usize = 0;
        for (0..n) |i| {
            const e = buf[i];
            var seen = false;
            for (0..i) |j| if (buf[j] == e) {
                seen = true;
                break;
            };
            if (seen) continue;
            distinct += 1;
            var m: usize = 0;
            for (0..n) |j| if (buf[j] == e) {
                m += 1;
            };
            mult.get().*[rows][@min(m, 5)] += 1;
        }
        slots_total.get().*[rows] += n;
        distinct_total.get().*[rows] += distinct;
        calls_rows.get().*[rows] += 1;
        calls.get().* += 1;
        if (calls.get().* % 480 == 0) print();
    }

    fn print() void {
        for (1..17) |r| if (calls_rows.get().*[r] > 0) {
            const saved = 100.0 * (1.0 - @as(f64, @floatFromInt(distinct_total.get().*[r])) / @as(f64, @floatFromInt(slots_total.get().*[r])));
            std.debug.print("[turboexl3 slot-stats] rows={d} calls={d} slots={d} distinct={d} perfect_grouping_saves={d:.1}% experts_by_multiplicity 1={d} 2={d} 3={d} 4={d} 5+={d}\n", .{
                r, calls_rows.get().*[r], slots_total.get().*[r], distinct_total.get().*[r], saved, mult.get().*[r][1], mult.get().*[r][2], mult.get().*[r][3], mult.get().*[r][4], mult.get().*[r][5],
            });
        };
    }
};

/// Form 5's kernels per geometry, as `cache` holds form 3's.
const cache5 = Global([engine_cache_slots]?decode.Kernels5, "root_cache5", @splat(null));

fn kernels5For(geo: decode.Geometry, out_dtype: mlx.mlx_dtype) !*decode.Kernels5 {
    while (cache_lock.get().*.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
    defer cache_lock.get().*.store(0, .release);
    var free_slot: ?usize = null;
    for (&cache5.get().*, 0..) |*slot, i| {
        if (slot.*) |*k| {
            const g = k.geo;
            if (g.hidden == geo.hidden and g.inter == geo.inter and g.topk == geo.topk and g.rate.n == geo.rate.n and
                g.dec.codebook == geo.dec.codebook and g.dec.window == geo.dec.window and k.out_dtype == out_dtype) return k;
        } else if (free_slot == null) free_slot = i;
    }
    const i = free_slot orelse return error.Exl3EngineCacheFull;
    // form 3's K partition (4 slices), so form 3's bytes; 4 output tiles per gate|up threadgroup, up to 4 row-slots per
    // expert group
    var k5 = try decode.Kernels5.init(geo, 4, 4, 4);
    k5.out_dtype = out_dtype;
    cache5.get().*[i] = k5;
    if (!decode_form_logged.get().*) {
        decode_form_logged.get().* = true;
        std.debug.print("[turboexl3] decode engaged: form {d} ({s}, expert groups of up to {d} row-slots, bt={d}, intr={})\n", .{ decodeForm(), if (decodeForm() == 6) "2 launches: the slot reduce by arrival" else "3 launches", k5.gmax, k5.bt, k5.intr });
    }
    return &cache5.get().*[i].?;
}
const decode_form_logged = Global(bool, "root_decode_form_logged", false);

/// The decode form (3, 5, 6 = form 5 with the slot reduce in the down launch, 7 = form 3 with fin / dfin's H128s in registers,
/// 8 = form 7 with the prepare inside the gate|up launch, 9 = form 8 at one row and form 7 from two; 7, 8 and 9 keep form 3's
/// bytes): `decode_form_override` (tests), else `Config.decode_form`.
pub const decode_form_override = Global(?u8, "root_decode_form_override", null);

fn decodeForm() u8 {
    return decode_form_override.get().* orelse config.get().decode_form;
}

/// The dense-linear kernels of every (in, out, rate, decode, dtype) this process has served: the trunk of a fully EXL3 model
/// has a dozen shapes (attention q/k/v/o, indexer, GDN qkv/z/out, shared gate/up/down, lm_head, MTP fc), DeepSeek-V4.1's
/// fourteen with its vision tower, its aligner and `wo_a`'s slice. 64 holds two such models at two dtypes (every test in
/// one process).
const dense_lock = Global(std.atomic.Value(u32), "root_dense_lock", std.atomic.Value(u32).init(0));
const dense_cache = Global([dense_cache_slots]?dense.Dense, "root_dense_cache", @splat(null));

fn denseFor(shape: dense.Shape) !*dense.Dense {
    while (dense_lock.get().*.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
    defer dense_lock.get().*.store(0, .release);
    var free_slot: ?usize = null;
    for (&dense_cache.get().*, 0..) |*slot, i| {
        if (slot.*) |*d| {
            const g = d.shape;
            if (g.in == shape.in and g.out == shape.out and g.rate.n == shape.rate.n and g.dec.codebook == shape.dec.codebook and
                g.dec.window == shape.dec.window and g.out_dtype == shape.out_dtype) return d;
        } else if (free_slot == null) free_slot = i;
    }
    const i = free_slot orelse return error.Exl3EngineCacheFull;
    dense_cache.get().*[i] = try dense.Dense.init(shape);
    return &dense_cache.get().*[i].?;
}

/// Test seam: the `dense.Dense` `linear` runs a shape on (the process's cached one, made on first use), for a test that
/// sets its launch shape (`bt_set`, `dec_prep_rows`, ..., then `resetCfgs`) or reads its plan
pub fn denseCached(shape: dense.Shape) !*dense.Dense {
    return denseFor(shape);
}

/// A dense EXL3 linear: y [..., out] in x's dtype for x [..., in], trellis U16/I16 [in/16, out/16, n], suh F16 [in], svh F16
/// [out]. Rows up to `kernels.DECODE_ROWS_MAX` take the GEMV kernels (DEC-ONE's one launch up to 4 rows), rows 17 to 32
/// the register-path GEMM (`Config.nax`), wider calls MLX's matmul against the dequantized trellis: decoded per call, or
/// the W_hat a host's resident table keeps, or the un-rotated W_std it installed (one matmul of x, past 32 rows). The
/// fused GEMM (`Dense.fused_prefill`) is the tests' arm. dense.zig's module comment has each path.
pub fn linear(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, dec: format.Decode) !mlx.mlx_array {
    return linearOn(s, s, x, trellis, suh, svh, dec);
}

/// `linear` split across two MLX streams (the host's side stream `gdnz`): x's reshape and the prepare on
/// `s`, the prefill rows' inner product (dequantize + matmul, or the fused GEMM) and finish on `rs`, y's reshape on `s` again.
/// MLX joins the two with a fence where the prepared rows cross to `rs` and where y2 crosses back, so `rs` starts once the
/// prepare (and everything `s` recorded before it) is done. The same launches, operands and graph as `linear`: the same
/// bytes. Rows the GEMV or the register path take run on `s` alone (no crossing).
pub fn linearSplit(s: mlx.mlx_stream, rs: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, dec: format.Decode) !mlx.mlx_array {
    return linearOn(s, rs, x, trellis, suh, svh, dec);
}

pub fn linearOn(s: mlx.mlx_stream, rs: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, dec: format.Decode) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    if (xsh.len < 1) return error.BadExl3Shape;
    const tsh = mlx.getShape(trellis);
    if (tsh.len != 3) return error.BadExl3Shape;
    const in_dim: u32 = @intCast(tsh[0] * 16);
    const out_dim: u32 = @intCast(tsh[1] * 16);
    const rate = format.Rate.fromN(@intCast(tsh[2])) orelse return error.BadExl3Shape;
    if (xsh[xsh.len - 1] != @as(c_int, @intCast(in_dim))) return error.BadExl3Shape;
    if (mlx.getShape(suh)[0] != @as(c_int, @intCast(in_dim)) or mlx.getShape(svh)[0] != @as(c_int, @intCast(out_dim))) return error.BadExl3Shape;
    const xd = mlx.mlx_array_dtype(x);
    if (xd != .bfloat16 and xd != .float32 and xd != .float16) return error.BadExl3Dtype;
    var rows: c_int = 1;
    for (xsh[0 .. xsh.len - 1]) |d| rows *= d;
    if (rows < 1) return error.BadExl3Shape;
    const d = try denseFor(.{ .in = in_dim, .out = out_dim, .rate = rate, .dec = dec, .out_dtype = xd });
    var x2 = mlx.mlx_array_new();
    defer freeArr(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows, @intCast(in_dim) }, 2, s));
    const y2 = try d.linearOn(s, rs, x2, trellis, suh, svh, @intCast(rows));
    defer freeArr(y2);
    var osh: [8]c_int = undefined;
    if (xsh.len > osh.len) return error.BadExl3Shape;
    for (xsh, 0..) |v, i| osh[i] = v;
    osh[xsh.len - 1] = @intCast(out_dim);
    var y = mlx.mlx_array_new();
    errdefer freeArr(y);
    try mlx.check(mlx.mlx_reshape(&y, y2, osh[0..xsh.len].ptr, @intCast(xsh.len), s));
    return y;
}

// ── DeepSeek-V4.1's trunk: the grouped linear (models/deepseek_v41/api.zig) and the biased linear ──

/// DeepSeek-V4.1's grouped linear (models/deepseek_v41/api.zig)
pub const groupedCached = deepseek_v41.groupedCached;
pub const linearGrouped = deepseek_v41.linearGrouped;

/// `linear` plus a bias, for the linears that carry one (DeepSeek-V4.1's vision tower q/k/v/wo and its aligner w1/w2):
/// y [..., out] = `linear`(x) + bias. `bias` [out] is in x's dtype: the host converts a pack's F16 bias once, at load, so
/// a call casts nothing. The add is one MLX Add in x's dtype after `linear`'s output rounding, so a sum rounds twice
/// (`linear`'s output, then the sum). It is a helper, not a finish epilogue: `linear`'s finish is another kernel on each
/// row path (DEC-ONE's two, the GEMV chain's, the register path's and the matmul's, the pieces'), and the un-rotated
/// trunk's matmul has none. A fused bias would need a variant of each, for a tower that runs once per image.
pub fn linearBias(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, bias: mlx.mlx_array, dec: format.Decode) !mlx.mlx_array {
    const tsh = mlx.getShape(trellis);
    const bsh = mlx.getShape(bias);
    if (tsh.len != 3 or bsh.len != 1 or bsh[0] != tsh[1] * 16) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(bias) != mlx.mlx_array_dtype(x)) return error.BadExl3Dtype;
    const y = try linear(s, x, trellis, suh, svh, dec);
    defer freeArr(y);
    var out = mlx.mlx_array_new();
    errdefer freeArr(out);
    try mlx.check(mlx.mlx_add(&out, y, bias, s));
    return out;
}

// ── The un-rotated trunk: the resident trunk out of the Hadamard basis (dense.zig's module comment) ──

/// What `trunkUnrot` installed: the groups (and of them the joins), their members and W_std bytes (the W_hat bytes they took
/// the place of), and the groups that kept their W_hat path.
pub const UnrotStats = struct { groups: u32 = 0, joined: u32 = 0, modules: u32 = 0, bytes: u64 = 0, failed: u32 = 0 };

/// At load, on an armed resident table (`dense.residentArm`): each group of `members` (`sizes[g]` consecutive
/// projections, 1..`dense.max_join`, reading one x, in the joined W_std's column order) un-rotated into its trellises' slots
/// in the W_hat's place, in `act` (the activation dtype; bf16 or f16), on `s`. A group of one is its member's W_std; a larger
/// group is one joined W_std [in, sum of outs] whose members are column views of it, so nothing is held twice. One member
/// at a time: its W_hat (`Dense.decodeTrellis`) and pass 1's f32 copy are evaluated and released before pass 2 makes its
/// W_std, so the transient is six bytes a weight of one member (189 MB at q_proj's 2560 x 12288), plus a join's copy of
/// its members (the joined bytes again) while it is made. A group that cannot be installed (a member not admitted or not
/// a trunk shape, a non-finite W_std, an MLX failure) keeps its W_hat path: `took[g]` (when given) says which took.
pub fn trunkUnrot(s: mlx.mlx_stream, members: []const Proj, sizes: []const u8, dec: format.Decode, act: mlx.mlx_dtype, took: ?[]bool) !UnrotStats {
    if (act != .bfloat16 and act != .float16) return error.BadExl3Dtype;
    if (took) |t| if (t.len != sizes.len) return error.BadExl3Shape;
    var st: UnrotStats = .{};
    var at: usize = 0;
    for (sizes, 0..) |n, g| {
        if (n == 0 or n > dense.max_join or at + n > members.len) return error.BadExl3Shape;
        const grp = members[at .. at + n];
        at += n;
        if (took) |t| t[g] = false;
        // the previous group's freed transients back to the system, not MLX's buffer cache: the load's peak is one group's
        _ = mlx.mlx_clear_cache();
        unrotGroup(s, grp, dec, act) catch |e| {
            st.failed += 1;
            if (!unrot_failed_said.get().*) {
                unrot_failed_said.get().* = true;
                std.debug.print("[turboexl3] un-rotated trunk: a group of {d} kept its W_hat path ({s})\n", .{ n, @errorName(e) });
            }
            continue;
        };
        if (took) |t| t[g] = true;
        st.groups += 1;
        if (n > 1) st.joined += 1;
        st.modules += n;
        for (grp) |m| st.bytes += dense.residentBytesOf(mlx.getShape(m.trellis));
    }
    if (at != members.len) return error.BadExl3Shape;
    return st;
}
const unrot_failed_said = Global(bool, "root_unrot_failed_said", false);

fn unrotGroup(s: mlx.mlx_stream, grp: []const Proj, dec: format.Decode, act: mlx.mlx_dtype) !void {
    var ws: [dense.max_join]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (ws) |w| if (w.ctx != null) freeArr(w);
    var outs: [dense.max_join]c_int = undefined;
    var in_dim: c_int = 0;
    var total: c_int = 0;
    for (grp, 0..) |m, i| {
        const tsh = mlx.getShape(m.trellis);
        if (tsh.len != 3 or tsh[0] <= 0 or tsh[1] <= 0) return error.BadExl3Shape;
        if (!dense.residentUnrotAdmits(m.trellis)) return error.Exl3ResidentNotAdmitted;
        if (i == 0) in_dim = tsh[0] * 16 else if (tsh[0] * 16 != in_dim) return error.BadExl3Shape;
        outs[i] = tsh[1] * 16;
        total += outs[i];
        const rate = format.Rate.fromN(@intCast(tsh[2])) orelse return error.BadExl3Shape;
        const d = try denseFor(.{ .in = @intCast(in_dim), .out = @intCast(outs[i]), .rate = rate, .dec = dec, .out_dtype = act });
        // pass 1 evaluated alone, so the W_hat's buffer is released before pass 2 allocates the W_std's
        const r = blk: {
            const w_hat = try d.decodeTrellis(s, m.trellis);
            defer freeArr(w_hat);
            break :blk try dense.unrotCols(s, w_hat);
        };
        defer freeArr(r);
        try mlx.check(mlx.mlx_array_eval(r));
        ws[i] = try dense.unrotRows(s, r, m.suh, m.svh, act);
        try mlx.check(mlx.mlx_array_eval(ws[i]));
    }
    const n = grp.len;
    // the group's W_std: the member's own, or the members' concatenated along the output (their views made below)
    var jw = mlx.mlx_array_new();
    var jw_owned = true;
    defer if (jw_owned) freeArr(jw);
    if (n == 1) {
        try mlx.check(mlx.mlx_array_set(&jw, ws[0]));
    } else {
        const vec = mlx.mlx_vector_array_new_data(&ws, n);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&jw, vec, 1, s));
        try mlx.check(mlx.mlx_array_eval(jw));
        // the members' own copies go now: the joined W_std is the group's one buffer
        for (ws[0..n]) |*w| {
            freeArr(w.*);
            w.* = .{ .ctx = null };
        }
    }
    // a non-finite weight (an f16 or bf16 overflow) keeps the group rotated
    {
        var fin = mlx.mlx_array_new();
        defer freeArr(fin);
        try mlx.check(mlx.mlx_isfinite(&fin, jw, s));
        var all = mlx.mlx_array_new();
        defer freeArr(all);
        try mlx.check(mlx.mlx_all(&all, fin, false, s));
        try mlx.check(mlx.mlx_array_eval(all));
        var ok = false;
        try mlx.check(mlx.mlx_array_item_bool(&ok, all));
        if (!ok) return error.Exl3UnrotNotFinite;
    }
    // each member's W_std: the group's whole (a group of one) or its column view, evaluated (a lazy view would stay bound to
    // this stream; an evaluated slice shares the joined buffer at its row stride)
    var views: [dense.max_join]mlx.mlx_array = @splat(.{ .ctx = null });
    var views_owned = true;
    defer if (views_owned) for (views[0..n]) |v| if (v.ctx != null) freeArr(v);
    var cols: [dense.max_join]u32 = undefined;
    var trellises: [dense.max_join]mlx.mlx_array = undefined;
    var col: c_int = 0;
    for (grp, 0..) |m, i| {
        trellises[i] = m.trellis;
        cols[i] = @intCast(col);
        views[i] = mlx.mlx_array_new();
        if (n == 1) {
            try mlx.check(mlx.mlx_array_set(&views[i], jw));
        } else {
            try mlx.check(mlx.mlx_slice(&views[i], jw, &[_]c_int{ 0, col }, 2, &[_]c_int{ in_dim, col + outs[i] }, 2, &[_]c_int{ 1, 1 }, 2, s));
            try mlx.check(mlx.mlx_array_eval(views[i]));
        }
        col += outs[i];
    }
    std.debug.assert(col == total);
    try dense.residentInstall(trellises[0..n], views[0..n], if (n > 1) jw else null, cols[0..n]);
    // the table owns the views and (a join's) jw now; a group of one's jw handle is this function's to drop
    views_owned = false;
    if (n > 1) jw_owned = false;
}

// ── Qwen3.8's attention entries (models/qwen38/api.zig): the decode-row merges at a gated attention layer's EXL3 ──
// linears (`decb.zig`) and the fused attention projections (`attn_io.zig`)

pub const decode_merge = @import("models/qwen38/decb.zig");

/// The fused attention projections (`attn_io.zig`).
pub const attn_io = @import("models/qwen38/attn_io.zig");

/// Qwen3.8's attention entries (models/qwen38/api.zig)
pub const decodeMergeGated = qwen38.decodeMergeGated;
pub const decodeMergeQmergeGated = qwen38.decodeMergeQmergeGated;
pub const decodeMergeQPlanes = qwen38.decodeMergeQPlanes;
pub const decodeMergeIndexer = qwen38.decodeMergeIndexer;
pub const attnIn = qwen38.attnIn;
pub const attnPrep4 = qwen38.attnPrep4;
pub const linearPreparedIdx = qwen38.linearPreparedIdx;
pub const linearGated = qwen38.linearGated;
pub const attnInStd = qwen38.attnInStd;
pub const linearGatedStd = qwen38.linearGatedStd;

// ── The helpers the dense entries share (`linear`'s pieces below, the model entry files) ──

/// The rows of x [..., in] and x as [rows, in] (the caller frees the view)
pub fn rowsOf(x: mlx.mlx_array, in_dim: u32, s: mlx.mlx_stream) !struct { rows: usize, x2: mlx.mlx_array } {
    const xsh = mlx.getShape(x);
    if (xsh.len < 1 or xsh[xsh.len - 1] != @as(c_int, @intCast(in_dim))) return error.BadExl3Shape;
    var rows: c_int = 1;
    for (xsh[0 .. xsh.len - 1]) |d| rows *= d;
    if (rows < 1) return error.BadExl3Shape;
    var x2 = mlx.mlx_array_new();
    errdefer freeArr(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows, @intCast(in_dim) }, 2, s));
    return .{ .rows = @intCast(rows), .x2 = x2 };
}

/// The `Dense` `linear` would take for one projection of x (in, its dtype), the trellis and suh / svh checked as `linear`
/// checks them (plus their f16 dtype, which the fused texts name).
pub fn denseOf(p: Proj, in_dim: u32, xd: mlx.mlx_dtype, dec: format.Decode) !*dense.Dense {
    const tsh = mlx.getShape(p.trellis);
    if (tsh.len != 3) return error.BadExl3Shape;
    const out_dim: u32 = @intCast(tsh[1] * 16);
    const rate = format.Rate.fromN(@intCast(tsh[2])) orelse return error.BadExl3Shape;
    if (@as(u32, @intCast(tsh[0] * 16)) != in_dim) return error.BadExl3Shape;
    if (mlx.getShape(p.suh)[0] != @as(c_int, @intCast(in_dim)) or mlx.getShape(p.svh)[0] != @as(c_int, @intCast(out_dim))) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(p.suh) != .float16 or mlx.mlx_array_dtype(p.svh) != .float16) return error.BadExl3Dtype;
    return denseFor(.{ .in = in_dim, .out = out_dim, .rate = rate, .dec = dec, .out_dtype = xd });
}

// ── `linear` in two pieces around the fused GDN tail ──
// in_proj_z stops at its inner product (`linearInnerSplit`), `gdnOutPrep` runs z's finish, the gated norm and out_proj's
// prepare in one launch, and out_proj continues from those prepared rows (`linearPrepared`). Each piece is `linear`'s own
// launches with `linear`'s configs on `linear`'s `Dense`; `linearFinish` and `linearPrep` are the launches left out, for the
// byte tests. Rows the GEMV or the fused-GEMM option take are refused (error.Exl3EngineNotImplemented) before any launch.

/// `linearSplit` without its finish: the inner product F16 [rows, out] of x [..., in] (bf16, f16 or f32), the
/// prepare on `s` and the dequantize + matmul on `rs` (the register path's GEMM on `s`): the bytes `linear`'s finish reads.
pub fn linearInnerSplit(s: mlx.mlx_stream, rs: mlx.mlx_stream, x: mlx.mlx_array, p: Proj, dec: format.Decode) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    if (xsh.len < 1) return error.BadExl3Shape;
    const in_dim: u32 = @intCast(xsh[xsh.len - 1]);
    const xd = mlx.mlx_array_dtype(x);
    if (xd != .bfloat16 and xd != .float32 and xd != .float16) return error.BadExl3Dtype;
    const d = try denseOf(p, in_dim, xd, dec);
    const v = try rowsOf(x, in_dim, s);
    defer freeArr(v.x2);
    return d.innerOn(s, rs, v.x2, p.trellis, p.suh, v.rows);
}

/// `linear` from prepared rows xp F16 [rows, in] (natural order, `linear`'s prepare arithmetic: the host's fused
/// norm-gate prepare): `linear`'s inner product and finish at this row count, y [rows, out] in `out_dtype`.
pub fn linearPrepared(s: mlx.mlx_stream, xp: mlx.mlx_array, p: Proj, dec: format.Decode, out_dtype: mlx.mlx_dtype) !mlx.mlx_array {
    const psh = mlx.getShape(xp);
    if (psh.len != 2 or psh[0] < 1 or mlx.mlx_array_dtype(xp) != .float16) return error.BadExl3Shape;
    if (out_dtype != .bfloat16 and out_dtype != .float32 and out_dtype != .float16) return error.BadExl3Dtype;
    const d = try denseOf(p, @intCast(psh[1]), out_dtype, dec);
    const rows: usize = @intCast(psh[0]);
    const path = d.pathFor(rows);
    if (path != .small and path != .matmul) return error.Exl3EngineNotImplemented;
    const z = try d.innerOf(s, xp, p.trellis, rows, path);
    defer freeArr(z);
    return d.finishOf(s, z, p.svh, rows);
}

/// `linear` from prepared rows xp F16 [rows, in] (natural order, `linear`'s prepare arithmetic: a prepared epilogue's
/// output) by `linear`'s own prefill tail (`Dense.linearPreparedOn`): the register path's GEMM, the fused GEMM, or the
/// dequantize with pg2's launch where the host's switch tables the shape (split K included), else MLX's matmul and the
/// finish; y [rows, out] in `out_dtype`, `linear`'s bytes. Unlike `linearPrepared` (the inner product and finish alone,
/// trunk int8's own inner launches included) it refuses (error.Exl3EngineNotImplemented) the rows `linear` serves from x
/// itself: the decode rows, an un-rotated resident trellis, trunk int8 and the fused GEMM's deferred affine map.
pub fn linearOnPrepared(s: mlx.mlx_stream, xp: mlx.mlx_array, p: Proj, dec: format.Decode, out_dtype: mlx.mlx_dtype) !mlx.mlx_array {
    const psh = mlx.getShape(xp);
    if (psh.len != 2 or psh[0] < 1 or mlx.mlx_array_dtype(xp) != .float16) return error.BadExl3Shape;
    if (out_dtype != .bfloat16 and out_dtype != .float32 and out_dtype != .float16) return error.BadExl3Dtype;
    // the decode rows: before any engine is made
    if (@as(usize, @intCast(psh[0])) <= kernels.DECODE_ROWS_MAX) return error.Exl3EngineNotImplemented;
    const d = try denseOf(p, @intCast(psh[1]), out_dtype, dec);
    return d.linearPreparedOn(s, s, xp, p.trellis, p.svh, @intCast(psh[0]));
}

/// What `decPrepared` reads for one projection at `rows` decode rows (`dense.Dense.decPrepSpec` on the `Dense` `linear`
/// takes for an x of `out_dtype`): null where DEC-ONE does not take the call or runs its prepare inside its GEMV launch
/// (the caller runs `linear`).
pub fn decPrepSpec(p: Proj, in_dim: u32, out_dtype: mlx.mlx_dtype, dec: format.Decode, rows: usize) !?dense.Dense.DecPrep {
    if (out_dtype != .bfloat16 and out_dtype != .float32 and out_dtype != .float16) return error.BadExl3Dtype;
    const d = try denseOf(p, in_dim, out_dtype, dec);
    return d.decPrepSpec(rows);
}

/// `linear` at decode rows from rows a launch before it prepared as `decPrepSpec` says: xp [rows, in] (f32 or f16, the
/// spec's), xs f32 [rows, in / 128], cnt u32 [ncnt] zeroed. DEC-ONE's GEMV launch on the `Dense` `linear` takes for an x
/// of `out_dtype`, at its config, so `linear`'s bytes where xp, xs and cnt are prep_sc's. y [rows, out] in `out_dtype`.
pub fn decPrepared(s: mlx.mlx_stream, xp: mlx.mlx_array, xs: mlx.mlx_array, cnt: mlx.mlx_array, p: Proj, dec: format.Decode, out_dtype: mlx.mlx_dtype) !mlx.mlx_array {
    const psh = mlx.getShape(xp);
    if (psh.len != 2 or psh[0] < 1) return error.BadExl3Shape;
    if (out_dtype != .bfloat16 and out_dtype != .float32 and out_dtype != .float16) return error.BadExl3Dtype;
    const d = try denseOf(p, @intCast(psh[1]), out_dtype, dec);
    const rows: usize = @intCast(psh[0]);
    const sp = (try d.decPrepSpec(rows)) orelse return error.Exl3EngineNotImplemented;
    const xp_dt: mlx.mlx_dtype = if (sp.xp_f32) .float32 else .float16;
    if (mlx.mlx_array_dtype(xp) != xp_dt or mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(cnt) != .uint32) return error.BadExl3Dtype;
    const xsh = mlx.getShape(xs);
    if (xsh.len != 2 or xsh[0] != psh[0] or xsh[1] != @as(c_int, @intCast(sp.nb)) or mlx.mlx_array_size(cnt) != sp.ncnt) return error.BadExl3Shape;
    return d.decPrepared(s, xp, xs, cnt, p.trellis, p.svh, rows);
}

/// `linear`'s finish of an inner product z F16 [rows, out] at prefill rows: y [rows, out] in `out_dtype`.
pub fn linearFinish(s: mlx.mlx_stream, z: mlx.mlx_array, p: Proj, dec: format.Decode, out_dtype: mlx.mlx_dtype) !mlx.mlx_array {
    const zsh = mlx.getShape(z);
    const tsh = mlx.getShape(p.trellis);
    if (zsh.len != 2 or zsh[0] < 1 or mlx.mlx_array_dtype(z) != .float16 or tsh.len != 3) return error.BadExl3Shape;
    if (out_dtype != .bfloat16 and out_dtype != .float32 and out_dtype != .float16) return error.BadExl3Dtype;
    const d = try denseOf(p, @intCast(tsh[0] * 16), out_dtype, dec);
    const rows: usize = @intCast(zsh[0]);
    if (zsh[1] != @as(c_int, @intCast(d.shape.out)) or rows <= kernels.DECODE_ROWS_MAX) return error.Exl3EngineNotImplemented;
    return d.finishOf(s, z, p.svh, rows);
}

/// `linear`'s prepare alone at prefill rows: xp F16 [rows, in] (natural order) of x [..., in].
pub fn linearPrep(s: mlx.mlx_stream, x: mlx.mlx_array, p: Proj, dec: format.Decode) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    if (xsh.len < 1) return error.BadExl3Shape;
    const in_dim: u32 = @intCast(xsh[xsh.len - 1]);
    const xd = mlx.mlx_array_dtype(x);
    if (xd != .bfloat16 and xd != .float32 and xd != .float16) return error.BadExl3Dtype;
    const d = try denseOf(p, in_dim, xd, dec);
    const v = try rowsOf(x, in_dim, s);
    defer freeArr(v.x2);
    const path = d.pathFor(v.rows);
    if (path != .small and path != .matmul) return error.Exl3EngineNotImplemented;
    return d.prepare(s, v.x2, p.suh, v.rows);
}

/// The GDN layer's tail at prefill rows (models/qwen38/api.zig)
pub const gdnOutPrep = qwen38.gdnOutPrep;

// ── `linear` of one call split into row pieces ──
// Three steps the host interleaves with its own launches and streams: `linearPiecesBegin` checks that the whole call and
// every piece take the matmul path (refusing with error.Exl3EngineNotImplemented before any launch) and dequantizes the
// trellis once; `linearPieceInner` runs one piece's prepare and matmul on the piece's stream (`linearPiecePrepared`: the
// matmul alone, on rows the host prepared as `linearPrepared` takes them: the fused GDN tail's); `linearPiecesFinish` runs
// one finish over every piece's inner product. Each launch is `linear`'s own on the matmul path (its configs, on `linear`'s
// `Dense`), so the result is `linear` (`linearPrepared`) of the concatenated rows bit for bit wherever MLX's matmul runs the
// whole call's kernel at every piece's row count (the caller's check).

/// The dequantized f16 W [in, out] of linear `p` for a call of x's dtype `xd` split into pieces of `rows` rows
/// (2..`dense.Dense.max_pieces`), made on `ws`, or error.Exl3EngineNotImplemented (nothing launched) where the call or a
/// piece leaves the matmul path. Where trunk int8 takes the linear's inner products (`trunk_q8.innerTakes`), its int8
/// wq [out, in] instead (`trunk_q8.decodeW`): the pieces then run its inner launches (lossy).
pub fn linearPiecesBegin(ws: mlx.mlx_stream, p: Proj, rows: []const usize, xd: mlx.mlx_dtype, dec: format.Decode) !mlx.mlx_array {
    const tsh = mlx.getShape(p.trellis);
    if (tsh.len != 3) return error.BadExl3Shape;
    if (xd != .bfloat16 and xd != .float32 and xd != .float16) return error.BadExl3Dtype;
    const d = try denseOf(p, @intCast(tsh[0] * 16), xd, dec);
    if (!d.piecesServe(rows)) return error.Exl3EngineNotImplemented;
    if (trunk_q8.innerTakes(d)) return trunk_q8.decodeW(ws, d, p.trellis);
    return d.dequantize(ws, p.trellis);
}

/// One piece's inner product f16 [rows, out] of x [..., in] (the call's dtype) against `linearPiecesBegin`'s W,
/// the reshape, prepare and matmul on `s`.
pub fn linearPieceInner(s: mlx.mlx_stream, x: mlx.mlx_array, W: mlx.mlx_array, p: Proj, dec: format.Decode) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    if (xsh.len < 1) return error.BadExl3Shape;
    const in_dim: u32 = @intCast(xsh[xsh.len - 1]);
    const xd = mlx.mlx_array_dtype(x);
    if (xd != .bfloat16 and xd != .float32 and xd != .float16) return error.BadExl3Dtype;
    const d = try denseOf(p, in_dim, xd, dec);
    const v = try rowsOf(x, in_dim, s);
    defer freeArr(v.x2);
    return d.pieceInner(s, v.x2, W, p.suh, v.rows);
}

/// One piece's inner product F16 [rows, out] from prepared rows xp F16 [rows, in] (natural order,
/// `linear`'s prepare arithmetic, as `linearPrepared` takes them) against `linearPiecesBegin`'s W, the matmul on `s`; `xd`
/// the call's dtype (the `Dense` the call's other steps take).
pub fn linearPiecePrepared(s: mlx.mlx_stream, xp: mlx.mlx_array, W: mlx.mlx_array, p: Proj, dec: format.Decode, xd: mlx.mlx_dtype) !mlx.mlx_array {
    const psh = mlx.getShape(xp);
    if (psh.len != 2 or psh[0] < 1 or mlx.mlx_array_dtype(xp) != .float16) return error.BadExl3Shape;
    if (xd != .bfloat16 and xd != .float32 and xd != .float16) return error.BadExl3Dtype;
    const d = try denseOf(p, @intCast(psh[1]), xd, dec);
    return d.piecePrepared(s, xp, W, @intCast(psh[0]));
}

/// `linear`'s finish over the pieces' inner products (in row order), one launch on `s`: y [their rows, out] in
/// `out_dtype` (the call's dtype).
pub fn linearPiecesFinish(s: mlx.mlx_stream, inners: []const mlx.mlx_array, p: Proj, dec: format.Decode, out_dtype: mlx.mlx_dtype) !mlx.mlx_array {
    const tsh = mlx.getShape(p.trellis);
    if (tsh.len != 3) return error.BadExl3Shape;
    if (out_dtype != .bfloat16 and out_dtype != .float32 and out_dtype != .float16) return error.BadExl3Dtype;
    const d = try denseOf(p, @intCast(tsh[0] * 16), out_dtype, dec);
    return d.finishPieces(s, inners, p.svh);
}

/// The prefill kernels of every geometry this process has served (one per expert bank shape, the bank's expert count
/// included): DeepSeek-V4.1 alone serves 8 (its K3 and K2 routed banks per streamed bank kind, the DSpark stages, the
/// shared expert as a one-expert bank).
const pf_lock = Global(std.atomic.Value(u32), "root_pf_lock", std.atomic.Value(u32).init(0));
const pf_cache = Global([prefill_cache_slots]?prefill.Prefill, "root_pf_cache", @splat(null));
const pf_logged = Global(bool, "root_pf_logged", false);
/// `Config.pf_size_class`'s engage line, once a process
const pf_class_logged = Global(bool, "root_pf_class_logged", false);
/// `Config.pf_int8`'s engage line, once a process
const pf_i8_logged = Global(bool, "root_pf_i8_logged", false);
/// `Config.pf_t1s`'s engage line, once a process
const pf_t1s_logged = Global(bool, "root_pf_t1s_logged", false);

/// The served prefill variant: 64-row tiles (bm 64) with the register path for <= 32-row remainders in one launch (mixed),
/// the double-buffered weight stage, unrolled MMA sub-steps, the stage in NAX fragment order and the integer-rate reader
/// where the rate allows it (outputs identical across these options). The deferred MUL1 map (faster at small row counts
/// per expert) multiplies by the exact affine weight A t + C where the reference rounds it to f16 first, as the decode
/// chain does. The GEMMs' A operands in the fragments' slot order (`Config.pf_alay`) and each expert's full 128-row runs
/// in 128-row tiles beside the mixed launch (`Config.pf_t128`) give the same bytes either way.
fn pfOptions() prefill.Options {
    // bm 64: faster than 128 on captured routing at every call size, bytes identical
    // ncb 4: the down GEMM's threadgroups take 4 column blocks each (faster on small calls, neutral on large; bytes identical)
    // sintr: the register path's integer-rate reader (faster at every call size, bytes identical)
    // froute: argsort + table in one launch (one launch fewer, bytes identical)
    var o: prefill.Options = .{ .bm = 64, .small = .mixed, .dbuf = true, .unroll = true, .fragb = true, .intr = true, .defer_affine = true, .ncb = 4, .sintr = true, .froute = true };
    o.alay = config.get().pf_alay;
    o.t128 = config.get().pf_t128;
    // the fused finish (off by default; the same bytes)
    o.dfin = config.get().pf_dfin;
    o.bk128 = config.get().pf_bk128;
    o.half_rows = config.get().pf_half_rows;
    o.t128_bk128 = config.get().pf_t128_bk128;
    o.t128_zfit = config.get().pf_t128_zfit;
    o.size_class = config.get().pf_size_class;
    o.int8 = config.get().pf_int8;
    o.int8_c2 = config.get().pf_int8_c2;
    o.int8_fault = config.get().pf_int8_fault;
    o.defer_affine = config.get().pf_defer_affine;
    o.occ = config.get().pf_occ;
    o.occ_fault = config.get().pf_occ_fault;
    o.t1s = config.get().pf_t1s;
    return o;
}

/// `pfOptions` with what `geo` cannot take dropped: the options `prefillFor` builds the geometry's kernels with (pub: the
/// timing tests build the served engine's stages and probes from it).
pub fn pfOptionsFor(geo: prefill.Geometry) prefill.Options {
    var o = pfOptions();
    if (geo.rate.n % 16 != 0) o.intr = false; // the integer-rate reader needs whole bits per weight
    if (!o.intr or o.small == .off) o.sintr = false; // the register path's use of it: intr's, where a register path runs
    if (geo.dec.codebook != .mul1) o.defer_affine = false; // the deferred affine map is MUL1's
    if (o.small != .mixed) o.split = 1; // split remainders are the mixed table's
    if (o.small == .all or o.stageBytes(128) > 32768) o.bk128 = false; // the shared-decode body's, within 32 KB
    if (o.small == .all or (geo.hidden / prefill.BN) % o.ncb != 0) o.ncb = 1; // whole column groups only
    // the A layout and the first-fragment-row MMA: the fragment-order body (or the all-register path); the layout's writers
    // are the strided prep and mid
    if (!o.fragb and o.small != .all) {
        o.alay = 0;
        o.half_rows = false;
    }
    if (o.aux != 0) o.alay = 0;
    // the 128-row tiles: their remainder tiles ride the mixed launch (froute's route at split 1, the strided mid and finish),
    // the 128-row tiles the bm-128 body beside bm 64's
    if (o.small != .mixed or o.split != 1 or !o.froute or o.aux != 0 or o.bm != 64) o.t128 = false;
    // the 128-row tile launches' 128-deep stages: where those launches run, within 32 KB
    if (!o.t128 or o.stageBytes(128) > 32768) o.t128_bk128 = false;
    // the compact mixed outputs: the 128-row tiles' mixed launch
    if (!o.t128) o.t128_zfit = false;
    // the GEMMs' occupancy variant: the 128-row tiles' four GEMM launches, not the compact mixed outputs'
    if (!o.t128 or o.t128_zfit) o.occ = 0;
    if (o.occ == 0) o.occ_fault = false;
    // the subnormal byte sums: the 128-row tiles' four GEMM launches on the deferred map (MUL1), not the compact mixed
    // outputs', int8's or the fused finish's
    if (!o.t128 or !o.defer_affine or o.t128_zfit) o.t1s = 0;
    // the size classes: the 128-row tiles' arrays at their sorted positions (not the compact mixed outputs)
    if (!o.t128 or o.t128_zfit) o.size_class = false;
    // int8 gate|up and down: beside the 128-row tiles, the mixed outputs at their sorted positions; on MUL1 the deferred
    // map, on MCG its own GEMMs at the one center
    if (!o.t128 or o.t128_zfit or (geo.dec.codebook == .mul1 and !o.defer_affine) or (geo.dec.codebook == .mcg and o.int8_c2 != 1020)) o.int8 = 0;
    // the compact mixed outputs' mids clamp the gate's input only; int8's mids the gate's input or after the SiLU (Hy4-flash):
    // another clamp keeps the exact chain
    if (geo.limit != 0 and geo.clamp != .gate_in) {
        o.t128_zfit = false;
        if (geo.clamp != .silu_out) o.int8 = 0;
    }
    // the planted fault: an MCG int8 engine's (tests only)
    if (o.int8 == 0 or geo.dec.codebook != .mcg) o.int8_fault = false;
    // the fused finish: a row's one slot (top-1), the 128-row tiles (one down launch over both tables), whole 128-column
    // blocks a threadgroup, its staging within 32 KB
    if (geo.topk != 1 or !o.t128 or o.t128_bk128 or o.t128_zfit or o.size_class or o.int8 != 0 or (o.ncb != 2 and o.ncb != 4) or o.wsp != 0 or o.dfinBytes() > 32768) o.dfin = false;
    if (o.int8 != 0 or o.dfin) o.t1s = 0;
    return o;
}

fn prefillFor(geo: prefill.Geometry) !*prefill.Prefill {
    while (pf_lock.get().*.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
    defer pf_lock.get().*.store(0, .release);
    var free_slot: ?usize = null;
    for (&pf_cache.get().*, 0..) |*slot, i| {
        if (slot.*) |*p| {
            const g = p.geo;
            if (g.hidden == geo.hidden and g.inter == geo.inter and g.topk == geo.topk and g.experts == geo.experts and
                g.rate.n == geo.rate.n and g.dec.codebook == geo.dec.codebook and g.dec.window == geo.dec.window and g.limit == geo.limit and (g.limit == 0 or g.clamp == geo.clamp)) return p;
        } else if (free_slot == null) free_slot = i;
    }
    const i = free_slot orelse return error.Exl3EngineCacheFull;
    const o = pfOptionsFor(geo);
    pf_cache.get().*[i] = try prefill.Prefill.init(geo, o);
    if (!pf_logged.get().*) {
        pf_logged.get().* = true;
        std.debug.print("[turboexl3] prefill engaged: fused EXL3 GEMM chain (bm={d} dbuf={} unroll={} fragb={} intr={} sintr={} defer={} split={d} small={s} down_bk={d} down_ncb={d} froute={} aux={d} alay={d} t128={} t128_bk128={} t128_zfit={})\n", .{ o.bm, o.dbuf, o.unroll, o.fragb, o.intr, o.sintr, o.defer_affine, o.split, @tagName(o.small), o.downStage(), o.ncb, o.froute, o.aux, o.alay, o.t128, o.t128_bk128, o.t128_zfit });
    }
    if (o.size_class and !pf_class_logged.get().*) {
        pf_class_logged.get().* = true;
        std.debug.print("[turboexl3] prefill size classes engaged: a routed call's row-slot-sized arrays at multiples of {d} rows\n", .{prefill.size_class_rows});
    }
    if (o.t1s != 0 and !pf_t1s_logged.get().*) {
        pf_t1s_logged.get().* = true;
        std.debug.print("[turboexl3] prefill t1s engaged: the routed GEMMs' MUL1 byte sums from their subnormal pair sums (t1s {d}: t 2^-{d} into the matrix units; the same bytes)\n", .{ o.t1s, @as(u32, if (o.t1s == 2) 24 else 10) });
    }
    if (o.int8 != 0 and !pf_i8_logged.get().*) {
        pf_i8_logged.get().* = true;
        std.debug.print("[turboexl3] prefill int8 engaged: the routed gate|up and down GEMMs on int8 ({s}{s})\n", .{ if (o.int8 == 2) "per-token scales" else "per-block scales", if (geo.dec.codebook == .mcg) ", MCG weights at one scale" else if (o.int8_c2 == 1020) "" else ", weights centered at 509.5" });
    }
    // the fused finish's own line, at each geometry built with it (a handful a process; the served shape prints none), so
    // the line names what the geometry runs: the top-1 rows path's dfin beside a top-8 geometry's; the launch shapes it
    // names are the served constants
    if (o.dfin)
        std.debug.print("[turboexl3] prefill variant engaged: bm={d} small={s} t128={} cut={d} gu_ncb={d} dfin={} dfr={d} (topk {d}, experts {d})\n", .{ o.bm, @tagName(o.small), o.t128, prefill.t128_cut, prefill.gu_ncb, o.dfin, prefill.dfr, geo.topk, geo.experts });
    return &pf_cache.get().*[i].?;
}

pub fn freeArr(a: mlx.mlx_array) void {
    _ = mlx.mlx_array_free(a);
}

/// Routed SwiGLU experts over `x` [B, S, D] for the top-k `inds`/`scores` [B, S, K], in x's shape and dtype.
/// Rows up to `kernels.DECODE_ROWS_MAX` take the decode form `Config.decode_form` names (form 9 by default: four or five
/// launches); wider calls take the fused prefill chain (`moePrefill`), or refuse `Exl3EngineNotImplemented` when
/// `Config.prefill` or `Config.nax` is off (the host keeps its prefill arm for them). Gate, up and down must share a rate.
pub fn moe(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool) !mlx.mlx_array {
    _ = verify_rows;
    return moeSwiglu(s, x, bank, inds, scores, dec, 0, .gate_in);
}

/// `moe`'s chains with the SwiGLU's clamp `limit` (0: none, `moe` itself; `moeClamped`, `moeLing`) at `clamp` (where it
/// clamps, `format.ClampAt`; the models' entries pass it). The clamp is part of the decode and
/// prefill geometries, so a clamped call builds and caches its own kernels (fin7's and the mids' clamped variants) beside
/// the unclamped ones, and every other kernel is the unclamped chain's.
pub fn moeSwiglu(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: u32, clamp: format.ClampAt) !mlx.mlx_array {
    return moeSwigluWith(s, x, bank, inds, scores, dec, limit, clamp, .{});
}

/// `moeSwiglu` with the call's own choices (`prefill.Call`): its prefill rows take the fused finish (`Config.pf_dfin`)
/// only where the call keeps it and its geometry's engine was built with it; `.{ .dfin = false }` runs the served route,
/// down launches and finish on that engine, the same bytes. Decode rows have no such choice. `moeSwiglu` is this at
/// `.{}`.
pub fn moeSwigluWith(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: u32, clamp: format.ClampAt, call: prefill.Call) !mlx.mlx_array {
    if (!format.limitAdmitted(limit, clamp)) return error.InvalidExl3Clamp;
    const geo = try validateCall(x, bank, inds, scores);
    if (geo.gate_up.n != geo.down.n) return error.Exl3EngineNotImplemented;
    const xsh = mlx.getShape(x);
    const rows_c: c_int = xsh[0] * xsh[1];
    const rows: usize = @intCast(rows_c);
    const K: c_int = mlx.getShape(inds)[2];
    if (limit != 0 and !clamp_logged.get().*) {
        clamp_logged.get().* = true;
        std.debug.print("[turboexl3] clamped SwiGLU engaged (swiglu_limit {d}, clamp {t}): fin7's and the prefill mid's clamped variants\n", .{ limit, clamp });
    }
    if (rows > kernels.DECODE_ROWS_MAX) {
        if (!config.get().prefill or !config.get().nax) return error.Exl3EngineNotImplemented;
        return moePrefill(s, x, bank, inds, scores, dec, geo, rows, K, limit, clamp, call);
    }
    if (SlotStats.enabled()) SlotStats.record(s, inds, rows, @intCast(K)) catch {};
    const dgeo: decode.Geometry = .{ .hidden = @intCast(geo.hidden), .inter = @intCast(geo.width), .topk = @intCast(K), .rate = geo.gate_up, .dec = dec, .limit = limit, .clamp = clamp };
    // the operands the kernels take as the host holds them: x [rows, D] (bf16/f16/f32), slots [rows * K] (i32/u32), scores
    // [rows * K] (bf16/f16/f32); the kernels convert in place and write y in x's dtype, so no cast launches per layer. At one
    // row (`flatOperands`) the host's x [1, 1, D], inds and scores [1, 1, K] go as they are: every kernel indexes them flat
    // and MLX hands a launch row-contiguous inputs whatever their shape (copying one that is not, as the reshape did), so
    // three reshape ops fewer to evaluate per MoE layer of a serial step, the same bytes.
    const flat = flatOperands(rows);
    var x2 = mlx.mlx_array_new();
    defer freeArr(x2);
    var inds1 = mlx.mlx_array_new();
    defer freeArr(inds1);
    var s1 = mlx.mlx_array_new();
    defer freeArr(s1);
    if (!flat) {
        try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows_c, xsh[2] }, 2, s));
        try mlx.check(mlx.mlx_reshape(&inds1, inds, &[_]c_int{rows_c * K}, 1, s));
        try mlx.check(mlx.mlx_reshape(&s1, scores, &[_]c_int{rows_c * K}, 1, s));
    }
    const xk = if (flat) x else x2;
    const ik = if (flat) inds else inds1;
    const sk = if (flat) scores else s1;
    const kb: decode.Kernels.Bank = .{
        .gate_t = bank.gate.trellis,
        .gate_suh = bank.gate.suh,
        .gate_svh = bank.gate.svh,
        .up_t = bank.up.trellis,
        .up_suh = bank.up.suh,
        .up_svh = bank.up.svh,
        .down_t = bank.down.trellis,
        .down_suh = bank.down.suh,
        .down_svh = bank.down.svh,
    };
    // the clamp is in fin7's variant (forms 7, 8 and 9): a clamped call under form 3, 5 or 6 runs form 9, whose bytes those
    // forms share
    const configured = decodeForm();
    const form: u8 = if (limit != 0 and configured < 7) 9 else configured;
    if (form >= 7 and !decode_form_logged.get().*) {
        decode_form_logged.get().* = true;
        std.debug.print("[turboexl3] decode engaged: form {d} (form 3's bytes in fewer dependent launches)\n", .{form});
    }
    const y0 = if (form == 5 or form == 6)
        try (try kernels5For(dgeo, mlx.mlx_array_dtype(x))).moe(s, xk, ik, sk, kb, rows, form == 6)
    else
        try (try kernelsFor(dgeo, mlx.mlx_array_dtype(x))).moeForm(s, xk, ik, sk, kb, rows, form);
    defer freeArr(y0);
    var y = mlx.mlx_array_new();
    errdefer freeArr(y);
    try mlx.check(mlx.mlx_reshape(&y, y0, xsh.ptr, 3, s));
    return y;
}

/// Whether `moe` hands the decode kernels the host's operands without reshaping them: one row, where x [1, 1, D] and the
/// [1, 1, K] slots and scores are already the flat rows the kernels index.
pub fn flatOperands(rows: usize) bool {
    return rows == 1;
}

/// Prefill rows (> DECODE_ROWS_MAX) through the fused chain (`prefill.zig`): sorted by expert, the trellis decoded inside the
/// GEMMs' weight loader; output in x's shape and dtype.
/// `Config.pf_capture_dir`: each prefill call's routing (u32 [rows, K], the slots `moePrefill` reads) written to
/// <dir>/pf-<call>-r<rows>.u32 for the first 512 calls, so the prefill timing test can replay real routing
/// (TURBOEXL3_PF_INDS). The eval syncs every call: a capture run, never a timed one.
const PfCapture = struct {
    const calls = Global(u32, "root_PfCapture_calls", 0);
    extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;
    extern "c" fn fwrite(ptr: *const anyopaque, size: usize, n: usize, f: *anyopaque) usize;
    extern "c" fn fclose(f: *anyopaque) c_int;

    fn record(s: mlx.mlx_stream, routes: mlx.mlx_array, rows: usize) !void {
        const dir = config.get().pf_capture_dir orelse return;
        if (calls.get().* >= 512) return;
        defer calls.get().* += 1;
        const inds1 = try hostRoutes(s, routes);
        defer freeArr(inds1);
        const n = mlx.mlx_array_size(inds1);
        var path_buf: [512]u8 = undefined;
        const path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/pf-{d:0>4}-r{d}.u32", .{ dir, calls.get().*, rows }, 0);
        const f = fopen(path, "wb") orelse return error.CaptureOpen;
        defer _ = fclose(f);
        const ptr: *const anyopaque = switch (mlx.mlx_array_dtype(inds1)) {
            .int32 => @ptrCast(mlx.mlx_array_data_int32(inds1) orelse return error.NullData),
            .uint32 => @ptrCast(mlx.mlx_array_data_uint32(inds1) orelse return error.NullData),
            else => return error.CaptureDtype,
        };
        if (fwrite(ptr, 4, n, f) != n) return error.CaptureWrite;
    }
};

fn moePrefill(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, geo: Geometry, rows: usize, K: c_int, limit: u32, clamp: format.ClampAt, call: prefill.Call) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    const rows_c: c_int = @intCast(rows);
    const pf = try prefillFor(.{ .hidden = @intCast(geo.hidden), .inter = @intCast(geo.width), .topk = @intCast(K), .experts = @intCast(geo.experts), .rate = geo.gate_up, .dec = dec, .limit = limit, .clamp = clamp });
    var x2 = mlx.mlx_array_new();
    defer freeArr(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows_c, xsh[2] }, 2, s));
    var inds1 = mlx.mlx_array_new();
    defer freeArr(inds1);
    try mlx.check(mlx.mlx_reshape(&inds1, inds, &[_]c_int{rows_c * K}, 1, s));
    PfCapture.record(s, inds1, rows) catch |e| std.debug.print("[turboexl3] prefill capture failed: {s}\n", .{@errorName(e)});
    var s1 = mlx.mlx_array_new();
    defer freeArr(s1);
    try mlx.check(mlx.mlx_reshape(&s1, scores, &[_]c_int{rows_c * K}, 1, s));
    const ops: prefill.Operands = .{
        .gate_t = bank.gate.trellis,
        .gate_suh = bank.gate.suh,
        .gate_svh = bank.gate.svh,
        .up_t = bank.up.trellis,
        .up_suh = bank.up.suh,
        .up_svh = bank.up.svh,
        .down_t = bank.down.trellis,
        .down_suh = bank.down.suh,
        .down_svh = bank.down.svh,
    };
    const y0 = if (pf.opts.t128) try pf.moeT128WithCall(s, x2, inds1, s1, ops, rows, mlx.mlx_array_dtype(x), null, null, call) else try pf.moeWith(s, x2, inds1, s1, ops, rows, mlx.mlx_array_dtype(x), null);
    defer freeArr(y0);
    var y = mlx.mlx_array_new();
    errdefer freeArr(y);
    try mlx.check(mlx.mlx_reshape(&y, y0, xsh.ptr, 3, s));
    return y;
}

/// `moe` plus an already gated shared expert, added at the routed output's rounding point.
pub fn moeWithShared(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool, shared: mlx.mlx_array) !mlx.mlx_array {
    if (mlx.mlx_array_dtype(shared) != mlx.mlx_array_dtype(x) or mlx.mlx_array_size(shared) != mlx.mlx_array_size(x)) return error.BadExl3Shape;
    const routed = try moe(s, x, bank, inds, scores, dec, verify_rows);
    defer freeArr(routed);
    var y = mlx.mlx_array_new();
    errdefer freeArr(y);
    try mlx.check(mlx.mlx_add(&y, routed, shared, s));
    return y;
}

/// The MoE with its gated shared expert in form 9's launches (models/qwen38/api.zig)
pub const moeFusedShared = qwen38.moeFusedShared;
pub const moeFusedSharedRouted = qwen38.moeFusedSharedRouted;

/// DeepSeek-V4's clamped SwiGLU (inference/model.py's Expert at `swiglu_limit`; GLM's is the same) over the routed experts:
/// `moe` with each row-slot's gate clamped from above at `limit` and its up to [-limit, limit] before the SiLU, in f32 on
/// the projections' f16-rounded outputs (an integer limit is exact in f16, so the clamp before or after that rounding is
/// the same). Decode rows run form 9's launches with fin7's clamped variant (`decode.text_fin7c`; forms 7 and 8 where the
/// config names them, form 9 for forms 3, 5 and 6, whose bytes it shares), prefill rows the fused chain with the clamped
/// mid (`prefill.text_mid_t128c` as served); `moe`'s refusals hold (prefill rows need `Config.prefill` and `Config.nax`;
/// gate, up and down at one rate). The routing weight: the reference model multiplies the f32 activation by it before w2
/// and rounds that product to x's dtype; here, as in `moe`, it multiplies the down projection's f16-rounded output in the
/// score-weighted f32 sum (the same value up to rounding, the down projection being linear). No fused shared-expert entry
/// takes a clamp (a clamped Kernels3 refuses `sharedAdmitted`): the caller runs a clamped shared expert itself.
/// `limit` in 1..128, else error.InvalidExl3Clamp. `ref.moeRowClamped` is the reference.
pub fn moeClamped(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: c_int) !mlx.mlx_array {
    if (limit <= 0 or limit > 128) return error.InvalidExl3Clamp;
    return moeSwiglu(s, x, bank, inds, scores, dec, @intCast(limit), .gate_in);
}
const clamp_logged = Global(bool, "root_clamp_logged", false);

/// `moeSwiglu`'s prefill chain at top-1 over gathered rows (an expert streamer's prompt calls over its slot bank:
/// Ling-3.1's `ling.moeLingRows`): row-slot p reads x's row `rows[p]` (x [n, hidden], the layer's activation) in the
/// chain's prepare (`prefill.text_prep_rows`), runs the expert at slot `inds[p]` at weight `scores[p]`, and y [S, hidden]
/// in `out_dtype` holds row-slot p's output at row p. No gathered copy of x is made, and the prepare rounds every x value
/// to f16 through f32 whatever x's dtype, so row p is, bit for bit, row p of `moeSwiglu` at top-1 over `take(x, rows)` in
/// any float dtype holding the same values (x [1, S, hidden], inds and scores [1, S, 1]), its y rounded once to
/// `out_dtype` (the chain's finish stores the one f32 sum in `out_dtype`, as an astype of an f32 y does): the same
/// geometry, so the same cached engine and launches but the prepare. x [n, hidden] bf16, f16 or f32; rows u32 [S], each
/// below n (not checked: the caller's routing); inds u32 or i32 [S] (slots of the bank); scores f32, bf16 or f16 [S]; S
/// more than `kernels.DECODE_ROWS_MAX` (a caller pads a smaller call, as `moe`'s prefill callers do); `out_dtype` bf16,
/// f16 or f32; `limit` 0 (none) to 128 at `clamp`, as `moeSwiglu` takes them, else error.InvalidExl3Clamp.
/// `Config.prefill` and `Config.nax` as `moe`'s prefill rows; gate, up and down at one rate. GLM-5.3-Flash's
/// `moeClampedRows` (glm53f-fused) is this chain at `limit` 1 to 128 and `gate_in`.
pub fn moeSwigluRows(s: mlx.mlx_stream, x: mlx.mlx_array, rows: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: u32, clamp: format.ClampAt, out_dtype: mlx.mlx_dtype) !mlx.mlx_array {
    return moeSwigluRowsWith(s, x, rows, bank, inds, scores, dec, limit, clamp, out_dtype, .{});
}

/// `moeSwigluRows` with the call's own choices (`prefill.Call`): the call takes the fused finish (`Config.pf_dfin`) only
/// where it keeps it and its geometry's engine was built with it; `.{ .dfin = false }` runs the served route, down
/// launches and finish on that engine (`Prefill.moeT128WithCall`), the same bytes. `moeSwigluRows` is this at `.{}`.
pub fn moeSwigluRowsWith(s: mlx.mlx_stream, x: mlx.mlx_array, rows: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: u32, clamp: format.ClampAt, out_dtype: mlx.mlx_dtype, call: prefill.Call) !mlx.mlx_array {
    return swigluRows(s, x, rows, bank, inds, scores, dec, limit, clamp, out_dtype, null, call);
}

/// `moeClamped`'s prefill chain at top-1 over gathered rows (GLM-5.3-Flash's prompt calls over an expert streamer's slot
/// bank, models/glm53f): row-slot p reads x's row `rows[p]`, runs the expert at slot `inds[p]` at weight `scores[p]`, and y
/// [S, hidden] in `out_dtype` holds row-slot p's output at row p. The gather is in the chain's prepare
/// (`prefill.text_prep_rows`), so no gathered copy of x is made, and the prepare rounds every x value to f16 whatever x's
/// dtype: row p is, bit for bit, row p of `moeClamped` at top-1 over `take(x, rows)` in any float dtype holding the same
/// values (x [1, S, hidden], inds and scores [1, S, 1]), its y rounded once to `out_dtype` (the chain's finish stores the
/// one f32 sum in `out_dtype`, as an astype of an f32 y does). x [n, hidden] bf16, f16 or f32; rows u32 [S], each below n
/// (not checked: the caller's routing); inds u32 or i32 [S] (slots of the bank); scores f32, bf16 or f16 [S]; S more than
/// `kernels.DECODE_ROWS_MAX` (the chain's rows: a caller pads a smaller call, as moeClamped's callers do); `out_dtype` bf16,
/// f16 or f32; `limit` 1..128, else error.InvalidExl3Clamp. `Config.prefill` and `Config.nax` as `moe`'s prefill rows;
/// gate, up and down at one rate.
pub fn moeClampedRows(s: mlx.mlx_stream, x: mlx.mlx_array, rows: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: c_int, out_dtype: mlx.mlx_dtype) !mlx.mlx_array {
    if (limit <= 0 or limit > 128) return error.InvalidExl3Clamp;
    return swigluRows(s, x, rows, bank, inds, scores, dec, @intCast(limit), .gate_in, out_dtype, null, .{});
}

/// `moeClampedRows` over a call whose `inds` hold at most `call_experts` distinct slots (the caller's count, 1 or more;
/// more slots than that in inds is the caller's error, not checked): with `Config.pf_t128_zfit` the mixed launch's compact
/// outputs take `prefill.t128ZCap` rows (64 an expert, at most S) in place of S. The same bytes.
pub fn moeClampedRowsFit(s: mlx.mlx_stream, x: mlx.mlx_array, rows: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: c_int, out_dtype: mlx.mlx_dtype, call_experts: u32) !mlx.mlx_array {
    if (call_experts == 0) return error.BadExl3Shape;
    if (limit <= 0 or limit > 128) return error.InvalidExl3Clamp;
    return swigluRows(s, x, rows, bank, inds, scores, dec, @intCast(limit), .gate_in, out_dtype, call_experts, .{});
}

/// The rows chain's body (`moeSwigluRowsWith`, `moeClampedRows`, `moeClampedRowsFit`): `limit` 0 (none) to 128 at
/// `clamp`; `call_experts` as `moeClampedRowsFit`'s (null: the call's row count bounds the compact outputs); `call` as
/// `moeSwigluRowsWith`'s.
fn swigluRows(s: mlx.mlx_stream, x: mlx.mlx_array, rows: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: u32, clamp: format.ClampAt, out_dtype: mlx.mlx_dtype, call_experts: ?u32, call: prefill.Call) !mlx.mlx_array {
    if (!format.limitAdmitted(limit, clamp)) return error.InvalidExl3Clamp;
    if (!config.get().prefill or !config.get().nax) return error.Exl3EngineNotImplemented;
    const xsh = mlx.getShape(x);
    const rs = mlx.getShape(rows);
    if (xsh.len != 2 or xsh[0] <= 0 or xsh[1] <= 0 or @mod(xsh[1], 128) != 0) return error.BadExl3Shape;
    if (rs.len != 1 or rs[0] <= 0 or !std.mem.eql(c_int, rs, mlx.getShape(inds)) or !std.mem.eql(c_int, rs, mlx.getShape(scores))) return error.BadExl3Shape;
    const S: usize = @intCast(rs[0]);
    if (S <= kernels.DECODE_ROWS_MAX) return error.Exl3EngineNotImplemented;
    const xd = mlx.mlx_array_dtype(x);
    const id = mlx.mlx_array_dtype(inds);
    const sd = mlx.mlx_array_dtype(scores);
    if ((xd != .bfloat16 and xd != .float32 and xd != .float16) or mlx.mlx_array_dtype(rows) != .uint32 or
        (id != .uint32 and id != .int32) or (sd != .float32 and sd != .bfloat16 and sd != .float16) or
        (out_dtype != .bfloat16 and out_dtype != .float32 and out_dtype != .float16)) return error.BadExl3Dtype;
    const geo = try bankGeometry(bank, xsh[1]);
    if (geo.gate_up.n != geo.down.n) return error.Exl3EngineNotImplemented;
    if (limit != 0 and !clamp_logged.get().*) {
        clamp_logged.get().* = true;
        std.debug.print("[turboexl3] clamped SwiGLU engaged (swiglu_limit {d}, clamp {t}): fin7's and the prefill mid's clamped variants\n", .{ limit, clamp });
    }
    const pf = try prefillFor(.{ .hidden = @intCast(geo.hidden), .inter = @intCast(geo.width), .topk = 1, .experts = @intCast(geo.experts), .rate = geo.gate_up, .dec = dec, .limit = limit, .clamp = clamp });
    const ops: prefill.Operands = .{
        .gate_t = bank.gate.trellis,
        .gate_suh = bank.gate.suh,
        .gate_svh = bank.gate.svh,
        .up_t = bank.up.trellis,
        .up_suh = bank.up.suh,
        .up_svh = bank.up.svh,
        .down_t = bank.down.trellis,
        .down_suh = bank.down.suh,
        .down_svh = bank.down.svh,
    };
    if (pf.opts.t128) return pf.moeT128WithCall(s, x, inds, scores, ops, S, out_dtype, rows, call_experts, call);
    return pf.moeWith(s, x, inds, scores, ops, S, out_dtype, rows);
}

/// DeepSeek-V4.1's clamped routed experts over an expert streamer's slot banks (models/deepseek_v41/api.zig)
pub const banked_rows_max = deepseek_v41.banked_rows_max;
pub const banked_skip_id = deepseek_v41.banked_skip_id;
pub const BankedHalf = deepseek_v41.BankedHalf;
pub const moeClampedBanked = deepseek_v41.moeClampedBanked;
pub const moeClampedBankedAs = deepseek_v41.moeClampedBankedAs;
pub const BankedSel = deepseek_v41.BankedSel;
pub const group_variants = deepseek_v41.group_variants;
pub const groupVariantOf = deepseek_v41.groupVariantOf;
pub const moeClampedBankedSel = deepseek_v41.moeClampedBankedSel;
pub const moeClampedBankedV = deepseek_v41.moeClampedBankedV;
pub const moeClampedBankedSelV = deepseek_v41.moeClampedBankedSelV;
pub const moeClampedBankedGateUp = deepseek_v41.moeClampedBankedGateUp;
pub const moeClampedBankedGateUpSel = deepseek_v41.moeClampedBankedGateUpSel;
pub const moeClampedBankedGateUpV = deepseek_v41.moeClampedBankedGateUpV;
pub const moeClampedBankedGateUpSelV = deepseek_v41.moeClampedBankedGateUpSelV;
pub const moeClampedBankedDown = deepseek_v41.moeClampedBankedDown;
pub const moeClampedBankedDownSel = deepseek_v41.moeClampedBankedDownSel;
pub const moeClampedBankedDownV = deepseek_v41.moeClampedBankedDownV;
pub const moeClampedBankedDownSelV = deepseek_v41.moeClampedBankedDownSelV;

/// Ling-3.1-flash's routed experts: unclamped, or clamped after the SiLU, stacked and banked, and a streamer's prompt call
/// over gathered rows (models/ling/api.zig)
pub const moeLing = ling.moeLing;
pub const moeLingRows = ling.moeLingRows;
/// `moeLing` and `moeLingRows` with the call's own choices (`prefill.Call`: the fused finish or the served ending, a call at
/// a time; the outside plugin's PF_DFIN whole-call switch)
pub const moeLingWith = ling.moeLingWith;
pub const moeLingRowsWith = ling.moeLingRowsWith;
pub const moeLingBanked = ling.moeLingBanked;
pub const moeLingBankedSel = ling.moeLingBankedSel;
pub const moeLingBankedGateUp = ling.moeLingBankedGateUp;
pub const moeLingBankedDown = ling.moeLingBankedDown;
/// Inkling 2's routed experts with its softcapped SwiGLU, stacked and banked, and a streamer's prompt call over gathered
/// rows (models/inkling2/api.zig)
pub const moeInkling2 = inkling2.moeInkling2;
pub const moeInkling2With = inkling2.moeInkling2With;
pub const moeInkling2Rows = inkling2.moeInkling2Rows;
pub const moeInkling2RowsWith = inkling2.moeInkling2RowsWith;
pub const moeInkling2Banked = inkling2.moeInkling2Banked;
pub const moeInkling2BankedSel = inkling2.moeInkling2BankedSel;
pub const moeInkling2BankedGateUp = inkling2.moeInkling2BankedGateUp;
pub const moeInkling2BankedDown = inkling2.moeInkling2BankedDown;
/// Ling-3.1-flash's shared expert at decode rows: the gate and the up in one launch with the host's SwiGLU and the down's
/// prepare in its pairs' second finishes, then the down's GEMV (models/ling/shared.zig)
pub const lingSharedExpert = ling.sharedExpert;
pub const lingSharedTakes = ling.sharedTakes;
pub const lingSigmoidTable = ling.sigmoidTable;
/// Ling-3.1-flash's prefill SwiGLU epilogue: up's finish at prompt rows running the host's SwiGLU of the gate's value
/// and its own (models/ling/swiglu.zig)
pub const lingUpSwiglu = ling.upSwiglu;
/// The same over a W_hat the caller decoded once (models/ling/swiglu.zig `upSwigluW`)
pub const lingUpSwigluW = ling.upSwigluW;
/// Ling-3.1-flash's routed combine at prompt rows, joined and JOINLESS (models/ling/combine.zig)
pub const ling_combine = @import("models/ling/combine.zig");
/// Ling-3.1-flash's MLA attention at decode rows in the latent (models/ling/mla_latent.zig)
pub const mlaLatentDecode = ling.mlaLatentDecode;
/// Test seam: every engine this process compiled freed and its slot emptied (the decode, dense, prefill and grouped
/// caches, and the banked, shared-head and F3 states keyed by those engines' addresses, which go first so no stale
/// key names a reused slot). For a test that runs more geometries in one process than a served model does
/// (`engine_cache_slots`); the stream synchronized, no call in flight and no engine pointer held. A later call compiles
/// its geometry again.
pub fn releaseEngines() void {
    banked.releaseAll();
    shared_heads.releaseAll();
    f3.releaseAll();
    deepseek_v41.releaseGrouped();
    {
        while (cache_lock.get().*.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
        defer cache_lock.get().*.store(0, .release);
        for (&cache.get().*) |*slot| if (slot.*) |*k| {
            k.deinit();
            slot.* = null;
        };
        for (&cache5.get().*) |*slot| if (slot.*) |*k| {
            k.deinit();
            slot.* = null;
        };
    }
    {
        while (dense_lock.get().*.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
        defer dense_lock.get().*.store(0, .release);
        for (&dense_cache.get().*) |*slot| if (slot.*) |*d| {
            d.deinit();
            slot.* = null;
        };
    }
    {
        while (pf_lock.get().*.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
        defer pf_lock.get().*.store(0, .release);
        for (&pf_cache.get().*) |*slot| if (slot.*) |*p| {
            p.deinit();
            slot.* = null;
        };
    }
}

/// The engines `releaseEngines` would free: the decode (forms 3 and 5), dense and prefill caches' filled slots.
pub const EnginesHeld = struct { decode: usize = 0, dense: usize = 0, prefill: usize = 0 };
pub fn enginesHeld() EnginesHeld {
    var n: EnginesHeld = .{};
    for (cache.get().*) |s| n.decode += @intFromBool(s != null);
    for (cache5.get().*) |s| n.decode += @intFromBool(s != null);
    for (dense_cache.get().*) |s| n.dense += @intFromBool(s != null);
    for (pf_cache.get().*) |s| n.prefill += @intFromBool(s != null);
    return n;
}

test "turboexl3 root: the routing diagnostics read a strided route view row by row (TURBOEXL3_GPU=1)" {
    _ = std.c.getenv("TURBOEXL3_GPU") orelse return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.mlx_default_gpu_stream_new();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var g = try @import("core/test_support.zig").Graph.init(std.heap.page_allocator, s);
    defer g.deinit();
    // [1, 3, 8] u32 routes; a call's top-6 is the column slice [:, :, 0..6], a strided view (a router's top-k slice).
    // Each row's first six are experts 0-5 and its last two are its own (100 + 2r, 101 + 2r): the view's 18 slots are 6
    // experts at multiplicity 3, while the raw buffer's first 18 words hold 10 distinct experts.
    var full: [24]u32 = undefined;
    for (0..3) |r| for (0..8) |c| {
        full[r * 8 + c] = if (c < 6) @intCast(c) else @intCast(100 + 2 * r + (c - 6));
    };
    const all = try g.hostArray(std.mem.sliceAsBytes(full[0..]), &.{ 1, 3, 8 }, .uint32);
    const view = try g.slice(all, &.{ 0, 0, 0 }, &.{ 1, 3, 6 }, &.{ 1, 1, 1 });
    // SlotStats: 6 distinct experts, each at multiplicity 3
    const d0 = SlotStats.distinct_total.get().*[3];
    const m0 = SlotStats.mult.get().*[3][3];
    try SlotStats.record(s, view, 3, 6);
    try t.expectEqual(@as(u64, 6), SlotStats.distinct_total.get().*[3] - d0);
    try t.expectEqual(@as(u64, 6), SlotStats.mult.get().*[3][3] - m0);
    // PfCapture: the file holds the view's 18 slots in row-major order
    const C = struct {
        extern "c" fn mkdtemp(template: [*:0]u8) ?[*:0]u8;
        extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;
        extern "c" fn fread(ptr: *anyopaque, size: usize, n: usize, f: *anyopaque) usize;
        extern "c" fn fclose(f: *anyopaque) c_int;
        extern "c" fn unlink(path: [*:0]const u8) c_int;
        extern "c" fn rmdir(path: [*:0]const u8) c_int;
    };
    var tmpl = "/tmp/turboexl3-pfcap-XXXXXX".*;
    const dir = std.mem.span(C.mkdtemp(&tmpl) orelse return error.TmpDir);
    defer _ = C.rmdir(dir.ptr);
    const saved = config.get().*;
    defer config.configure(saved) catch unreachable;
    var cfg = saved;
    cfg.pf_capture_dir = dir;
    try config.configure(cfg);
    const call = PfCapture.calls.get().*;
    if (call >= 512) return error.SkipZigTest;
    try PfCapture.record(s, view, 3);
    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/pf-{d:0>4}-r3.u32", .{ dir, call }, 0);
    defer _ = C.unlink(path.ptr);
    const f = C.fopen(path.ptr, "rb") orelse return error.CaptureMissing;
    var got: [18]u32 = undefined;
    const n = C.fread(&got, 4, got.len, f);
    _ = C.fclose(f);
    try t.expectEqual(@as(usize, 18), n);
    for (0..3) |r| for (0..6) |c| try t.expectEqual(@as(u32, @intCast(c)), got[r * 6 + c]);
}

test "turboexl3 root: releaseEngines empties every engine cache (a no-op on empty ones)" {
    releaseEngines();
    const n = enginesHeld();
    try std.testing.expectEqual(@as(usize, 0), n.decode + n.dense + n.prefill);
}

test {
    _ = config;
    _ = format;
    _ = spec;
    _ = lane;
    _ = decode;
    _ = ref;
    _ = unfused;
    _ = prefill;
}

test "turboexl3 root: the served prefill options follow the config, and the decode form is the config's" {
    const t = std.testing;
    const saved = config.get().*;
    defer config.configure(saved) catch unreachable;
    // the served set takes the 128-row tiles in fragment order; the vector-layout prep / mid / finish and bm 128 do not
    const o = pfOptions();
    try t.expect(o.valid() and o.t128 and o.alay == 2 and o.bm == 64);
    var v = o;
    v.bm = 128;
    try t.expect(!v.valid());
    v = o;
    v.alay = 0;
    v.aux = 8;
    try t.expect(!v.valid());
    try config.configure(.{ .pf_alay = 0, .pf_t128 = false, .decode_form = 5 });
    const p = pfOptions();
    try t.expect(p.alay == 0 and !p.t128);
    try t.expectEqual(@as(u8, 5), decodeForm());
    decode_form_override.get().* = 3;
    defer decode_form_override.get().* = null;
    try t.expectEqual(@as(u8, 3), decodeForm());
    // the routed prefill's launch shapes are constants at the served values (V1's knobs: the remainder cut 64, gate|up's
    // column blocks 1, the fused finish's staging rows 32, bm 64, the mixed launch); the fused finish is off by default,
    // from its field; at Ling's routed geometries (n 40 and 32) it is valid, and a top-8 geometry drops it (a row's slots
    // in other tiles)
    try t.expect(prefill.t128_cut == 64 and prefill.gu_ncb == 1 and prefill.dfr == 32 and o.bm == 64 and o.small == .mixed and !o.dfin);
    for ([_]u32{ 40, 32 }) |n| {
        const g1: prefill.Geometry = .{ .hidden = 4096, .inter = 1280, .topk = 1, .experts = 512, .rate = format.Rate.fromN(n).?, .dec = .mul1, .limit = 10, .clamp = .silu_out };
        var g8 = g1;
        g8.topk = 8;
        try config.configure(.{});
        try t.expect(pfOptionsFor(g1).valid() and pfOptionsFor(g1).t128 and !pfOptionsFor(g1).dfin);
        try config.configure(.{ .pf_dfin = true });
        const q = pfOptionsFor(g1);
        try t.expect(q.valid() and q.t128 and q.dfin and q.bm == 64);
        const q8 = pfOptionsFor(g8);
        try t.expect(q8.valid() and !q8.dfin);
        // a call's ending on those engines (`prefill.Call`): the top-1 engine's own is the fused finish, a call that
        // declines it the served ending; the top-8 engine has the served ending whatever the call keeps
        try t.expect(prefill.endOf(q, .{}) == .dfin and prefill.endOf(q, .{ .dfin = false }) == .served and prefill.endOf(q8, .{}) == .served);
        // the fused finish needs the 128-row tiles (one down launch over both tables): without them it drops it
        try config.configure(.{ .pf_t128 = false, .pf_dfin = true });
        const m = pfOptionsFor(g1);
        try t.expect(m.valid() and m.small == .mixed and !m.dfin);
    }
}

/// turboexl3's module state (`Global`): what a host that shares its objects' state registers (mlx-serve:
/// `src/shared_all.zig`).
pub const shared_state = .{
    cache_lock,
    cache,
    SlotStats.calls,
    SlotStats.calls_rows,
    SlotStats.slots_total,
    SlotStats.distinct_total,
    SlotStats.mult,
    cache5,
    decode_form_logged,
    decode_form_override,
    dense_lock,
    dense_cache,
    unrot_failed_said,
    pf_lock,
    pf_cache,
    pf_logged,
    pf_class_logged,
    pf_i8_logged,
    PfCapture.calls,
    clamp_logged,
    attn_io.shared_state,
    config.shared_state,
    decode_merge.shared_state,
    dense.shared_state,
    gdn_out.shared_state,
    banked.shared_state,
    f3.shared_state,
    shared_heads.shared_state,
    ricursive.shared_state,
    qwen38.shared_state,
    deepseek_v41.shared_state,
    ling.shared_state,
    ling_combine.shared_state,
    glm53f.shared_gu.shared_state,
    glm53f.pair_ks.shared_state,
    hy4f_qrope.shared_state,
    hy4f_rms.shared_state,
};

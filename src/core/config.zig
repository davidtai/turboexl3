//! The choices a consumer makes once, before its first call (`configure`). The defaults are the served configuration;
//! every other launch shape is a constant of the file that reads it. A kernel cache keeps what it built, so a change
//! after the first launch reaches only the geometries built after it.
const std = @import("std");
const Global = @import("global.zig").Global;

pub const Config = struct {
    /// The routed decode chain's form: 3, 5, 6, 7, 8 or 9, each with form 3's bytes (the GPU tests hold forms 5 and 6, and
    /// 7, 8 and 9, to form 3 byte for byte). 5 and 6 share one decode among the row-slots that chose an expert (three and
    /// two launches); 7 keeps fin / dfin's H128s in registers, 8 also moves the prepare into the gate|up launch, and 9 runs
    /// 8 at one row and 7 from two.
    decode_form: u8 = 9,
    /// Form 9's output tiles per GEMV threadgroup from two rows (`decode.Kernels3.bt9`): 0 keeps the engine's (2), 4 runs
    /// four. Launch shape only (the K partition, so every sum, does not depend on it): the same bytes. A geometry's
    /// engine reads it when it is made.
    decode_bt9: u8 = 0,
    /// The resident routed decode's gate|up and down GEMVs (form 3's gu3 / down3) on the x texts (`decode.text_gu3x`,
    /// `text_down3x`): each tile's words by a 32-bit index from the expert base and, at integer rates, the tile's 64-bit
    /// window without the variable funnel (a geometry whose expert passes 2^32 tile words keeps the 64-bit index); the
    /// same reads, decodes and FMA order, so the same bytes. A geometry's engine reads it when it is made.
    decode_iop: bool = false,
    /// The routed MUL1 decode's byte sums t as subnormal halves (`decode.newT1sKernels`: lane/helpers.metal's EXL3_T1V
    /// 16, t 2^-24, the GEMVs' sums times 2^24 before the fold): form 9's one-row gate|up launch and the x texts' GEMVs.
    /// The same exact t, so the same bytes as route 3's texts (false, a diagnosis only). On by default; it acts where
    /// `decode_iop` names the x texts on a MUL1 geometry, whose engine reads it when it is made (MCG decodes no t).
    decode_t1s: bool = true,
    /// Gate|up K slices per GEMV threadgroup of the fused shared expert (of its 20): 1, 2, 4, 5, 10 or 20. Launch shape
    /// only.
    shared_spt: u32 = 4,
    /// The fused shared expert from two rows with fin7s folded into the gate|up launch (gu3sf: one dependent launch
    /// fewer); false keeps gu3s + fin7s. The same bytes.
    fused_fin_fold: bool = true,
    /// The prefill GEMMs' A operands in fragment order per 16 (2) or 32 (1) elements, or natural (0). The same bytes.
    pf_alay: u8 = 2,
    /// Each expert's full 128-row runs in 128-row prefill tiles. The same bytes.
    pf_t128: bool = true,
    /// The routed prefill's finish as the down GEMM's epilogue (`prefill.Options.dfin`): every top-1 routed prefill call
    /// (an expert streamer's prompt calls, `moeSwigluRows`, or `moe` at top-1), the down launch writing y; a call can
    /// decline it (`prefill.Call`, the `...With` entries) for the served ending of the same engine. The same bytes.
    pf_dfin: bool = false,
    /// The routed prefill's down GEMM in 128-deep K stages (`prefill.Options.bk128`: two 64-deep sub-stages per buffer
    /// between barriers). The same bytes.
    pf_bk128: bool = false,
    /// A routed prefill simdgroup whose rows end within its first 16 multiplies only that fragment row
    /// (`prefill.Options.half_rows`). The same bytes.
    pf_half_rows: bool = false,
    /// Both routed prefill GEMMs' 128-row tile launches in 128-deep K stages, the mixed launches at their own depth
    /// (`prefill.Options.t128_bk128`; with `pf_t128`). The same bytes.
    pf_t128_bk128: bool = false,
    /// Beside the 128-row tiles, the mixed launch's outputs at the rows they hold (`prefill.Options.t128_zfit`; with
    /// `pf_t128`): each expert's remainder back to back, in arrays of `prefill.t128ZCap` rows where the caller names the
    /// call's experts (`root.moeClampedRowsFit`). The same bytes.
    pf_t128_zfit: bool = false,
    /// The routed prefill's row-slot-sized arrays (prep's, both GEMMs' and mid's outputs, and y) allocated at the call's
    /// row-slots rounded up to a multiple of `prefill.size_class_rows` (`prefill.Options.size_class`; with `pf_t128`,
    /// without `pf_t128_zfit`): successive calls' buffers then match MLX's cache, which reuses a buffer only within two
    /// pages of a request. The kernels run over the call's rows and nothing reads the padding. The same bytes.
    pf_size_class: bool = false,
    /// The routed prefill's gate|up and down GEMMs on int8 (`prefill.Options.int8`, with `pf_t128` and without
    /// `pf_t128_zfit`; lossy): 1 each activation 128-block at its own scale, 2 one scale a row (per token); 0 the exact chain.
    pf_int8: u8 = 0,
    /// The int8 GEMMs' weight center, doubled (`prefill.Options.int8_c2`, trunk_q8.zig's GEMMs): a MUL1 weight is int8
    /// q = round((t - 510) / 4) of its byte sum t, halves rounded up, and each epilogue rebuilds it as 4 A q + (c A + C).
    /// 1020 (c = 510: the texts GLM-5.3-Flash serves, half a unit of t high on average) or 1019 (c = 509.5, centered: the
    /// texts' `_c` variants, the center a template argument). int8_center.zig pins both over every codeword.
    pf_int8_c2: u16 = 1020,
    /// The red checks' planted fault in the MCG int8 GEMMs, routed and trunk (`prefill.Options.int8_fault`, trunk_q8.zig's
    /// I8F; tests only, outputs wrong): their epilogue rebuilds at a scale 127 / 120 off. Needs `pf_int8` or
    /// `pf_trunk_int8`
    pf_int8_fault: bool = false,
    /// A dense linear's prefill rows on int8 at the host's shapes (`trunk_q8.shapes`; lossy): `Dense.linearOn`'s matmul
    /// path as trunk_q8.zig's int8 prepare (one scale a row), int8 decode and int8 GEMM with the finish, on MUL1 packs on the
    /// NAX path; false (or a shape the host did not name) the chain.
    pf_trunk_int8: bool = false,
    /// With `pf_trunk_int8`, at its shapes: also the inner products a host splits off `linear` at prefill rows (lossy):
    /// `Dense.innerOf` and `innerOn` on the matmul path, the row pieces (`root.linearPiecesBegin` hands them int8 wq), and
    /// ATTN-IN's and ATTN-OUT's GEMMs (`attn_io.prefillInner`) on trunk int8's launches up to z, the host's finish after
    /// (trunk_q8.zig's module comment). False keeps them on the chain.
    pf_trunk_int8_inner: bool = false,
    /// The routed prefill's deferred MUL1 map (`prefill.Options.defer_affine`): its GEMMs sum each input times a codeword's
    /// byte sum and apply the affine map once per output. False decodes every weight to its f16 value first (the reference's
    /// rounding, the dense prefill's): exact either way, a rounding apart, the floor arm beside an int8 arm's NLL. The routed
    /// int8 GEMMs need the map (`pf_int8` is refused without it).
    pf_defer_affine: bool = true,
    /// Routed prefill rows on the fused GEMM chain; false refuses them (`error.Exl3EngineNotImplemented`).
    prefill: bool = true,
    /// The device passes MLX's NAX gate (an M5-class GPU and macOS 26.2 or later), the consumer's to say. False keeps
    /// every kernel built on MLX's NAX tiles off: routed prefill rows are refused (`error.Exl3EngineNotImplemented`), and
    /// a dense linear's prefill rows dequantize + run MLX's matmul instead of the register-path GEMM. Below the M5 those
    /// GEMMs compute wrong.
    nax: bool = true,
    /// Dense decode linears in one launch (DEC-ONE); false the three-launch chain. The same bytes.
    dec_one: bool = true,
    /// A one-row dense decode call on its trunk shape's entry of `dense.one_row_table` (Ling-3.1-flash's shapes on the M5
    /// Max: output tiles per GEMV threadgroup, and DEC-ONE's prepare inside the launch or in its own); a shape the table
    /// does not name keeps the rest of this configuration's. Launch shape only: the same bytes.
    dec_one_row_table: bool = false,
    /// Ling-3.1-flash's router (`ling.routerLogits`) at a call of 2 rows or more over the f16 weight on the rows launch
    /// (`turboexl3_ling_router_logits_hr`, `_pred_hr`, `_pred_sig_hr`): each router threadgroup 16 logits of each row of a
    /// group of up to 4 rows, every weight word read once for them, each row's statements the served launch's. The same
    /// bytes.
    router_rows: bool = false,
    /// DEC-ONE's GEMV variant (`dense.dec_variants`, `dense_variants` of them; 0 today's): another schedule of the same
    /// reads, decodes and sums, so the same bytes. A dense shape's engine reads it when it is made.
    dense_variant: u8 = 0,
    /// The three-launch chain's output tiles per GEMV threadgroup at 5 to 8 decode rows (a verify's widths past DEC-ONE):
    /// 0 keeps `dense.Dense.btAt`'s, 2 runs two. Launch shape only (a row's sums do not depend on it): the same bytes. A
    /// dense shape's engine reads it when it is made.
    chain_bt: u8 = 0,
    /// DEC-ONE's output tiles per GEMV threadgroup at each decode row count (index: the call's rows, 1 to 4; 0 the
    /// default, `dense.Dense.btFor`'s): 1, 2, 4 or 8. Launch shape only (a row's sums do not depend on it), so the same
    /// bytes. A dense shape's engine reads it when it is made.
    dec_bt: [5]u8 = @splat(0),
    /// The row chunks of the dense decode GEMV chain: at most 8 rows, a chunk of 6 to 8 rows on the lean GEMV text (its
    /// codeword loop by input element); false keeps chunks of at most 5 rows, all on the plain GEMV text. The same bytes.
    dense_lean: bool = true,
    /// Chunks of 5 rows in a GEMV launch of `dense.Dense.lean_bt2_threadgroups` or more at BT 1 on the lean text at BT 2
    /// (`dense.Dense.wideLean`: DeepSeek-V4.1's LM head, wq_b and wo_a at 5, 9 and 10 rows); false keeps them on
    /// text_dgemv at BT 1. The same bytes.
    dense_lean5: bool = true,
    /// The dense decode chain's lean chunks (`dense.Dense.leanAt`: 6 to 8 rows a chunk, and 5 where `dense_lean5` takes
    /// them) on the matrix units (`dense.text_dgemv_mma`): each weight decoded once into the MMA's operand, half x half
    /// products exact in f32, each 16-deep sum added to f32 accumulators. Reorder-class, NOT the same bytes. Needs `nax`.
    /// A dense shape's engine reads it when it is made.
    dense_mma: bool = false,
    /// The banked decode's row-slots of one packed id per GEMV lead threadgroup (`moeClampedBanked`): 2 pairs them, 4 runs
    /// the grouped texts, which take up to four and skip a row-slot whose id is `skip_id` (no decode, its y row 0). The
    /// same bytes for every other row-slot.
    banked_group: u32 = 2,
    /// hw4b: the grouped texts with an M = 3 member path (`decode.text_gu3bgm3`, `text_down3bgm3`) for a lead with three
    /// members (today's run the M = 4 path, a fourth member's FMAs padding). The same bytes. Needs `banked_group` 4.
    banked_m3: bool = false,
    /// hw2: the grouped banked gate|up and down GEMVs' variants (`decode.group_variants`, `banked_variants` of them; 0
    /// today's): other schedules of the same reads, decodes and sums, so the same bytes, on the grouped texts the call
    /// runs (today's, or hw4b's with `banked_m3`). Any but 0 needs `banked_group` 4.
    banked_variant_gu: u8 = 0,
    banked_variant_dn: u8 = 0,
    /// Ling-3.1-flash's MLA attention in the latent (`ling.mlaLatentDecode`): launch 2 with each sub-chunk's latents and
    /// rope keys staged in f32 in threadgroup memory (`mla_latent.Attn.stage`). The same bytes.
    mla_latent_stage: bool = false,
    /// The same launch on the matrix units (`mla_latent.Attn` `nax_served`; `turboexl3_ling_mla_attn_nax`): the query
    /// rounded to the cache's dtype, the scores and the weighted sums on MLX steel's NAX tiles into f32. Not the same
    /// bytes: a host serves it where the words move no output (the plugin: the MTP head, whose drafts the exact verify
    /// checks). Ahead of `mla_latent_stage` at every call it takes (a bf16 or f16 cache), which keeps the rest.
    mla_latent_nax: bool = false,
    /// Ling-3.1-flash's MLA prompt attention over the rope-once cache (`ling.mlaFlashPrefillRope1`: each head's nope keys
    /// and the token's one roped key read in place, the expanded key never built); off refuses the calls. The same bytes
    /// as `ling.mlaFlashPrefill` over the expanded key.
    mla_rope_once: bool = false,
    /// The grouped banked GEMVs as persistent threadgroups (`banked_ptg.text_gu3bgp`, `text_down3bgp`, or hw4b's with
    /// `banked_m3`): each runs the call's work items in turn from one lead list, so no threadgroup runs for a row-slot that
    /// leads nothing and no work item scans its members. The same work items, so the same bytes. Needs `banked_group` 4.
    banked_ptg: bool = false,
    /// A diagnostic: each routed decode call's routing read back (a sync per call), its expert multiplicities printed
    /// every 480 calls.
    slot_stats: bool = false,
    /// wave3: the whole banked call (`moeClampedBanked`, `moeClampedBankedAs`) on the grouped texts in three launches
    /// where five run (models/deepseek_v41/banked_wave3.zig): prep2bg zeroing the arrival counters, then each GEMV with
    /// its finish run by the last threadgroup to arrive at each finish unit (fin7's after the gate|up, dfin3's after the
    /// down). The same words. Needs `banked_group` 4; a geometry's banked state reads it at its first whole call.
    banked_wave3: bool = false,
    /// A diagnostic: the first 512 routed prefill calls' routing written under this directory (a sync per call).
    pf_capture_dir: ?[]const u8 = null,
    /// The routed prefill GEMMs' occupancy variant (`prefill.Options.occ`: 1 the trellis words and A rows by 32-bit
    /// offsets; 0 the served kernels), where the 128-row tiles run (`pf_t128`). The same bytes.
    pf_occ: u8 = 0,
    /// The red checks' planted fault in `pf_occ`'s variant (`prefill.Options.occ_fault`; tests only, outputs wrong).
    pf_occ_fault: bool = false,
    /// The routed prefill GEMMs' MUL1 byte sums from their subnormal pair sums (`prefill.Options.t1s`: 1 t 2^-10 into the
    /// matrix units, 2 t 2^-24, the epilogue's A scaled back; 3 the red checks' planted fault, outputs wrong; 0 the served
    /// kernels), where the 128-row tiles run on a MUL1 geometry. The same bytes (1, 2).
    pf_t1s: u8 = 0,

    /// Whether every field holds a value the library serves.
    pub fn valid(c: Config) bool {
        const forms = [_]u8{ 3, 5, 6, 7, 8, 9 };
        const spts = [_]u32{ 1, 2, 4, 5, 10, 20 };
        return std.mem.indexOfScalar(u8, &forms, c.decode_form) != null and
            std.mem.indexOfScalar(u32, &spts, c.shared_spt) != null and c.pf_alay <= 2 and c.pf_int8 <= 2 and
            (c.pf_int8_c2 == 1020 or c.pf_int8_c2 == 1019) and (!c.pf_trunk_int8_inner or c.pf_trunk_int8) and
            (c.pf_defer_affine or c.pf_int8 == 0) and (!c.pf_int8_fault or c.pf_int8 != 0 or c.pf_trunk_int8) and
            (c.banked_group == 2 or c.banked_group == 4) and (!c.banked_m3 or c.banked_group == 4) and
            (!c.banked_ptg or c.banked_group == 4) and
            c.banked_variant_gu < banked_variants and c.banked_variant_dn < banked_variants and
            ((c.banked_variant_gu == 0 and c.banked_variant_dn == 0) or c.banked_group == 4) and
            c.dense_variant < dense_variants and decBtValid(c.dec_bt) and
            (!c.banked_wave3 or (c.banked_group == 4 and !ptgSet(c))) and
            (c.decode_bt9 == 0 or c.decode_bt9 == 4) and (c.chain_bt == 0 or c.chain_bt == 2) and
            (!c.dense_mma or c.nax) and c.pf_occ <= 1 and c.pf_t1s <= 3;
    }

    /// Whether `c` also names the persistent grouped GEMVs (`banked_ptg`, where this build has that field; false where
    /// it has none): wave3 runs GEMV grids of its own, so a configuration naming both is refused
    fn ptgSet(c: Config) bool {
        return if (@hasField(Config, "banked_ptg")) c.banked_ptg else false;
    }

    fn decBtValid(bt: [5]u8) bool {
        if (bt[0] != 0) return false;
        for (bt[1..]) |b| if (b != 0 and b != 1 and b != 2 and b != 4 and b != 8) return false;
        return true;
    }
};

/// The grouped banked GEMVs' variant count (`decode.group_variants.len`, checked there).
pub const banked_variants: u8 = 12;
/// DEC-ONE's GEMV variant count (`dense.dec_variants.len`, checked there).
pub const dense_variants: u8 = 8;

const current = Global(Config, "config_current", .{});

/// Sets the process's configuration; refused (nothing changed) when a field holds a value the library does not serve.
pub fn configure(c: Config) error{InvalidTurboexl3Config}!void {
    if (!c.valid()) return error.InvalidTurboexl3Config;
    current.get().* = c;
}

/// The configuration in force.
pub fn get() *const Config {
    return &current.get().*;
}

test "turboexl3 config: the defaults are valid and served; an unserved form, slice count or layout is refused" {
    const t = std.testing;
    const d: Config = .{};
    try t.expect(d.valid());
    try t.expectEqual(@as(u8, 9), d.decode_form);
    try t.expect(d.prefill and d.nax and d.dec_one and d.pf_t128 and !d.slot_stats and d.pf_capture_dir == null);
    for ([_]u8{ 3, 5, 6, 7, 8, 9 }) |f| try t.expect((Config{ .decode_form = f }).valid());
    for ([_]u8{ 0, 4, 10 }) |f| try t.expect(!(Config{ .decode_form = f }).valid());
    // form 9's tiles from two rows: 0 (the engine's) or 4
    try t.expect(d.decode_bt9 == 0 and (Config{ .decode_bt9 = 4 }).valid());
    for ([_]u8{ 1, 2, 3, 8 }) |b| try t.expect(!(Config{ .decode_bt9 = b }).valid());
    // the chain's tiles at 5 to 8 rows: 0 (the engine's) or 2
    try t.expect(d.chain_bt == 0 and (Config{ .chain_bt = 2 }).valid());
    for ([_]u8{ 1, 3, 4, 8 }) |b| try t.expect(!(Config{ .chain_bt = b }).valid());
    // the x texts: off by default
    try t.expect(!d.decode_iop);
    try t.expect((Config{ .decode_iop = true }).valid());
    // the routed MUL1 decode's subnormal byte sums: on by default; off valid (a diagnosis)
    try t.expect(d.decode_t1s);
    try t.expect((Config{ .decode_iop = true, .decode_t1s = false }).valid());
    try t.expect(!(Config{ .shared_spt = 3 }).valid());
    try t.expect(!(Config{ .pf_alay = 3 }).valid());
    // the routed prefill's fused finish: off by default
    try t.expect(!d.pf_dfin and (Config{ .pf_dfin = true }).valid());
    // the int8 center: 510 (today's texts) by default, 509.5 served, any other refused
    try t.expectEqual(@as(u16, 1020), d.pf_int8_c2);
    try t.expect((Config{ .pf_int8 = 1, .pf_int8_c2 = 1019 }).valid());
    for ([_]u16{ 0, 1018, 1021, 510 }) |c2| try t.expect(!(Config{ .pf_int8_c2 = c2 }).valid());
    // trunk int8's inner products ride trunk int8; the routed int8 rides the deferred map
    try t.expect(!d.pf_trunk_int8_inner and d.pf_defer_affine);
    try t.expect((Config{ .pf_trunk_int8 = true, .pf_trunk_int8_inner = true }).valid());
    try t.expect(!(Config{ .pf_trunk_int8_inner = true }).valid());
    try t.expect((Config{ .pf_defer_affine = false }).valid());
    try t.expect(!(Config{ .pf_defer_affine = false, .pf_int8 = 1 }).valid());
    try t.expectEqual(@as(u32, 2), d.banked_group);
    try t.expect((Config{ .banked_group = 4 }).valid());
    for ([_]u32{ 0, 1, 3, 8 }) |g| try t.expect(!(Config{ .banked_group = g }).valid());
    try t.expect(!d.banked_m3);
    try t.expect((Config{ .banked_group = 4, .banked_m3 = true }).valid());
    try t.expect(!(Config{ .banked_group = 2, .banked_m3 = true }).valid());
    try t.expect(d.banked_variant_gu == 0 and d.banked_variant_dn == 0);
    for (1..banked_variants) |v| {
        try t.expect((Config{ .banked_group = 4, .banked_variant_gu = @intCast(v) }).valid());
        try t.expect((Config{ .banked_group = 4, .banked_variant_dn = @intCast(v) }).valid());
        try t.expect((Config{ .banked_group = 4, .banked_m3 = true, .banked_variant_gu = @intCast(v), .banked_variant_dn = @intCast(v) }).valid());
        try t.expect(!(Config{ .banked_variant_gu = @intCast(v) }).valid());
        try t.expect(!(Config{ .banked_variant_dn = @intCast(v) }).valid());
    }
    try t.expect(!(Config{ .banked_group = 4, .banked_variant_gu = banked_variants }).valid());
    try t.expect(!(Config{ .banked_group = 4, .banked_variant_dn = banked_variants }).valid());
    try t.expect(d.dense_lean);
    // the lean chunks on the matrix units: off by default, served only on the NAX path
    try t.expect(!d.dense_mma);
    try t.expect((Config{ .dense_mma = true }).valid());
    try t.expect(!(Config{ .dense_mma = true, .nax = false }).valid());
    try t.expect(d.fused_fin_fold);
    try t.expect(!d.dec_one_row_table);
    try t.expect((Config{ .dec_one_row_table = true }).valid());
    try t.expect(!d.router_rows and (Config{ .router_rows = true }).valid());
    try t.expect(!d.mla_latent_stage and (Config{ .mla_latent_stage = true }).valid());
    // the NAX launch: off by default, with the stage (ahead of it)
    try t.expect(!d.mla_latent_nax);
    try t.expect((Config{ .mla_latent_nax = true }).valid());
    try t.expect((Config{ .mla_latent_nax = true, .mla_latent_stage = true }).valid());
    try t.expect(!d.mla_rope_once);
    try t.expect((Config{ .mla_rope_once = true }).valid());
    // DEC-ONE's variants and output tiles: today's by default, every variant and tile count served, others refused
    try t.expectEqual(@as(u8, 0), d.dense_variant);
    try t.expectEqualSlices(u8, &.{ 0, 0, 0, 0, 0 }, &d.dec_bt);
    for (0..dense_variants) |v| try t.expect((Config{ .dense_variant = @intCast(v) }).valid());
    try t.expect(!(Config{ .dense_variant = dense_variants }).valid());
    for ([_]u8{ 1, 2, 4, 8 }) |b| try t.expect((Config{ .dec_bt = .{ 0, b, b, b, b } }).valid());
    for ([_]u8{ 3, 5, 16 }) |b| try t.expect(!(Config{ .dec_bt = .{ 0, 0, 0, b, 0 } }).valid());
    try t.expect(!(Config{ .dec_bt = .{ 2, 0, 0, 0, 0 } }).valid());
    const saved = current.get().*;
    defer current.get().* = saved;
    try t.expectError(error.InvalidTurboexl3Config, configure(.{ .decode_form = 4 }));
    try t.expectEqual(saved.decode_form, get().decode_form);
    try configure(.{ .decode_form = 3, .dec_one = false });
    try t.expectEqual(@as(u8, 3), get().decode_form);
    try t.expect(!get().dec_one);
}

/// This file's module state (`Global`): what a host that shares its units' state registers.
pub const shared_state = .{current};

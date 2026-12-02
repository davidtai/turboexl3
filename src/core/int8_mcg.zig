//! The int8 GEMMs' weights on MCG packs (Hy4-flash's): the routed int8 GEMMs (prefill.zig's `text_gemm_i8m`,
//! `text_gemm_i8dm`) and trunk int8's (trunk_q8.zig on `prefill.header_i8m`) multiply each MCG weight w (the codebook
//! value, `format.decodeMcg`: the f16 sum of the hashed codeword's two halves) as the int8 q = rint(w 127 / W) with
//! W = 3.94921875, the largest |w| over the 65,536 codewords (`exl3pf_q8` in kernels/prefill/i8m_helpers.metal, halves
//! to even as Metal's rint), and their epilogues rebuild it as q W / 127: one scale, no offset (the codebook is symmetric,
//! so the rebuild needs no center). MLX-free: std and format.zig only (`zig test src/core/int8_mcg.zig`).
const std = @import("std");
const format = @import("format.zig");

/// The codewords' count: every 16-bit codeword
pub const codewords: usize = 1 << 16;

/// The largest |w| over the codewords (f16 0x43E6), the scale's numerator
pub const w_max: f32 = 3.94921875;
/// `EXL3PF_Q8M_R` and `EXL3PF_Q8M_S` as the kernels' f32 constants
pub const r: f32 = 127.0 / w_max;
pub const s: f32 = w_max / 127.0;

/// MCG's weight of codeword `cw` as the kernels read it (`exl3_decode<1>`: the f16 sum, widened)
pub fn weight(cw: u16) f32 {
    return format.f16BitsToF32(format.decodeMcg(cw));
}

/// `exl3pf_q8` (i8m_helpers.metal): rint(w r) in f32, halves to even
pub fn q8(cw: u16) i32 {
    const y = weight(cw) * r;
    var q = @round(y);
    // @round takes halves away from zero; rint takes them to the even neighbour
    if (@abs(y - @trunc(y)) == 0.5 and @mod(q, 2.0) != 0) q -= std.math.sign(y);
    return @intFromFloat(q);
}

/// Over every codeword: the rebuild's error against MCG's weight (w - q s, f64), its mean and rms, the weights' rms, the
/// largest |w|, the range of q and the halves met
pub const Stats = struct { mean: f64, rms: f64, w_rms: f64, w_abs_max: f32, q_min: i32, q_max: i32, halves: u32 };

pub fn stats() Stats {
    var sum: f64 = 0;
    var sq: f64 = 0;
    var ww: f64 = 0;
    var st: Stats = .{ .mean = 0, .rms = 0, .w_rms = 0, .w_abs_max = 0, .q_min = 127, .q_max = -127, .halves = 0 };
    for (0..codewords) |i| {
        const cw: u16 = @intCast(i);
        const w = weight(cw);
        const q = q8(cw);
        const y = w * r;
        st.halves += @intFromBool(@abs(y - @trunc(y)) == 0.5);
        const e = @as(f64, w) - @as(f64, @as(f32, @floatFromInt(q)) * s);
        sum += e;
        sq += e * e;
        ww += @as(f64, w) * w;
        st.w_abs_max = @max(st.w_abs_max, @abs(w));
        st.q_min = @min(st.q_min, q);
        st.q_max = @max(st.q_max, q);
    }
    const n: f64 = @floatFromInt(codewords);
    st.mean = sum / n;
    st.rms = @sqrt(sq / n);
    st.w_rms = @sqrt(ww / n);
    return st;
}

const testing = std.testing;

test "turboexl3 int8 mcg: over all 65,536 MCG codewords |w| tops at 3.94921875, so q = rint(w 127 / 3.94921875) spans -127 .. 127 with no clamp; the rebuild q 3.94921875 / 127 is unbiased (mean |e| < 1e-5) at rms 0.008966, 0.72 % of the weights' rms 1.2441" {
    const st = stats();
    try testing.expectEqual(w_max, st.w_abs_max);
    try testing.expectEqual(@as(u16, 0x43E6), format.f32ToF16Bits(w_max));
    try testing.expectEqual(@as(i32, -127), st.q_min);
    try testing.expectEqual(@as(i32, 127), st.q_max);
    try testing.expect(@abs(st.mean) < 1e-5);
    try testing.expectApproxEqAbs(@as(f64, 0.008966), st.rms, 0.000002);
    try testing.expectApproxEqAbs(@as(f64, 1.24411), st.w_rms, 0.00002);
    // the rebuild's error is the rounding's: at most half a step, rms near a uniform rounding's s / sqrt(12)
    try testing.expect(st.rms <= 1.01 * @as(f64, s) / @sqrt(12.0));
    try testing.expect(st.rms / st.w_rms < 0.0073);
}

test "turboexl3 int8 mcg: q8 rounds to nearest, halves to even, and every q rebuilds within half a step of its weight" {
    for (0..codewords) |i| {
        const cw: u16 = @intCast(i);
        const w = weight(cw);
        const q = q8(cw);
        const e = @abs(@as(f64, w) - @as(f64, @as(f32, @floatFromInt(q)) * s));
        try testing.expect(e <= 0.5 * @as(f64, s) * 1.0001);
    }
    // the halves rule on its own (rint's): 2.5 -> 2, 3.5 -> 4, -2.5 -> -2
    const H = struct {
        fn rint(y: f32) f32 {
            var q = @round(y);
            if (@abs(y - @trunc(y)) == 0.5 and @mod(q, 2.0) != 0) q -= std.math.sign(y);
            return q;
        }
    };
    try testing.expectEqual(@as(f32, 2), H.rint(2.5));
    try testing.expectEqual(@as(f32, 4), H.rint(3.5));
    try testing.expectEqual(@as(f32, -2), H.rint(-2.5));
    try testing.expectEqual(@as(f32, -4), H.rint(-3.5));
    try testing.expectEqual(@as(f32, 3), H.rint(2.6));
}

//! Hy4-flash's int8 prefill levels (the quant plugin turboexl3_hy4f's and the model plugin hy4f's
//! TURBOEXL3_HY4F_PF_INT8; lossy, off by default): 1 the routed experts' prompt GEMMs on int8 at a scale each activation
//! 128-block (`Config.pf_int8` 1), 2 the same at one scale a row (`Config.pf_int8` 2: a row of the latent 1536 is 12
//! blocks, so it fits), 3 level 1 and the attention projections at prompt rows on trunk int8 (`Config.pf_trunk_int8` at
//! `trunkShapes(3)`: q_a, q_b, kv_a, linear_gate and o_proj at both head counts), 4 level 1 and every trunk linear
//! (`trunkShapes(4)`: the latent MoE's down and up, the shared expert and layer 0's dense MLP too). Hy4's packs are MCG:
//! the int8 weights are rint(w 127 / 3.94921875) (core/int8_mcg.zig), one center. Decode and verify rows stay exact.
const pg2 = @import("pg2.zig");
const trunk_q8 = @import("../../core/trunk_q8.zig");

/// Whether `l` is an attention projection (level 3's)
pub fn attn(l: pg2.Linear) bool {
    const std = @import("std");
    for ([_][]const u8{ "q_a", "q_b.", "kv_a", "linear_gate.", "o_proj." }) |p| if (std.mem.startsWith(u8, l.name, p)) return true;
    return false;
}

/// The trunk int8 shapes of level `level` (3: the attention projections; 4: every linear of `pg2.trunk`; else none),
/// written to `out` (the caller keeps it while the shapes are in force). Any rate: the 2.08 pack's trunk is K4 and every
/// (K, N) is one family's.
pub fn trunkShapes(level: u8, out: *[pg2.trunk.len]trunk_q8.Shape) []const trunk_q8.Shape {
    var n: usize = 0;
    for (pg2.trunk) |l| {
        if (level == 4 or (level == 3 and attn(l))) {
            out[n] = .{ .k = l.k, .n = l.n };
            n += 1;
        }
    }
    return out[0..n];
}

test "turboexl3 hy4f int8 levels: level 3 names the eight attention shapes, level 4 all twelve trunk shapes, levels 0 to 2 none; every shape takes trunk int8 (out a multiple of 128, in of 128)" {
    const std = @import("std");
    var b: [pg2.trunk.len]trunk_q8.Shape = undefined;
    for ([_]u8{ 0, 1, 2 }) |lv| try std.testing.expectEqual(@as(usize, 0), trunkShapes(lv, &b).len);
    try std.testing.expectEqual(@as(usize, 8), trunkShapes(3, &b).len);
    for (trunkShapes(3, &b)) |sh| {
        var hit = false;
        for (pg2.trunk) |l| hit = hit or (attn(l) and l.k == sh.k and l.n == sh.n);
        try std.testing.expect(hit);
    }
    var b4: [pg2.trunk.len]trunk_q8.Shape = undefined;
    const lv4 = trunkShapes(4, &b4);
    try std.testing.expectEqual(pg2.trunk.len, lv4.len);
    // no level-4-only shape is an attention shape's (K, N): level 3 runs the attention projections alone
    for (pg2.trunk) |l| {
        if (attn(l)) continue;
        for (trunkShapes(3, &b)) |sh| try std.testing.expect(sh.k != l.k or sh.n != l.n);
    }
    for (lv4) |sh| try std.testing.expect(sh.n % trunk_q8.bn == 0 and sh.k % 128 == 0);
}

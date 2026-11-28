// `prefill.Options.t1s` (EXL3_PF_T1S, defined ahead of the header): small_helpers_1's deferred MUL1 map and weight with the
// byte sums t reaching the matrix units from their subnormal pair sums (lane/helpers.metal's route 16: bs = rr - 255 ((rr >>
// 8) & 0x00FF00FF), whose two halves read as halfs are exactly p 2^-24, p = b0 + b1 and b2 + b3 <= 510, so their half sum
// is t 2^-24 exactly: t <= 1020 < 1024 stays subnormal and needs no rounding). 1: that sum times 2^14, t 2^-10 (a normal
// half, exact), and the epilogue's A times 2^10; 2: the subnormal sum itself, t 2^-24, and A times 2^24; 3 (the red checks
// only, outputs wrong): 1 with t + 1 at every odd codeword. Every product x t 2^-k is the served x t times a power of two,
// exact in f32 as the served one is, so the f32 sums are the served sums times 2^-k, and fma(acc, A 2^k, C sx) is the served
// fma(acc, A, C sx) to the bit. The served weight costs a multiply, two mask-and-adds, a shift-add, a constant add and a
// half subtract; this one a multiply, a shift, a mask, a multiply-add, a half add and (1) a half multiply.
inline void exl3pf_affine(thread NAXTile<float, 2, 2>& Dt, const device float* xsr, int nb, int rows, uint L) {
    const float MA0 = float(as_type<half>(ushort(0x1EEEu)));
#if EXL3_PF_T1S == 2
    const float MA = MA0 * 16777216.0f;
#else
    const float MA = MA0 * 1024.0f;
#endif
    const float MC = 1024.0f * MA0 + float(as_type<half>(ushort(0xC931u)));
    const int fm = int(((L >> 2u) & 4u) | ((L >> 1u) & 3u));
    for (short mm = 0; mm < 2; ++mm) {
        for (short hh = 0; hh < 2; ++hh) {
            const int r = fm + 8 * hh + 16 * mm;
            float sx = 0.0f;
            if (r < rows) for (int q = 0; q < nb; ++q) sx += xsr[ulong(r) * ulong(nb) + q];
            for (short nn = 0; nn < 2; ++nn) {
                for (short jj = 0; jj < 4; ++jj) Dt.frag_at(mm, nn)[hh * 4 + jj] = fma(Dt.frag_at(mm, nn)[hh * 4 + jj], MA, MC * sx);
            }
        }
    }
}
inline half exl3pf_mul1_t1s(uint cw) {
    const uint rr = cw * 0x83DCD12Du;
    const half2 h = as_type<half2>(rr - 255u * ((rr >> 8u) & 0x00FF00FFu));
#if EXL3_PF_T1S == 2
    return h.x + h.y;
#elif EXL3_PF_T1S == 3
    return (h.x + h.y) * 16384.0h + half(float(cw & 1u) * 0.0009765625f);
#else
    return (h.x + h.y) * 16384.0h;
#endif
}
template <int CB, int DF> inline half exl3pf_w(uint cw) {
    if (DF != 0) return exl3pf_mul1_t1s(cw);
    return exl3_decode<CB>(cw);
}

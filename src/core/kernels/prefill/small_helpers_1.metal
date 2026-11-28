// the deferred MUL1 map on a 32 x 32 accumulator block: lane L holds rows fm + 8 h + 16 mm (BaseNAXFrag::get_coord); each
// row's input sum is its NB per-128-block partials (prep / mid); rows past `rows` are never stored
inline void exl3pf_affine(thread NAXTile<float, 2, 2>& Dt, const device float* xsr, int nb, int rows, uint L) {
    const float MA = float(as_type<half>(ushort(0x1EEEu)));
    const float MC = 1024.0f * MA + float(as_type<half>(ushort(0xC931u)));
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
// a decoded weight for the GEMMs: the codebook value, or (DF, MUL1) the codeword's byte sum t in [0, 1020], exact in f16; the
// epilogue then applies w = A t + C as A acc + C sum(x) (A = half 0x1EEE, C = 1024 A + half 0xC931)
template <int CB, int DF> inline half exl3pf_w(uint cw) {
    if (DF != 0) return exl3_mul1_th(cw);
    return exl3_decode<CB>(cw);
}

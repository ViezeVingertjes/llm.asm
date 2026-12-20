"""Generate the slim K-quant decode GEMVs k_gemv_q4k_s / k_gemv_q5k_s and
splice them into kernels/gfx803/decode_qwen4.s between // >>> KQS and
// <<< KQS.

usage: python -I tools/gen_kqs.py kernels/gfx803/decode_qwen4.s

kernel(q5, 2) also writes a two-token variant (_s2: each weight read serves
tokens b and b + 1). Measured for a 2-token forward, it is only ~7% faster
than two passes of _s, so it is not generated."""
import sys

o = []


def e(s=""):
    o.append(s)


def kernel(q5, nt):
    name = f"k_gemv_{'q5k' if q5 else 'q4k'}_s{'2' if nt == 2 else ''}"
    bs = 176 if q5 else 144
    qso = 48 if q5 else 16
    vg = 64 if nt == 2 else 44
    e("// ----------------------------------------------------------------------------")
    e(f"// {name}: y[b*M + r] (+)= W[r] . x[b] for {'Q5_K' if q5 else 'Q4_K'} with K % 512 == 0,")
    e("// one row per 32-lane half (4 rows per group), x read straight from memory,")
    e("// K walked in steps of 2 super-blocks. Lane l takes super-block l >> 4 of the")
    e("// step and qs bytes 8p .. 8p + 7 (p = l & 15): values 8 (p & 3) .. + 7 of")
    e("// sub-block 2 (p >> 2) (low nibbles) and of sub-block 2 (p >> 2) + 1 (high)")
    if q5:
        e("// and their high bits: qh bytes 8 (p & 3) .. + 7, bits 2 (p >> 2), + 1.")
    if nt == 2:
        e("// Two tokens per workgroup row: b = 2 * group y and b + 1 (if < T, +0xf8).")
        e("// grid = ((M + 3) / 4, (T + 1) / 2, 1), block = 128")
    else:
        e("// grid = ((M + 3) / 4, batch, 1), block = 128")
    e("// +0 w, +8 x, +0x10 y, +0x18 u32 M, +0x1c u32 K, +0x20 u32 row_stride,")
    e("// +0x24 u32 flags (bit0 add, bit1 * sigmoid(scale[b]), scale: u64 at +0x30)")
    e(f"// @k {name} vgpr={vg} sgpr=56 lds=0 block=128")
    e(".p2align 8")
    e(f"{name}:")
    e("    s_load_dwordx8 s[24:31], s[0:1], 0x0        // w x y M K")
    e("    s_load_dwordx2 s[32:33], s[0:1], 0x20       // row_stride flags")
    if nt == 2:
        e("    s_load_dword s45, s[0:1], 0xf8              // T")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_mov_b32 m0, -1")
    e("    s_mov_b32 s4, s24")
    e("    s_mov_b32 s5, s25")
    e("    MKV s5, s6, s7")
    if nt == 2:
        e("    s_lshl_b32 s44, s3, 1                       // b: the first token")
    else:
        e("    s_mov_b32 s44, s3                           // b")
    e("    s_mul_i32 s36, s44, s31")
    e("    s_lshl_b32 s36, s36, 2")
    e("    s_add_u32 s8, s26, s36                      // x + b * K * 4")
    e("    s_addc_u32 s9, s27, 0")
    e("    MKV s9, s10, s11")
    if nt == 2:
        e("    s_add_u32 s46, s44, 1                       // b + 1")
        e("    s_lshl_b32 s47, s31, 2                      // its x: + K * 4")
        e("    s_cmp_lt_u32 s46, s45")
        e("    s_cselect_b32 s47, s47, 0                   // past T: read b's again")
    e("    s_mov_b32 s12, s28")
    e("    s_mov_b32 s13, s29")
    e("    MKV s13, s14, s15")
    e("    v_and_b32 v1, 31, v0                        // lane")
    e("    v_lshrrev_b32 v2, 5, v0")
    e("    s_lshl_b32 s36, s2, 2")
    e("    v_add_u32 v3, vcc, s36, v2                  // row")
    e("    v_cmp_gt_u32 vcc, s30, v3")
    e("    s_and_b64 exec, exec, vcc")
    e(f"    s_cbranch_execz .L{name}_end")
    e("    v_mul_lo_u32 v4, v3, s32                    // row bytes")
    e("    v_lshrrev_b32 v5, 4, v1                     // super-block in the step")
    e(f"    v_mul_u32_u24 v2, {bs}, v5")
    e("    v_add_u32 v4, vcc, v4, v2                   // its header")
    e("    v_and_b32 v2, 15, v1                        // p")
    e("    v_lshlrev_b32 v7, 3, v2")
    e(f"    v_add_u32 v7, vcc, {qso}, v7")
    e("    v_add_u32 v7, vcc, v4, v7                   // its qs bytes")
    if q5:
        e("    v_and_b32 v42, 3, v2")
        e("    v_lshlrev_b32 v42, 3, v42")
        e("    v_add_u32 v41, vcc, 16, v42")
        e("    v_add_u32 v41, vcc, v4, v41                 // its qh bytes")
        e("    v_lshrrev_b32 v42, 2, v2")
        e("    v_lshlrev_b32 v42, 1, v42                   // 2i: its qh bit")
    e("    v_lshlrev_b32 v8, 10, v5")
    e("    v_lshrrev_b32 v9, 2, v2")
    e("    v_lshlrev_b32 v9, 8, v9")
    e("    v_add_u32 v8, vcc, v8, v9")
    e("    v_and_b32 v9, 3, v2")
    e("    v_lshlrev_b32 v9, 5, v9")
    e("    v_add_u32 v8, vcc, v8, v9                   // its x bytes")
    e("    v_lshrrev_b32 v9, 2, v2                     // i: sub-blocks j = 2i, 2i + 1")
    e("    v_cmp_le_u32 s[34:35], 2, v9                // j >= 4")
    e("    v_and_b32 v9, 1, v9")
    e("    v_lshlrev_b32 v9, 4, v9                     // 16 (i & 1): the word of s[j]")
    e("    v_mov_b32 v6, 0")
    if nt == 2:
        e("    v_mov_b32 v43, 0")
    e("    s_lshr_b32 s39, s31, 9                      // steps")
    e(f".L{name}_k:")
    e("    buffer_load_dwordx4 v[10:13], v4, s[4:7], 0 offen      // d dmin scales")
    e("    buffer_load_dwordx2 v[14:15], v7, s[4:7], 0 offen      // qs")
    nw = 2
    if q5:
        e("    buffer_load_dwordx2 v[39:40], v41, s[4:7], 0 offen     // qh")
        nw = 3
    for t in range(nt):
        xr = 16 if t == 0 else 44
        so = "0" if t == 0 else "s47"
        for c, off in enumerate((0, 16, 128, 144)):
            e(f"    buffer_load_dwordx4 v[{xr + 4 * c}:{xr + 4 * c + 3}], v8, s[8:11], {so} offen offset:{off}")
    e(f"    v_add_u32 v4, vcc, {2 * bs}, v4")
    e(f"    v_add_u32 v7, vcc, {2 * bs}, v7")
    if q5:
        e(f"    v_add_u32 v41, vcc, {2 * bs}, v41")
    e("    v_add_u32 v8, vcc, 2048, v8")
    nx = 4 * nt
    e(f"    s_waitcnt vmcnt({nx})")
    e("""    // scale / min pairs (bytes j, j + 1): j < 4: sc = s[j] & 63,
    // m = s[j + 4] & 63; j >= 4: sc = s[j + 4] & 15 | (s[j - 4] >> 6) << 4,
    // m = s[j + 4] >> 4 | (s[j] >> 6) << 4
    v_cndmask_b32 v32, v11, v12, s[34:35]
    v_cndmask_b32 v33, v12, v13, s[34:35]
    v_lshrrev_b32 v32, v9, v32                  // A = s[j], s[j + 1]
    v_lshrrev_b32 v33, v9, v33                  // B = s[j + 4], s[j + 5]
    v_lshrrev_b32 v34, v9, v11                  // C = s[j - 4], s[j - 3]
    v_and_b32 v35, 0x0f0f, v33
    v_lshrrev_b32 v34, 2, v34
    v_and_b32 v34, 0x3030, v34
    v_or_b32 v35, v35, v34
    v_and_b32 v34, 0x3f3f, v32
    v_cndmask_b32 v35, v34, v35, s[34:35]       // sc pair
    v_lshrrev_b32 v36, 4, v33
    v_and_b32 v36, 0x0f0f, v36
    v_lshrrev_b32 v32, 2, v32
    v_and_b32 v32, 0x3030, v32
    v_or_b32 v36, v36, v32
    v_and_b32 v33, 0x3f3f, v33
    v_cndmask_b32 v36, v33, v36, s[34:35]       // m pair
    v_and_b32 v37, 0x0f0f0f0f, v14              // sub-block j
    v_and_b32 v38, 0x0f0f0f0f, v15
    v_lshrrev_b32 v14, 4, v14
    v_lshrrev_b32 v15, 4, v15
    v_and_b32 v14, 0x0f0f0f0f, v14              // sub-block j + 1
    v_and_b32 v15, 0x0f0f0f0f, v15""")
    if q5:
        # high bits: qh >> 2i (sub-block j), >> 2i + 1 (j + 1), & 0x01.. << 4
        for lo_q, hi_q, qh in ((37, 14, 39), (38, 15, 40)):
            e(f"    v_lshrrev_b32 v32, v42, v{qh}")
            e("    v_and_b32 v33, 0x01010101, v32")
            e("    v_lshlrev_b32 v33, 4, v33")
            e(f"    v_or_b32 v{lo_q}, v{lo_q}, v33")
            e("    v_lshrrev_b32 v32, 1, v32")
            e("    v_and_b32 v32, 0x01010101, v32")
            e("    v_lshlrev_b32 v32, 4, v32")
            e(f"    v_or_b32 v{hi_q}, v{hi_q}, v32")
        e("    v_cvt_f32_f16 v39, v10                      // d")
    else:
        e("    v_cvt_f32_f16 v39, v10                      // d")
    e("    v_lshrrev_b32 v10, 16, v10")
    e("    v_cvt_f32_f16 v10, v10                      // dmin")

    def dot(dst, sx, qa, qb, x0):
        for k in range(8):
            q = qa if k < 4 else qb
            e(f"    v_cvt_f32_ubyte{k % 4} v11, v{q}")
            e(f"    v_{'mul' if k == 0 else 'mac'}_f32 v{dst}, v11, v{x0 + k}")
        e(f"    v_add_f32 v{sx}, v{x0}, v{x0 + 1}")
        for k in range(2, 8):
            e(f"    v_add_f32 v{sx}, v{sx}, v{x0 + k}")

    def combine(acc, dlo, slo, dhi, shi):
        e("    v_cvt_f32_ubyte0 v13, v35")
        e(f"    v_mul_f32 v{dlo}, v{dlo}, v13")
        e("    v_cvt_f32_ubyte1 v13, v35")
        e(f"    v_mac_f32 v{dlo}, v{dhi}, v13               // sc_j dot_j + sc_j+1 dot_j+1")
        e("    v_cvt_f32_ubyte0 v13, v36")
        e(f"    v_mul_f32 v{slo}, v{slo}, v13")
        e("    v_cvt_f32_ubyte1 v13, v36")
        e(f"    v_mac_f32 v{slo}, v{shi}, v13               // m_j sum_j + m_j+1 sum_j+1")
        e(f"    v_mac_f32 v{acc}, v39, v{dlo}")
        e(f"    v_mul_f32 v{slo}, v{slo}, v10")
        e(f"    v_sub_f32 v{acc}, v{acc}, v{slo}")

    # token 0: x v16..v31 ; token 1: x v44..v59
    left = nx - 2
    e(f"    s_waitcnt vmcnt({left})")
    dot(32, 33, 37, 38, 16)
    left -= 2
    e(f"    s_waitcnt vmcnt({left})")
    dot(34, 12, 14, 15, 24)
    combine(6, 32, 33, 34, 12)
    if nt == 2:
        left -= 2
        e(f"    s_waitcnt vmcnt({left})")
        dot(60, 61, 37, 38, 44)
        e("    s_waitcnt vmcnt(0)")
        dot(62, 63, 14, 15, 52)
        combine(43, 60, 61, 62, 63)
    e("    s_sub_u32 s39, s39, 1")
    e("    s_cmp_lg_u32 s39, 0")
    e(f"    s_cbranch_scc1 .L{name}_k")
    e("    HSUM32 v6, v11")
    if nt == 2:
        e("    HSUM32 v43, v11")
    e("    v_cmp_eq_u32 vcc, 0, v1")
    e("    s_and_b64 exec, exec, vcc")
    e("    s_mul_i32 s36, s44, s30")
    e("    v_add_u32 v14, vcc, s36, v3")
    e("    v_lshlrev_b32 v14, 2, v14                   // y offset of the row")
    e("    KST1 v6, 0, s44")
    if nt == 2:
        e("    s_cmp_lt_u32 s46, s45")
        e(f"    s_cbranch_scc0 .L{name}_end")
        e("    s_mul_i32 s36, s46, s30")
        e("    v_add_u32 v14, vcc, s36, v3")
        e("    v_lshlrev_b32 v14, 2, v14")
        e("    KST1 v43, 0, s46")
    e(f".L{name}_end:")
    e("    s_waitcnt vmcnt(0)")
    e("    s_endpgm")
    e()


def main():
    path = sys.argv[1]
    e("// >>> KQS (generated by tools/gen_kqs.py: edit that, not this)")
    for q5 in (False, True):
        kernel(q5, 1)
    e("// <<< KQS")
    src = open(path).read()
    a = src.find("// >>> KQS")
    if a >= 0:
        b = src.index("// <<< KQS", a) + len("// <<< KQS\n")
        src = src[:a] + "\n".join(o) + "\n" + src[b:]
    else:
        src = src.rstrip("\n") + "\n\n" + "\n".join(o) + "\n"
    open(path, "w").write(src)
    print(len(o), "lines")


main()

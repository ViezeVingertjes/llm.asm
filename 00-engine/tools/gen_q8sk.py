"""Generate k_gemv_q8_sk (Q8_0 GEMV for few rows and long K) and splice it into
kernels/gfx803/decode_qwen4.s between the markers // >>> Q8SK and // <<< Q8SK."""
import sys

o = []


def e(s=""):
    o.append(s)


X = 10                  # x of the lane: v10 .. v10 + 16 nh - 1
ROWS = {"A": (74, 94, 122, "s44"), "B": (98, 118, 123, "s45")}   # q, d, acc, row bytes


def path(nh):
    L = f"q8sk{nh}"
    e(f".L{L}:")
    for i in range(nh):
        e(f"    v_add_u32 v127, vcc, {128 * i}, v0           // half-block t + 128 i")
        e("    v_lshrrev_b32 v126, 1, v127                 // its block")
        e(f"    v_mul_u32_u24 v{6 + i}, 34, v126             // d bytes")
        e("    v_and_b32 v125, 1, v127")
        e("    v_lshlrev_b32 v125, 4, v125")
        e(f"    v_add_u32 v125, vcc, v125, v{6 + i}")
        e("    v_add_u32 v125, vcc, 2, v125                // its 16 quants")
        e(f"    v_and_b32 v{2 + i}, -4, v125                 // from the dword below")
    e("    s_lshl_b32 s40, s31, 2                      // K * 4")
    e("    s_mul_i32 s41, s3, s40                      // x of the batch row")
    e("    v_lshlrev_b32 v127, 4, v0")
    for j in range(4 * nh):                      # all of x in one round
        r = X + 4 * j
        e(f"    buffer_load_dwordx4 v[{r}:{r + 3}], v127, s[8:11], s41 offen offset:{2048 * j % 4096} glc")
        if j % 2 == 1:
            e("    v_add_u32 v127, vcc, 4096, v127")
    e("    v_lshlrev_b32 v127, 4, v0")
    e("    s_waitcnt vmcnt(0)")
    for j in range(4 * nh):
        r = X + 4 * j
        e(f"    ds_write_b128 v127, v[{r}:{r + 3}] offset:{2048 * j}")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    v_lshlrev_b32 v127, 6, v0                   // x bytes of half-block t in LDS")
    for i in range(nh):
        for k in range(4):
            r = X + 16 * i + 4 * k
            e(f"    ds_read_b128 v[{r}:{r + 3}], v127 offset:{8192 * i + 16 * k}")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_mov_b32 s46, s2                           // rows s2, s2 + N (A, B), then + 2N")
    e(f".L{L}_row:")
    e("    s_cmp_ge_u32 s46, s30")
    e(f"    s_cbranch_scc1 .Lq8sk_end")
    e("    s_add_u32 s47, s46, s38")
    e("    s_min_u32 s36, s47, s37                     // B past M reads row M - 1")
    e("    s_mul_i32 s44, s46, s32")
    e("    s_mul_i32 s45, s36, s32")
    e("    v_mov_b32 v123, 0                           // B stays 0 past M")
    for r in "AB":
        q, d, acc, sr = ROWS[r]
        if r == "B":
            e("    s_cmp_ge_u32 s47, s30")
            e(f"    s_cbranch_scc1 .L{L}_noB_ld")
        for i in range(nh):
            e(f"    buffer_load_dwordx4 v[{q + 5 * i}:{q + 5 * i + 3}], v{2 + i}, s[4:7], {sr} offen")
            e(f"    buffer_load_dword v{q + 5 * i + 4}, v{2 + i}, s[4:7], {sr} offen offset:16")
            e(f"    buffer_load_ushort v{d + i}, v{6 + i}, s[4:7], {sr} offen")
    e(f".L{L}_noB_ld:")
    e("    s_waitcnt vmcnt(0)")
    for r in "AB":
        q, d, acc, sr = ROWS[r]
        if r == "B":
            e("    s_cmp_ge_u32 s47, s30")
            e(f"    s_cbranch_scc1 .L{L}_noB")
        e(f"    v_mov_b32 v{acc}, 0")
        for i in range(nh):
            e(f"    v_add_u32 v127, vcc, 2, v{6 + i}           // low bits: the quants' shift")
            for j in range(4):
                e(f"    v_alignbyte_b32 v{q + 5 * i + j}, v{q + 5 * i + j + 1}, v{q + 5 * i + j}, v127")
            e("    v_mov_b32 v124, 0")
            for t in range(16):
                e(f"    v_bfe_i32 v125, v{q + 5 * i + t // 4}, {8 * (t % 4)}, 8")
                e("    v_cvt_f32_i32 v125, v125")
                e(f"    v_mac_f32 v124, v125, v{X + 16 * i + t}")
            e(f"    v_cvt_f32_f16 v125, v{d + i}")
            e(f"    v_mac_f32 v{acc}, v125, v124")
    e(f".L{L}_noB:")
    # the sum over the workgroup and the store
    e("    HSUM32 v122, v127")
    e("    HSUM32 v123, v127")
    e("    v_and_b32 v127, 31, v0")
    e("    v_cmp_eq_u32 vcc, 0, v127")
    e("    s_and_saveexec_b64 s[42:43], vcc")
    e("    v_lshrrev_b32 v126, 5, v0")
    e("    v_lshlrev_b32 v126, 3, v126")
    e("    v_add_u32 v126, vcc, s40, v126              // half-wave h: LDS K*4 + 8h (A, B)")
    e("    ds_write2_b32 v126, v122, v123 offset1:1")
    e("    s_mov_b64 exec, s[42:43]")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    v_cmp_eq_u32 vcc, 0, v0")
    e("    s_and_saveexec_b64 s[42:43], vcc")
    e(f"    s_cbranch_execz .L{L}_next")
    e("    v_mov_b32 v126, s40")
    e("    ds_read_b128 v[74:77], v126")
    e("    ds_read_b128 v[78:81], v126 offset:16")
    e("    s_waitcnt lgkmcnt(0)")
    e("    v_add_f32 v74, v74, v76")
    e("    v_add_f32 v78, v78, v80")
    e("    v_add_f32 v74, v74, v78                     // A")
    e("    v_add_f32 v75, v75, v77")
    e("    v_add_f32 v79, v79, v81")
    e("    v_add_f32 v75, v75, v79                     // B")
    e("    s_mul_i32 s36, s3, s30")
    e("    s_add_u32 s36, s36, s46")
    e("    s_lshl_b32 s36, s36, 2                      // y bytes of row A")
    e("    s_lshl_b32 s39, s38, 2                      // B: N rows on")
    for r, v in (("A", 74), ("B", 75)):
        if r == "B":
            e("    s_cmp_ge_u32 s47, s30")
            e(f"    s_cbranch_scc1 .L{L}_next")
            e("    s_add_u32 s36, s36, s39")
        e("    s_bitcmp1_b32 s33, 0")
        e(f"    s_cbranch_scc0 .L{L}_st{r}")
        e("    v_mov_b32 v126, 0")
        e("    buffer_load_dword v125, v126, s[12:15], s36 offen glc")
        e("    s_waitcnt vmcnt(0)")
        e(f"    v_add_f32 v{v}, v{v}, v125")
        e(f".L{L}_st{r}:")
        e("    v_mov_b32 v126, 0")
        e(f"    buffer_store_dword v{v}, v126, s[12:15], s36 offen")
    e(f".L{L}_next:")
    e("    s_mov_b64 exec, s[42:43]")
    e("    s_barrier                                   // LDS free again")
    e("    s_lshl_b32 s36, s38, 1")
    e("    s_add_u32 s46, s46, s36")
    e(f"    s_branch .L{L}_row")


e("// >>> Q8SK (generated by tools/gen_q8sk.py: edit that, not this)")
e("// k_gemv_q8_sk: y[b*M + r] (+)= W[r] . x[b] for Q8_0 with few rows (flags")
e("// bit0: add). The 128 threads of a workgroup split K: thread t takes the")
e("// half-blocks (16 values each) t + 128 i, i < nh = K / 2048 (neighbouring")
e("// threads read neighbouring bytes), keeps their x (copied to LDS once per")
e("// workgroup) in registers for all its rows, and reads 2 rows at once")
e("// (A = r, B = r + N).")
e("// Q8_0 blocks are 34 bytes: the quants are read from the dword below and")
e("// shifted with v_alignbyte. Sums meet in LDS; thread 0 stores.")
e("// K = 2048, 4096 or 8192. grid = (N, batch, 1), block = 128")
e("// +0 w, +8 x, +0x10 y, +0x18 u32 M, +0x1c u32 K, +0x20 u32 row_stride,")
e("// +0x24 u32 flags, +0x2c u32 N (launch_ex). LDS K*4 + 32 (sized by launch_ex)")
e("// v2.. quant bytes, v6.. d bytes of the thread's half-blocks, v10-73 x,")
e("// rows A/B: quants v74-93/v98-117, d v94-97/v118-121, sums v122/v123")
e("// @k k_gemv_q8_sk vgpr=128 sgpr=56 lds=64 block=128")
e(".p2align 8")
e("k_gemv_q8_sk:")
e("    s_load_dwordx8 s[24:31], s[0:1], 0x0")
e("    s_load_dwordx2 s[32:33], s[0:1], 0x20")
e("    s_load_dword s38, s[0:1], 0x2c")
e("    s_waitcnt lgkmcnt(0)")
e("    s_mov_b32 m0, -1")
e("    s_mov_b32 s4, s24")
e("    s_mov_b32 s5, s25")
e("    MKV s5, s6, s7")
e("    s_mov_b32 s8, s26")
e("    s_mov_b32 s9, s27")
e("    MKV s9, s10, s11")
e("    s_mov_b32 s12, s28")
e("    s_mov_b32 s13, s29")
e("    MKV s13, s14, s15")
e("    s_sub_u32 s37, s30, 1")
e("    s_cmp_eq_u32 s31, 2048")
e("    s_cbranch_scc1 .Lq8sk1")
e("    s_cmp_eq_u32 s31, 4096")
e("    s_cbranch_scc1 .Lq8sk2")
e("    s_branch .Lq8sk4")
for nh in (1, 2, 4):
    path(nh)
e(".Lq8sk_end:")
e("    s_endpgm")
e("// <<< Q8SK")

p = sys.argv[1]
src = open(p, "rb").read().decode()
nl = "\r\n" if "\r\n" in src else "\n"
src = src.replace("\r\n", "\n")
i, j = src.index("// >>> Q8SK"), src.index("// <<< Q8SK")
src = src[:i] + "\n".join(o) + src[j + len("// <<< Q8SK"):]
open(p, "wb").write(src.replace("\n", nl).encode())
print(len(o), "lines")

"""Generate the wide Q4_K / Q5_K 1w GEMV kernels (k_gemv_q4k_1w, k_gemv_q5k_1w)
and splice them into kernels/gfx803/decode_qwen4.s between the markers
// >>> K45W and // <<< K45W."""
import sys

B = "\\"
o = []


def e(s=""):
    o.append(s)


# register map (see the comment block emitted below)
ROW = {
    "A": dict(d=13, sc=(14, 15, 16), qs=17, qh=25, acc=11, sq=62, base=7),
    "B": dict(d=33, sc=(34, 35, 36), qs=37, qh=45, acc=12, sq=63, base=8),
}


def loads(r, q5, bs):
    R = ROW[r]
    va = 73 if r == "A" else 74
    e(f"    v_add_u32 v{va}, vcc, v{R['base']}, v65")
    e(f"    buffer_load_dword v{R['d']}, v{va}, s[4:7], 0 offen")
    e(f"    v_add_u32 v66, vcc, v{va}, v69")
    qo = 48 if q5 else 16
    e(f"    buffer_load_dwordx4 v[{R['qs']}:{R['qs']+3}], v66, s[4:7], 0 offen offset:{qo}")
    e(f"    buffer_load_dwordx4 v[{R['qs']+4}:{R['qs']+7}], v66, s[4:7], 0 offen offset:{qo+16}")
    if q5:
        e(f"    buffer_load_dwordx4 v[{R['qh']}:{R['qh']+3}], v{va}, s[4:7], 0 offen offset:16")
        e(f"    buffer_load_dwordx4 v[{R['qh']+4}:{R['qh']+7}], v{va}, s[4:7], 0 offen offset:32")
    e(f"    v_add_u32 v66, vcc, v{va}, v5")
    a, b, c = R["sc"]
    e(f"    buffer_load_ushort v{a}, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]")
    e(f"    buffer_load_ushort v{b}, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]")
    e(f"    buffer_load_ushort v{c}, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]")


def chunk_row(r, s, c, q5):
    R = ROW[r]
    q0, q1 = R["qs"] + 2 * c, R["qs"] + 2 * c + 1
    if s:
        e(f"    v_lshrrev_b32 v65, 4, v{q0}")
        e(f"    v_lshrrev_b32 v66, 4, v{q1}")
        e(f"    v_and_b32 v65, 0x0f0f0f0f, v65")
        e(f"    v_and_b32 v66, 0x0f0f0f0f, v66")
    else:
        e(f"    v_and_b32 v65, 0x0f0f0f0f, v{q0}")
        e(f"    v_and_b32 v66, 0x0f0f0f0f, v{q1}")
    if q5:
        h0, h1 = R["qh"] + 2 * c, R["qh"] + 2 * c + 1
        j = "v68" if s else "v5"
        e(f"    v_lshrrev_b32 v70, {j}, v{h0}")
        e(f"    v_lshrrev_b32 v71, {j}, v{h1}")
        e(f"    v_and_b32 v70, 0x01010101, v70")
        e(f"    v_and_b32 v71, 0x01010101, v71")
        e(f"    v_lshlrev_b32 v70, 4, v70")
        e(f"    v_lshlrev_b32 v71, 4, v71")
        e(f"    v_or_b32 v65, v65, v70")
        e(f"    v_or_b32 v66, v66, v71")
    for t in range(8):
        q = "v65" if t < 4 else "v66"
        e(f"    v_cvt_f32_ubyte{t % 4} v72, {q}")
        e(f"    v_mac_f32 v{R['sq']}, v72, v{53 + t}")


def scale_row(r, s):
    R = ROW[r]
    a, b, c = R["sc"]
    e(f"    v_bfe_u32 v65, v{a}, {8 * s}, 8                // A = s[j]")
    e(f"    v_bfe_u32 v66, v{b}, {8 * s}, 8                // B = s[j + 4]")
    e(f"    v_bfe_u32 v70, v{c}, {8 * s}, 8                // C = s[j - 4]")
    e(f"    v_and_b32 v71, 63, v65")
    e(f"    v_and_b32 v72, 63, v66")
    e(f"    v_and_b32 v53, 15, v66")
    e(f"    v_lshrrev_b32 v70, 6, v70")
    e(f"    v_lshlrev_b32 v70, 4, v70")
    e(f"    v_or_b32 v53, v53, v70")
    e(f"    v_cndmask_b32 v71, v71, v53, s[34:35]")
    e(f"    v_lshrrev_b32 v53, 4, v66")
    e(f"    v_lshrrev_b32 v65, 6, v65")
    e(f"    v_lshlrev_b32 v65, 4, v65")
    e(f"    v_or_b32 v53, v53, v65")
    e(f"    v_cndmask_b32 v72, v72, v53, s[34:35]")
    e(f"    v_cvt_f32_u32 v71, v71")
    e(f"    v_cvt_f32_u32 v72, v72")
    e(f"    v_cvt_f32_f16 v65, v{R['d']}")
    e(f"    v_lshrrev_b32 v66, 16, v{R['d']}")
    e(f"    v_cvt_f32_f16 v66, v66")
    e(f"    v_mul_f32 v71, v71, v65")
    e(f"    v_mul_f32 v72, v72, v66")
    e(f"    v_mac_f32 v{R['acc']}, v71, v{R['sq']}")
    e(f"    v_mul_f32 v72, v72, v64")
    e(f"    v_sub_f32 v{R['acc']}, v{R['acc']}, v72")


def kernel(name, q5, bs):
    e(".p2align 8")
    e(f"{name}:")
    e("    s_load_dwordx8 s[24:31], s[0:1], 0x0")
    e("    s_load_dwordx2 s[32:33], s[0:1], 0x20")
    e("    s_load_dword s38, s[0:1], 0x2c                // workgroups in the grid")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_mov_b32 m0, -1")
    for a, b in (("s4", "s24"), ("s5", "s25")):
        e(f"    s_mov_b32 {a}, {b}")
    e("    MKV s5, s6, s7")
    e("    s_mov_b32 s8, s26")
    e("    s_mov_b32 s9, s27")
    e("    MKV s9, s10, s11")
    e("    s_mov_b32 s12, s28")
    e("    s_mov_b32 s13, s29")
    e("    MKV s13, s14, s15")
    e("    s_lshr_b32 s48, s31, 8                     // super-blocks per row")
    e("    v_and_b32 v1, 31, v0                        // lane")
    e("    v_lshrrev_b32 v2, 2, v1                     // its super-block in the step")
    e("    v_and_b32 v4, 3, v1                         // m: sub-blocks 2m, 2m + 1")
    e("    v_lshlrev_b32 v5, 1, v4                     // j = 2m")
    e("    v_add_u32 v68, vcc, 1, v5                   // j = 2m + 1")
    e("    v_lshlrev_b32 v69, 5, v4                    // 32 m: its qs bytes")
    e(f"    v_mul_u32_u24 v9, {bs}, v2                   // its super-block's bytes")
    e("    v_lshlrev_b32 v10, 10, v2")
    e("    v_lshlrev_b32 v67, 8, v4")
    e("    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS")
    e("    v_cmp_le_u32 s[34:35], 2, v4                // j >= 4")
    e("    XLDS")
    e("    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...")
    e(f".L{name}_grp:")
    e("    s_lshl_b32 s36, s46, 3                      // 8 rows per group")
    e("    s_cmp_ge_u32 s36, s30")
    e(f"    s_cbranch_scc1 .L{name}_end")
    e("    v_lshrrev_b32 v3, 5, v0")
    e("    v_lshlrev_b32 v3, 1, v3")
    e("    v_add_u32 v3, vcc, s36, v3                  // this half-wave's 2 rows")
    e("    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1")
    e("    v_min_u32 v66, s37, v3")
    e("    v_mul_lo_u32 v7, v66, s32")
    e("    v_add_u32 v66, vcc, 1, v3")
    e("    v_min_u32 v66, s37, v66")
    e("    v_mul_lo_u32 v8, v66, s32")
    e("    v_mov_b32 v11, 0")
    e("    v_mov_b32 v12, 0")
    e("    s_mov_b32 s39, 0                            // first super-block of the step")
    e(f".L{name}_step:")
    e("    v_add_u32 v66, vcc, s39, v2")
    e("    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256")
    e("    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first")
    e(f"    s_mul_i32 s49, s39, {bs}")
    e("    v_add_u32 v65, vcc, s49, v65")
    loads("A", q5, bs)
    loads("B", q5, bs)
    e("    v_lshlrev_b32 v67, 8, v4")
    e("    v_cndmask_b32 v67, v67, v10, s[50:51]")
    e("    s_lshl_b32 s49, s39, 10")
    e("    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block")
    e("    s_waitcnt vmcnt(0)")
    e("    v_cndmask_b32 v13, 0, v13, s[50:51]         // past K: d = dmin = 0")
    e("    v_cndmask_b32 v33, 0, v33, s[50:51]")
    for s in (0, 1):
        e(f"    // sub-block j = 2m + {s}")
        e("    v_mov_b32 v62, 0")
        e("    v_mov_b32 v63, 0")
        e("    v_mov_b32 v64, 0")
        for c in range(4):
            off = s * 128 + c * 32
            e(f"    ds_read_b128 v[53:56], v67 offset:{off}")
            e(f"    ds_read_b128 v[57:60], v67 offset:{off + 16}")
            e("    s_waitcnt lgkmcnt(0)")
            for t in range(8):
                e(f"    v_add_f32 v64, v64, v{53 + t}")
            chunk_row("A", s, c, q5)
            chunk_row("B", s, c, q5)
        scale_row("A", s)
        scale_row("B", s)
    e("    s_add_u32 s39, s39, 8")
    e("    s_cmp_lt_u32 s39, s48")
    e(f"    s_cbranch_scc1 .L{name}_step")
    e("    HSUM32 v11, v72")
    e("    HSUM32 v12, v72")
    e("    s_mov_b64 s[44:45], exec")
    e("    v_cmp_eq_u32 vcc, 0, v1")
    e("    s_and_b64 exec, exec, vcc")
    e("    s_mul_i32 s36, s3, s30")
    e("    v_add_u32 v14, vcc, s36, v3")
    e("    v_lshlrev_b32 v14, 2, v14                   // y offset of the first row")
    e("    KST1 v11, 0")
    e("    KST1 v12, 1")
    e("    s_mov_b64 exec, s[44:45]")
    e("    s_add_u32 s46, s46, s38")
    e(f"    s_branch .L{name}_grp")
    e(f".L{name}_end:")
    e("    s_waitcnt vmcnt(0)")
    e("    s_endpgm")
    e()


e("// >>> K45W (generated by tools/gen_k45w.py: edit that, not this)")
e("// k_gemv_q4k_1w / k_gemv_q5k_1w: y[b*M + r] (+)= W[r] . x[b]  (flags bit0: add)")
e("// x[b] is copied once per workgroup into LDS (K * 4 bytes, sized by")
e("// launch_ex). Each 32-lane half-wave takes 2 rows; lane l takes the")
e("// sub-blocks 2m, 2m + 1 (m = l & 3, 64 values) of super-block l / 4 of every")
e("// step of 8 super-blocks, so a step reads 8 whole super-blocks of a row with")
e("// 16-byte loads. Workgroup w takes the groups of 8 rows w, w + N, w + 2N..")
e("// (N workgroups): the workgroups running at once read neighbouring rows.")
e("// grid = (min(ceil(M / 8), 3888), batch, 1), block = 128")
e("// +0 w, +8 x, +0x10 y, +0x18 u32 M, +0x1c u32 K (multiple of 256),")
e("// +0x20 u32 row_stride, +0x24 u32 flags, +0x2c u32 N (launch_ex)")
e("// v7/v8 row bytes, v11/v12 sums, row A: d v13, scale bytes v14-16, qs v17-24,")
e("// qh v25-32; row B: v33, v34-36, v37-44, v45-52; x v53-60; sum q*x v62/v63,")
e("// sum x v64; temps v65, v66, v70-72")
for name, q5, bs in (("k_gemv_q4k_1w", 0, 144), ("k_gemv_q5k_1w", 1, 176)):
    e(f"// @k {name} vgpr=76 sgpr=56 lds=0 block=128")
    kernel(name, q5, bs)
e("// <<< K45W")

p = sys.argv[1]
src = open(p, "rb").read().decode()
nl = "\r\n" if "\r\n" in src else "\n"
src = src.replace("\r\n", "\n")
i, j = src.index("// >>> K45W"), src.index("// <<< K45W")
src = src[:i] + "\n".join(o) + src[j + len("// <<< K45W"):]
open(p, "wb").write(src.replace("\n", nl).encode())
print(len(o), "lines")

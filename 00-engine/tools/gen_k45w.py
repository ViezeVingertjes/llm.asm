"""Generate the wide K-quant 1w GEMV kernels (k_gemv_q4k_1w, k_gemv_q5k_1w,
k_gemv_q6k_1w)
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


# Lanes per row: wide (nl = None) 32, the lane's super-block l / 4 of a step of
# 8; with K = 512 (nl = 3) 8 lanes, super-block (l / 4) & 1; with K = 256
# (nl = 2) 4 lanes, super-block 0. A narrow half-wave takes 32 / 2^nl row
# pairs: rows v3 + l >> nl (A) and v3 + 32 / 2^nl + l >> nl (B).
MODES = ((None, ""), (3, "_k512"), (2, "_k256"))


def lane_sb(nl, bs):
    if nl is None:
        e("    v_lshrrev_b32 v2, 2, v1                     // its super-block in the step")
    elif nl == 3:
        e("    v_bfe_u32 v2, v1, 2, 1                      // its super-block (K = 512)")
    else:
        e("    v_mov_b32 v2, 0                             // one super-block (K = 256)")
    e(f"    v_mul_u32_u24 v9, {bs}, v2                   // its super-block's bytes")
    e("    v_lshlrev_b32 v10, 10, v2")
    e("    v_lshlrev_b32 v67, 8, v4")
    e("    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS")


def pair_rows(nl):
    """rows per half-wave slot pair: the B row is v3 + rb"""
    return 1 if nl is None else 32 >> nl


def rows_v3(nl):
    rb = pair_rows(nl)
    e("    v_lshrrev_b32 v3, 5, v0")
    e(f"    v_mul_u32_u24 v3, {2 * rb}, v3")
    e("    v_add_u32 v3, vcc, s36, v3                  // this half-wave's rows")
    if nl is not None:
        e(f"    v_lshrrev_b32 v66, {nl}, v1")
        e("    v_add_u32 v3, vcc, v66, v3                  // the lane's row pair")
    e("    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1")
    e("    v_min_u32 v66, s37, v3")
    e("    v_mul_lo_u32 v7, v66, s32")
    e(f"    v_add_u32 v66, vcc, {rb}, v3")
    e("    v_min_u32 v66, s37, v66")
    e("    v_mul_lo_u32 v8, v66, s32")


def row_sum(v, nl):
    if nl is None:
        e(f"    HSUM32 v{v}, v72")
        return
    for sw in [1 << i for i in range(nl - 1, -1, -1)]:
        e(f"    ds_swizzle_b32 v72, v{v} offset:swizzle(SWAP,{sw})")
        e("    s_waitcnt lgkmcnt(0)")
        e(f"    v_add_f32 v{v}, v{v}, v72")


def store_lanes(nl):
    e("    s_mov_b64 s[44:45], exec")
    if nl is None:
        e("    v_cmp_eq_u32 vcc, 0, v1")
    else:
        e(f"    v_and_b32 v66, {(1 << nl) - 1}, v1")
        e("    v_cmp_eq_u32 vcc, 0, v66                    // the row's first lane stores")
    e("    s_and_b64 exec, exec, vcc")


def mode_branches(name):
    e("    s_cmp_eq_u32 s48, 2")
    e(f"    s_cbranch_scc1 .L{name}_k512")
    e("    s_cmp_eq_u32 s48, 1")
    e(f"    s_cbranch_scc1 .L{name}_k256")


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
    e("    v_and_b32 v4, 3, v1                         // m: sub-blocks 2m, 2m + 1")
    e("    v_lshlrev_b32 v5, 1, v4                     // j = 2m")
    e("    v_add_u32 v68, vcc, 1, v5                   // j = 2m + 1")
    e("    v_lshlrev_b32 v69, 5, v4                    // 32 m: its qs bytes")
    e("    v_cmp_le_u32 s[34:35], 2, v4                // j >= 4")
    e("    XLDS")
    mode_branches(name)
    for nl, sfx in MODES:
        body1w(name, name + sfx, q5, bs, nl)
    e(f".L{name}_end:")
    e("    s_waitcnt vmcnt(0)")
    e("    s_endpgm")
    e()


def body1w(name, L, q5, bs, nl):
    if nl is not None:
        e(f".L{L}:")
    lane_sb(nl, bs)
    e("    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...")
    e(f".L{L}_grp:")
    e(f"    s_lshl_b32 s36, s46, {3 if nl is None else 8 - nl}                      // rows per group")
    e("    s_cmp_ge_u32 s36, s30")
    e(f"    s_cbranch_scc1 .L{name}_end")
    rows_v3(nl)
    e("    v_mov_b32 v11, 0")
    e("    v_mov_b32 v12, 0")
    e("    s_mov_b32 s39, 0                            // first super-block of the step")
    e(f".L{L}_step:")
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
    e(f"    s_cbranch_scc1 .L{L}_step")
    row_sum(11, nl)
    row_sum(12, nl)
    store_lanes(nl)
    e("    s_mul_i32 s36, s3, s30")
    e("    v_add_u32 v14, vcc, s36, v3")
    e("    v_lshlrev_b32 v14, 2, v14                   // y offset of the first row")
    e("    KST1 v11, 0, s3")
    e(f"    KST1 v12, {pair_rows(nl)}, s3")
    e("    s_mov_b64 exec, s[44:45]")
    e("    s_add_u32 s46, s46, s38")
    e(f"    s_branch .L{L}_grp")


# Q6_K (210-byte super-blocks: ql[128], qh[64], int8 scales[16], f16 d).
# Lane m (m = l & 3) takes half h = m >> 1 and l in 16 (m & 1) .. +15 of every
# group j = 0..3: 64 values, ql bytes 64h + 16(m & 1) (+32), qh bytes
# 128 + 32h + 16(m & 1), scales 8h + (m & 1) + 2j. A super-block starts 2 bytes
# past a dword when its byte offset is, so every 16 bytes are read as 5 dwords
# from the dword below and shifted with v_alignbyte (the low 2 bits of the
# address give the shift).
ROW6 = {
    "A": dict(d=13, sc=14, ql=17, qh=27, acc=11, sq=62, base=7, va=73),
    "B": dict(d=33, sc=34, ql=37, qh=47, acc=12, sq=63, base=8, va=74),
}


def align5(r0, a):
    for i in range(4):
        e(f"    v_alignbyte_b32 v{r0 + i}, v{r0 + i + 1}, v{r0 + i}, v{a}")


def loads6(r):
    R = ROW6[r]
    va = R["va"]
    e(f"    v_add_u32 v{va}, vcc, v{R['base']}, v65         // super-block address")
    e(f"    buffer_load_ushort v{R['d']}, v{va}, s[4:7], 0 offen offset:208")
    e(f"    v_and_b32 v66, -4, v{va}")
    e(f"    v_add_u32 v70, vcc, v66, v5")
    e(f"    buffer_load_dwordx4 v[{R['ql']}:{R['ql']+3}], v70, s[4:7], 0 offen")
    e(f"    buffer_load_dword v{R['ql']+4}, v70, s[4:7], 0 offen offset:16")
    e(f"    buffer_load_dwordx4 v[{R['ql']+5}:{R['ql']+8}], v70, s[4:7], 0 offen offset:32")
    e(f"    buffer_load_dword v{R['ql']+9}, v70, s[4:7], 0 offen offset:48")
    e(f"    v_add_u32 v70, vcc, v66, v6")
    e(f"    buffer_load_dwordx4 v[{R['qh']}:{R['qh']+3}], v70, s[4:7], 0 offen")
    e(f"    buffer_load_dword v{R['qh']+4}, v70, s[4:7], 0 offen offset:16")
    e(f"    v_add_u32 v70, vcc, v66, v68")
    e(f"    buffer_load_dwordx3 v[{R['sc']}:{R['sc']+2}], v70, s[4:7], 0 offen")


def fix6(r):
    R = ROW6[r]
    va = R["va"]
    align5(R["ql"], va)
    align5(R["ql"] + 5, va)
    align5(R["qh"], va)
    e(f"    v_alignbyte_b32 v{R['sc']}, v{R['sc']+1}, v{R['sc']}, v{va}")
    e(f"    v_alignbyte_b32 v{R['sc']+1}, v{R['sc']+2}, v{R['sc']+1}, v{va}")
    e(f"    v_cndmask_b32 v{R['d']}, 0, v{R['d']}, s[50:51]   // past K: d = 0")
    e(f"    v_cvt_f32_f16 v{R['d']}, v{R['d']}")


def chunk6(r, j, c):
    R = ROW6[r]
    for k in range(2):
        ql = R["ql"] + 5 * (j & 1) + 2 * c + k
        qh = R["qh"] + 2 * c + k
        t = 65 + k
        if j >= 2:
            e(f"    v_lshrrev_b32 v{t}, 4, v{ql}")
            e(f"    v_and_b32 v{t}, 0x0f0f0f0f, v{t}")
        else:
            e(f"    v_and_b32 v{t}, 0x0f0f0f0f, v{ql}")
        sh = 4 - 2 * j
        if sh > 0:
            e(f"    v_lshlrev_b32 v70, {sh}, v{qh}")
        elif sh < 0:
            e(f"    v_lshrrev_b32 v70, {-sh}, v{qh}")
        e(f"    v_and_b32 v70, 0x30303030, v{qh if sh == 0 else 70}")
        e(f"    v_or_b32 v{t}, v{t}, v70")
    for t in range(8):
        q = "v65" if t < 4 else "v66"
        e(f"    v_cvt_f32_ubyte{t % 4} v72, {q}")
        e(f"    v_mac_f32 v{R['sq']}, v72, v{53 + t}")


def scale6(r, j):
    R = ROW6[r]
    src = R["sc"] + (j >> 1)
    if j & 1:
        e(f"    v_add_u32 v70, vcc, 16, v67")
        e(f"    v_bfe_i32 v65, v{src}, v70, 8              // scale 8h + (m & 1) + 2j")
    else:
        e(f"    v_bfe_i32 v65, v{src}, v67, 8              // scale 8h + (m & 1) + 2j")
    e(f"    v_cvt_f32_i32 v65, v65")
    e(f"    v_mul_f32 v65, v65, v{R['d']}")
    e(f"    v_mac_f32 v{R['sq']}, -32.0, v64                // sum (q - 32) x")
    e(f"    v_mac_f32 v{R['acc']}, v65, v{R['sq']}")



def rows6(name, w):
    bs = 210
    L = f"{name}_{w}"
    e("    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...")
    e(f".L{L}_grp:")
    if w == "w":
        e("    s_lshl_b32 s36, s46, 3                      // 8 rows per group")
    else:
        e("    s_lshl_b32 s36, s46, 6                      // 64 rows per group")
    e("    s_cmp_ge_u32 s36, s30")
    e(f"    s_cbranch_scc1 .L{name}_end")
    e("    v_lshrrev_b32 v3, 5, v0")
    if w == "w":
        e("    v_lshlrev_b32 v3, 1, v3")
        e("    v_add_u32 v3, vcc, s36, v3                  // this half-wave's 2 rows")
        rb = 1
    else:
        e("    v_lshlrev_b32 v3, 4, v3")
        e("    v_add_u32 v3, vcc, s36, v3")
        e("    v_lshrrev_b32 v66, 2, v1")
        e("    v_add_u32 v3, vcc, v66, v3                  // rows v3 and v3 + 8")
        rb = 8
    e("    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1")
    e("    v_min_u32 v66, s37, v3")
    e("    v_mul_lo_u32 v7, v66, s32")
    e(f"    v_add_u32 v66, vcc, {rb}, v3")
    e("    v_min_u32 v66, s37, v66")
    e("    v_mul_lo_u32 v8, v66, s32")
    e("    v_mov_b32 v11, 0")
    e("    v_mov_b32 v12, 0")
    e("    s_mov_b32 s39, 0                            // first super-block of the step")
    e(f".L{L}_step:")
    e("    v_add_u32 v66, vcc, s39, v2")
    e("    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256")
    e("    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first")
    e(f"    s_mul_i32 s49, s39, {bs}")
    e("    v_add_u32 v65, vcc, s49, v65")
    loads6("A")
    loads6("B")
    e("    v_cndmask_b32 v69, v32, v10, s[50:51]")
    e("    s_lshl_b32 s49, s39, 10")
    e("    v_add_u32 v69, vcc, s49, v69                // x of the lane's values")
    e("    s_waitcnt vmcnt(0)")
    fix6("A")
    fix6("B")
    for j in range(4):
        e(f"    // group j = {j}: values 32j + 16(m & 1) .. +15 of half h")
        e("    v_mov_b32 v62, 0")
        e("    v_mov_b32 v63, 0")
        e("    v_mov_b32 v64, 0")
        for c in range(2):
            off = 128 * j + 32 * c
            e(f"    ds_read_b128 v[53:56], v69 offset:{off}")
            e(f"    ds_read_b128 v[57:60], v69 offset:{off + 16}")
            e("    s_waitcnt lgkmcnt(0)")
            for t in range(8):
                e(f"    v_add_f32 v64, v64, v{53 + t}")
            chunk6("A", j, c)
            chunk6("B", j, c)
        scale6("A", j)
        scale6("B", j)
    e("    s_add_u32 s39, s39, 8")
    e("    s_cmp_lt_u32 s39, s48")
    e(f"    s_cbranch_scc1 .L{L}_step")
    if w == "w":
        e("    HSUM32 v11, v72")
        e("    HSUM32 v12, v72")
    else:
        for v in (11, 12):
            for sw in (2, 1):
                e(f"    ds_swizzle_b32 v72, v{v} offset:swizzle(SWAP,{sw})")
                e("    s_waitcnt lgkmcnt(0)")
                e(f"    v_add_f32 v{v}, v{v}, v72")
    e("    s_mov_b64 s[44:45], exec")
    if w == "w":
        e("    v_cmp_eq_u32 vcc, 0, v1")
    else:
        e("    v_cmp_eq_u32 vcc, 0, v4                     // m = 0 stores the row")
    e("    s_and_b64 exec, exec, vcc")
    e("    s_mul_i32 s36, s3, s30")
    e("    v_add_u32 v14, vcc, s36, v3")
    e("    v_lshlrev_b32 v14, 2, v14                   // y offset of the first row")
    e("    KST1 v11, 0, s3")
    e(f"    KST1 v12, {rb}, s3")
    e("    s_mov_b64 exec, s[44:45]")
    e("    s_add_u32 s46, s46, s38")
    e(f"    s_branch .L{L}_grp")


def kernel6(name):
    bs = 210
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
    e("    v_and_b32 v4, 3, v1                         // m")
    e("    v_lshrrev_b32 v66, 1, v4                    // h")
    e("    v_and_b32 v65, 1, v4                        // m & 1")
    e("    v_lshlrev_b32 v67, 3, v65                   // bit of its scales")
    e("    v_lshlrev_b32 v5, 6, v66")
    e("    v_lshlrev_b32 v70, 4, v65")
    e("    v_add_u32 v5, vcc, v5, v70                  // ql bytes 64h + 16(m & 1)")
    e("    v_lshlrev_b32 v6, 5, v66")
    e("    v_add_u32 v6, vcc, v6, v70")
    e("    v_add_u32 v6, vcc, 128, v6                  // qh bytes 128 + 32h + 16(m & 1)")
    e("    v_lshlrev_b32 v68, 3, v66")
    e("    v_add_u32 v68, vcc, 192, v68                // scales 192 + 8h")
    e("    v_lshlrev_b32 v32, 9, v66")
    e("    v_lshlrev_b32 v70, 6, v65")
    e("    v_add_u32 v32, vcc, v32, v70                // x bytes 4(128h + 16(m & 1))")
    e(f"    v_mul_u32_u24 v9, {bs}, v2                   // its super-block's bytes")
    e("    v_lshlrev_b32 v10, 10, v2")
    e("    v_add_u32 v10, vcc, v10, v32                // its x bytes in LDS")
    e("    XLDS")
    e("    s_cmp_eq_u32 s48, 1")
    e(f"    s_cbranch_scc1 .L{name}_n")
    rows6(name, "w")
    e(f".L{name}_n:")
    e("    v_mov_b32 v2, 0                             // K = 256: one super-block,")
    e("    v_mov_b32 v9, 0                             // 4 lanes per row")
    e("    v_mov_b32 v10, v32")
    rows6(name, "n")
    e(f".L{name}_end:")
    e("    s_waitcnt vmcnt(0)")
    e("    s_endpgm")
    e()


# ---------------------------------------------------------------- batched
# 4 tokens per workgroup (grid y = ceil(T / 4)): x of the 4 tokens in LDS
# (token t at t * K * 4), each weight value dequantised once into a float and
# used for the 4 tokens. Per token t: sums of q x for rows A / B and of x
# (v91 + 5t .. v93 + 5t), row sums A / B (v94 + 5t, v95 + 5t). T at +0xf8.
TB = 4
XB = (156, 164, 172, 180)           # x of the 4 tokens, read before the chunk's math
QF = {"A": 75, "B": 83}             # the 8 dequantised values of a chunk
# two banks of row registers: bank 1 = bank 0 (v13-52) + 103 (v116-155)
ROWS = {0: ROW, 1: {r: {k: (tuple(x + 103 for x in v) if isinstance(v, tuple) else
                            v + 103 if k in ("d", "qs", "qh") else v)
                        for k, v in R.items()} for r, R in ROW.items()}}


def tok(t):
    return dict(sqA=91 + 5 * t, sqB=92 + 5 * t, sx=93 + 5 * t, A=94 + 5 * t, B=95 + 5 * t)


def xlds_bt(skew=True):
    e("    s_lshl_b32 s40, s31, 2                      // K * 4")
    if skew:
        e("    s_mul_i32 s55, s31, 17")
        e("    s_lshr_b32 s55, s55, 2                      // token stride in LDS: K * 4 * 17 / 16")
    else:
        e("    s_mov_b32 s55, s40                          // token stride in LDS: K * 4")
    e("    s_lshl_b32 s54, s3, 2                       // first token t0")
    e("    s_sub_u32 s53, s52, s54")
    e(f"    s_min_u32 s53, s53, {TB}                     // tokens of this workgroup")
    e("    s_sub_u32 s43, s40, 16")
    for t in range(TB):
        e(f"    s_add_u32 s41, s54, {t}")
        e("    s_sub_u32 s42, s52, 1")
        e("    s_min_u32 s41, s41, s42                     // past T: token T - 1")
        e("    s_mul_i32 s41, s41, s40                     // its x")
        e(f"    s_mul_i32 s45, s55, {t}                      // its LDS")
        e("    s_mov_b32 s42, 0")
        e(f".Lxb{t}_\\@:" if False else f".Lxb{t}_{{L}}:")
        e("    v_lshlrev_b32 v36, 4, v0")
        e("    v_add_u32 v29, vcc, s42, v36")
        e("    v_add_u32 v30, vcc, 4096, v29               // 256 threads x 16 bytes apart")
        e("    v_add_u32 v31, vcc, 8192, v29")
        e("    v_add_u32 v37, vcc, 12288, v29")
        for v in (29, 30, 31, 37):
            e(f"    v_min_u32 v{v}, s43, v{v}")
        for i, v in enumerate((29, 30, 31, 37)):
            e(f"    buffer_load_dwordx4 v[{13 + 4 * i}:{16 + 4 * i}], v{v}, s[8:11], s41 offen glc")
        e("    s_waitcnt vmcnt(0)")
        for i, v in enumerate((29, 30, 31, 37)):
            if skew:
                e(f"    v_lshrrev_b32 v36, 8, v{v}")
                e(f"    v_lshlrev_b32 v36, 4, v36")
                e(f"    v_add_u32 v{v}, vcc, v{v}, v36            // 16 bytes skew per 256")
            e(f"    v_add_u32 v{v}, vcc, s45, v{v}")
            e(f"    ds_write_b128 v{v}, v[{13 + 4 * i}:{16 + 4 * i}]")
        e("    s_add_u32 s42, s42, 16384")
        e("    s_cmp_lt_u32 s42, s40")
        e(f"    s_cbranch_scc1 .Lxb{t}_{{L}}")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    if skew:
        sx_table()


def sx_table():
    """after the x of the 4 tokens (LDS 4 s55 = v115): sx[b][t] = sum of the
    32 values of block b of token t, i = 4 b + t at v115 + 4 i"""
    e("    s_lshl_b32 s41, s55, 2")
    e("    v_mov_b32 v115, s41                         // the block sums' LDS")
    e("    s_lshr_b32 s41, s31, 3                      // K / 32 blocks x 4 tokens")
    e("    v_mov_b32 v36, v0")
    e(".Lsx_{L}:")
    e("    v_cmp_gt_u32 vcc, s41, v36")
    e("    s_and_saveexec_b64 s[42:43], vcc")
    e("    s_cbranch_execz .Lsxd_{L}")
    e("    v_and_b32 v29, 3, v36                       // t")
    e("    v_mul_lo_u32 v29, v29, s55")
    e("    v_lshrrev_b32 v30, 2, v36                   // b")
    e("    v_lshlrev_b32 v31, 7, v30")
    e("    v_add_u32 v29, vcc, v29, v31")
    e("    v_lshrrev_b32 v31, 1, v30")
    e("    v_lshlrev_b32 v31, 4, v31")
    e("    v_add_u32 v29, vcc, v29, v31                // skewed")
    for h in range(2):
        for i in range(4):
            e(f"    ds_read_b128 v[{13 + 4 * i}:{16 + 4 * i}], v29 offset:{64 * h + 16 * i}")
        e("    s_waitcnt lgkmcnt(0)")
        if h == 0:
            e("    v_mov_b32 v31, v13")
        else:
            e("    v_add_f32 v31, v31, v13")
        for r in range(14, 29):
            e(f"    v_add_f32 v31, v31, v{r}")
    e("    v_lshlrev_b32 v29, 2, v36")
    e("    v_add_u32 v29, vcc, v115, v29")
    e("    ds_write_b32 v29, v31")
    e("    s_mov_b64 exec, s[42:43]")
    e("    v_add_u32 v36, vcc, 256, v36")
    e("    s_branch .Lsx_{L}")
    e(".Lsxd_{L}:")
    e("    s_mov_b64 exec, s[42:43]")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")


def unpack_row(r, s, c, q5):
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
        e(f"    v_cvt_f32_ubyte{t % 4} v{QF[r] + t}, {q}")


def factors_row(r, s, fsc, fm):
    """d * scale -> v{fsc}, dmin * min -> v{fm} of sub-block 2m + s"""
    R = ROW[r]
    a, b, c = R["sc"]
    e(f"    v_bfe_u32 v65, v{a}, {8 * s}, 8")
    e(f"    v_bfe_u32 v66, v{b}, {8 * s}, 8")
    e(f"    v_bfe_u32 v70, v{c}, {8 * s}, 8")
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
    e(f"    v_mul_f32 v{fsc}, v71, v65")
    e(f"    v_mul_f32 v{fm}, v72, v66")


def xaddr(t):
    return 67 if t == 0 else 110 + t


def store_bt(acc_a, acc_b, t, L, rb):
    e(f"    s_cmp_le_u32 s53, {t}")
    e(f"    s_cbranch_scc1 .L{L}_st{t}")
    e(f"    s_add_u32 s47, s54, {t}")
    e("    s_mul_i32 s36, s47, s30")
    e("    v_add_u32 v14, vcc, s36, v3")
    e("    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row")
    e(f"    KST1 v{acc_a}, 0, s47")
    e(f"    KST1 v{acc_b}, {rb}, s47")
    e(f".L{L}_st{t}:")


def step_addr(sreg, mask, bs):
    """v65 = the lane's super-block bytes of the step starting at super-block
    sreg (lanes past K: the step's first); mask = lanes inside K"""
    e(f"    v_add_u32 v66, vcc, {sreg}, v2")
    e(f"    v_cmp_gt_u32 {mask}, s48, v66             // lane's super-block < K / 256")
    e(f"    v_cndmask_b32 v65, 0, v9, {mask}          // else read the step's first")
    e(f"    s_mul_i32 s49, {sreg}, {bs}")
    e("    v_add_u32 v65, vcc, s49, v65")


def bank_loads(bank, q5, bs):
    global ROW
    keep, ROW = ROW, ROWS[bank]
    loads("A", q5, bs)
    loads("B", q5, bs)
    ROW = keep


def bank_math(bank, q5, mask):
    """per chunk of 8 values the x reads of the 4 tokens go out first, the
    chunk's weights are unpacked while they come in"""
    global ROW
    keep, ROW = ROW, ROWS[bank]
    e(f"    v_cndmask_b32 v{ROW['A']['d']}, 0, v{ROW['A']['d']}, {mask}   // past K: d = dmin = 0")
    e(f"    v_cndmask_b32 v{ROW['B']['d']}, 0, v{ROW['B']['d']}, {mask}")
    for s_ in (0, 1):
        e(f"    // sub-block j = 2m + {s_}")
        for t in range(TB):
            T = tok(t)
            for k in ("sqA", "sqB"):
                e(f"    v_mov_b32 v{T[k]}, 0")
        for c in range(4):
            off = s_ * 128 + c * 32
            for t in range(TB):
                xb = XB[t]
                e(f"    ds_read_b128 v[{xb}:{xb + 3}], v{xaddr(t)} offset:{off}")
                e(f"    ds_read_b128 v[{xb + 4}:{xb + 7}], v{xaddr(t)} offset:{off + 16}")
            unpack_row("A", s_, c, q5)
            unpack_row("B", s_, c, q5)
            for t in range(TB):
                T = tok(t)
                xb = XB[t]
                e(f"    s_waitcnt lgkmcnt({2 * (TB - 1 - t)})")
                for i in range(8):
                    e(f"    v_mac_f32 v{T['sqA']}, v{QF['A'] + i}, v{xb + i}")
                for i in range(8):
                    e(f"    v_mac_f32 v{T['sqB']}, v{QF['B'] + i}, v{xb + i}")
        if s_ == 0:
            e("    v_add_u32 v72, vcc, s39, v2")
            e("    v_lshlrev_b32 v72, 7, v72                   // the lane's super-block: 8 blocks x 16")
            e("    v_lshlrev_b32 v114, 5, v4")
            e("    v_add_u32 v114, vcc, v114, v72")
            e("    v_add_u32 v114, vcc, v115, v114             // sx of block 2m, 4 tokens")
        e(f"    ds_read_b128 v[{XB[0]}:{XB[0] + 3}], v114 offset:{16 * s_}   // sx of the 4 tokens")
        factors_row("A", s_, 62, 63)
        factors_row("B", s_, 64, 61)
        e("    s_waitcnt lgkmcnt(0)")
        # lanes past K read sx beyond the table (LDS nobody wrote): their
        # dmin is 0, but 0 * NaN is NaN, so their sx is 0 too
        for t in range(TB):
            e(f"    v_cndmask_b32 v{XB[0] + t}, 0, v{XB[0] + t}, {mask}")
        for t in range(TB):
            T = tok(t)
            e(f"    v_mac_f32 v{T['A']}, v62, v{T['sqA']}")
            e(f"    v_mul_f32 v72, v63, v{XB[0] + t}")
            e(f"    v_sub_f32 v{T['A']}, v{T['A']}, v72")
            e(f"    v_mac_f32 v{T['B']}, v64, v{T['sqB']}")
            e(f"    v_mul_f32 v72, v61, v{XB[0] + t}")
            e(f"    v_sub_f32 v{T['B']}, v{T['B']}, v72")
    ROW = keep


def kernel_bt(name, q5, bs):
    L = name
    nld = 16 if q5 else 12              # loads per bank
    e(".p2align 8")
    e(f"{name}:")
    e("    s_load_dwordx8 s[24:31], s[0:1], 0x0")
    e("    s_load_dwordx2 s[32:33], s[0:1], 0x20")
    e("    s_load_dword s38, s[0:1], 0x2c                // workgroups in the grid")
    e("    s_load_dword s52, s[0:1], 0xf8                // T")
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
    e("    v_and_b32 v4, 3, v1                         // m: sub-blocks 2m, 2m + 1")
    e("    v_lshlrev_b32 v5, 1, v4                     // j = 2m")
    e("    v_add_u32 v68, vcc, 1, v5                   // j = 2m + 1")
    e("    v_lshlrev_b32 v69, 5, v4                    // 32 m: its qs bytes")
    e("    v_cmp_le_u32 s[34:35], 2, v4                // j >= 4")
    for ln in [x.replace("{L}", L) for x in _capture(xlds_bt)]:
        e(ln)
    mode_branches(name)
    for nl, sfx in MODES:
        body_bt(name, name + sfx, q5, bs, nl)
    e(f".L{name}_end:")
    e("    s_waitcnt vmcnt(0)")
    e("    s_endpgm")
    e()


def body_bt(name, L, q5, bs, nl):
    nld = 16 if q5 else 12              # loads per bank
    if nl is not None:
        e(f".L{L}:")
    lane_sb(nl, bs)
    e("    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...")
    e(f".L{L}_grp:")
    e(f"    s_lshl_b32 s36, s46, {4 if nl is None else 9 - nl}                      // rows per group")
    e("    s_cmp_ge_u32 s36, s30")
    e(f"    s_cbranch_scc1 .L{name}_end")
    rows_v3(nl)
    for t in range(TB):
        T = tok(t)
        e(f"    v_mov_b32 v{T['A']}, 0")
        e(f"    v_mov_b32 v{T['B']}, 0")
    e("    s_mov_b32 s39, 0                            // first super-block of the step")
    step_addr("s39", "s[50:51]", bs)
    bank_loads(0, q5, bs)
    e(f".L{L}_step:")
    for half, (cur, nxt, mc, mn) in enumerate(((0, 1, "s[50:51]", "s[56:57]"),
                                                (1, 0, "s[56:57]", "s[50:51]"))):
        e(f"    // step s39 from bank {cur}; the next step's loads into bank {nxt}")
        e("    v_lshlrev_b32 v67, 8, v4")
        e(f"    v_cndmask_b32 v67, v67, v10, {mc}")
        e("    s_lshl_b32 s49, s39, 10")
        e("    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block")
        e("    v_lshrrev_b32 v66, 4, v67")
        e("    v_add_u32 v67, vcc, v67, v66                // skewed: + 16 bytes per 256")
        for t in range(1, TB):
            e(f"    v_add_u32 v{xaddr(t)}, vcc, s55, v{xaddr(t - 1)}   // token {t}")
        e("    s_add_u32 s47, s39, 8")
        e("    s_cmp_lt_u32 s47, s48")
        e("    s_cselect_b32 s47, s47, s39                 // past the last: a dummy read")
        step_addr("s47", mn, bs)
        bank_loads(nxt, q5, bs)
        e(f"    s_waitcnt vmcnt({min(nld, 15)})                     // bank {cur} in")
        bank_math(cur, q5, mc)
        e("    s_add_u32 s39, s39, 8")
        e("    s_cmp_lt_u32 s39, s48")
        e(f"    s_cbranch_scc0 .L{L}_done")
    e(f"    s_branch .L{L}_step")
    e(f".L{L}_done:")
    e("    s_waitcnt vmcnt(0)                          // the dummy reads")
    for t in range(TB):
        T = tok(t)
        row_sum(T["A"], nl)
        row_sum(T["B"], nl)
    store_lanes(nl)
    for t in range(TB):
        T = tok(t)
        store_bt(T["A"], T["B"], t, L, pair_rows(nl))
    e("    s_mov_b64 exec, s[44:45]")
    e("    s_add_u32 s46, s46, s38")
    e(f"    s_branch .L{L}_grp")



# Q6_K batched: like rows6, 4 tokens per workgroup, 256 threads
def unpack6(r, j, c):
    R = ROW6[r]
    for k in range(2):
        ql = R["ql"] + 5 * (j & 1) + 2 * c + k
        qh = R["qh"] + 2 * c + k
        t = 65 + k
        if j >= 2:
            e(f"    v_lshrrev_b32 v{t}, 4, v{ql}")
            e(f"    v_and_b32 v{t}, 0x0f0f0f0f, v{t}")
        else:
            e(f"    v_and_b32 v{t}, 0x0f0f0f0f, v{ql}")
        sh = 4 - 2 * j
        if sh > 0:
            e(f"    v_lshlrev_b32 v70, {sh}, v{qh}")
        elif sh < 0:
            e(f"    v_lshrrev_b32 v70, {-sh}, v{qh}")
        e(f"    v_and_b32 v70, 0x30303030, v{qh if sh == 0 else 70}")
        e(f"    v_or_b32 v{t}, v{t}, v70")
    for t in range(8):
        q = "v65" if t < 4 else "v66"
        e(f"    v_cvt_f32_ubyte{t % 4} v{QF[r] + t}, {q}")


def factor6(r, j, dst):
    R = ROW6[r]
    src = R["sc"] + (j >> 1)
    if j & 1:
        e(f"    v_add_u32 v70, vcc, 16, v67")
        e(f"    v_bfe_i32 v{dst}, v{src}, v70, 8")
    else:
        e(f"    v_bfe_i32 v{dst}, v{src}, v67, 8")
    e(f"    v_cvt_f32_i32 v{dst}, v{dst}")
    e(f"    v_mul_f32 v{dst}, v{dst}, v{R['d']}")


def xaddr6(t):
    return 69 if t == 0 else 110 + t


def rows6_bt(name, w):
    bs = 210
    L = f"{name}_{w}"
    e("    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...")
    e(f".L{L}_grp:")
    if w == "w":
        e("    s_lshl_b32 s36, s46, 4                      // 16 rows per group")
    else:
        e("    s_lshl_b32 s36, s46, 7                      // 128 rows per group")
    e("    s_cmp_ge_u32 s36, s30")
    e(f"    s_cbranch_scc1 .L{name}_end")
    e("    v_lshrrev_b32 v3, 5, v0")
    if w == "w":
        e("    v_lshlrev_b32 v3, 1, v3")
        e("    v_add_u32 v3, vcc, s36, v3                  // this half-wave's 2 rows")
        rb = 1
    else:
        e("    v_lshlrev_b32 v3, 4, v3")
        e("    v_add_u32 v3, vcc, s36, v3")
        e("    v_lshrrev_b32 v66, 2, v1")
        e("    v_add_u32 v3, vcc, v66, v3                  // rows v3 and v3 + 8")
        rb = 8
    e("    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1")
    e("    v_min_u32 v66, s37, v3")
    e("    v_mul_lo_u32 v7, v66, s32")
    e(f"    v_add_u32 v66, vcc, {rb}, v3")
    e("    v_min_u32 v66, s37, v66")
    e("    v_mul_lo_u32 v8, v66, s32")
    for t in range(TB):
        T = tok(t)
        e(f"    v_mov_b32 v{T['A']}, 0")
        e(f"    v_mov_b32 v{T['B']}, 0")
    e("    s_mov_b32 s39, 0                            // first super-block of the step")
    e(f".L{L}_step:")
    e("    v_add_u32 v66, vcc, s39, v2")
    e("    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256")
    e("    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first")
    e(f"    s_mul_i32 s49, s39, {bs}")
    e("    v_add_u32 v65, vcc, s49, v65")
    loads6("A")
    loads6("B")
    e("    v_cndmask_b32 v69, v32, v10, s[50:51]")
    e("    s_lshl_b32 s49, s39, 10")
    e("    v_add_u32 v69, vcc, s49, v69                // x of the lane's values")
    for t in range(1, TB):
        e(f"    v_add_u32 v{xaddr6(t)}, vcc, s55, v{xaddr6(t - 1)}   // token {t}")
    e("    s_waitcnt vmcnt(0)")
    fix6("A")
    fix6("B")
    for j in range(4):
        e(f"    // group j = {j}: values 32j + 16(m & 1) .. +15 of half h")
        for t in range(TB):
            T = tok(t)
            for k in ("sqA", "sqB", "sx"):
                e(f"    v_mov_b32 v{T[k]}, 0")
        for c in range(2):
            off = 128 * j + 32 * c
            unpack6("A", j, c)
            unpack6("B", j, c)
            for t in range(TB):
                T = tok(t)
                e(f"    ds_read_b128 v[53:56], v{xaddr6(t)} offset:{off}")
                e(f"    ds_read_b128 v[57:60], v{xaddr6(t)} offset:{off + 16}")
                e("    s_waitcnt lgkmcnt(0)")
                for i in range(8):
                    e(f"    v_add_f32 v{T['sx']}, v{T['sx']}, v{53 + i}")
                for i in range(8):
                    e(f"    v_mac_f32 v{T['sqA']}, v{QF['A'] + i}, v{53 + i}")
                for i in range(8):
                    e(f"    v_mac_f32 v{T['sqB']}, v{QF['B'] + i}, v{53 + i}")
        factor6("A", j, 62)
        factor6("B", j, 64)
        for t in range(TB):
            T = tok(t)
            e(f"    v_mac_f32 v{T['sqA']}, -32.0, v{T['sx']}          // sum (q - 32) x")
            e(f"    v_mac_f32 v{T['A']}, v62, v{T['sqA']}")
            e(f"    v_mac_f32 v{T['sqB']}, -32.0, v{T['sx']}")
            e(f"    v_mac_f32 v{T['B']}, v64, v{T['sqB']}")
    e("    s_add_u32 s39, s39, 8")
    e("    s_cmp_lt_u32 s39, s48")
    e(f"    s_cbranch_scc1 .L{L}_step")
    for t in range(TB):
        T = tok(t)
        for v in (T["A"], T["B"]):
            if w == "w":
                e(f"    HSUM32 v{v}, v72")
            else:
                for sw in (2, 1):
                    e(f"    ds_swizzle_b32 v72, v{v} offset:swizzle(SWAP,{sw})")
                    e("    s_waitcnt lgkmcnt(0)")
                    e(f"    v_add_f32 v{v}, v{v}, v72")
    e("    s_mov_b64 s[44:45], exec")
    if w == "w":
        e("    v_cmp_eq_u32 vcc, 0, v1")
    else:
        e("    v_cmp_eq_u32 vcc, 0, v4                     // m = 0 stores the row")
    e("    s_and_b64 exec, exec, vcc")
    for t in range(TB):
        T = tok(t)
        e(f"    s_cmp_le_u32 s53, {t}")
        e(f"    s_cbranch_scc1 .L{L}_st{t}")
        e(f"    s_add_u32 s47, s54, {t}")
        e("    s_mul_i32 s36, s47, s30")
        e("    v_add_u32 v14, vcc, s36, v3")
        e("    v_lshlrev_b32 v14, 2, v14")
        e(f"    KST1 v{T['A']}, 0, s47")
        e(f"    KST1 v{T['B']}, {rb}, s47")
        e(f".L{L}_st{t}:")
    e("    s_mov_b64 exec, s[44:45]")
    e("    s_add_u32 s46, s46, s38")
    e(f"    s_branch .L{L}_grp")


def kernel6_bt(name):
    bs = 210
    e(".p2align 8")
    e(f"{name}:")
    e("    s_load_dwordx8 s[24:31], s[0:1], 0x0")
    e("    s_load_dwordx2 s[32:33], s[0:1], 0x20")
    e("    s_load_dword s38, s[0:1], 0x2c                // workgroups in the grid")
    e("    s_load_dword s52, s[0:1], 0xf8                // T")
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
    e("    v_and_b32 v4, 3, v1                         // m")
    e("    v_lshrrev_b32 v66, 1, v4                    // h")
    e("    v_and_b32 v65, 1, v4                        // m & 1")
    e("    v_lshlrev_b32 v67, 3, v65                   // bit of its scales")
    e("    v_lshlrev_b32 v5, 6, v66")
    e("    v_lshlrev_b32 v70, 4, v65")
    e("    v_add_u32 v5, vcc, v5, v70                  // ql bytes 64h + 16(m & 1)")
    e("    v_lshlrev_b32 v6, 5, v66")
    e("    v_add_u32 v6, vcc, v6, v70")
    e("    v_add_u32 v6, vcc, 128, v6                  // qh bytes 128 + 32h + 16(m & 1)")
    e("    v_lshlrev_b32 v68, 3, v66")
    e("    v_add_u32 v68, vcc, 192, v68                // scales 192 + 8h")
    e("    v_lshlrev_b32 v32, 9, v66")
    e("    v_lshlrev_b32 v70, 6, v65")
    e("    v_add_u32 v32, vcc, v32, v70                // x bytes 4(128h + 16(m & 1))")
    e(f"    v_mul_u32_u24 v9, {bs}, v2                   // its super-block's bytes")
    e("    v_lshlrev_b32 v10, 10, v2")
    e("    v_add_u32 v10, vcc, v10, v32                // its x bytes in LDS")
    for ln in [x.replace("{L}", name) for x in _capture(xlds_bt, False)]:
        e(ln)
    e("    s_cmp_eq_u32 s48, 1")
    e(f"    s_cbranch_scc1 .L{name}_n")
    rows6_bt(name, "w")
    e(f".L{name}_n:")
    e("    v_mov_b32 v2, 0                             // K = 256: one super-block,")
    e("    v_mov_b32 v9, 0                             // 4 lanes per row")
    e("    v_mov_b32 v10, v32")
    rows6_bt(name, "n")
    e(f".L{name}_end:")
    e("    s_waitcnt vmcnt(0)")
    e("    s_endpgm")
    e()

def _capture(fn, *a):
    global o
    keep, o = o, []
    fn(*a)
    out, o = o, keep
    return out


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
e("// k_gemv_q6k_1w: the same for Q6_K. v13/v33 d, v14-16/v34-36 scales, ql")
e("// v17-26/v37-46, qh v27-31/v47-51 (5 dwords each 16 bytes, shifted in place),")
e("// v5/v6/v68 ql/qh/scale bytes, v67 scale bit, v32/v10 x bytes. With K = 256")
e("// (one super-block) a row takes 4 lanes instead: a half-wave takes rows")
e("// r .. r + 15 (A: r + l / 4, B: r + 8 + l / 4), a workgroup 64 rows.")
e("// @k k_gemv_q6k_1w vgpr=76 sgpr=56 lds=0 block=128")
kernel6("k_gemv_q6k_1w")
e("// k_gemv_q4k_bt / k_gemv_q5k_bt: the 1w kernels for a batch, 4 tokens and")
e("// 256 threads (groups of 16 rows) per workgroup: grid = (N, ceil(T / 4), 1),")
e("// T at +0xf8, LDS 4 K * 4 * 17 / 16")
e("// (launch_ex): x of token t at t K 17, with 16 bytes of skew per 256 so the")
e("// lanes' x (256 bytes apart) fall in different LDS banks.")
e("// Each weight value is dequantised once and used for the 4 tokens; per token")
e("// t the sums of q x (rows A / B) and of x are v91 + 5t .. v93 + 5t, the row")
e("// sums v94 + 5t / v95 + 5t, the chunk's dequantised values v75-82 / v83-90.")
e("// The row registers come in two banks (v13-52, v116-155): the next step's")
e("// loads go out before this step's math.")
for name, q5, bs in (("k_gemv_q4k_bt", 0, 144), ("k_gemv_q5k_bt", 1, 176)):
    e(f"// @k {name} vgpr=188 sgpr=64 lds=0 block=256")
    kernel_bt(name, q5, bs)
e("// k_gemv_q6k_bt: k_gemv_q6k_1w for a batch, 4 tokens and 256 threads per")
e("// workgroup (groups of 16 rows, 128 with K = 256), x of token t at LDS t K 4")
e("// (no skew), LDS 4 K * 4. T at +0xf8.")
e("// @k k_gemv_q6k_bt vgpr=116 sgpr=64 lds=0 block=256")
kernel6_bt("k_gemv_q6k_bt")
e("// <<< K45W")

p = sys.argv[1]
src = open(p, "rb").read().decode()
nl = "\r\n" if "\r\n" in src else "\n"
src = src.replace("\r\n", "\n")
i, j = src.index("// >>> K45W"), src.index("// <<< K45W")
src = src[:i] + "\n".join(o) + src[j + len("// <<< K45W"):]
open(p, "wb").write(src.replace("\n", nl).encode())
print(len(o), "lines")

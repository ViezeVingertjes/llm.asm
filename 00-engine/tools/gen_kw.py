"""Generate the wide K-quant decode GEMVs k_gemv_q4k_w / k_gemv_q5k_w /
k_gemv_q6k_w and splice them into kernels/gfx803/decode_qwen4.s between
// >>> KW and // <<< KW.

usage: python -I tools/gen_kw.py kernels/gfx803/decode_qwen4.s

A lane unpacks 64 weights of a row instead of 16, so the scales and the K loop
cost less per weight, and keeps its 64 x in VGPRs for all rows of the group.
Two rows (Q6_K: three half rows) are in flight: one computes, the next loads."""
import sys

X = 64                                  # v64..v127: the lane's x
o = []


def e(s):
    for line in s.strip().split("\n"):
        o.append("    " + line.strip())


def sum_x(dst, first, n):
    e(f"v_add_f32 v{dst}, v{first}, v{first + 1}")
    for i in range(2, n):
        e(f"v_add_f32 v{dst}, v{dst}, v{first + i}")


def head(name, kind, rows, consts):
    o.append("// " + "-" * 76)
    o.append(f"// {name}: y[b*M + r] = W[r] . x[b] for {kind} with K % 4096 == 0, no flags.")
    o.append(f"// A wave takes {rows} rows, K in steps of 16 super-blocks, 4 lanes each.")
    o.append(f"// grid = ((M + {rows - 1}) / {rows}, batch, 1), block = 64")
    o.append("// +0 w, +8 x, +0x10 y, +0x18 u32 M, +0x1c u32 K, +0x20 u32 row_stride")
    o.append(f"// @k {name} vgpr=128 sgpr=72 lds=0 block=64")
    o.append(".p2align 8")
    o.append(f"{name}:")
    e("""s_load_dwordx8 s[24:31], s[0:1], 0x0        // w x y M K
         s_load_dword s32, s[0:1], 0x20              // row_stride
         s_waitcnt lgkmcnt(0)
         s_mov_b32 m0, -1
         s_mov_b32 s4, s24
         s_mov_b32 s5, s25
         MKV s5, s6, s7
         s_mul_i32 s36, s3, s31
         s_lshl_b32 s36, s36, 2
         s_add_u32 s8, s26, s36                      // x + b * K * 4
         s_addc_u32 s9, s27, 0
         MKV s9, s10, s11
         s_mov_b32 s12, s28
         s_mov_b32 s13, s29
         MKV s13, s14, s15""")
    for reg, val in consts.items():
        e(f"s_mov_b32 {reg}, {val}")
    e(f"""s_mul_i32 s37, s2, {rows}                   // first row
          s_sub_u32 s38, s30, 1                       // rows past M read row M - 1
          s_lshr_b32 s39, s31, 12                     // steps""")
    for r in range(rows):
        e(f"""s_add_u32 s40, s37, {r}
              s_min_u32 s40, s40, s38
              s_mul_i32 s{48 + r}, s40, s32""")


def loop(name, bump):
    """the end of the K loop: advance the addresses {vgpr: bytes}"""
    for v, n in bump.items():
        e(f"v_add_u32 v{v}, vcc, {n:#x}, v{v}")
    e(f"""s_sub_u32 s39, s39, 1
          s_cmp_lg_u32 s39, 0
          s_cbranch_scc1 .L{name}_k""")


def tail(rows, acc, t):
    """sum each row over the lanes, then lane r stores row r"""
    for r in range(rows):
        a = acc + r
        for sw in (1, 2, 4, 8, 16):
            e(f"""ds_swizzle_b32 v{t}, v{a} offset:swizzle(SWAP,{sw})
                  s_waitcnt lgkmcnt(0)
                  v_add_f32 v{a}, v{a}, v{t}""")
        e(f"""v_readlane_b32 s40, v{a}, 0
              v_readlane_b32 s41, v{a}, 32
              v_writelane_b32 v{t + 1}, s40, {r}
              v_writelane_b32 v{t + 2}, s41, {r}""")
    e(f"""v_add_f32 v{t + 1}, v{t + 1}, v{t + 2}
          v_add_u32 v3, vcc, s37, v0
          v_cmp_gt_u32 s[40:41], {rows}, v0
          v_cmp_gt_u32 vcc, s30, v3
          s_and_b64 vcc, vcc, s[40:41]
          s_and_b64 exec, exec, vcc
          s_mul_i32 s36, s3, s30
          v_add_u32 v3, vcc, s36, v3
          v_lshlrev_b32 v3, 2, v3                     // y offset of the row
          buffer_store_dword v{t + 1}, v3, s[12:15], 0 offen
          s_waitcnt vmcnt(0)
          s_endpgm""")
    o.append("")


def q45(q5):
    """Lane l: super-block l >> 2, qs bytes 32 m .. + 31 (m = l & 3): sub-blocks
    2m (low nibbles) and 2m + 1 (high); Q5_K: qh bits 2m and 2m + 1."""
    name = "k_gemv_q5k_w" if q5 else "k_gemv_q4k_w"
    rows, bs, qs = (8, 176, 48) if q5 else (16, 144, 16)
    regs = 20 if q5 else 12             # per row: header, qs, qh
    acc = 8
    buf = acc + rows
    t = [f"v{buf + 2 * regs + i}" for i in range(8)]
    # Q4_K leaves the high nibbles in place, 16 q, and divides their x by 16
    head(name, "Q5_K" if q5 else "Q4_K", rows,
         {"s44": "0x0f0f0f0f", "s45": "0x1f1f1f1f" if q5 else "0xf0f0f0f0",
          "s46": "0x3f3f", "s47": "0x3d800000"})
    e(f"""v_lshrrev_b32 v3, 2, v0
          v_and_b32 v7, 3, v0                         // m
          v_mul_u32_u24 v1, {bs}, v3                  // super-block
          v_lshlrev_b32 v2, 5, v7
          v_add_u32 v2, vcc, v1, v2                   // its qs bytes
          v_lshlrev_b32 v3, 8, v0                     // its x bytes
          v_and_b32 v4, 1, v7
          v_lshlrev_b32 v4, 4, v4                     // bit of s[2m & 3]
          v_cmp_le_u32 s[34:35], 2, v7                // sub-blocks 4 .. 7""")
    if q5:
        e("""v_lshlrev_b32 v7, 1, v7
             v_subrev_u32 v7, vcc, 4, v7                 // rotates bit 2m to bit 4""")
    for r in range(rows):
        e(f"v_mov_b32 v{acc + r}, 0")
    o.append(f".L{name}_k:")

    def load(r):
        h, at = buf + regs * (r & 1), f"s[4:7], s{48 + r} offen"
        e(f"""buffer_load_dwordx4 v[{h}:{h + 3}], v1, {at}
              buffer_load_dwordx4 v[{h + 4}:{h + 7}], v2, {at} offset:{qs}
              buffer_load_dwordx4 v[{h + 8}:{h + 11}], v2, {at} offset:{qs + 16}""")
        if q5:
            e(f"""buffer_load_dwordx4 v[{h + 12}:{h + 15}], v1, {at} offset:16
                  buffer_load_dwordx4 v[{h + 16}:{h + 19}], v1, {at} offset:32""")

    nl = regs // 4
    for i in range(16):
        e(f"buffer_load_dwordx4 v[{X + 4 * i}:{X + 4 * i + 3}], v3, s[8:11], 0 offen offset:{16 * i}")
    load(0)
    load(1)
    e(f"s_waitcnt vmcnt({2 * nl})")
    sum_x(5, X, 32)
    sum_x(6, X + 32, 32)
    if not q5:
        for i in range(32, 64):
            e(f"v_mul_f32 v{X + i}, s47, v{X + i}")
    for r in range(rows):
        h = buf + regs * (r & 1)
        e(f"s_waitcnt vmcnt({nl if r + 1 < rows else 0})")
        for w in range(8):
            q = f"v{h + 4 + w}"
            if q5:
                b = f"v{h + 12 + w}"
                e(f"""v_alignbit_b32 {b}, {b}, {b}, v7
                      v_bfi_b32 {t[0]}, s44, {q}, {b}
                      v_and_b32 {t[0]}, s45, {t[0]}
                      v_lshrrev_b32 {q}, 4, {q}
                      v_lshrrev_b32 {b}, 1, {b}
                      v_bfi_b32 {t[1]}, s44, {q}, {b}
                      v_and_b32 {t[1]}, s45, {t[1]}""")
            else:
                e(f"""v_and_b32 {t[0]}, s44, {q}
                      v_and_b32 {t[1]}, s45, {q}""")
            for s in (0, 1):
                for k in range(4):
                    op = "mul" if w == k == 0 else "mac"
                    e(f"""v_cvt_f32_ubyte{k} {t[2]}, {t[s]}
                          v_{op}_f32 {t[6 + s]}, {t[2]}, v{X + 32 * s + 4 * w + k}""")
        # scale and min pairs: sub-blocks j < 4: s[j] & 63 and s[j + 4] & 63;
        # else s[j + 4] & 15 | s[j - 4] >> 6 << 4 and s[j + 4] >> 4 | s[j] >> 6 << 4
        e(f"""v_lshrrev_b32 {t[0]}, v4, v{h + 1}
              v_lshrrev_b32 {t[1]}, v4, v{h + 2}
              v_lshrrev_b32 {t[2]}, v4, v{h + 3}
              v_lshrrev_b32 {t[3]}, 2, {t[0]}
              v_lshrrev_b32 {t[4]}, 2, {t[1]}
              v_lshrrev_b32 {t[5]}, 4, {t[2]}
              v_bfi_b32 {t[3]}, s44, {t[2]}, {t[3]}
              v_bfi_b32 {t[4]}, s44, {t[5]}, {t[4]}
              v_cndmask_b32 {t[0]}, {t[0]}, {t[3]}, s[34:35]
              v_cndmask_b32 {t[1]}, {t[1]}, {t[4]}, s[34:35]
              v_and_b32 {t[0]}, s46, {t[0]}
              v_and_b32 {t[1]}, s46, {t[1]}
              v_cvt_f32_f16 {t[4]}, v{h}                  // d
              v_lshrrev_b32 {t[5]}, 16, v{h}
              v_cvt_f32_f16 {t[5]}, {t[5]}                // dmin""")
        if r + 2 < rows:
            load(r + 2)
        e(f"""v_cvt_f32_ubyte0 {t[2]}, {t[0]}
              v_cvt_f32_ubyte1 {t[3]}, {t[0]}
              v_mul_f32 {t[2]}, {t[2]}, {t[6]}
              v_mac_f32 {t[2]}, {t[3]}, {t[7]}
              v_mac_f32 v{acc + r}, {t[4]}, {t[2]}
              v_cvt_f32_ubyte0 {t[2]}, {t[1]}
              v_cvt_f32_ubyte1 {t[3]}, {t[1]}
              v_mul_f32 {t[2]}, {t[2]}, v5
              v_mac_f32 {t[2]}, {t[3]}, v6
              v_mad_f32 v{acc + r}, -{t[5]}, {t[2]}, v{acc + r}""")
    loop(name, {1: 16 * bs, 2: 16 * bs, 3: 0x4000})
    tail(rows, acc, buf + 2 * regs)


def q6():
    """Lane l: super-block l >> 2, half h = l >> 1 & 1, e = l & 1: ql bytes
    64 h + 32 e .. + 31, qh bytes 32 h .. + 31 at bits 2e (low nibbles) and
    2e + 4 (high). A super-block (210 bytes) may start 2 bytes past a dword:
    each 16 bytes are read as 5 dwords and shifted."""
    name, rows, bs = "k_gemv_q6k_w", 8, 210
    sx, acc, sc, buf, t0 = 10, 14, 22, 28, 58
    t = [f"v{t0 + i}" for i in range(6)]
    head(name, "Q6_K", rows, {"s43": "0xc2000000", "s44": "0x0f0f0f0f", "s47": "0x30303030"})
    e(f"""v_lshrrev_b32 v8, 2, v0
          v_mul_u32_u24 v7, {bs}, v8                  // super-block
          v_bfe_u32 v9, v0, 1, 1                      // h
          v_and_b32 v5, 1, v0                         // e
          v_lshlrev_b32 v1, 6, v9
          v_lshlrev_b32 v6, 5, v5
          v_add_u32 v1, vcc, v1, v6
          v_add_u32 v1, vcc, v1, v7                   // ql bytes
          v_lshlrev_b32 v2, 5, v9
          v_add_u32 v2, vcc, v2, v7                   // qh bytes - 128
          v_lshlrev_b32 v6, 3, v9
          v_add_u32 v6, vcc, v6, v7
          v_lshlrev_b32 v3, 10, v8
          v_lshlrev_b32 v9, 9, v9
          v_add_u32 v3, vcc, v3, v9
          v_lshlrev_b32 v9, 7, v5
          v_add_u32 v3, vcc, v3, v9                   // x bytes (+ 256: the high nibbles')
          v_lshlrev_b32 v5, 1, v5                     // 2e
          v_add_u32 v6, vcc, v6, v5                   // scales 8h + 2e - 192
          v_subrev_u32 v4, vcc, 4, v5                 // rotates bit 2e to bit 4
          v_and_b32 v8, 3, v7                         // bytes past a dword
          v_and_b32 v1, -4, v1
          v_and_b32 v2, -4, v2""")
    for r in range(rows):
        e(f"v_mov_b32 v{acc + r}, 0")
    o.append(f".L{name}_k:")

    def loads(u):                       # in flight for half row u
        return 0 if u >= 2 * rows else 4 if u & 1 else 7

    def load(u):
        if u >= 2 * rows:
            return
        r, half, b = u >> 1, u & 1, buf + 10 * (u % 3)
        at = f"s[4:7], s{48 + r} offen"
        if not half:
            c = sc + 3 * (r & 1)
            e(f"""buffer_load_ushort v{c}, v6, {at} offset:192
                  buffer_load_ushort v{c + 1}, v6, {at} offset:196
                  buffer_load_ushort v{c + 2}, v7, {at} offset:208""")
        e(f"""buffer_load_dwordx4 v[{b}:{b + 3}], v1, {at} offset:{16 * half}
              buffer_load_dword v{b + 4}, v1, {at} offset:{16 * half + 16}
              buffer_load_dwordx4 v[{b + 5}:{b + 8}], v2, {at} offset:{16 * half + 128}
              buffer_load_dword v{b + 9}, v2, {at} offset:{16 * half + 144}""")

    for i in range(16):
        e(f"buffer_load_dwordx4 v[{X + 4 * i}:{X + 4 * i + 3}], v3, s[8:11], 0 offen "
          f"offset:{16 * i + (128 if i >= 8 else 0)}")
    for u in range(3):
        load(u)
    e("s_waitcnt vmcnt(15)")            # at most: the counter has 4 bits
    for g in range(4):
        sum_x(sx + g, X + 16 * g, 16)
        e(f"v_mul_f32 v{sx + g}, s43, v{sx + g}                 // -32 sum x")
    for u in range(2 * rows):
        r, half, b = u >> 1, u & 1, buf + 10 * (u % 3)
        c = sc + 3 * (r & 1)
        e(f"s_waitcnt vmcnt({loads(u + 1) + loads(u + 2)})")
        for w in range(4):
            q, p = f"v{b + w}", f"v{b + 5 + w}"
            e(f"""v_alignbyte_b32 {q}, v{b + w + 1}, {q}, v8
                  v_alignbyte_b32 {p}, v{b + w + 6}, {p}, v8
                  v_alignbit_b32 {t[0]}, {p}, {p}, v4
                  v_and_b32 {t[1]}, s44, {q}
                  v_bfi_b32 {t[0]}, s47, {t[0]}, {t[1]}
                  v_lshrrev_b32 {q}, 4, {q}
                  v_lshrrev_b32 {p}, v5, {p}
                  v_and_b32 {q}, s44, {q}
                  v_bfi_b32 {t[1]}, s47, {p}, {q}""")
            for s in (0, 1):
                for k in range(4):
                    x = X + 32 * s + 16 * half + 4 * w + k
                    e(f"v_cvt_f32_ubyte{k} {t[2]}, {t[s]}")
                    if w == k == 0:
                        e(f"v_mad_f32 {t[4 + s]}, {t[2]}, v{x}, v{sx + 2 * s + half}")
                    else:
                        e(f"v_mac_f32 {t[4 + s]}, {t[2]}, v{x}")
        for s in (0, 1):
            e(f"v_cvt_f32_i32_sdwa {t[2 + s]}, sext(v{c + s}) dst_sel:DWORD "
              f"dst_unused:UNUSED_PAD src0_sel:BYTE_{half}")
        if not half:
            e(f"v_cvt_f32_f16 v{c + 2}, v{c + 2}                  // d")
        e(f"""v_mul_f32 {t[2]}, {t[2]}, {t[4]}
              v_mac_f32 {t[2]}, {t[3]}, {t[5]}
              v_mac_f32 v{acc + r}, v{c + 2}, {t[2]}""")
        load(u + 3)
    loop(name, {1: 16 * bs, 2: 16 * bs, 6: 16 * bs, 7: 16 * bs, 3: 0x4000})
    tail(rows, acc, t0)


def main():
    path = sys.argv[1]
    o.append("// >>> KW (generated by tools/gen_kw.py: edit that, not this)")
    q45(False)
    q45(True)
    q6()
    o.append("// <<< KW")
    src = open(path).read()
    a = src.find("// >>> KW ")
    if a >= 0:
        end = "// <<< KW\n"
        b = src.index(end, a) + len(end)
        src = src[:a] + "\n".join(o) + "\n" + src[b:]
    else:
        src = src.rstrip("\n") + "\n\n" + "\n".join(o) + "\n"
    open(path, "w").write(src)
    print(len(o), "lines")


main()

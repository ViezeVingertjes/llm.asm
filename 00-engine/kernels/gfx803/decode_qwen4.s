// ============================================================================
// kernels/gfx803/decode_qwen4.s - GCN3 (gfx803) kernels for Qwen4-35B-A3B
//
// Assembled after decode_base.s, decode_qwen35.s and iq_grids.s (one file
// for llvm-mc). Kernarg layouts are those of the SASS kernels of the same
// name; the i-quant expert kernels have no SASS twin and follow the layout
// the host's GEMV macro (host_graph.asm) gives the generic expert kernels:
//   +0 w, +8 x, +0x10 y, +0x18 ids (u32), +0x20 u64 K, +0x28 u64 row bytes,
//   +0x30 u64 n (rows per expert), +0x38 u64 count (topk), +0x40, +0x48,
//   +0x50 w_up (gate/up) or prob (down)
// One wave64 per output row; lane l takes 8 consecutive values
// (one 8-group of the i-quant super-block) of every 512-value chunk.
// ============================================================================

// \v = max of \v over the 32-lane half; \t clobbered
.macro HMAX32 v, t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,16)
    s_waitcnt lgkmcnt(0)
    v_max_f32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,8)
    s_waitcnt lgkmcnt(0)
    v_max_f32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_max_f32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_max_f32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_max_f32 \v, \v, \t
.endm

// \v = unsigned min of \v over the 32-lane half; \t clobbered
.macro HMINU32 v, t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,16)
    s_waitcnt lgkmcnt(0)
    v_min_u32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,8)
    s_waitcnt lgkmcnt(0)
    v_min_u32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_min_u32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_min_u32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_min_u32 \v, \v, \t
.endm

// \v (lane 0) = sum of \v over the wave64; \t and \s clobbered
.macro WSUM64 v, t, s
    HSUM32 \v, \t
    v_readlane_b32 \s, \v, 32
    v_add_f32 \v, \s, \v
.endm

// s[\d0:\d0+3] = buffer descriptor of the table at \label in the kernel
// blob; the tables (iq_grids.s) come before this file, so pc - (pc - label)
.macro TABLE_DESC d0, d1, d2, d3, label
    s_getpc_b64 s[\d0:\d1]
1:
    s_sub_u32 s\d0, s\d0, 1b - \label
    s_subb_u32 s\d1, s\d1, 0
    MKV s\d1, s\d2, s\d3
.endm

// One sign-applied product: \out (+)= grid byte \bsel of \g * (x \xv with
// the sign bit \j of v8). \first: 1 = write, 0 = accumulate. v26, v27 temps.
.macro IQSPROD out, g, bsel, xv, j, first
    v_lshlrev_b32 v26, 31 - \j, v8
    v_and_b32 v26, 0x80000000, v26
    v_xor_b32 v26, \xv, v26
    v_cvt_f32_ubyte\bsel v27, \g
.if \first
    v_mul_f32 \out, v27, v26
.else
    v_mac_f32 \out, v27, v26
.endif
.endm

// v16 = sum_j grid[j] * (+-x[j]) for 8 values: grid bytes in v14 (0..3) and
// v15 (4..7), sign bits in v8, x in v[18:25]
.macro IQDOT8
    IQSPROD v16, v14, 0, v18, 0, 1
    IQSPROD v16, v14, 1, v19, 1, 0
    IQSPROD v16, v14, 2, v20, 2, 0
    IQSPROD v16, v14, 3, v21, 3, 0
    IQSPROD v16, v15, 0, v22, 4, 0
    IQSPROD v16, v15, 1, v23, 5, 0
    IQSPROD v16, v15, 2, v24, 6, 0
    IQSPROD v16, v15, 3, v25, 7, 0
.endm

// x[8] of this lane -> v[18:25] (x buffer s[36:39], byte offset v3)
.macro IQX8
    buffer_load_dwordx4 v[18:21], v3, s[36:39], 0 offen glc
    buffer_load_dwordx4 v[22:25], v3, s[36:39], 0 offen offset:16 glc
.endm

// IQ2_S (82-byte super-block at byte v2 of \w): \acc += this lane's 8-group
// (g = v4) . x. Grid table s[52:55]. Clobbers v5..v16, v26, v27.
.macro IQ2S_GROUP w, acc
    buffer_load_ushort v5, v2, \w, 0 offen              // d
    v_add_u32 v6, vcc, v2, v4
    buffer_load_ubyte v7, v6, \w, 0 offen offset:2      // qs[g]
    buffer_load_ubyte v8, v6, \w, 0 offen offset:34     // signs[g]
    v_lshrrev_b32 v9, 2, v4
    v_add_u32 v9, vcc, v2, v9
    buffer_load_ubyte v10, v9, \w, 0 offen offset:66    // qh[g / 4]
    buffer_load_ubyte v11, v9, \w, 0 offen offset:74    // scales[g / 4]
    v_and_b32 v12, 3, v4
    v_lshlrev_b32 v12, 1, v12                           // 2 * (g & 3)
    v_bfe_u32 v13, v4, 1, 1
    v_lshlrev_b32 v13, 2, v13                           // 4 * ((g >> 1) & 1)
    s_waitcnt vmcnt(0)
    v_bfe_u32 v10, v10, v12, 2
    v_lshlrev_b32 v10, 8, v10
    v_or_b32 v7, v7, v10                                // 10-bit grid index
    v_lshlrev_b32 v7, 3, v7
    ds_read_b64 v[14:15], v7
    v_bfe_u32 v11, v11, v13, 4
    v_lshlrev_b32 v11, 1, v11
    v_or_b32 v11, 1, v11
    v_cvt_f32_u32 v11, v11                              // 2 * sc + 1
    v_cvt_f32_f16 v5, v5
    v_mul_f32 v5, v5, v11
    v_mul_f32 v5, 0x3e000000, v5                        // d * (0.5 + sc) * 0.25
    s_waitcnt lgkmcnt(0)
    IQDOT8
    v_mac_f32 \acc, v5, v16
.endm

// IQ3_XXS (98-byte super-block): sub-block s = g / 4, 8-group l = g & 3.
// Grid table s[52:55], ksigns s[56:59].
.macro IQ3XXS_GROUP w, acc
    buffer_load_ushort v5, v2, \w, 0 offen              // d
    v_lshlrev_b32 v6, 1, v4
    v_add_u32 v6, vcc, v2, v6
    buffer_load_ushort v7, v6, \w, 0 offen offset:2     // qs[2g], qs[2g + 1]
    v_and_b32 v9, -4, v4                                // 4 * s
    v_add_u32 v9, vcc, v2, v9
    buffer_load_ushort v10, v9, \w, 0 offen offset:66   // aux low half
    buffer_load_ushort v11, v9, \w, 0 offen offset:68   // aux high half
    v_and_b32 v12, 3, v4
    v_mul_u32_u24 v12, 7, v12                           // 7 * l
    s_waitcnt vmcnt(0)
    v_lshlrev_b32 v11, 16, v11
    v_or_b32 v10, v10, v11                              // aux
    v_bfe_u32 v13, v10, v12, 7
    ds_read_u8 v8, v13 offset:1024        // ksigns
    v_and_b32 v13, 0xff, v7
    v_lshlrev_b32 v13, 2, v13
    ds_read_b32 v14, v13
    v_lshrrev_b32 v13, 8, v7
    v_lshlrev_b32 v13, 2, v13
    ds_read_b32 v15, v13
    v_lshrrev_b32 v11, 28, v10
    v_lshlrev_b32 v11, 1, v11
    v_or_b32 v11, 1, v11
    v_cvt_f32_u32 v11, v11                              // 2 * (aux >> 28) + 1
    v_cvt_f32_f16 v5, v5
    v_mul_f32 v5, v5, v11
    v_mul_f32 v5, 0.25, v5                              // d * (0.5 + s) * 0.5
    s_waitcnt lgkmcnt(0)
    IQDOT8
    v_mac_f32 \acc, v5, v16
.endm

// IQ3_S (110-byte super-block): two 4-groups 2g, 2g + 1. Grid table s[52:55].
.macro IQ3S_GROUP w, acc
    buffer_load_ushort v5, v2, \w, 0 offen              // d
    v_lshlrev_b32 v6, 1, v4
    v_add_u32 v6, vcc, v2, v6
    buffer_load_ushort v7, v6, \w, 0 offen offset:2     // qs[2g], qs[2g + 1]
    v_add_u32 v6, vcc, v2, v4
    buffer_load_ubyte v8, v6, \w, 0 offen offset:74     // signs[g]
    v_lshrrev_b32 v9, 2, v4
    v_add_u32 v9, vcc, v2, v9
    buffer_load_ubyte v10, v9, \w, 0 offen offset:66    // qh[g / 4]
    v_lshrrev_b32 v9, 3, v4
    v_add_u32 v9, vcc, v2, v9
    buffer_load_ubyte v11, v9, \w, 0 offen offset:106   // scales[g / 8]
    v_and_b32 v12, 3, v4
    v_lshlrev_b32 v12, 1, v12                           // (2g) & 7
    v_bfe_u32 v13, v4, 2, 1
    v_lshlrev_b32 v13, 2, v13                           // 4 * (s & 1)
    s_waitcnt vmcnt(0)
    v_bfe_u32 v9, v10, v12, 1
    v_lshlrev_b32 v9, 8, v9
    v_and_b32 v6, 0xff, v7
    v_or_b32 v6, v6, v9
    v_lshlrev_b32 v6, 2, v6
    ds_read_b32 v14, v6
    v_add_u32 v12, vcc, 1, v12
    v_bfe_u32 v9, v10, v12, 1
    v_lshlrev_b32 v9, 8, v9
    v_lshrrev_b32 v6, 8, v7
    v_or_b32 v6, v6, v9
    v_lshlrev_b32 v6, 2, v6
    ds_read_b32 v15, v6
    v_bfe_u32 v11, v11, v13, 4
    v_lshlrev_b32 v11, 1, v11
    v_or_b32 v11, 1, v11
    v_cvt_f32_u32 v11, v11                              // 1 + 2 * sc
    v_cvt_f32_f16 v5, v5
    v_mul_f32 v5, v5, v11
    s_waitcnt lgkmcnt(0)
    IQDOT8
    v_mac_f32 \acc, v5, v16
.endm

// Expert kernels, 4 waves (rows) per workgroup: the grid table (\gbytes at
// LDS 0) and ksigns (128 bytes at LDS 1024, IQ3_XXS) go to LDS once per
// workgroup; then s2 = this wave's row, v0 = lane. Rows >= n end here.
.macro EXPERT_LDS gbytes, name
    v_lshlrev_b32 v5, 4, v0
    LDS_ROUND 0, \gbytes, 52, 0
.if \gbytes > 4096
    LDS_ROUND 4096, \gbytes, 52, 0
.endif
.if \gbytes == 1024
    LDS_ROUND 0, 128, 56, 1024
.endif
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_lshrrev_b32 v29, 6, v0
    v_readfirstlane_b32 s7, v29
    s_lshl_b32 s2, s2, 2
    s_add_u32 s2, s2, s7
    s_lshl_b32 s2, s2, 2                        // first of the wave's 4 rows
    v_and_b32 v0, 63, v0
    s_cmp_ge_u32 s2, s20
    s_cbranch_scc0 .L\name\()_row
    s_endpgm
.L\name\()_row:
.endm

// threads with byte offset v5 + \at < \bytes copy 16 bytes of table s[\d:\d+3]
// to LDS \ldsoff + v5 + \at
.macro LDS_ROUND at, bytes, d, ldsoff
    v_add_u32 v6, vcc, \at, v5
    v_cmp_gt_u32 vcc, \bytes, v6
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz 1f
    buffer_load_dwordx4 v[8:11], v6, s[\d:\d+3], 0 offen
    s_waitcnt vmcnt(0)
    ds_write_b128 v6, v[8:11] offset:\ldsoff
1:
    s_mov_b64 exec, s[26:27]
.endm

// Common setup of the expert kernels: kernargs, descriptors W s[32:35],
// X s[36:39], Y s[40:43], IDS s[44:47], WU/PROB s[48:51]; v4 = g = lane & 31,
// v30 = (lane >> 5) * BS; s63 = K / 512
.macro EXPERT_SETUP bs
    s_load_dwordx16 s[8:23], s[0:1], 0x0
    s_load_dwordx2 s[28:29], s[0:1], 0x50
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s32, s8
    s_mov_b32 s33, s9
    MKV s33, s34, s35
    s_mov_b32 s36, s10
    s_mov_b32 s37, s11
    MKV s37, s38, s39
    s_mov_b32 s40, s12
    s_mov_b32 s41, s13
    MKV s41, s42, s43
    s_mov_b32 s44, s14
    s_mov_b32 s45, s15
    MKV s45, s46, s47
    s_mov_b32 s48, s28
    s_mov_b32 s49, s29
    MKV s49, s50, s51
    v_and_b32 v4, 31, v0
    v_bfe_u32 v30, v0, 5, 1                     // half of the wave
    v_mul_u32_u24 v30, \bs, v30
    s_lshr_b32 s63, s16, 9
.endm

// s60 = ids[\slot] (u32 written by the router: vector load with glc)
.macro LOAD_ID slot
    s_lshl_b32 s61, \slot, 2
    v_mov_b32 v1, s61
    buffer_load_dword v1, v1, s[44:47], 0 offen glc
    s_waitcnt vmcnt(0)
    v_readfirstlane_b32 s60, v1
.endm

.text
// IQ4_NL values (ggml kvalues_iq4nl), signed bytes
.p2align 8
kvalues_iq4nl:
    .byte -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
.p2align 8

// ----------------------------------------------------------------------------
// Gate + up + SwiGLU of the routed experts, decode:
//   y[(b*count + z)*n + r] = silu(Wg_e[r] . x[b]) * (Wu_e[r] . x[b]),
//   e = ids[b*count + z]
// Each wave takes 4 rows with the same x registers, 4 waves per workgroup:
// grid = ((n + 15) / 16, batch, count), block = 256 (launch_ex divides the
// host's n); K a multiple of 512, n a multiple of 4
.macro EXPERT_GU name, bs, group, table, gbytes
.p2align 8
\name:
    EXPERT_SETUP \bs
    TABLE_DESC 52, 53, 54, 55, \table
    TABLE_DESC 56, 57, 58, 59, ksigns_iq2xs
    EXPERT_LDS \gbytes, \name
    s_lshl_b32 s28, s18, 2                      // 4 rows of bytes
    s_mul_i32 s62, s3, s22
    s_add_u32 s62, s62, s4                      // slot = b*count + z
    LOAD_ID s62
    s_mul_i32 s61, s60, s20
    s_add_u32 s61, s61, s2
    s_mul_i32 s61, s61, s18                     // (e*n + r) * row bytes
    v_add_u32 v2, vcc, s61, v30                 // this half's super-block
    s_mul_i32 s60, s3, s16
    s_lshl_b32 s60, s60, 2                      // x + b*K*4
    v_lshlrev_b32 v3, 5, v0
    v_add_u32 v3, vcc, s60, v3
    v_mov_b32 v31, 0                            // gate, up of rows 0..3
    v_mov_b32 v32, 0
    v_mov_b32 v34, 0
    v_mov_b32 v35, 0
    v_mov_b32 v36, 0
    v_mov_b32 v37, 0
    v_mov_b32 v38, 0
    v_mov_b32 v39, 0
.L\name\()_k:
    IQX8
    \group s[32:35], v31
    \group s[48:51], v32
    v_add_u32 v2, vcc, s18, v2
    \group s[32:35], v34
    \group s[48:51], v35
    v_add_u32 v2, vcc, s18, v2
    \group s[32:35], v36
    \group s[48:51], v37
    v_add_u32 v2, vcc, s18, v2
    \group s[32:35], v38
    \group s[48:51], v39
    v_add_u32 v2, vcc, s18, v2
    v_subrev_u32 v2, vcc, s28, v2
    v_add_u32 v2, vcc, 2 * \bs, v2
    v_add_u32 v3, vcc, 2048, v3
    s_sub_u32 s63, s63, 1
    s_cmp_lg_u32 s63, 0
    s_cbranch_scc1 .L\name\()_k
    EX_GU_ROW v31, v32
    EX_GU_ROW v34, v35
    EX_GU_ROW v36, v37
    EX_GU_ROW v38, v39
    s_mul_i32 s61, s62, s20
    s_add_u32 s61, s61, s2
    s_lshl_b32 s61, s61, 2
    v_mov_b32 v1, s61
    s_mov_b64 exec, 1
    buffer_store_dword v31, v1, s[40:43], 0 offen
    buffer_store_dword v34, v1, s[40:43], 0 offen offset:4
    buffer_store_dword v36, v1, s[40:43], 0 offen offset:8
    buffer_store_dword v38, v1, s[40:43], 0 offen offset:12
    s_waitcnt vmcnt(0)
    s_endpgm
.endm

// \g = silu(sum \g) * sum \u over the wave
.macro EX_GU_ROW g, u
    WSUM64 \g, v33, s60
    WSUM64 \u, v33, s60
    SILU \g, v33
    v_mul_f32 \g, \g, \u
.endm

// Down of the routed experts with the router weights, decode:
//   y[b*n + r] = sum_z prob[b*count + z] * (Wd_e[r] . x[(b*count + z)])
// Each wave takes 4 rows with the same x registers, 4 waves per workgroup:
// grid = ((n + 15) / 16, batch, 1), block = 256; K a multiple of 512, n a
// multiple of 4
.macro EXPERT_DOWN name, bs, group, table, gbytes
.p2align 8
\name:
    EXPERT_SETUP \bs
    TABLE_DESC 52, 53, 54, 55, \table
    TABLE_DESC 56, 57, 58, 59, ksigns_iq2xs
    EXPERT_LDS \gbytes, \name
    s_lshl_b32 s28, s18, 2                      // 4 rows of bytes
    s_mov_b32 s24, s63                          // chunks per expert
    v_mov_b32 v32, 0                            // sums over the experts, rows 0..3
    v_mov_b32 v37, 0
    v_mov_b32 v38, 0
    v_mov_b32 v39, 0
    // lane z < count: ids[b*count + z] -> v40, prob[b*count + z] -> v41
    s_mul_i32 s62, s3, s22
    v_add_u32 v1, vcc, s62, v0
    v_lshlrev_b32 v1, 2, v1
    v_cmp_gt_u32 s[26:27], s22, v0
    s_and_saveexec_b64 s[30:31], s[26:27]
    buffer_load_dword v40, v1, s[44:47], 0 offen glc
    buffer_load_dword v41, v1, s[48:51], 0 offen glc
    s_mov_b64 exec, s[30:31]
    s_waitcnt vmcnt(0)
    s_mov_b32 s25, 0                            // z
.L\name\()_z:
    s_mul_i32 s62, s3, s22
    s_add_u32 s62, s62, s25                     // slot
    v_readlane_b32 s60, v40, s25
    s_mul_i32 s61, s60, s20
    s_add_u32 s61, s61, s2
    s_mul_i32 s61, s61, s18
    v_add_u32 v2, vcc, s61, v30
    s_mul_i32 s60, s62, s16
    s_lshl_b32 s60, s60, 2                      // x + slot*K*4
    v_lshlrev_b32 v3, 5, v0
    v_add_u32 v3, vcc, s60, v3
    v_mov_b32 v31, 0
    v_mov_b32 v34, 0
    v_mov_b32 v35, 0
    v_mov_b32 v36, 0
    s_mov_b32 s63, s24
.L\name\()_k:
    IQX8
    \group s[32:35], v31
    v_add_u32 v2, vcc, s18, v2
    \group s[32:35], v34
    v_add_u32 v2, vcc, s18, v2
    \group s[32:35], v35
    v_add_u32 v2, vcc, s18, v2
    \group s[32:35], v36
    v_add_u32 v2, vcc, s18, v2
    v_subrev_u32 v2, vcc, s28, v2
    v_add_u32 v2, vcc, 2 * \bs, v2
    v_add_u32 v3, vcc, 2048, v3
    s_sub_u32 s63, s63, 1
    s_cmp_lg_u32 s63, 0
    s_cbranch_scc1 .L\name\()_k
    v_readlane_b32 s61, v41, s25                // prob
    v_mac_f32 v32, s61, v31
    v_mac_f32 v37, s61, v34
    v_mac_f32 v38, s61, v35
    v_mac_f32 v39, s61, v36
    s_add_u32 s25, s25, 1
    s_cmp_lt_u32 s25, s22
    s_cbranch_scc1 .L\name\()_z
    WSUM64 v32, v33, s60
    WSUM64 v37, v33, s60
    WSUM64 v38, v33, s60
    WSUM64 v39, v33, s60
    s_mul_i32 s61, s3, s20
    s_add_u32 s61, s61, s2
    s_lshl_b32 s61, s61, 2
    v_mov_b32 v1, s61
    s_mov_b64 exec, 1
    buffer_store_dword v32, v1, s[40:43], 0 offen
    buffer_store_dword v37, v1, s[40:43], 0 offen offset:4
    buffer_store_dword v38, v1, s[40:43], 0 offen offset:8
    buffer_store_dword v39, v1, s[40:43], 0 offen offset:12
    s_waitcnt vmcnt(0)
    s_endpgm
.endm

.text

// @k k_moe_expert_gate_up_swiglu_iq2s vgpr=44 sgpr=72 lds=8192 block=256
EXPERT_GU k_moe_expert_gate_up_swiglu_iq2s, 82, IQ2S_GROUP, iq2s_grid, 8192
// @k k_moe_expert_gate_up_swiglu_iq3xxs vgpr=44 sgpr=72 lds=1152 block=256
EXPERT_GU k_moe_expert_gate_up_swiglu_iq3xxs, 98, IQ3XXS_GROUP, iq3xxs_grid, 1024
// @k k_moe_expert_down_accum_iq3xxs vgpr=44 sgpr=72 lds=1152 block=256
EXPERT_DOWN k_moe_expert_down_accum_iq3xxs, 98, IQ3XXS_GROUP, iq3xxs_grid, 1024
// @k k_moe_expert_down_accum_iq3s vgpr=44 sgpr=72 lds=2048 block=256
EXPERT_DOWN k_moe_expert_down_accum_iq3s, 110, IQ3S_GROUP, iq3s_grid, 2048

// ----------------------------------------------------------------------------
// k_moe_router_topk_256: top-k of the router logits (largest first, lowest
// id on ties), weights = softmax over the k chosen * expert_scale.
// grid = (batch, 1, 1), block = 64 (the SASS kernel uses 256); lane l holds
// experts l, l+64, l+128, l+192.
// +0 logits [batch, experts] f32, +8 ids [batch, topk] u32,
// +0x10 prob [batch, topk] f32, +0x18 u32 experts (<= 256), +0x1c u32 topk
// (<= 32), +0x20 f32 expert_scale
// @k k_moe_router_topk_256 vgpr=32 sgpr=56 lds=0 block=64
.p2align 8
k_moe_router_topk_256:
    s_load_dwordx4 s[8:11], s[0:1], 0x0
    s_load_dwordx2 s[12:13], s[0:1], 0x10
    s_load_dwordx4 s[16:19], s[0:1], 0x18      // experts, topk, scale
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s20, s8
    s_mov_b32 s21, s9
    MKV s21, s22, s23
    s_mov_b32 s24, s10
    s_mov_b32 s25, s11
    MKV s25, s26, s27
    s_mov_b32 s28, s12
    s_mov_b32 s29, s13
    MKV s29, s30, s31
    s_mul_i32 s32, s2, s16
    s_lshl_b32 s32, s32, 2                      // logits + b*experts*4
    v_mov_b32 v19, 0xff800000                   // -inf
    v_mov_b32 v4, v19
    v_mov_b32 v5, v19
    v_mov_b32 v6, v19
    v_mov_b32 v7, v19
    s_mov_b64 s[40:41], exec
    v_lshlrev_b32 v1, 2, v0
    v_add_u32 v1, vcc, s32, v1
    v_add_u32 v2, vcc, 0, v0
    v_cmp_gt_u32 vcc, s16, v2
    s_and_b64 exec, s[40:41], vcc
    buffer_load_dword v4, v1, s[20:23], 0 offen offset:0 glc
    s_mov_b64 exec, s[40:41]
    v_add_u32 v2, vcc, 64, v0
    v_cmp_gt_u32 vcc, s16, v2
    s_and_b64 exec, s[40:41], vcc
    buffer_load_dword v5, v1, s[20:23], 0 offen offset:256 glc
    s_mov_b64 exec, s[40:41]
    v_add_u32 v2, vcc, 128, v0
    v_cmp_gt_u32 vcc, s16, v2
    s_and_b64 exec, s[40:41], vcc
    buffer_load_dword v6, v1, s[20:23], 0 offen offset:512 glc
    s_mov_b64 exec, s[40:41]
    v_add_u32 v2, vcc, 192, v0
    v_cmp_gt_u32 vcc, s16, v2
    s_and_b64 exec, s[40:41], vcc
    buffer_load_dword v7, v1, s[20:23], 0 offen offset:768 glc
    s_mov_b64 exec, s[40:41]
    s_waitcnt vmcnt(0)
    v_mov_b32 v8, 0                             // my id (lane r < topk)
    v_mov_b32 v9, 0                             // my p
    v_mov_b32 v10, 0                            // sum of p
    v_mov_b32 v11, 0                            // top-1 logit
    s_mov_b32 s33, 0                            // r
.Lq4tk_rank:
    v_mov_b32 v12, v4                           // lane best, lowest id first
    v_mov_b32 v13, v0
    v_add_u32 v2, vcc, 64, v0
    v_cmp_gt_f32 vcc, v5, v12
    v_cndmask_b32 v12, v12, v5, vcc
    v_cndmask_b32 v13, v13, v2, vcc
    v_add_u32 v2, vcc, 128, v0
    v_cmp_gt_f32 vcc, v6, v12
    v_cndmask_b32 v12, v12, v6, vcc
    v_cndmask_b32 v13, v13, v2, vcc
    v_add_u32 v2, vcc, 192, v0
    v_cmp_gt_f32 vcc, v7, v12
    v_cndmask_b32 v12, v12, v7, vcc
    v_cndmask_b32 v13, v13, v2, vcc
    v_mov_b32 v14, v12
    HMAX32 v14, v15
    v_readlane_b32 s34, v14, 0
    v_readlane_b32 s35, v14, 32
    v_mov_b32 v15, s35
    v_max_f32 v14, s34, v15                     // wave max, every lane
    v_mov_b32 v16, 0x7fffffff
    v_cmp_eq_f32 vcc, v12, v14
    v_cndmask_b32 v16, v16, v13, vcc
    HMINU32 v16, v15
    v_readlane_b32 s34, v16, 0
    v_readlane_b32 s35, v16, 32
    s_min_u32 s36, s34, s35                     // winner id
    s_cmp_eq_u32 s33, 0
    s_cbranch_scc0 .Lq4tk_m0
    v_mov_b32 v11, v14
.Lq4tk_m0:
    v_sub_f32 v17, v14, v11
    v_mul_f32 v17, 0x3fb8aa3b, v17
    v_exp_f32 v17, v17                          // p = exp(v - top1)
    v_add_f32 v10, v10, v17
    v_cmp_eq_u32 vcc, s33, v0
    v_mov_b32 v18, s36
    v_cndmask_b32 v8, v8, v18, vcc
    v_cndmask_b32 v9, v9, v17, vcc
    s_and_b32 s37, s36, 63                      // drop the winner
    s_lshr_b32 s38, s36, 6
    v_cmp_eq_u32 vcc, s37, v0
    s_cmp_eq_u32 s38, 0
    s_cbranch_scc0 .Lq4tk_d0
    v_cndmask_b32 v4, v4, v19, vcc
.Lq4tk_d0:
    s_cmp_eq_u32 s38, 1
    s_cbranch_scc0 .Lq4tk_d1
    v_cndmask_b32 v5, v5, v19, vcc
.Lq4tk_d1:
    s_cmp_eq_u32 s38, 2
    s_cbranch_scc0 .Lq4tk_d2
    v_cndmask_b32 v6, v6, v19, vcc
.Lq4tk_d2:
    s_cmp_eq_u32 s38, 3
    s_cbranch_scc0 .Lq4tk_d3
    v_cndmask_b32 v7, v7, v19, vcc
.Lq4tk_d3:
    s_add_u32 s33, s33, 1
    s_cmp_lt_u32 s33, s17
    s_cbranch_scc1 .Lq4tk_rank
    v_rcp_f32 v10, v10
    v_mul_f32 v10, s18, v10                     // expert_scale / sum
    v_mul_f32 v9, v9, v10
    v_cmp_gt_u32 vcc, s17, v0
    s_and_b64 exec, exec, vcc
    s_mul_i32 s32, s2, s17
    s_lshl_b32 s32, s32, 2
    v_lshlrev_b32 v1, 2, v0
    v_add_u32 v1, vcc, s32, v1
    buffer_store_dword v8, v1, s[24:27], 0 offen
    buffer_store_dword v9, v1, s[28:31], 0 offen
    s_waitcnt vmcnt(0)
    s_endpgm

// ============================================================================
// Dense K-quant / BF16 GEMVs. A 32-lane half-wave owns a row; lane l takes
// values 8l .. 8l+7 of every 256-value super-block (BF16: of every 256-value
// chunk). Weights W s[4:7], x X s[8:11] (byte offset v13), super-block base
// v10. Lane constants v40.. are set once per kernel by the *_LANE macros.
// x[8] -> v[24:31]; partial dot -> v30.
// ============================================================================

.macro KX8
    buffer_load_dwordx4 v[24:27], v13, s[8:11], 0 offen glc
    buffer_load_dwordx4 v[28:31], v13, s[8:11], 0 offen offset:16 glc
.endm

// 8 bytes at the 2-byte aligned byte offset \a of s[4:7] -> \d0, \d1
// (v36..v39 clobbered)
.macro LOAD8U a, d0, d1
    v_and_b32 v36, -4, \a
    buffer_load_dwordx3 v[37:39], v36, s[4:7], 0 offen
    v_and_b32 v36, 3, \a
    s_waitcnt vmcnt(0)
    v_alignbyte_b32 \d0, v38, v37, v36
    v_alignbyte_b32 \d1, v39, v38, v36
.endm

// sum over t of float(byte-wide field t of \q0 (t < 4) / \q1) * x[t]: the
// field is (byte >> 0) already masked; \out = sum, v34 = sum of x (if \sx)
.macro QDOT8 out, q0, q1
    v_cvt_f32_ubyte0 v35, \q0
    v_mul_f32 \out, v35, v24
    v_cvt_f32_ubyte1 v35, \q0
    v_mac_f32 \out, v35, v25
    v_cvt_f32_ubyte2 v35, \q0
    v_mac_f32 \out, v35, v26
    v_cvt_f32_ubyte3 v35, \q0
    v_mac_f32 \out, v35, v27
    v_cvt_f32_ubyte0 v35, \q1
    v_mac_f32 \out, v35, v28
    v_cvt_f32_ubyte1 v35, \q1
    v_mac_f32 \out, v35, v29
    v_cvt_f32_ubyte2 v35, \q1
    v_mac_f32 \out, v35, v30
    v_cvt_f32_ubyte3 v35, \q1
    v_mac_f32 \out, v35, v31
.endm

.macro XSUM8 out
    v_add_f32 \out, v24, v25
    v_add_f32 \out, \out, v26
    v_add_f32 \out, \out, v27
    v_add_f32 \out, \out, v28
    v_add_f32 \out, \out, v29
    v_add_f32 \out, \out, v30
    v_add_f32 \out, \out, v31
.endm

// Q4_K / Q5_K lane constants: j = l / 4 (sub-block), v41 = 4 * (j & 1)
// (nibble shift), v43 = 32 * (j / 2) + 8 * (l & 3), v44 = 4 + j, v45 = 8 + j,
// v46 = j, v47 = 2 * (j / 2) + (j & 1) = j (Q5_K high-bit index),
// v48 = 8 * (l & 3); s[34:35] = lanes with j >= 4
.macro K45_LANE
    v_lshrrev_b32 v46, 2, v1
    v_and_b32 v41, 1, v46
    v_lshlrev_b32 v41, 2, v41
    v_and_b32 v48, 3, v1
    v_lshlrev_b32 v48, 3, v48
    v_lshrrev_b32 v43, 1, v46
    v_lshlrev_b32 v43, 5, v43
    v_add_u32 v43, vcc, v43, v48
    v_add_u32 v44, vcc, 4, v46
    v_add_u32 v45, vcc, 8, v46
    v_cmp_le_u32 s[34:35], 4, v46
.endm

// 6-bit scale v20 / min v21 of sub-block j (ggml get_scale_min_k4)
.macro K45_SCALES base
    v_add_u32 v36, vcc, \base, v44
    buffer_load_ubyte v32, v36, s[4:7], 0 offen       // A = s[j]
    v_add_u32 v36, vcc, \base, v45
    buffer_load_ubyte v33, v36, s[4:7], 0 offen       // B = s[j + 4]
    v_add_u32 v36, vcc, \base, v46
    buffer_load_ubyte v34, v36, s[4:7], 0 offen       // C = s[j - 4] (j >= 4)
    s_waitcnt vmcnt(0)
    v_and_b32 v20, 63, v32
    v_and_b32 v21, 63, v33
    v_and_b32 v35, 15, v33
    v_lshrrev_b32 v34, 6, v34
    v_lshlrev_b32 v34, 4, v34
    v_or_b32 v35, v35, v34
    v_cndmask_b32 v20, v20, v35, s[34:35]
    v_lshrrev_b32 v35, 4, v33
    v_lshrrev_b32 v32, 6, v32
    v_lshlrev_b32 v32, 4, v32
    v_or_b32 v35, v35, v32
    v_cndmask_b32 v21, v21, v35, s[34:35]
    v_cvt_f32_u32 v20, v20
    v_cvt_f32_u32 v21, v21
.endm

// v30 += d*sc*sum(q*x) - dmin*m*sum(x); d|dmin dword in v22, q-sum in v16
.macro K45_ACC acc, xs
.if \xs
    XSUM8 v50
.endif
    v_cvt_f32_f16 v32, v22
    v_lshrrev_b32 v33, 16, v22
    v_cvt_f32_f16 v33, v33
    v_mul_f32 v20, v20, v32
    v_mul_f32 v21, v21, v33
    v_mul_f32 v34, v50, v21
    v_sub_f32 v34, 0, v34
    v_mac_f32 v34, v20, v16
    v_add_f32 \acc, \acc, v34
.endm

// One Q4_K super-block (144 bytes): d, dmin, scales[12], qs[128]
.macro Q4K_W base, acc, xs
    buffer_load_dword v22, \base, s[4:7], 0 offen
    v_add_u32 v36, vcc, \base, v43
    buffer_load_dwordx2 v[18:19], v36, s[4:7], 0 offen offset:16
    K45_SCALES \base
    s_waitcnt vmcnt(0)
    v_lshrrev_b32 v18, v41, v18
    v_lshrrev_b32 v19, v41, v19
    v_and_b32 v18, 0x0f0f0f0f, v18
    v_and_b32 v19, 0x0f0f0f0f, v19
    QDOT8 v16, v18, v19
    K45_ACC \acc, \xs
.endm
.macro Q4K_SB
    KX8
    Q4K_W v10, v17, 1
.endm

// One Q5_K super-block (176 bytes): d, dmin, scales[12], qh[32], qs[128]
.macro Q5K_W base, acc, xs
    buffer_load_dword v22, \base, s[4:7], 0 offen
    v_add_u32 v36, vcc, \base, v43
    buffer_load_dwordx2 v[18:19], v36, s[4:7], 0 offen offset:48
    v_add_u32 v36, vcc, \base, v48
    buffer_load_dwordx2 v[14:15], v36, s[4:7], 0 offen offset:16
    K45_SCALES \base
    s_waitcnt vmcnt(0)
    v_lshrrev_b32 v18, v41, v18
    v_lshrrev_b32 v19, v41, v19
    v_and_b32 v18, 0x0f0f0f0f, v18
    v_and_b32 v19, 0x0f0f0f0f, v19
    v_lshrrev_b32 v14, v46, v14                       // qh bit j of each byte
    v_lshrrev_b32 v15, v46, v15
    v_and_b32 v14, 0x01010101, v14
    v_and_b32 v15, 0x01010101, v15
    v_lshlrev_b32 v14, 4, v14
    v_lshlrev_b32 v15, 4, v15
    v_or_b32 v18, v18, v14
    v_or_b32 v19, v19, v15
    QDOT8 v16, v18, v19
    K45_ACC \acc, \xs
.endm
.macro Q5K_SB
    KX8
    Q5K_W v10, v17, 1
.endm

// Q6_K lane constants: h = l / 16, qq = (l & 15) / 4, lw = 8 * (l & 3):
// v43 = 64h + 32(qq & 1) + lw (ql), v41 = 4 * (qq / 2) (ql nibble shift),
// v44 = 128 + 32h + lw (qh), v45 = 2 qq (qh shift), v46 = 192 + 8h + lw/16 + 2qq
.macro K6_LANE
    v_lshrrev_b32 v40, 4, v1                          // h
    v_bfe_u32 v42, v1, 2, 2                           // qq
    v_and_b32 v48, 3, v1
    v_lshlrev_b32 v48, 3, v48                         // lw
    v_lshlrev_b32 v43, 6, v40
    v_and_b32 v36, 1, v42
    v_lshlrev_b32 v36, 5, v36
    v_add_u32 v43, vcc, v43, v36
    v_add_u32 v43, vcc, v43, v48
    v_lshrrev_b32 v41, 1, v42
    v_lshlrev_b32 v41, 2, v41
    v_lshlrev_b32 v44, 5, v40
    v_add_u32 v44, vcc, v44, v48
    v_add_u32 v44, vcc, 128, v44
    v_lshlrev_b32 v45, 1, v42
    v_lshlrev_b32 v46, 3, v40
    v_lshrrev_b32 v36, 4, v48
    v_add_u32 v46, vcc, v46, v36
    v_add_u32 v46, vcc, v46, v45
    v_add_u32 v46, vcc, 192, v46
.endm

// One Q6_K super-block (210 bytes): ql[128], qh[64], scales[16] (i8), d
.macro Q6K_W base, acc, xs
    v_add_u32 v36, vcc, 208, \base
    buffer_load_ushort v22, v36, s[4:7], 0 offen
    v_add_u32 v36, vcc, \base, v46
    buffer_load_sbyte v20, v36, s[4:7], 0 offen
    v_add_u32 v49, vcc, \base, v43
    LOAD8U v49, v18, v19
    v_add_u32 v49, vcc, \base, v44
    LOAD8U v49, v14, v15
    v_lshrrev_b32 v18, v41, v18
    v_lshrrev_b32 v19, v41, v19
    v_and_b32 v18, 0x0f0f0f0f, v18
    v_and_b32 v19, 0x0f0f0f0f, v19
    v_lshrrev_b32 v14, v45, v14
    v_lshrrev_b32 v15, v45, v15
    v_and_b32 v14, 0x03030303, v14
    v_and_b32 v15, 0x03030303, v15
    v_lshlrev_b32 v14, 4, v14
    v_lshlrev_b32 v15, 4, v15
    v_or_b32 v18, v18, v14
    v_or_b32 v19, v19, v15
    QDOT8 v16, v18, v19                               // sum(q x), q in 0..63
.if \xs
    XSUM8 v50
.endif
    v_mac_f32 v16, -32.0, v50                         // sum((q - 32) x)
    v_cvt_f32_i32 v20, v20
    v_cvt_f32_f16 v22, v22
    v_mul_f32 v20, v20, v22
    v_mac_f32 \acc, v20, v16
.endm
.macro Q6K_SB
    KX8
    Q6K_W v10, v17, 1
.endm

// One BF16 chunk of 256 values (512 bytes): lane l has bytes 16l .. 16l+15
.macro BF16_SB
    buffer_load_dwordx4 v[18:21], v10, s[4:7], 0 offen
    KX8
    s_waitcnt vmcnt(0)
    v_lshlrev_b32 v36, 16, v18
    v_mac_f32 v17, v36, v24
    v_and_b32 v36, 0xffff0000, v18
    v_mac_f32 v17, v36, v25
    v_lshlrev_b32 v36, 16, v19
    v_mac_f32 v17, v36, v26
    v_and_b32 v36, 0xffff0000, v19
    v_mac_f32 v17, v36, v27
    v_lshlrev_b32 v36, 16, v20
    v_mac_f32 v17, v36, v28
    v_and_b32 v36, 0xffff0000, v20
    v_mac_f32 v17, v36, v29
    v_lshlrev_b32 v36, 16, v21
    v_mac_f32 v17, v36, v30
    v_and_b32 v36, 0xffff0000, v21
    v_mac_f32 v17, v36, v31
.endm

.macro NOLANE
.endm

// The super-block loop of one row: v10 = row base (+ lane offset for BF16),
// v13 = x offset, s39 = K / 256, \bs bytes per super-block -> v17
.macro KROW sb, bs
    v_mov_b32 v17, 0
.Lkr\@:
    \sb
    v_add_u32 v10, vcc, \bs, v10
    v_add_u32 v13, vcc, 1024, v13
    s_sub_u32 s39, s39, 1
    s_cmp_lg_u32 s39, 0
    s_cbranch_scc1 .Lkr\@
.endm

// store row v3 + \i (if < M) of the 1w kernels: y (+)= \acc, times
// sigmoid(scale[\tok]) with flags bit1 (scale: u64 at +0x30)
.macro KST1 acc, i, tok
    s_bitcmp1_b32 s33, 1
    s_cbranch_scc0 .Lksg\@
    s_load_dwordx2 s[40:41], s[0:1], 0x30
    s_lshl_b32 s42, \tok, 2
    s_waitcnt lgkmcnt(0)
    s_load_dword s42, s[40:41], s42
    s_waitcnt lgkmcnt(0)
    v_mov_b32 v15, s42
    v_mul_f32 v15, 0xbfb8aa3b, v15              // -scale * log2(e)
    v_exp_f32 v15, v15
    v_add_f32 v15, 1.0, v15
    v_rcp_f32 v15, v15
    v_mul_f32 \acc, \acc, v15
.Lksg\@:
    v_add_u32 v37, vcc, \i, v3
    v_cmp_gt_u32 s[40:41], s30, v37
    s_and_saveexec_b64 s[42:43], s[40:41]
    s_cbranch_execz .Lks\@
    s_bitcmp1_b32 s33, 0
    s_cbranch_scc0 .Lkst\@
    buffer_load_dword v15, v14, s[12:15], 0 offen offset:4*\i glc
    s_waitcnt vmcnt(0)
    v_add_f32 \acc, \acc, v15
.Lkst\@:
    buffer_store_dword \acc, v14, s[12:15], 0 offen offset:4*\i
.Lks\@:
    s_mov_b64 exec, s[42:43]
.endm

// k_gemv_<q> (generic, host GEMV macro): y[b*n + r] = W[r] . x[b]
// grid = (n, batch, 1), block = 32
// +0 w, +8 x, +0x10 y, +0x20 u64 K, +0x28 u64 row bytes, +0x30 u64 n
.macro KGEMV_GEN name, lane, sb, bs, bf
.p2align 8
\name:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_load_dwordx4 s[36:39], s[0:1], 0x20
    s_load_dword s40, s[0:1], 0x30
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    s_mov_b32 s31, s36                          // K
    s_mov_b32 s32, s38                          // row bytes
    v_and_b32 v1, 31, v0
    \lane
    s_mul_i32 s36, s2, s32
    v_mov_b32 v10, s36
.if \bf
    v_lshlrev_b32 v36, 4, v1
    v_add_u32 v10, vcc, v10, v36
.endif
    s_mul_i32 s36, s3, s31
    s_lshl_b32 s36, s36, 2
    v_lshlrev_b32 v13, 5, v1
    v_add_u32 v13, vcc, s36, v13
    s_lshr_b32 s39, s31, 8
    KROW \sb, \bs
    HSUM32 v17, v36
    s_mov_b64 exec, 1
    s_mul_i32 s36, s3, s40
    s_add_u32 s36, s36, s2
    s_lshl_b32 s36, s36, 2
    v_mov_b32 v14, s36
    buffer_store_dword v17, v14, s[12:15], 0 offen
    s_waitcnt vmcnt(0)
    s_endpgm
.endm

// x of this batch row into LDS (K floats at LDS 0), all 128 threads: 4 loads
// of 16 bytes in flight per thread; offsets past K * 4 are clamped to the
// last 16 bytes (the same bytes written twice). Uses v[13:31], v36, v37.
.macro XLDS
    s_lshl_b32 s40, s31, 2                      // K * 4 bytes
    s_mul_i32 s41, s3, s40                      // the batch row's x
    s_sub_u32 s43, s40, 16
    v_lshlrev_b32 v36, 4, v0
    s_mov_b32 s42, 0
.Lxl\@:
    v_add_u32 v29, vcc, s42, v36
    v_add_u32 v30, vcc, 2048, v29
    v_add_u32 v31, vcc, 4096, v29
    v_add_u32 v37, vcc, 6144, v29
    v_min_u32 v29, s43, v29
    v_min_u32 v30, s43, v30
    v_min_u32 v31, s43, v31
    v_min_u32 v37, s43, v37
    buffer_load_dwordx4 v[13:16], v29, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[17:20], v30, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[21:24], v31, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[25:28], v37, s[8:11], s41 offen glc
    s_waitcnt vmcnt(0)
    ds_write_b128 v29, v[13:16]
    ds_write_b128 v30, v[17:20]
    ds_write_b128 v31, v[21:24]
    ds_write_b128 v37, v[25:28]
    s_add_u32 s42, s42, 8192
    s_cmp_lt_u32 s42, s40
    s_cbranch_scc1 .Lxl\@
    s_waitcnt lgkmcnt(0)
    s_barrier
.endm

// >>> K45W (generated by tools/gen_k45w.py: edit that, not this)
// k_gemv_q4k_1w / k_gemv_q5k_1w: y[b*M + r] (+)= W[r] . x[b]  (flags bit0: add)
// x[b] is copied once per workgroup into LDS (K * 4 bytes, sized by
// launch_ex). Each 32-lane half-wave takes 2 rows; lane l takes the
// sub-blocks 2m, 2m + 1 (m = l & 3, 64 values) of super-block l / 4 of every
// step of 8 super-blocks, so a step reads 8 whole super-blocks of a row with
// 16-byte loads. Workgroup w takes the groups of 8 rows w, w + N, w + 2N..
// (N workgroups): the workgroups running at once read neighbouring rows.
// grid = (min(ceil(M / 8), 3888), batch, 1), block = 128
// +0 w, +8 x, +0x10 y, +0x18 u32 M, +0x1c u32 K (multiple of 256),
// +0x20 u32 row_stride, +0x24 u32 flags, +0x2c u32 N (launch_ex)
// v7/v8 row bytes, v11/v12 sums, row A: d v13, scale bytes v14-16, qs v17-24,
// qh v25-32; row B: v33, v34-36, v37-44, v45-52; x v53-60; sum q*x v62/v63,
// sum x v64; temps v65, v66, v70-72
// @k k_gemv_q4k_1w vgpr=76 sgpr=56 lds=0 block=128
.p2align 8
k_gemv_q4k_1w:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_load_dwordx2 s[32:33], s[0:1], 0x20
    s_load_dword s38, s[0:1], 0x2c                // workgroups in the grid
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    s_lshr_b32 s48, s31, 8                     // super-blocks per row
    v_and_b32 v1, 31, v0                        // lane
    v_and_b32 v4, 3, v1                         // m: sub-blocks 2m, 2m + 1
    v_lshlrev_b32 v5, 1, v4                     // j = 2m
    v_add_u32 v68, vcc, 1, v5                   // j = 2m + 1
    v_lshlrev_b32 v69, 5, v4                    // 32 m: its qs bytes
    v_cmp_le_u32 s[34:35], 2, v4                // j >= 4
    XLDS
    s_cmp_eq_u32 s48, 2
    s_cbranch_scc1 .Lk_gemv_q4k_1w_k512
    s_cmp_eq_u32 s48, 1
    s_cbranch_scc1 .Lk_gemv_q4k_1w_k256
    v_lshrrev_b32 v2, 2, v1                     // its super-block in the step
    v_mul_u32_u24 v9, 144, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_lshlrev_b32 v67, 8, v4
    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q4k_1w_grp:
    s_lshl_b32 s36, s46, 3                      // rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q4k_1w_end
    v_lshrrev_b32 v3, 5, v0
    v_mul_u32_u24 v3, 2, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's rows
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 1, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v11, 0
    v_mov_b32 v12, 0
    s_mov_b32 s39, 0                            // first super-block of the step
.Lk_gemv_q4k_1w_step:
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 144
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    s_waitcnt vmcnt(0)
    v_cndmask_b32 v13, 0, v13, s[50:51]         // past K: d = dmin = 0
    v_cndmask_b32 v33, 0, v33, s[50:51]
    // sub-block j = 2m + 0
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v21
    v_and_b32 v66, 0x0f0f0f0f, v22
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v41
    v_and_b32 v66, 0x0f0f0f0f, v42
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v23
    v_and_b32 v66, 0x0f0f0f0f, v24
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v43
    v_and_b32 v66, 0x0f0f0f0f, v44
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_u32 v65, v14, 0, 8                // A = s[j]
    v_bfe_u32 v66, v15, 0, 8                // B = s[j + 4]
    v_bfe_u32 v70, v16, 0, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v11, v71, v62
    v_mul_f32 v72, v72, v64
    v_sub_f32 v11, v11, v72
    v_bfe_u32 v65, v34, 0, 8                // A = s[j]
    v_bfe_u32 v66, v35, 0, 8                // B = s[j + 4]
    v_bfe_u32 v70, v36, 0, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v12, v71, v63
    v_mul_f32 v72, v72, v64
    v_sub_f32 v12, v12, v72
    // sub-block j = 2m + 1
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v17
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v37
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v19
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v39
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v21
    v_lshrrev_b32 v66, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v41
    v_lshrrev_b32 v66, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v23
    v_lshrrev_b32 v66, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v43
    v_lshrrev_b32 v66, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_u32 v65, v14, 8, 8                // A = s[j]
    v_bfe_u32 v66, v15, 8, 8                // B = s[j + 4]
    v_bfe_u32 v70, v16, 8, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v11, v71, v62
    v_mul_f32 v72, v72, v64
    v_sub_f32 v11, v11, v72
    v_bfe_u32 v65, v34, 8, 8                // A = s[j]
    v_bfe_u32 v66, v35, 8, 8                // B = s[j + 4]
    v_bfe_u32 v70, v36, 8, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v12, v71, v63
    v_mul_f32 v72, v72, v64
    v_sub_f32 v12, v12, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc1 .Lk_gemv_q4k_1w_step
    HSUM32 v11, v72
    HSUM32 v12, v72
    s_mov_b64 s[44:45], exec
    v_cmp_eq_u32 vcc, 0, v1
    s_and_b64 exec, exec, vcc
    s_mul_i32 s36, s3, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y offset of the first row
    KST1 v11, 0, s3
    KST1 v12, 1, s3
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q4k_1w_grp
.Lk_gemv_q4k_1w_k512:
    v_bfe_u32 v2, v1, 2, 1                      // its super-block (K = 512)
    v_mul_u32_u24 v9, 144, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_lshlrev_b32 v67, 8, v4
    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q4k_1w_k512_grp:
    s_lshl_b32 s36, s46, 5                      // rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q4k_1w_end
    v_lshrrev_b32 v3, 5, v0
    v_mul_u32_u24 v3, 8, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's rows
    v_lshrrev_b32 v66, 3, v1
    v_add_u32 v3, vcc, v66, v3                  // the lane's row pair
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 4, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v11, 0
    v_mov_b32 v12, 0
    s_mov_b32 s39, 0                            // first super-block of the step
.Lk_gemv_q4k_1w_k512_step:
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 144
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    s_waitcnt vmcnt(0)
    v_cndmask_b32 v13, 0, v13, s[50:51]         // past K: d = dmin = 0
    v_cndmask_b32 v33, 0, v33, s[50:51]
    // sub-block j = 2m + 0
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v21
    v_and_b32 v66, 0x0f0f0f0f, v22
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v41
    v_and_b32 v66, 0x0f0f0f0f, v42
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v23
    v_and_b32 v66, 0x0f0f0f0f, v24
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v43
    v_and_b32 v66, 0x0f0f0f0f, v44
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_u32 v65, v14, 0, 8                // A = s[j]
    v_bfe_u32 v66, v15, 0, 8                // B = s[j + 4]
    v_bfe_u32 v70, v16, 0, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v11, v71, v62
    v_mul_f32 v72, v72, v64
    v_sub_f32 v11, v11, v72
    v_bfe_u32 v65, v34, 0, 8                // A = s[j]
    v_bfe_u32 v66, v35, 0, 8                // B = s[j + 4]
    v_bfe_u32 v70, v36, 0, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v12, v71, v63
    v_mul_f32 v72, v72, v64
    v_sub_f32 v12, v12, v72
    // sub-block j = 2m + 1
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v17
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v37
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v19
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v39
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v21
    v_lshrrev_b32 v66, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v41
    v_lshrrev_b32 v66, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v23
    v_lshrrev_b32 v66, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v43
    v_lshrrev_b32 v66, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_u32 v65, v14, 8, 8                // A = s[j]
    v_bfe_u32 v66, v15, 8, 8                // B = s[j + 4]
    v_bfe_u32 v70, v16, 8, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v11, v71, v62
    v_mul_f32 v72, v72, v64
    v_sub_f32 v11, v11, v72
    v_bfe_u32 v65, v34, 8, 8                // A = s[j]
    v_bfe_u32 v66, v35, 8, 8                // B = s[j + 4]
    v_bfe_u32 v70, v36, 8, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v12, v71, v63
    v_mul_f32 v72, v72, v64
    v_sub_f32 v12, v12, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc1 .Lk_gemv_q4k_1w_k512_step
    ds_swizzle_b32 v72, v11 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v11, v11, v72
    ds_swizzle_b32 v72, v11 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v11, v11, v72
    ds_swizzle_b32 v72, v11 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v11, v11, v72
    ds_swizzle_b32 v72, v12 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v12, v12, v72
    ds_swizzle_b32 v72, v12 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v12, v12, v72
    ds_swizzle_b32 v72, v12 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v12, v12, v72
    s_mov_b64 s[44:45], exec
    v_and_b32 v66, 7, v1
    v_cmp_eq_u32 vcc, 0, v66                    // the row's first lane stores
    s_and_b64 exec, exec, vcc
    s_mul_i32 s36, s3, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y offset of the first row
    KST1 v11, 0, s3
    KST1 v12, 4, s3
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q4k_1w_k512_grp
.Lk_gemv_q4k_1w_k256:
    v_mov_b32 v2, 0                             // one super-block (K = 256)
    v_mul_u32_u24 v9, 144, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_lshlrev_b32 v67, 8, v4
    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q4k_1w_k256_grp:
    s_lshl_b32 s36, s46, 6                      // rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q4k_1w_end
    v_lshrrev_b32 v3, 5, v0
    v_mul_u32_u24 v3, 16, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's rows
    v_lshrrev_b32 v66, 2, v1
    v_add_u32 v3, vcc, v66, v3                  // the lane's row pair
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 8, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v11, 0
    v_mov_b32 v12, 0
    s_mov_b32 s39, 0                            // first super-block of the step
.Lk_gemv_q4k_1w_k256_step:
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 144
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    s_waitcnt vmcnt(0)
    v_cndmask_b32 v13, 0, v13, s[50:51]         // past K: d = dmin = 0
    v_cndmask_b32 v33, 0, v33, s[50:51]
    // sub-block j = 2m + 0
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v21
    v_and_b32 v66, 0x0f0f0f0f, v22
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v41
    v_and_b32 v66, 0x0f0f0f0f, v42
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v23
    v_and_b32 v66, 0x0f0f0f0f, v24
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v43
    v_and_b32 v66, 0x0f0f0f0f, v44
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_u32 v65, v14, 0, 8                // A = s[j]
    v_bfe_u32 v66, v15, 0, 8                // B = s[j + 4]
    v_bfe_u32 v70, v16, 0, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v11, v71, v62
    v_mul_f32 v72, v72, v64
    v_sub_f32 v11, v11, v72
    v_bfe_u32 v65, v34, 0, 8                // A = s[j]
    v_bfe_u32 v66, v35, 0, 8                // B = s[j + 4]
    v_bfe_u32 v70, v36, 0, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v12, v71, v63
    v_mul_f32 v72, v72, v64
    v_sub_f32 v12, v12, v72
    // sub-block j = 2m + 1
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v17
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v37
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v19
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v39
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v21
    v_lshrrev_b32 v66, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v41
    v_lshrrev_b32 v66, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v23
    v_lshrrev_b32 v66, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v43
    v_lshrrev_b32 v66, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_u32 v65, v14, 8, 8                // A = s[j]
    v_bfe_u32 v66, v15, 8, 8                // B = s[j + 4]
    v_bfe_u32 v70, v16, 8, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v11, v71, v62
    v_mul_f32 v72, v72, v64
    v_sub_f32 v11, v11, v72
    v_bfe_u32 v65, v34, 8, 8                // A = s[j]
    v_bfe_u32 v66, v35, 8, 8                // B = s[j + 4]
    v_bfe_u32 v70, v36, 8, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v12, v71, v63
    v_mul_f32 v72, v72, v64
    v_sub_f32 v12, v12, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc1 .Lk_gemv_q4k_1w_k256_step
    ds_swizzle_b32 v72, v11 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v11, v11, v72
    ds_swizzle_b32 v72, v11 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v11, v11, v72
    ds_swizzle_b32 v72, v12 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v12, v12, v72
    ds_swizzle_b32 v72, v12 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v12, v12, v72
    s_mov_b64 s[44:45], exec
    v_and_b32 v66, 3, v1
    v_cmp_eq_u32 vcc, 0, v66                    // the row's first lane stores
    s_and_b64 exec, exec, vcc
    s_mul_i32 s36, s3, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y offset of the first row
    KST1 v11, 0, s3
    KST1 v12, 8, s3
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q4k_1w_k256_grp
.Lk_gemv_q4k_1w_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// @k k_gemv_q5k_1w vgpr=76 sgpr=56 lds=0 block=128
.p2align 8
k_gemv_q5k_1w:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_load_dwordx2 s[32:33], s[0:1], 0x20
    s_load_dword s38, s[0:1], 0x2c                // workgroups in the grid
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    s_lshr_b32 s48, s31, 8                     // super-blocks per row
    v_and_b32 v1, 31, v0                        // lane
    v_and_b32 v4, 3, v1                         // m: sub-blocks 2m, 2m + 1
    v_lshlrev_b32 v5, 1, v4                     // j = 2m
    v_add_u32 v68, vcc, 1, v5                   // j = 2m + 1
    v_lshlrev_b32 v69, 5, v4                    // 32 m: its qs bytes
    v_cmp_le_u32 s[34:35], 2, v4                // j >= 4
    XLDS
    s_cmp_eq_u32 s48, 2
    s_cbranch_scc1 .Lk_gemv_q5k_1w_k512
    s_cmp_eq_u32 s48, 1
    s_cbranch_scc1 .Lk_gemv_q5k_1w_k256
    v_lshrrev_b32 v2, 2, v1                     // its super-block in the step
    v_mul_u32_u24 v9, 176, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_lshlrev_b32 v67, 8, v4
    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q5k_1w_grp:
    s_lshl_b32 s36, s46, 3                      // rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q5k_1w_end
    v_lshrrev_b32 v3, 5, v0
    v_mul_u32_u24 v3, 2, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's rows
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 1, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v11, 0
    v_mov_b32 v12, 0
    s_mov_b32 s39, 0                            // first super-block of the step
.Lk_gemv_q5k_1w_step:
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 176
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[25:28], v73, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[29:32], v73, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[45:48], v74, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[49:52], v74, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    s_waitcnt vmcnt(0)
    v_cndmask_b32 v13, 0, v13, s[50:51]         // past K: d = dmin = 0
    v_cndmask_b32 v33, 0, v33, s[50:51]
    // sub-block j = 2m + 0
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_lshrrev_b32 v70, v5, v25
    v_lshrrev_b32 v71, v5, v26
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_lshrrev_b32 v70, v5, v45
    v_lshrrev_b32 v71, v5, v46
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_lshrrev_b32 v70, v5, v27
    v_lshrrev_b32 v71, v5, v28
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_lshrrev_b32 v70, v5, v47
    v_lshrrev_b32 v71, v5, v48
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v21
    v_and_b32 v66, 0x0f0f0f0f, v22
    v_lshrrev_b32 v70, v5, v29
    v_lshrrev_b32 v71, v5, v30
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v41
    v_and_b32 v66, 0x0f0f0f0f, v42
    v_lshrrev_b32 v70, v5, v49
    v_lshrrev_b32 v71, v5, v50
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v23
    v_and_b32 v66, 0x0f0f0f0f, v24
    v_lshrrev_b32 v70, v5, v31
    v_lshrrev_b32 v71, v5, v32
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v43
    v_and_b32 v66, 0x0f0f0f0f, v44
    v_lshrrev_b32 v70, v5, v51
    v_lshrrev_b32 v71, v5, v52
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_u32 v65, v14, 0, 8                // A = s[j]
    v_bfe_u32 v66, v15, 0, 8                // B = s[j + 4]
    v_bfe_u32 v70, v16, 0, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v11, v71, v62
    v_mul_f32 v72, v72, v64
    v_sub_f32 v11, v11, v72
    v_bfe_u32 v65, v34, 0, 8                // A = s[j]
    v_bfe_u32 v66, v35, 0, 8                // B = s[j + 4]
    v_bfe_u32 v70, v36, 0, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v12, v71, v63
    v_mul_f32 v72, v72, v64
    v_sub_f32 v12, v12, v72
    // sub-block j = 2m + 1
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v17
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v25
    v_lshrrev_b32 v71, v68, v26
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v37
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v45
    v_lshrrev_b32 v71, v68, v46
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v19
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v27
    v_lshrrev_b32 v71, v68, v28
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v39
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v47
    v_lshrrev_b32 v71, v68, v48
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v21
    v_lshrrev_b32 v66, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v29
    v_lshrrev_b32 v71, v68, v30
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v41
    v_lshrrev_b32 v66, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v49
    v_lshrrev_b32 v71, v68, v50
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v23
    v_lshrrev_b32 v66, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v31
    v_lshrrev_b32 v71, v68, v32
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v43
    v_lshrrev_b32 v66, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v51
    v_lshrrev_b32 v71, v68, v52
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_u32 v65, v14, 8, 8                // A = s[j]
    v_bfe_u32 v66, v15, 8, 8                // B = s[j + 4]
    v_bfe_u32 v70, v16, 8, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v11, v71, v62
    v_mul_f32 v72, v72, v64
    v_sub_f32 v11, v11, v72
    v_bfe_u32 v65, v34, 8, 8                // A = s[j]
    v_bfe_u32 v66, v35, 8, 8                // B = s[j + 4]
    v_bfe_u32 v70, v36, 8, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v12, v71, v63
    v_mul_f32 v72, v72, v64
    v_sub_f32 v12, v12, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc1 .Lk_gemv_q5k_1w_step
    HSUM32 v11, v72
    HSUM32 v12, v72
    s_mov_b64 s[44:45], exec
    v_cmp_eq_u32 vcc, 0, v1
    s_and_b64 exec, exec, vcc
    s_mul_i32 s36, s3, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y offset of the first row
    KST1 v11, 0, s3
    KST1 v12, 1, s3
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q5k_1w_grp
.Lk_gemv_q5k_1w_k512:
    v_bfe_u32 v2, v1, 2, 1                      // its super-block (K = 512)
    v_mul_u32_u24 v9, 176, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_lshlrev_b32 v67, 8, v4
    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q5k_1w_k512_grp:
    s_lshl_b32 s36, s46, 5                      // rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q5k_1w_end
    v_lshrrev_b32 v3, 5, v0
    v_mul_u32_u24 v3, 8, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's rows
    v_lshrrev_b32 v66, 3, v1
    v_add_u32 v3, vcc, v66, v3                  // the lane's row pair
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 4, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v11, 0
    v_mov_b32 v12, 0
    s_mov_b32 s39, 0                            // first super-block of the step
.Lk_gemv_q5k_1w_k512_step:
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 176
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[25:28], v73, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[29:32], v73, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[45:48], v74, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[49:52], v74, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    s_waitcnt vmcnt(0)
    v_cndmask_b32 v13, 0, v13, s[50:51]         // past K: d = dmin = 0
    v_cndmask_b32 v33, 0, v33, s[50:51]
    // sub-block j = 2m + 0
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_lshrrev_b32 v70, v5, v25
    v_lshrrev_b32 v71, v5, v26
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_lshrrev_b32 v70, v5, v45
    v_lshrrev_b32 v71, v5, v46
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_lshrrev_b32 v70, v5, v27
    v_lshrrev_b32 v71, v5, v28
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_lshrrev_b32 v70, v5, v47
    v_lshrrev_b32 v71, v5, v48
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v21
    v_and_b32 v66, 0x0f0f0f0f, v22
    v_lshrrev_b32 v70, v5, v29
    v_lshrrev_b32 v71, v5, v30
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v41
    v_and_b32 v66, 0x0f0f0f0f, v42
    v_lshrrev_b32 v70, v5, v49
    v_lshrrev_b32 v71, v5, v50
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v23
    v_and_b32 v66, 0x0f0f0f0f, v24
    v_lshrrev_b32 v70, v5, v31
    v_lshrrev_b32 v71, v5, v32
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v43
    v_and_b32 v66, 0x0f0f0f0f, v44
    v_lshrrev_b32 v70, v5, v51
    v_lshrrev_b32 v71, v5, v52
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_u32 v65, v14, 0, 8                // A = s[j]
    v_bfe_u32 v66, v15, 0, 8                // B = s[j + 4]
    v_bfe_u32 v70, v16, 0, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v11, v71, v62
    v_mul_f32 v72, v72, v64
    v_sub_f32 v11, v11, v72
    v_bfe_u32 v65, v34, 0, 8                // A = s[j]
    v_bfe_u32 v66, v35, 0, 8                // B = s[j + 4]
    v_bfe_u32 v70, v36, 0, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v12, v71, v63
    v_mul_f32 v72, v72, v64
    v_sub_f32 v12, v12, v72
    // sub-block j = 2m + 1
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v17
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v25
    v_lshrrev_b32 v71, v68, v26
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v37
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v45
    v_lshrrev_b32 v71, v68, v46
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v19
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v27
    v_lshrrev_b32 v71, v68, v28
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v39
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v47
    v_lshrrev_b32 v71, v68, v48
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v21
    v_lshrrev_b32 v66, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v29
    v_lshrrev_b32 v71, v68, v30
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v41
    v_lshrrev_b32 v66, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v49
    v_lshrrev_b32 v71, v68, v50
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v23
    v_lshrrev_b32 v66, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v31
    v_lshrrev_b32 v71, v68, v32
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v43
    v_lshrrev_b32 v66, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v51
    v_lshrrev_b32 v71, v68, v52
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_u32 v65, v14, 8, 8                // A = s[j]
    v_bfe_u32 v66, v15, 8, 8                // B = s[j + 4]
    v_bfe_u32 v70, v16, 8, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v11, v71, v62
    v_mul_f32 v72, v72, v64
    v_sub_f32 v11, v11, v72
    v_bfe_u32 v65, v34, 8, 8                // A = s[j]
    v_bfe_u32 v66, v35, 8, 8                // B = s[j + 4]
    v_bfe_u32 v70, v36, 8, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v12, v71, v63
    v_mul_f32 v72, v72, v64
    v_sub_f32 v12, v12, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc1 .Lk_gemv_q5k_1w_k512_step
    ds_swizzle_b32 v72, v11 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v11, v11, v72
    ds_swizzle_b32 v72, v11 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v11, v11, v72
    ds_swizzle_b32 v72, v11 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v11, v11, v72
    ds_swizzle_b32 v72, v12 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v12, v12, v72
    ds_swizzle_b32 v72, v12 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v12, v12, v72
    ds_swizzle_b32 v72, v12 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v12, v12, v72
    s_mov_b64 s[44:45], exec
    v_and_b32 v66, 7, v1
    v_cmp_eq_u32 vcc, 0, v66                    // the row's first lane stores
    s_and_b64 exec, exec, vcc
    s_mul_i32 s36, s3, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y offset of the first row
    KST1 v11, 0, s3
    KST1 v12, 4, s3
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q5k_1w_k512_grp
.Lk_gemv_q5k_1w_k256:
    v_mov_b32 v2, 0                             // one super-block (K = 256)
    v_mul_u32_u24 v9, 176, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_lshlrev_b32 v67, 8, v4
    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q5k_1w_k256_grp:
    s_lshl_b32 s36, s46, 6                      // rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q5k_1w_end
    v_lshrrev_b32 v3, 5, v0
    v_mul_u32_u24 v3, 16, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's rows
    v_lshrrev_b32 v66, 2, v1
    v_add_u32 v3, vcc, v66, v3                  // the lane's row pair
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 8, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v11, 0
    v_mov_b32 v12, 0
    s_mov_b32 s39, 0                            // first super-block of the step
.Lk_gemv_q5k_1w_k256_step:
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 176
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[25:28], v73, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[29:32], v73, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[45:48], v74, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[49:52], v74, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    s_waitcnt vmcnt(0)
    v_cndmask_b32 v13, 0, v13, s[50:51]         // past K: d = dmin = 0
    v_cndmask_b32 v33, 0, v33, s[50:51]
    // sub-block j = 2m + 0
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_lshrrev_b32 v70, v5, v25
    v_lshrrev_b32 v71, v5, v26
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_lshrrev_b32 v70, v5, v45
    v_lshrrev_b32 v71, v5, v46
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_lshrrev_b32 v70, v5, v27
    v_lshrrev_b32 v71, v5, v28
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_lshrrev_b32 v70, v5, v47
    v_lshrrev_b32 v71, v5, v48
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v21
    v_and_b32 v66, 0x0f0f0f0f, v22
    v_lshrrev_b32 v70, v5, v29
    v_lshrrev_b32 v71, v5, v30
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v41
    v_and_b32 v66, 0x0f0f0f0f, v42
    v_lshrrev_b32 v70, v5, v49
    v_lshrrev_b32 v71, v5, v50
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v23
    v_and_b32 v66, 0x0f0f0f0f, v24
    v_lshrrev_b32 v70, v5, v31
    v_lshrrev_b32 v71, v5, v32
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v43
    v_and_b32 v66, 0x0f0f0f0f, v44
    v_lshrrev_b32 v70, v5, v51
    v_lshrrev_b32 v71, v5, v52
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_u32 v65, v14, 0, 8                // A = s[j]
    v_bfe_u32 v66, v15, 0, 8                // B = s[j + 4]
    v_bfe_u32 v70, v16, 0, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v11, v71, v62
    v_mul_f32 v72, v72, v64
    v_sub_f32 v11, v11, v72
    v_bfe_u32 v65, v34, 0, 8                // A = s[j]
    v_bfe_u32 v66, v35, 0, 8                // B = s[j + 4]
    v_bfe_u32 v70, v36, 0, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v12, v71, v63
    v_mul_f32 v72, v72, v64
    v_sub_f32 v12, v12, v72
    // sub-block j = 2m + 1
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v17
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v25
    v_lshrrev_b32 v71, v68, v26
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v37
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v45
    v_lshrrev_b32 v71, v68, v46
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v19
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v27
    v_lshrrev_b32 v71, v68, v28
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v39
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v47
    v_lshrrev_b32 v71, v68, v48
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v21
    v_lshrrev_b32 v66, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v29
    v_lshrrev_b32 v71, v68, v30
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v41
    v_lshrrev_b32 v66, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v49
    v_lshrrev_b32 v71, v68, v50
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v23
    v_lshrrev_b32 v66, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v31
    v_lshrrev_b32 v71, v68, v32
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v43
    v_lshrrev_b32 v66, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v51
    v_lshrrev_b32 v71, v68, v52
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_u32 v65, v14, 8, 8                // A = s[j]
    v_bfe_u32 v66, v15, 8, 8                // B = s[j + 4]
    v_bfe_u32 v70, v16, 8, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v11, v71, v62
    v_mul_f32 v72, v72, v64
    v_sub_f32 v11, v11, v72
    v_bfe_u32 v65, v34, 8, 8                // A = s[j]
    v_bfe_u32 v66, v35, 8, 8                // B = s[j + 4]
    v_bfe_u32 v70, v36, 8, 8                // C = s[j - 4]
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v71, v71, v65
    v_mul_f32 v72, v72, v66
    v_mac_f32 v12, v71, v63
    v_mul_f32 v72, v72, v64
    v_sub_f32 v12, v12, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc1 .Lk_gemv_q5k_1w_k256_step
    ds_swizzle_b32 v72, v11 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v11, v11, v72
    ds_swizzle_b32 v72, v11 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v11, v11, v72
    ds_swizzle_b32 v72, v12 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v12, v12, v72
    ds_swizzle_b32 v72, v12 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v12, v12, v72
    s_mov_b64 s[44:45], exec
    v_and_b32 v66, 3, v1
    v_cmp_eq_u32 vcc, 0, v66                    // the row's first lane stores
    s_and_b64 exec, exec, vcc
    s_mul_i32 s36, s3, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y offset of the first row
    KST1 v11, 0, s3
    KST1 v12, 8, s3
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q5k_1w_k256_grp
.Lk_gemv_q5k_1w_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// k_gemv_q6k_1w: the same for Q6_K. v13/v33 d, v14-16/v34-36 scales, ql
// v17-26/v37-46, qh v27-31/v47-51 (5 dwords each 16 bytes, shifted in place),
// v5/v6/v68 ql/qh/scale bytes, v67 scale bit, v32/v10 x bytes. With K = 256
// (one super-block) a row takes 4 lanes instead: a half-wave takes rows
// r .. r + 15 (A: r + l / 4, B: r + 8 + l / 4), a workgroup 64 rows.
// @k k_gemv_q6k_1w vgpr=76 sgpr=56 lds=0 block=128
.p2align 8
k_gemv_q6k_1w:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_load_dwordx2 s[32:33], s[0:1], 0x20
    s_load_dword s38, s[0:1], 0x2c                // workgroups in the grid
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    s_lshr_b32 s48, s31, 8                     // super-blocks per row
    v_and_b32 v1, 31, v0                        // lane
    v_lshrrev_b32 v2, 2, v1                     // its super-block in the step
    v_and_b32 v4, 3, v1                         // m
    v_lshrrev_b32 v66, 1, v4                    // h
    v_and_b32 v65, 1, v4                        // m & 1
    v_lshlrev_b32 v67, 3, v65                   // bit of its scales
    v_lshlrev_b32 v5, 6, v66
    v_lshlrev_b32 v70, 4, v65
    v_add_u32 v5, vcc, v5, v70                  // ql bytes 64h + 16(m & 1)
    v_lshlrev_b32 v6, 5, v66
    v_add_u32 v6, vcc, v6, v70
    v_add_u32 v6, vcc, 128, v6                  // qh bytes 128 + 32h + 16(m & 1)
    v_lshlrev_b32 v68, 3, v66
    v_add_u32 v68, vcc, 192, v68                // scales 192 + 8h
    v_lshlrev_b32 v32, 9, v66
    v_lshlrev_b32 v70, 6, v65
    v_add_u32 v32, vcc, v32, v70                // x bytes 4(128h + 16(m & 1))
    v_mul_u32_u24 v9, 210, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_add_u32 v10, vcc, v10, v32                // its x bytes in LDS
    XLDS
    s_cmp_eq_u32 s48, 1
    s_cbranch_scc1 .Lk_gemv_q6k_1w_n
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q6k_1w_w_grp:
    s_lshl_b32 s36, s46, 3                      // 8 rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q6k_1w_end
    v_lshrrev_b32 v3, 5, v0
    v_lshlrev_b32 v3, 1, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's 2 rows
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 1, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v11, 0
    v_mov_b32 v12, 0
    s_mov_b32 s39, 0                            // first super-block of the step
.Lk_gemv_q6k_1w_w_step:
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 210
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65         // super-block address
    buffer_load_ushort v13, v73, s[4:7], 0 offen offset:208
    v_and_b32 v66, -4, v73
    v_add_u32 v70, vcc, v66, v5
    buffer_load_dwordx4 v[17:20], v70, s[4:7], 0 offen
    buffer_load_dword v21, v70, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[22:25], v70, s[4:7], 0 offen offset:32
    buffer_load_dword v26, v70, s[4:7], 0 offen offset:48
    v_add_u32 v70, vcc, v66, v6
    buffer_load_dwordx4 v[27:30], v70, s[4:7], 0 offen
    buffer_load_dword v31, v70, s[4:7], 0 offen offset:16
    v_add_u32 v70, vcc, v66, v68
    buffer_load_dwordx3 v[14:16], v70, s[4:7], 0 offen
    v_add_u32 v74, vcc, v8, v65         // super-block address
    buffer_load_ushort v33, v74, s[4:7], 0 offen offset:208
    v_and_b32 v66, -4, v74
    v_add_u32 v70, vcc, v66, v5
    buffer_load_dwordx4 v[37:40], v70, s[4:7], 0 offen
    buffer_load_dword v41, v70, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[42:45], v70, s[4:7], 0 offen offset:32
    buffer_load_dword v46, v70, s[4:7], 0 offen offset:48
    v_add_u32 v70, vcc, v66, v6
    buffer_load_dwordx4 v[47:50], v70, s[4:7], 0 offen
    buffer_load_dword v51, v70, s[4:7], 0 offen offset:16
    v_add_u32 v70, vcc, v66, v68
    buffer_load_dwordx3 v[34:36], v70, s[4:7], 0 offen
    v_cndmask_b32 v69, v32, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v69, vcc, s49, v69                // x of the lane's values
    s_waitcnt vmcnt(0)
    v_alignbyte_b32 v17, v18, v17, v73
    v_alignbyte_b32 v18, v19, v18, v73
    v_alignbyte_b32 v19, v20, v19, v73
    v_alignbyte_b32 v20, v21, v20, v73
    v_alignbyte_b32 v22, v23, v22, v73
    v_alignbyte_b32 v23, v24, v23, v73
    v_alignbyte_b32 v24, v25, v24, v73
    v_alignbyte_b32 v25, v26, v25, v73
    v_alignbyte_b32 v27, v28, v27, v73
    v_alignbyte_b32 v28, v29, v28, v73
    v_alignbyte_b32 v29, v30, v29, v73
    v_alignbyte_b32 v30, v31, v30, v73
    v_alignbyte_b32 v14, v15, v14, v73
    v_alignbyte_b32 v15, v16, v15, v73
    v_cndmask_b32 v13, 0, v13, s[50:51]   // past K: d = 0
    v_cvt_f32_f16 v13, v13
    v_alignbyte_b32 v37, v38, v37, v74
    v_alignbyte_b32 v38, v39, v38, v74
    v_alignbyte_b32 v39, v40, v39, v74
    v_alignbyte_b32 v40, v41, v40, v74
    v_alignbyte_b32 v42, v43, v42, v74
    v_alignbyte_b32 v43, v44, v43, v74
    v_alignbyte_b32 v44, v45, v44, v74
    v_alignbyte_b32 v45, v46, v45, v74
    v_alignbyte_b32 v47, v48, v47, v74
    v_alignbyte_b32 v48, v49, v48, v74
    v_alignbyte_b32 v49, v50, v49, v74
    v_alignbyte_b32 v50, v51, v50, v74
    v_alignbyte_b32 v34, v35, v34, v74
    v_alignbyte_b32 v35, v36, v35, v74
    v_cndmask_b32 v33, 0, v33, s[50:51]   // past K: d = 0
    v_cvt_f32_f16 v33, v33
    // group j = 0: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v69 offset:0
    ds_read_b128 v[57:60], v69 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_lshlrev_b32 v70, 4, v27
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_lshlrev_b32 v70, 4, v28
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_lshlrev_b32 v70, 4, v47
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_lshlrev_b32 v70, 4, v48
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v69 offset:32
    ds_read_b128 v[57:60], v69 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_lshlrev_b32 v70, 4, v29
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_lshlrev_b32 v70, 4, v30
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_lshlrev_b32 v70, 4, v49
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_lshlrev_b32 v70, 4, v50
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_i32 v65, v14, v67, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v13
    v_mac_f32 v62, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v11, v65, v62
    v_bfe_i32 v65, v34, v67, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v33
    v_mac_f32 v63, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v12, v65, v63
    // group j = 1: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v69 offset:128
    ds_read_b128 v[57:60], v69 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v22
    v_lshlrev_b32 v70, 2, v27
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v23
    v_lshlrev_b32 v70, 2, v28
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v42
    v_lshlrev_b32 v70, 2, v47
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v43
    v_lshlrev_b32 v70, 2, v48
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v69 offset:160
    ds_read_b128 v[57:60], v69 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v24
    v_lshlrev_b32 v70, 2, v29
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v25
    v_lshlrev_b32 v70, 2, v30
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v44
    v_lshlrev_b32 v70, 2, v49
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v45
    v_lshlrev_b32 v70, 2, v50
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v65, v14, v70, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v13
    v_mac_f32 v62, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v11, v65, v62
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v65, v34, v70, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v33
    v_mac_f32 v63, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v12, v65, v63
    // group j = 2: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v69 offset:256
    ds_read_b128 v[57:60], v69 offset:272
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v17
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v27
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v28
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v37
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v47
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v48
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v69 offset:288
    ds_read_b128 v[57:60], v69 offset:304
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v19
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v29
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v30
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v39
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v49
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v50
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_i32 v65, v15, v67, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v13
    v_mac_f32 v62, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v11, v65, v62
    v_bfe_i32 v65, v35, v67, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v33
    v_mac_f32 v63, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v12, v65, v63
    // group j = 3: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v69 offset:384
    ds_read_b128 v[57:60], v69 offset:400
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v27
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v23
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v28
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v47
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v43
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v48
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v69 offset:416
    ds_read_b128 v[57:60], v69 offset:432
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v29
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v25
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v30
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v49
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v45
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v50
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v65, v15, v70, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v13
    v_mac_f32 v62, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v11, v65, v62
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v65, v35, v70, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v33
    v_mac_f32 v63, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v12, v65, v63
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc1 .Lk_gemv_q6k_1w_w_step
    HSUM32 v11, v72
    HSUM32 v12, v72
    s_mov_b64 s[44:45], exec
    v_cmp_eq_u32 vcc, 0, v1
    s_and_b64 exec, exec, vcc
    s_mul_i32 s36, s3, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y offset of the first row
    KST1 v11, 0, s3
    KST1 v12, 1, s3
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q6k_1w_w_grp
.Lk_gemv_q6k_1w_n:
    v_mov_b32 v2, 0                             // K = 256: one super-block,
    v_mov_b32 v9, 0                             // 4 lanes per row
    v_mov_b32 v10, v32
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q6k_1w_n_grp:
    s_lshl_b32 s36, s46, 6                      // 64 rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q6k_1w_end
    v_lshrrev_b32 v3, 5, v0
    v_lshlrev_b32 v3, 4, v3
    v_add_u32 v3, vcc, s36, v3
    v_lshrrev_b32 v66, 2, v1
    v_add_u32 v3, vcc, v66, v3                  // rows v3 and v3 + 8
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 8, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v11, 0
    v_mov_b32 v12, 0
    s_mov_b32 s39, 0                            // first super-block of the step
.Lk_gemv_q6k_1w_n_step:
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 210
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65         // super-block address
    buffer_load_ushort v13, v73, s[4:7], 0 offen offset:208
    v_and_b32 v66, -4, v73
    v_add_u32 v70, vcc, v66, v5
    buffer_load_dwordx4 v[17:20], v70, s[4:7], 0 offen
    buffer_load_dword v21, v70, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[22:25], v70, s[4:7], 0 offen offset:32
    buffer_load_dword v26, v70, s[4:7], 0 offen offset:48
    v_add_u32 v70, vcc, v66, v6
    buffer_load_dwordx4 v[27:30], v70, s[4:7], 0 offen
    buffer_load_dword v31, v70, s[4:7], 0 offen offset:16
    v_add_u32 v70, vcc, v66, v68
    buffer_load_dwordx3 v[14:16], v70, s[4:7], 0 offen
    v_add_u32 v74, vcc, v8, v65         // super-block address
    buffer_load_ushort v33, v74, s[4:7], 0 offen offset:208
    v_and_b32 v66, -4, v74
    v_add_u32 v70, vcc, v66, v5
    buffer_load_dwordx4 v[37:40], v70, s[4:7], 0 offen
    buffer_load_dword v41, v70, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[42:45], v70, s[4:7], 0 offen offset:32
    buffer_load_dword v46, v70, s[4:7], 0 offen offset:48
    v_add_u32 v70, vcc, v66, v6
    buffer_load_dwordx4 v[47:50], v70, s[4:7], 0 offen
    buffer_load_dword v51, v70, s[4:7], 0 offen offset:16
    v_add_u32 v70, vcc, v66, v68
    buffer_load_dwordx3 v[34:36], v70, s[4:7], 0 offen
    v_cndmask_b32 v69, v32, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v69, vcc, s49, v69                // x of the lane's values
    s_waitcnt vmcnt(0)
    v_alignbyte_b32 v17, v18, v17, v73
    v_alignbyte_b32 v18, v19, v18, v73
    v_alignbyte_b32 v19, v20, v19, v73
    v_alignbyte_b32 v20, v21, v20, v73
    v_alignbyte_b32 v22, v23, v22, v73
    v_alignbyte_b32 v23, v24, v23, v73
    v_alignbyte_b32 v24, v25, v24, v73
    v_alignbyte_b32 v25, v26, v25, v73
    v_alignbyte_b32 v27, v28, v27, v73
    v_alignbyte_b32 v28, v29, v28, v73
    v_alignbyte_b32 v29, v30, v29, v73
    v_alignbyte_b32 v30, v31, v30, v73
    v_alignbyte_b32 v14, v15, v14, v73
    v_alignbyte_b32 v15, v16, v15, v73
    v_cndmask_b32 v13, 0, v13, s[50:51]   // past K: d = 0
    v_cvt_f32_f16 v13, v13
    v_alignbyte_b32 v37, v38, v37, v74
    v_alignbyte_b32 v38, v39, v38, v74
    v_alignbyte_b32 v39, v40, v39, v74
    v_alignbyte_b32 v40, v41, v40, v74
    v_alignbyte_b32 v42, v43, v42, v74
    v_alignbyte_b32 v43, v44, v43, v74
    v_alignbyte_b32 v44, v45, v44, v74
    v_alignbyte_b32 v45, v46, v45, v74
    v_alignbyte_b32 v47, v48, v47, v74
    v_alignbyte_b32 v48, v49, v48, v74
    v_alignbyte_b32 v49, v50, v49, v74
    v_alignbyte_b32 v50, v51, v50, v74
    v_alignbyte_b32 v34, v35, v34, v74
    v_alignbyte_b32 v35, v36, v35, v74
    v_cndmask_b32 v33, 0, v33, s[50:51]   // past K: d = 0
    v_cvt_f32_f16 v33, v33
    // group j = 0: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v69 offset:0
    ds_read_b128 v[57:60], v69 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_lshlrev_b32 v70, 4, v27
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_lshlrev_b32 v70, 4, v28
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_lshlrev_b32 v70, 4, v47
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_lshlrev_b32 v70, 4, v48
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v69 offset:32
    ds_read_b128 v[57:60], v69 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_lshlrev_b32 v70, 4, v29
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_lshlrev_b32 v70, 4, v30
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_lshlrev_b32 v70, 4, v49
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_lshlrev_b32 v70, 4, v50
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_i32 v65, v14, v67, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v13
    v_mac_f32 v62, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v11, v65, v62
    v_bfe_i32 v65, v34, v67, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v33
    v_mac_f32 v63, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v12, v65, v63
    // group j = 1: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v69 offset:128
    ds_read_b128 v[57:60], v69 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v22
    v_lshlrev_b32 v70, 2, v27
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v23
    v_lshlrev_b32 v70, 2, v28
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v42
    v_lshlrev_b32 v70, 2, v47
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v43
    v_lshlrev_b32 v70, 2, v48
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v69 offset:160
    ds_read_b128 v[57:60], v69 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_and_b32 v65, 0x0f0f0f0f, v24
    v_lshlrev_b32 v70, 2, v29
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v25
    v_lshlrev_b32 v70, 2, v30
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_and_b32 v65, 0x0f0f0f0f, v44
    v_lshlrev_b32 v70, 2, v49
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v45
    v_lshlrev_b32 v70, 2, v50
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v65, v14, v70, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v13
    v_mac_f32 v62, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v11, v65, v62
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v65, v34, v70, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v33
    v_mac_f32 v63, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v12, v65, v63
    // group j = 2: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v69 offset:256
    ds_read_b128 v[57:60], v69 offset:272
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v17
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v27
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v28
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v37
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v47
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v48
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v69 offset:288
    ds_read_b128 v[57:60], v69 offset:304
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v19
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v29
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v30
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v39
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v49
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v50
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_bfe_i32 v65, v15, v67, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v13
    v_mac_f32 v62, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v11, v65, v62
    v_bfe_i32 v65, v35, v67, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v33
    v_mac_f32 v63, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v12, v65, v63
    // group j = 3: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v62, 0
    v_mov_b32 v63, 0
    v_mov_b32 v64, 0
    ds_read_b128 v[53:56], v69 offset:384
    ds_read_b128 v[57:60], v69 offset:400
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v27
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v23
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v28
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v47
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v43
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v48
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    ds_read_b128 v[53:56], v69 offset:416
    ds_read_b128 v[57:60], v69 offset:432
    s_waitcnt lgkmcnt(0)
    v_add_f32 v64, v64, v53
    v_add_f32 v64, v64, v54
    v_add_f32 v64, v64, v55
    v_add_f32 v64, v64, v56
    v_add_f32 v64, v64, v57
    v_add_f32 v64, v64, v58
    v_add_f32 v64, v64, v59
    v_add_f32 v64, v64, v60
    v_lshrrev_b32 v65, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v29
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v25
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v30
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v62, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v62, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v62, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v62, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v62, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v62, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v62, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v62, v72, v60
    v_lshrrev_b32 v65, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v49
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v45
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v50
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v72, v65
    v_mac_f32 v63, v72, v53
    v_cvt_f32_ubyte1 v72, v65
    v_mac_f32 v63, v72, v54
    v_cvt_f32_ubyte2 v72, v65
    v_mac_f32 v63, v72, v55
    v_cvt_f32_ubyte3 v72, v65
    v_mac_f32 v63, v72, v56
    v_cvt_f32_ubyte0 v72, v66
    v_mac_f32 v63, v72, v57
    v_cvt_f32_ubyte1 v72, v66
    v_mac_f32 v63, v72, v58
    v_cvt_f32_ubyte2 v72, v66
    v_mac_f32 v63, v72, v59
    v_cvt_f32_ubyte3 v72, v66
    v_mac_f32 v63, v72, v60
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v65, v15, v70, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v13
    v_mac_f32 v62, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v11, v65, v62
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v65, v35, v70, 8              // scale 8h + (m & 1) + 2j
    v_cvt_f32_i32 v65, v65
    v_mul_f32 v65, v65, v33
    v_mac_f32 v63, -32.0, v64                // sum (q - 32) x
    v_mac_f32 v12, v65, v63
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc1 .Lk_gemv_q6k_1w_n_step
    ds_swizzle_b32 v72, v11 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v11, v11, v72
    ds_swizzle_b32 v72, v11 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v11, v11, v72
    ds_swizzle_b32 v72, v12 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v12, v12, v72
    ds_swizzle_b32 v72, v12 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v12, v12, v72
    s_mov_b64 s[44:45], exec
    v_cmp_eq_u32 vcc, 0, v4                     // m = 0 stores the row
    s_and_b64 exec, exec, vcc
    s_mul_i32 s36, s3, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y offset of the first row
    KST1 v11, 0, s3
    KST1 v12, 8, s3
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q6k_1w_n_grp
.Lk_gemv_q6k_1w_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// k_gemv_q4k_bt / k_gemv_q5k_bt: the 1w kernels for a batch, 4 tokens and
// 256 threads (groups of 16 rows) per workgroup: grid = (N, ceil(T / 4), 1),
// T at +0xf8, LDS 4 K * 4 * 17 / 16
// (launch_ex): x of token t at t K 17, with 16 bytes of skew per 256 so the
// lanes' x (256 bytes apart) fall in different LDS banks.
// Each weight value is dequantised once and used for the 4 tokens; per token
// t the sums of q x (rows A / B) and of x are v91 + 5t .. v93 + 5t, the row
// sums v94 + 5t / v95 + 5t, the chunk's dequantised values v75-82 / v83-90.
// The row registers come in two banks (v13-52, v116-155): the next step's
// loads go out before this step's math.
// @k k_gemv_q4k_bt vgpr=156 sgpr=64 lds=0 block=256
.p2align 8
k_gemv_q4k_bt:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_load_dwordx2 s[32:33], s[0:1], 0x20
    s_load_dword s38, s[0:1], 0x2c                // workgroups in the grid
    s_load_dword s52, s[0:1], 0xf8                // T
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    s_lshr_b32 s48, s31, 8                     // super-blocks per row
    v_and_b32 v1, 31, v0                        // lane
    v_and_b32 v4, 3, v1                         // m: sub-blocks 2m, 2m + 1
    v_lshlrev_b32 v5, 1, v4                     // j = 2m
    v_add_u32 v68, vcc, 1, v5                   // j = 2m + 1
    v_lshlrev_b32 v69, 5, v4                    // 32 m: its qs bytes
    v_cmp_le_u32 s[34:35], 2, v4                // j >= 4
    s_lshl_b32 s40, s31, 2                      // K * 4
    s_mul_i32 s55, s31, 17
    s_lshr_b32 s55, s55, 2                      // token stride in LDS: K * 4 * 17 / 16
    s_lshl_b32 s54, s3, 2                       // first token t0
    s_sub_u32 s53, s52, s54
    s_min_u32 s53, s53, 4                     // tokens of this workgroup
    s_sub_u32 s43, s40, 16
    s_add_u32 s41, s54, 0
    s_sub_u32 s42, s52, 1
    s_min_u32 s41, s41, s42                     // past T: token T - 1
    s_mul_i32 s41, s41, s40                     // its x
    s_mul_i32 s45, s55, 0                      // its LDS
    s_mov_b32 s42, 0
.Lxb0_k_gemv_q4k_bt:
    v_lshlrev_b32 v36, 4, v0
    v_add_u32 v29, vcc, s42, v36
    v_add_u32 v30, vcc, 4096, v29               // 256 threads x 16 bytes apart
    v_add_u32 v31, vcc, 8192, v29
    v_add_u32 v37, vcc, 12288, v29
    v_min_u32 v29, s43, v29
    v_min_u32 v30, s43, v30
    v_min_u32 v31, s43, v31
    v_min_u32 v37, s43, v37
    buffer_load_dwordx4 v[13:16], v29, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[17:20], v30, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[21:24], v31, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[25:28], v37, s[8:11], s41 offen glc
    s_waitcnt vmcnt(0)
    v_lshrrev_b32 v36, 8, v29
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v29, vcc, v29, v36            // 16 bytes skew per 256
    v_add_u32 v29, vcc, s45, v29
    ds_write_b128 v29, v[13:16]
    v_lshrrev_b32 v36, 8, v30
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v30, vcc, v30, v36            // 16 bytes skew per 256
    v_add_u32 v30, vcc, s45, v30
    ds_write_b128 v30, v[17:20]
    v_lshrrev_b32 v36, 8, v31
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v31, vcc, v31, v36            // 16 bytes skew per 256
    v_add_u32 v31, vcc, s45, v31
    ds_write_b128 v31, v[21:24]
    v_lshrrev_b32 v36, 8, v37
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v37, vcc, v37, v36            // 16 bytes skew per 256
    v_add_u32 v37, vcc, s45, v37
    ds_write_b128 v37, v[25:28]
    s_add_u32 s42, s42, 16384
    s_cmp_lt_u32 s42, s40
    s_cbranch_scc1 .Lxb0_k_gemv_q4k_bt
    s_add_u32 s41, s54, 1
    s_sub_u32 s42, s52, 1
    s_min_u32 s41, s41, s42                     // past T: token T - 1
    s_mul_i32 s41, s41, s40                     // its x
    s_mul_i32 s45, s55, 1                      // its LDS
    s_mov_b32 s42, 0
.Lxb1_k_gemv_q4k_bt:
    v_lshlrev_b32 v36, 4, v0
    v_add_u32 v29, vcc, s42, v36
    v_add_u32 v30, vcc, 4096, v29               // 256 threads x 16 bytes apart
    v_add_u32 v31, vcc, 8192, v29
    v_add_u32 v37, vcc, 12288, v29
    v_min_u32 v29, s43, v29
    v_min_u32 v30, s43, v30
    v_min_u32 v31, s43, v31
    v_min_u32 v37, s43, v37
    buffer_load_dwordx4 v[13:16], v29, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[17:20], v30, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[21:24], v31, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[25:28], v37, s[8:11], s41 offen glc
    s_waitcnt vmcnt(0)
    v_lshrrev_b32 v36, 8, v29
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v29, vcc, v29, v36            // 16 bytes skew per 256
    v_add_u32 v29, vcc, s45, v29
    ds_write_b128 v29, v[13:16]
    v_lshrrev_b32 v36, 8, v30
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v30, vcc, v30, v36            // 16 bytes skew per 256
    v_add_u32 v30, vcc, s45, v30
    ds_write_b128 v30, v[17:20]
    v_lshrrev_b32 v36, 8, v31
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v31, vcc, v31, v36            // 16 bytes skew per 256
    v_add_u32 v31, vcc, s45, v31
    ds_write_b128 v31, v[21:24]
    v_lshrrev_b32 v36, 8, v37
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v37, vcc, v37, v36            // 16 bytes skew per 256
    v_add_u32 v37, vcc, s45, v37
    ds_write_b128 v37, v[25:28]
    s_add_u32 s42, s42, 16384
    s_cmp_lt_u32 s42, s40
    s_cbranch_scc1 .Lxb1_k_gemv_q4k_bt
    s_add_u32 s41, s54, 2
    s_sub_u32 s42, s52, 1
    s_min_u32 s41, s41, s42                     // past T: token T - 1
    s_mul_i32 s41, s41, s40                     // its x
    s_mul_i32 s45, s55, 2                      // its LDS
    s_mov_b32 s42, 0
.Lxb2_k_gemv_q4k_bt:
    v_lshlrev_b32 v36, 4, v0
    v_add_u32 v29, vcc, s42, v36
    v_add_u32 v30, vcc, 4096, v29               // 256 threads x 16 bytes apart
    v_add_u32 v31, vcc, 8192, v29
    v_add_u32 v37, vcc, 12288, v29
    v_min_u32 v29, s43, v29
    v_min_u32 v30, s43, v30
    v_min_u32 v31, s43, v31
    v_min_u32 v37, s43, v37
    buffer_load_dwordx4 v[13:16], v29, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[17:20], v30, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[21:24], v31, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[25:28], v37, s[8:11], s41 offen glc
    s_waitcnt vmcnt(0)
    v_lshrrev_b32 v36, 8, v29
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v29, vcc, v29, v36            // 16 bytes skew per 256
    v_add_u32 v29, vcc, s45, v29
    ds_write_b128 v29, v[13:16]
    v_lshrrev_b32 v36, 8, v30
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v30, vcc, v30, v36            // 16 bytes skew per 256
    v_add_u32 v30, vcc, s45, v30
    ds_write_b128 v30, v[17:20]
    v_lshrrev_b32 v36, 8, v31
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v31, vcc, v31, v36            // 16 bytes skew per 256
    v_add_u32 v31, vcc, s45, v31
    ds_write_b128 v31, v[21:24]
    v_lshrrev_b32 v36, 8, v37
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v37, vcc, v37, v36            // 16 bytes skew per 256
    v_add_u32 v37, vcc, s45, v37
    ds_write_b128 v37, v[25:28]
    s_add_u32 s42, s42, 16384
    s_cmp_lt_u32 s42, s40
    s_cbranch_scc1 .Lxb2_k_gemv_q4k_bt
    s_add_u32 s41, s54, 3
    s_sub_u32 s42, s52, 1
    s_min_u32 s41, s41, s42                     // past T: token T - 1
    s_mul_i32 s41, s41, s40                     // its x
    s_mul_i32 s45, s55, 3                      // its LDS
    s_mov_b32 s42, 0
.Lxb3_k_gemv_q4k_bt:
    v_lshlrev_b32 v36, 4, v0
    v_add_u32 v29, vcc, s42, v36
    v_add_u32 v30, vcc, 4096, v29               // 256 threads x 16 bytes apart
    v_add_u32 v31, vcc, 8192, v29
    v_add_u32 v37, vcc, 12288, v29
    v_min_u32 v29, s43, v29
    v_min_u32 v30, s43, v30
    v_min_u32 v31, s43, v31
    v_min_u32 v37, s43, v37
    buffer_load_dwordx4 v[13:16], v29, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[17:20], v30, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[21:24], v31, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[25:28], v37, s[8:11], s41 offen glc
    s_waitcnt vmcnt(0)
    v_lshrrev_b32 v36, 8, v29
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v29, vcc, v29, v36            // 16 bytes skew per 256
    v_add_u32 v29, vcc, s45, v29
    ds_write_b128 v29, v[13:16]
    v_lshrrev_b32 v36, 8, v30
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v30, vcc, v30, v36            // 16 bytes skew per 256
    v_add_u32 v30, vcc, s45, v30
    ds_write_b128 v30, v[17:20]
    v_lshrrev_b32 v36, 8, v31
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v31, vcc, v31, v36            // 16 bytes skew per 256
    v_add_u32 v31, vcc, s45, v31
    ds_write_b128 v31, v[21:24]
    v_lshrrev_b32 v36, 8, v37
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v37, vcc, v37, v36            // 16 bytes skew per 256
    v_add_u32 v37, vcc, s45, v37
    ds_write_b128 v37, v[25:28]
    s_add_u32 s42, s42, 16384
    s_cmp_lt_u32 s42, s40
    s_cbranch_scc1 .Lxb3_k_gemv_q4k_bt
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s48, 2
    s_cbranch_scc1 .Lk_gemv_q4k_bt_k512
    s_cmp_eq_u32 s48, 1
    s_cbranch_scc1 .Lk_gemv_q4k_bt_k256
    v_lshrrev_b32 v2, 2, v1                     // its super-block in the step
    v_mul_u32_u24 v9, 144, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_lshlrev_b32 v67, 8, v4
    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q4k_bt_grp:
    s_lshl_b32 s36, s46, 4                      // rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q4k_bt_end
    v_lshrrev_b32 v3, 5, v0
    v_mul_u32_u24 v3, 2, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's rows
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 1, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v94, 0
    v_mov_b32 v95, 0
    v_mov_b32 v99, 0
    v_mov_b32 v100, 0
    v_mov_b32 v104, 0
    v_mov_b32 v105, 0
    v_mov_b32 v109, 0
    v_mov_b32 v110, 0
    s_mov_b32 s39, 0                            // first super-block of the step
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 144
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
.Lk_gemv_q4k_bt_step:
    // step s39 from bank 0; the next step's loads into bank 1
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    v_lshrrev_b32 v66, 4, v67
    v_add_u32 v67, vcc, v67, v66                // skewed: + 16 bytes per 256
    v_add_u32 v111, vcc, s55, v67   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_add_u32 s47, s39, 8
    s_cmp_lt_u32 s47, s48
    s_cselect_b32 s47, s47, s39                 // past the last: a dummy read
    v_add_u32 v66, vcc, s47, v2
    v_cmp_gt_u32 s[56:57], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[56:57]          // else read the step's first
    s_mul_i32 s49, s47, 144
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v116, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[120:123], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[124:127], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v117, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v118, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v119, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v136, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[140:143], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[144:147], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v137, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v138, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v139, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    s_waitcnt vmcnt(12)                     // bank 0 in
    v_cndmask_b32 v13, 0, v13, s[50:51]   // past K: d = dmin = 0
    v_cndmask_b32 v33, 0, v33, s[50:51]
    // sub-block j = 2m + 0
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v21
    v_and_b32 v66, 0x0f0f0f0f, v22
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v41
    v_and_b32 v66, 0x0f0f0f0f, v42
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:64
    ds_read_b128 v[57:60], v111 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:64
    ds_read_b128 v[57:60], v112 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:64
    ds_read_b128 v[57:60], v113 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v23
    v_and_b32 v66, 0x0f0f0f0f, v24
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v43
    v_and_b32 v66, 0x0f0f0f0f, v44
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:96
    ds_read_b128 v[57:60], v111 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:96
    ds_read_b128 v[57:60], v112 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:96
    ds_read_b128 v[57:60], v113 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v14, 0, 8
    v_bfe_u32 v66, v15, 0, 8
    v_bfe_u32 v70, v16, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v34, 0, 8
    v_bfe_u32 v66, v35, 0, 8
    v_bfe_u32 v70, v36, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    // sub-block j = 2m + 1
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v17
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v37
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v19
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v39
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v21
    v_lshrrev_b32 v66, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v41
    v_lshrrev_b32 v66, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:192
    ds_read_b128 v[57:60], v111 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:192
    ds_read_b128 v[57:60], v112 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:192
    ds_read_b128 v[57:60], v113 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v23
    v_lshrrev_b32 v66, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v43
    v_lshrrev_b32 v66, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:224
    ds_read_b128 v[57:60], v111 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:224
    ds_read_b128 v[57:60], v112 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:224
    ds_read_b128 v[57:60], v113 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v14, 8, 8
    v_bfe_u32 v66, v15, 8, 8
    v_bfe_u32 v70, v16, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v34, 8, 8
    v_bfe_u32 v66, v35, 8, 8
    v_bfe_u32 v70, v36, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc0 .Lk_gemv_q4k_bt_done
    // step s39 from bank 1; the next step's loads into bank 0
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[56:57]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    v_lshrrev_b32 v66, 4, v67
    v_add_u32 v67, vcc, v67, v66                // skewed: + 16 bytes per 256
    v_add_u32 v111, vcc, s55, v67   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_add_u32 s47, s39, 8
    s_cmp_lt_u32 s47, s48
    s_cselect_b32 s47, s47, s39                 // past the last: a dummy read
    v_add_u32 v66, vcc, s47, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s47, 144
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    s_waitcnt vmcnt(12)                     // bank 1 in
    v_cndmask_b32 v116, 0, v116, s[56:57]   // past K: d = dmin = 0
    v_cndmask_b32 v136, 0, v136, s[56:57]
    // sub-block j = 2m + 0
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v120
    v_and_b32 v66, 0x0f0f0f0f, v121
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v140
    v_and_b32 v66, 0x0f0f0f0f, v141
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v122
    v_and_b32 v66, 0x0f0f0f0f, v123
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v142
    v_and_b32 v66, 0x0f0f0f0f, v143
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v124
    v_and_b32 v66, 0x0f0f0f0f, v125
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v144
    v_and_b32 v66, 0x0f0f0f0f, v145
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:64
    ds_read_b128 v[57:60], v111 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:64
    ds_read_b128 v[57:60], v112 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:64
    ds_read_b128 v[57:60], v113 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v126
    v_and_b32 v66, 0x0f0f0f0f, v127
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v146
    v_and_b32 v66, 0x0f0f0f0f, v147
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:96
    ds_read_b128 v[57:60], v111 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:96
    ds_read_b128 v[57:60], v112 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:96
    ds_read_b128 v[57:60], v113 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v117, 0, 8
    v_bfe_u32 v66, v118, 0, 8
    v_bfe_u32 v70, v119, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v116
    v_lshrrev_b32 v66, 16, v116
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v137, 0, 8
    v_bfe_u32 v66, v138, 0, 8
    v_bfe_u32 v70, v139, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v136
    v_lshrrev_b32 v66, 16, v136
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    // sub-block j = 2m + 1
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v120
    v_lshrrev_b32 v66, 4, v121
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v140
    v_lshrrev_b32 v66, 4, v141
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v122
    v_lshrrev_b32 v66, 4, v123
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v142
    v_lshrrev_b32 v66, 4, v143
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v124
    v_lshrrev_b32 v66, 4, v125
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v144
    v_lshrrev_b32 v66, 4, v145
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:192
    ds_read_b128 v[57:60], v111 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:192
    ds_read_b128 v[57:60], v112 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:192
    ds_read_b128 v[57:60], v113 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v126
    v_lshrrev_b32 v66, 4, v127
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v146
    v_lshrrev_b32 v66, 4, v147
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:224
    ds_read_b128 v[57:60], v111 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:224
    ds_read_b128 v[57:60], v112 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:224
    ds_read_b128 v[57:60], v113 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v117, 8, 8
    v_bfe_u32 v66, v118, 8, 8
    v_bfe_u32 v70, v119, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v116
    v_lshrrev_b32 v66, 16, v116
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v137, 8, 8
    v_bfe_u32 v66, v138, 8, 8
    v_bfe_u32 v70, v139, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v136
    v_lshrrev_b32 v66, 16, v136
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc0 .Lk_gemv_q4k_bt_done
    s_branch .Lk_gemv_q4k_bt_step
.Lk_gemv_q4k_bt_done:
    s_waitcnt vmcnt(0)                          // the dummy reads
    HSUM32 v94, v72
    HSUM32 v95, v72
    HSUM32 v99, v72
    HSUM32 v100, v72
    HSUM32 v104, v72
    HSUM32 v105, v72
    HSUM32 v109, v72
    HSUM32 v110, v72
    s_mov_b64 s[44:45], exec
    v_cmp_eq_u32 vcc, 0, v1
    s_and_b64 exec, exec, vcc
    s_cmp_le_u32 s53, 0
    s_cbranch_scc1 .Lk_gemv_q4k_bt_st0
    s_add_u32 s47, s54, 0
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v94, 0, s47
    KST1 v95, 1, s47
.Lk_gemv_q4k_bt_st0:
    s_cmp_le_u32 s53, 1
    s_cbranch_scc1 .Lk_gemv_q4k_bt_st1
    s_add_u32 s47, s54, 1
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v99, 0, s47
    KST1 v100, 1, s47
.Lk_gemv_q4k_bt_st1:
    s_cmp_le_u32 s53, 2
    s_cbranch_scc1 .Lk_gemv_q4k_bt_st2
    s_add_u32 s47, s54, 2
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v104, 0, s47
    KST1 v105, 1, s47
.Lk_gemv_q4k_bt_st2:
    s_cmp_le_u32 s53, 3
    s_cbranch_scc1 .Lk_gemv_q4k_bt_st3
    s_add_u32 s47, s54, 3
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v109, 0, s47
    KST1 v110, 1, s47
.Lk_gemv_q4k_bt_st3:
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q4k_bt_grp
.Lk_gemv_q4k_bt_k512:
    v_bfe_u32 v2, v1, 2, 1                      // its super-block (K = 512)
    v_mul_u32_u24 v9, 144, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_lshlrev_b32 v67, 8, v4
    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q4k_bt_k512_grp:
    s_lshl_b32 s36, s46, 6                      // rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q4k_bt_end
    v_lshrrev_b32 v3, 5, v0
    v_mul_u32_u24 v3, 8, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's rows
    v_lshrrev_b32 v66, 3, v1
    v_add_u32 v3, vcc, v66, v3                  // the lane's row pair
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 4, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v94, 0
    v_mov_b32 v95, 0
    v_mov_b32 v99, 0
    v_mov_b32 v100, 0
    v_mov_b32 v104, 0
    v_mov_b32 v105, 0
    v_mov_b32 v109, 0
    v_mov_b32 v110, 0
    s_mov_b32 s39, 0                            // first super-block of the step
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 144
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
.Lk_gemv_q4k_bt_k512_step:
    // step s39 from bank 0; the next step's loads into bank 1
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    v_lshrrev_b32 v66, 4, v67
    v_add_u32 v67, vcc, v67, v66                // skewed: + 16 bytes per 256
    v_add_u32 v111, vcc, s55, v67   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_add_u32 s47, s39, 8
    s_cmp_lt_u32 s47, s48
    s_cselect_b32 s47, s47, s39                 // past the last: a dummy read
    v_add_u32 v66, vcc, s47, v2
    v_cmp_gt_u32 s[56:57], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[56:57]          // else read the step's first
    s_mul_i32 s49, s47, 144
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v116, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[120:123], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[124:127], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v117, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v118, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v119, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v136, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[140:143], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[144:147], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v137, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v138, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v139, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    s_waitcnt vmcnt(12)                     // bank 0 in
    v_cndmask_b32 v13, 0, v13, s[50:51]   // past K: d = dmin = 0
    v_cndmask_b32 v33, 0, v33, s[50:51]
    // sub-block j = 2m + 0
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v21
    v_and_b32 v66, 0x0f0f0f0f, v22
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v41
    v_and_b32 v66, 0x0f0f0f0f, v42
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:64
    ds_read_b128 v[57:60], v111 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:64
    ds_read_b128 v[57:60], v112 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:64
    ds_read_b128 v[57:60], v113 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v23
    v_and_b32 v66, 0x0f0f0f0f, v24
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v43
    v_and_b32 v66, 0x0f0f0f0f, v44
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:96
    ds_read_b128 v[57:60], v111 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:96
    ds_read_b128 v[57:60], v112 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:96
    ds_read_b128 v[57:60], v113 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v14, 0, 8
    v_bfe_u32 v66, v15, 0, 8
    v_bfe_u32 v70, v16, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v34, 0, 8
    v_bfe_u32 v66, v35, 0, 8
    v_bfe_u32 v70, v36, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    // sub-block j = 2m + 1
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v17
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v37
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v19
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v39
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v21
    v_lshrrev_b32 v66, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v41
    v_lshrrev_b32 v66, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:192
    ds_read_b128 v[57:60], v111 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:192
    ds_read_b128 v[57:60], v112 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:192
    ds_read_b128 v[57:60], v113 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v23
    v_lshrrev_b32 v66, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v43
    v_lshrrev_b32 v66, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:224
    ds_read_b128 v[57:60], v111 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:224
    ds_read_b128 v[57:60], v112 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:224
    ds_read_b128 v[57:60], v113 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v14, 8, 8
    v_bfe_u32 v66, v15, 8, 8
    v_bfe_u32 v70, v16, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v34, 8, 8
    v_bfe_u32 v66, v35, 8, 8
    v_bfe_u32 v70, v36, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc0 .Lk_gemv_q4k_bt_k512_done
    // step s39 from bank 1; the next step's loads into bank 0
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[56:57]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    v_lshrrev_b32 v66, 4, v67
    v_add_u32 v67, vcc, v67, v66                // skewed: + 16 bytes per 256
    v_add_u32 v111, vcc, s55, v67   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_add_u32 s47, s39, 8
    s_cmp_lt_u32 s47, s48
    s_cselect_b32 s47, s47, s39                 // past the last: a dummy read
    v_add_u32 v66, vcc, s47, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s47, 144
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    s_waitcnt vmcnt(12)                     // bank 1 in
    v_cndmask_b32 v116, 0, v116, s[56:57]   // past K: d = dmin = 0
    v_cndmask_b32 v136, 0, v136, s[56:57]
    // sub-block j = 2m + 0
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v120
    v_and_b32 v66, 0x0f0f0f0f, v121
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v140
    v_and_b32 v66, 0x0f0f0f0f, v141
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v122
    v_and_b32 v66, 0x0f0f0f0f, v123
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v142
    v_and_b32 v66, 0x0f0f0f0f, v143
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v124
    v_and_b32 v66, 0x0f0f0f0f, v125
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v144
    v_and_b32 v66, 0x0f0f0f0f, v145
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:64
    ds_read_b128 v[57:60], v111 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:64
    ds_read_b128 v[57:60], v112 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:64
    ds_read_b128 v[57:60], v113 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v126
    v_and_b32 v66, 0x0f0f0f0f, v127
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v146
    v_and_b32 v66, 0x0f0f0f0f, v147
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:96
    ds_read_b128 v[57:60], v111 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:96
    ds_read_b128 v[57:60], v112 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:96
    ds_read_b128 v[57:60], v113 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v117, 0, 8
    v_bfe_u32 v66, v118, 0, 8
    v_bfe_u32 v70, v119, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v116
    v_lshrrev_b32 v66, 16, v116
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v137, 0, 8
    v_bfe_u32 v66, v138, 0, 8
    v_bfe_u32 v70, v139, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v136
    v_lshrrev_b32 v66, 16, v136
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    // sub-block j = 2m + 1
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v120
    v_lshrrev_b32 v66, 4, v121
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v140
    v_lshrrev_b32 v66, 4, v141
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v122
    v_lshrrev_b32 v66, 4, v123
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v142
    v_lshrrev_b32 v66, 4, v143
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v124
    v_lshrrev_b32 v66, 4, v125
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v144
    v_lshrrev_b32 v66, 4, v145
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:192
    ds_read_b128 v[57:60], v111 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:192
    ds_read_b128 v[57:60], v112 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:192
    ds_read_b128 v[57:60], v113 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v126
    v_lshrrev_b32 v66, 4, v127
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v146
    v_lshrrev_b32 v66, 4, v147
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:224
    ds_read_b128 v[57:60], v111 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:224
    ds_read_b128 v[57:60], v112 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:224
    ds_read_b128 v[57:60], v113 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v117, 8, 8
    v_bfe_u32 v66, v118, 8, 8
    v_bfe_u32 v70, v119, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v116
    v_lshrrev_b32 v66, 16, v116
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v137, 8, 8
    v_bfe_u32 v66, v138, 8, 8
    v_bfe_u32 v70, v139, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v136
    v_lshrrev_b32 v66, 16, v136
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc0 .Lk_gemv_q4k_bt_k512_done
    s_branch .Lk_gemv_q4k_bt_k512_step
.Lk_gemv_q4k_bt_k512_done:
    s_waitcnt vmcnt(0)                          // the dummy reads
    ds_swizzle_b32 v72, v94 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v94, v94, v72
    ds_swizzle_b32 v72, v94 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v94, v94, v72
    ds_swizzle_b32 v72, v94 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v94, v94, v72
    ds_swizzle_b32 v72, v95 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v95, v95, v72
    ds_swizzle_b32 v72, v95 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v95, v95, v72
    ds_swizzle_b32 v72, v95 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v95, v95, v72
    ds_swizzle_b32 v72, v99 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v99, v99, v72
    ds_swizzle_b32 v72, v99 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v99, v99, v72
    ds_swizzle_b32 v72, v99 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v99, v99, v72
    ds_swizzle_b32 v72, v100 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v100, v100, v72
    ds_swizzle_b32 v72, v100 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v100, v100, v72
    ds_swizzle_b32 v72, v100 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v100, v100, v72
    ds_swizzle_b32 v72, v104 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v104, v104, v72
    ds_swizzle_b32 v72, v104 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v104, v104, v72
    ds_swizzle_b32 v72, v104 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v104, v104, v72
    ds_swizzle_b32 v72, v105 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v105, v105, v72
    ds_swizzle_b32 v72, v105 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v105, v105, v72
    ds_swizzle_b32 v72, v105 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v105, v105, v72
    ds_swizzle_b32 v72, v109 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v109, v109, v72
    ds_swizzle_b32 v72, v109 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v109, v109, v72
    ds_swizzle_b32 v72, v109 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v109, v109, v72
    ds_swizzle_b32 v72, v110 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v110, v110, v72
    ds_swizzle_b32 v72, v110 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v110, v110, v72
    ds_swizzle_b32 v72, v110 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v110, v110, v72
    s_mov_b64 s[44:45], exec
    v_and_b32 v66, 7, v1
    v_cmp_eq_u32 vcc, 0, v66                    // the row's first lane stores
    s_and_b64 exec, exec, vcc
    s_cmp_le_u32 s53, 0
    s_cbranch_scc1 .Lk_gemv_q4k_bt_k512_st0
    s_add_u32 s47, s54, 0
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v94, 0, s47
    KST1 v95, 4, s47
.Lk_gemv_q4k_bt_k512_st0:
    s_cmp_le_u32 s53, 1
    s_cbranch_scc1 .Lk_gemv_q4k_bt_k512_st1
    s_add_u32 s47, s54, 1
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v99, 0, s47
    KST1 v100, 4, s47
.Lk_gemv_q4k_bt_k512_st1:
    s_cmp_le_u32 s53, 2
    s_cbranch_scc1 .Lk_gemv_q4k_bt_k512_st2
    s_add_u32 s47, s54, 2
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v104, 0, s47
    KST1 v105, 4, s47
.Lk_gemv_q4k_bt_k512_st2:
    s_cmp_le_u32 s53, 3
    s_cbranch_scc1 .Lk_gemv_q4k_bt_k512_st3
    s_add_u32 s47, s54, 3
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v109, 0, s47
    KST1 v110, 4, s47
.Lk_gemv_q4k_bt_k512_st3:
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q4k_bt_k512_grp
.Lk_gemv_q4k_bt_k256:
    v_mov_b32 v2, 0                             // one super-block (K = 256)
    v_mul_u32_u24 v9, 144, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_lshlrev_b32 v67, 8, v4
    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q4k_bt_k256_grp:
    s_lshl_b32 s36, s46, 7                      // rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q4k_bt_end
    v_lshrrev_b32 v3, 5, v0
    v_mul_u32_u24 v3, 16, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's rows
    v_lshrrev_b32 v66, 2, v1
    v_add_u32 v3, vcc, v66, v3                  // the lane's row pair
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 8, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v94, 0
    v_mov_b32 v95, 0
    v_mov_b32 v99, 0
    v_mov_b32 v100, 0
    v_mov_b32 v104, 0
    v_mov_b32 v105, 0
    v_mov_b32 v109, 0
    v_mov_b32 v110, 0
    s_mov_b32 s39, 0                            // first super-block of the step
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 144
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
.Lk_gemv_q4k_bt_k256_step:
    // step s39 from bank 0; the next step's loads into bank 1
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    v_lshrrev_b32 v66, 4, v67
    v_add_u32 v67, vcc, v67, v66                // skewed: + 16 bytes per 256
    v_add_u32 v111, vcc, s55, v67   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_add_u32 s47, s39, 8
    s_cmp_lt_u32 s47, s48
    s_cselect_b32 s47, s47, s39                 // past the last: a dummy read
    v_add_u32 v66, vcc, s47, v2
    v_cmp_gt_u32 s[56:57], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[56:57]          // else read the step's first
    s_mul_i32 s49, s47, 144
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v116, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[120:123], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[124:127], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v117, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v118, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v119, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v136, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[140:143], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[144:147], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v137, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v138, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v139, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    s_waitcnt vmcnt(12)                     // bank 0 in
    v_cndmask_b32 v13, 0, v13, s[50:51]   // past K: d = dmin = 0
    v_cndmask_b32 v33, 0, v33, s[50:51]
    // sub-block j = 2m + 0
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v21
    v_and_b32 v66, 0x0f0f0f0f, v22
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v41
    v_and_b32 v66, 0x0f0f0f0f, v42
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:64
    ds_read_b128 v[57:60], v111 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:64
    ds_read_b128 v[57:60], v112 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:64
    ds_read_b128 v[57:60], v113 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v23
    v_and_b32 v66, 0x0f0f0f0f, v24
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v43
    v_and_b32 v66, 0x0f0f0f0f, v44
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:96
    ds_read_b128 v[57:60], v111 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:96
    ds_read_b128 v[57:60], v112 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:96
    ds_read_b128 v[57:60], v113 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v14, 0, 8
    v_bfe_u32 v66, v15, 0, 8
    v_bfe_u32 v70, v16, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v34, 0, 8
    v_bfe_u32 v66, v35, 0, 8
    v_bfe_u32 v70, v36, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    // sub-block j = 2m + 1
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v17
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v37
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v19
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v39
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v21
    v_lshrrev_b32 v66, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v41
    v_lshrrev_b32 v66, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:192
    ds_read_b128 v[57:60], v111 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:192
    ds_read_b128 v[57:60], v112 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:192
    ds_read_b128 v[57:60], v113 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v23
    v_lshrrev_b32 v66, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v43
    v_lshrrev_b32 v66, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:224
    ds_read_b128 v[57:60], v111 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:224
    ds_read_b128 v[57:60], v112 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:224
    ds_read_b128 v[57:60], v113 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v14, 8, 8
    v_bfe_u32 v66, v15, 8, 8
    v_bfe_u32 v70, v16, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v34, 8, 8
    v_bfe_u32 v66, v35, 8, 8
    v_bfe_u32 v70, v36, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc0 .Lk_gemv_q4k_bt_k256_done
    // step s39 from bank 1; the next step's loads into bank 0
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[56:57]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    v_lshrrev_b32 v66, 4, v67
    v_add_u32 v67, vcc, v67, v66                // skewed: + 16 bytes per 256
    v_add_u32 v111, vcc, s55, v67   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_add_u32 s47, s39, 8
    s_cmp_lt_u32 s47, s48
    s_cselect_b32 s47, s47, s39                 // past the last: a dummy read
    v_add_u32 v66, vcc, s47, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s47, 144
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    s_waitcnt vmcnt(12)                     // bank 1 in
    v_cndmask_b32 v116, 0, v116, s[56:57]   // past K: d = dmin = 0
    v_cndmask_b32 v136, 0, v136, s[56:57]
    // sub-block j = 2m + 0
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v120
    v_and_b32 v66, 0x0f0f0f0f, v121
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v140
    v_and_b32 v66, 0x0f0f0f0f, v141
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v122
    v_and_b32 v66, 0x0f0f0f0f, v123
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v142
    v_and_b32 v66, 0x0f0f0f0f, v143
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v124
    v_and_b32 v66, 0x0f0f0f0f, v125
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v144
    v_and_b32 v66, 0x0f0f0f0f, v145
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:64
    ds_read_b128 v[57:60], v111 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:64
    ds_read_b128 v[57:60], v112 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:64
    ds_read_b128 v[57:60], v113 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v126
    v_and_b32 v66, 0x0f0f0f0f, v127
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v146
    v_and_b32 v66, 0x0f0f0f0f, v147
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:96
    ds_read_b128 v[57:60], v111 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:96
    ds_read_b128 v[57:60], v112 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:96
    ds_read_b128 v[57:60], v113 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v117, 0, 8
    v_bfe_u32 v66, v118, 0, 8
    v_bfe_u32 v70, v119, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v116
    v_lshrrev_b32 v66, 16, v116
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v137, 0, 8
    v_bfe_u32 v66, v138, 0, 8
    v_bfe_u32 v70, v139, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v136
    v_lshrrev_b32 v66, 16, v136
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    // sub-block j = 2m + 1
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v120
    v_lshrrev_b32 v66, 4, v121
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v140
    v_lshrrev_b32 v66, 4, v141
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v122
    v_lshrrev_b32 v66, 4, v123
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v142
    v_lshrrev_b32 v66, 4, v143
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v124
    v_lshrrev_b32 v66, 4, v125
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v144
    v_lshrrev_b32 v66, 4, v145
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:192
    ds_read_b128 v[57:60], v111 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:192
    ds_read_b128 v[57:60], v112 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:192
    ds_read_b128 v[57:60], v113 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v126
    v_lshrrev_b32 v66, 4, v127
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v146
    v_lshrrev_b32 v66, 4, v147
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:224
    ds_read_b128 v[57:60], v111 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:224
    ds_read_b128 v[57:60], v112 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:224
    ds_read_b128 v[57:60], v113 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v117, 8, 8
    v_bfe_u32 v66, v118, 8, 8
    v_bfe_u32 v70, v119, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v116
    v_lshrrev_b32 v66, 16, v116
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v137, 8, 8
    v_bfe_u32 v66, v138, 8, 8
    v_bfe_u32 v70, v139, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v136
    v_lshrrev_b32 v66, 16, v136
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc0 .Lk_gemv_q4k_bt_k256_done
    s_branch .Lk_gemv_q4k_bt_k256_step
.Lk_gemv_q4k_bt_k256_done:
    s_waitcnt vmcnt(0)                          // the dummy reads
    ds_swizzle_b32 v72, v94 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v94, v94, v72
    ds_swizzle_b32 v72, v94 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v94, v94, v72
    ds_swizzle_b32 v72, v95 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v95, v95, v72
    ds_swizzle_b32 v72, v95 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v95, v95, v72
    ds_swizzle_b32 v72, v99 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v99, v99, v72
    ds_swizzle_b32 v72, v99 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v99, v99, v72
    ds_swizzle_b32 v72, v100 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v100, v100, v72
    ds_swizzle_b32 v72, v100 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v100, v100, v72
    ds_swizzle_b32 v72, v104 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v104, v104, v72
    ds_swizzle_b32 v72, v104 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v104, v104, v72
    ds_swizzle_b32 v72, v105 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v105, v105, v72
    ds_swizzle_b32 v72, v105 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v105, v105, v72
    ds_swizzle_b32 v72, v109 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v109, v109, v72
    ds_swizzle_b32 v72, v109 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v109, v109, v72
    ds_swizzle_b32 v72, v110 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v110, v110, v72
    ds_swizzle_b32 v72, v110 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v110, v110, v72
    s_mov_b64 s[44:45], exec
    v_and_b32 v66, 3, v1
    v_cmp_eq_u32 vcc, 0, v66                    // the row's first lane stores
    s_and_b64 exec, exec, vcc
    s_cmp_le_u32 s53, 0
    s_cbranch_scc1 .Lk_gemv_q4k_bt_k256_st0
    s_add_u32 s47, s54, 0
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v94, 0, s47
    KST1 v95, 8, s47
.Lk_gemv_q4k_bt_k256_st0:
    s_cmp_le_u32 s53, 1
    s_cbranch_scc1 .Lk_gemv_q4k_bt_k256_st1
    s_add_u32 s47, s54, 1
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v99, 0, s47
    KST1 v100, 8, s47
.Lk_gemv_q4k_bt_k256_st1:
    s_cmp_le_u32 s53, 2
    s_cbranch_scc1 .Lk_gemv_q4k_bt_k256_st2
    s_add_u32 s47, s54, 2
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v104, 0, s47
    KST1 v105, 8, s47
.Lk_gemv_q4k_bt_k256_st2:
    s_cmp_le_u32 s53, 3
    s_cbranch_scc1 .Lk_gemv_q4k_bt_k256_st3
    s_add_u32 s47, s54, 3
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v109, 0, s47
    KST1 v110, 8, s47
.Lk_gemv_q4k_bt_k256_st3:
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q4k_bt_k256_grp
.Lk_gemv_q4k_bt_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// @k k_gemv_q5k_bt vgpr=156 sgpr=64 lds=0 block=256
.p2align 8
k_gemv_q5k_bt:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_load_dwordx2 s[32:33], s[0:1], 0x20
    s_load_dword s38, s[0:1], 0x2c                // workgroups in the grid
    s_load_dword s52, s[0:1], 0xf8                // T
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    s_lshr_b32 s48, s31, 8                     // super-blocks per row
    v_and_b32 v1, 31, v0                        // lane
    v_and_b32 v4, 3, v1                         // m: sub-blocks 2m, 2m + 1
    v_lshlrev_b32 v5, 1, v4                     // j = 2m
    v_add_u32 v68, vcc, 1, v5                   // j = 2m + 1
    v_lshlrev_b32 v69, 5, v4                    // 32 m: its qs bytes
    v_cmp_le_u32 s[34:35], 2, v4                // j >= 4
    s_lshl_b32 s40, s31, 2                      // K * 4
    s_mul_i32 s55, s31, 17
    s_lshr_b32 s55, s55, 2                      // token stride in LDS: K * 4 * 17 / 16
    s_lshl_b32 s54, s3, 2                       // first token t0
    s_sub_u32 s53, s52, s54
    s_min_u32 s53, s53, 4                     // tokens of this workgroup
    s_sub_u32 s43, s40, 16
    s_add_u32 s41, s54, 0
    s_sub_u32 s42, s52, 1
    s_min_u32 s41, s41, s42                     // past T: token T - 1
    s_mul_i32 s41, s41, s40                     // its x
    s_mul_i32 s45, s55, 0                      // its LDS
    s_mov_b32 s42, 0
.Lxb0_k_gemv_q5k_bt:
    v_lshlrev_b32 v36, 4, v0
    v_add_u32 v29, vcc, s42, v36
    v_add_u32 v30, vcc, 4096, v29               // 256 threads x 16 bytes apart
    v_add_u32 v31, vcc, 8192, v29
    v_add_u32 v37, vcc, 12288, v29
    v_min_u32 v29, s43, v29
    v_min_u32 v30, s43, v30
    v_min_u32 v31, s43, v31
    v_min_u32 v37, s43, v37
    buffer_load_dwordx4 v[13:16], v29, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[17:20], v30, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[21:24], v31, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[25:28], v37, s[8:11], s41 offen glc
    s_waitcnt vmcnt(0)
    v_lshrrev_b32 v36, 8, v29
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v29, vcc, v29, v36            // 16 bytes skew per 256
    v_add_u32 v29, vcc, s45, v29
    ds_write_b128 v29, v[13:16]
    v_lshrrev_b32 v36, 8, v30
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v30, vcc, v30, v36            // 16 bytes skew per 256
    v_add_u32 v30, vcc, s45, v30
    ds_write_b128 v30, v[17:20]
    v_lshrrev_b32 v36, 8, v31
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v31, vcc, v31, v36            // 16 bytes skew per 256
    v_add_u32 v31, vcc, s45, v31
    ds_write_b128 v31, v[21:24]
    v_lshrrev_b32 v36, 8, v37
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v37, vcc, v37, v36            // 16 bytes skew per 256
    v_add_u32 v37, vcc, s45, v37
    ds_write_b128 v37, v[25:28]
    s_add_u32 s42, s42, 16384
    s_cmp_lt_u32 s42, s40
    s_cbranch_scc1 .Lxb0_k_gemv_q5k_bt
    s_add_u32 s41, s54, 1
    s_sub_u32 s42, s52, 1
    s_min_u32 s41, s41, s42                     // past T: token T - 1
    s_mul_i32 s41, s41, s40                     // its x
    s_mul_i32 s45, s55, 1                      // its LDS
    s_mov_b32 s42, 0
.Lxb1_k_gemv_q5k_bt:
    v_lshlrev_b32 v36, 4, v0
    v_add_u32 v29, vcc, s42, v36
    v_add_u32 v30, vcc, 4096, v29               // 256 threads x 16 bytes apart
    v_add_u32 v31, vcc, 8192, v29
    v_add_u32 v37, vcc, 12288, v29
    v_min_u32 v29, s43, v29
    v_min_u32 v30, s43, v30
    v_min_u32 v31, s43, v31
    v_min_u32 v37, s43, v37
    buffer_load_dwordx4 v[13:16], v29, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[17:20], v30, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[21:24], v31, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[25:28], v37, s[8:11], s41 offen glc
    s_waitcnt vmcnt(0)
    v_lshrrev_b32 v36, 8, v29
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v29, vcc, v29, v36            // 16 bytes skew per 256
    v_add_u32 v29, vcc, s45, v29
    ds_write_b128 v29, v[13:16]
    v_lshrrev_b32 v36, 8, v30
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v30, vcc, v30, v36            // 16 bytes skew per 256
    v_add_u32 v30, vcc, s45, v30
    ds_write_b128 v30, v[17:20]
    v_lshrrev_b32 v36, 8, v31
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v31, vcc, v31, v36            // 16 bytes skew per 256
    v_add_u32 v31, vcc, s45, v31
    ds_write_b128 v31, v[21:24]
    v_lshrrev_b32 v36, 8, v37
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v37, vcc, v37, v36            // 16 bytes skew per 256
    v_add_u32 v37, vcc, s45, v37
    ds_write_b128 v37, v[25:28]
    s_add_u32 s42, s42, 16384
    s_cmp_lt_u32 s42, s40
    s_cbranch_scc1 .Lxb1_k_gemv_q5k_bt
    s_add_u32 s41, s54, 2
    s_sub_u32 s42, s52, 1
    s_min_u32 s41, s41, s42                     // past T: token T - 1
    s_mul_i32 s41, s41, s40                     // its x
    s_mul_i32 s45, s55, 2                      // its LDS
    s_mov_b32 s42, 0
.Lxb2_k_gemv_q5k_bt:
    v_lshlrev_b32 v36, 4, v0
    v_add_u32 v29, vcc, s42, v36
    v_add_u32 v30, vcc, 4096, v29               // 256 threads x 16 bytes apart
    v_add_u32 v31, vcc, 8192, v29
    v_add_u32 v37, vcc, 12288, v29
    v_min_u32 v29, s43, v29
    v_min_u32 v30, s43, v30
    v_min_u32 v31, s43, v31
    v_min_u32 v37, s43, v37
    buffer_load_dwordx4 v[13:16], v29, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[17:20], v30, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[21:24], v31, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[25:28], v37, s[8:11], s41 offen glc
    s_waitcnt vmcnt(0)
    v_lshrrev_b32 v36, 8, v29
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v29, vcc, v29, v36            // 16 bytes skew per 256
    v_add_u32 v29, vcc, s45, v29
    ds_write_b128 v29, v[13:16]
    v_lshrrev_b32 v36, 8, v30
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v30, vcc, v30, v36            // 16 bytes skew per 256
    v_add_u32 v30, vcc, s45, v30
    ds_write_b128 v30, v[17:20]
    v_lshrrev_b32 v36, 8, v31
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v31, vcc, v31, v36            // 16 bytes skew per 256
    v_add_u32 v31, vcc, s45, v31
    ds_write_b128 v31, v[21:24]
    v_lshrrev_b32 v36, 8, v37
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v37, vcc, v37, v36            // 16 bytes skew per 256
    v_add_u32 v37, vcc, s45, v37
    ds_write_b128 v37, v[25:28]
    s_add_u32 s42, s42, 16384
    s_cmp_lt_u32 s42, s40
    s_cbranch_scc1 .Lxb2_k_gemv_q5k_bt
    s_add_u32 s41, s54, 3
    s_sub_u32 s42, s52, 1
    s_min_u32 s41, s41, s42                     // past T: token T - 1
    s_mul_i32 s41, s41, s40                     // its x
    s_mul_i32 s45, s55, 3                      // its LDS
    s_mov_b32 s42, 0
.Lxb3_k_gemv_q5k_bt:
    v_lshlrev_b32 v36, 4, v0
    v_add_u32 v29, vcc, s42, v36
    v_add_u32 v30, vcc, 4096, v29               // 256 threads x 16 bytes apart
    v_add_u32 v31, vcc, 8192, v29
    v_add_u32 v37, vcc, 12288, v29
    v_min_u32 v29, s43, v29
    v_min_u32 v30, s43, v30
    v_min_u32 v31, s43, v31
    v_min_u32 v37, s43, v37
    buffer_load_dwordx4 v[13:16], v29, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[17:20], v30, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[21:24], v31, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[25:28], v37, s[8:11], s41 offen glc
    s_waitcnt vmcnt(0)
    v_lshrrev_b32 v36, 8, v29
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v29, vcc, v29, v36            // 16 bytes skew per 256
    v_add_u32 v29, vcc, s45, v29
    ds_write_b128 v29, v[13:16]
    v_lshrrev_b32 v36, 8, v30
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v30, vcc, v30, v36            // 16 bytes skew per 256
    v_add_u32 v30, vcc, s45, v30
    ds_write_b128 v30, v[17:20]
    v_lshrrev_b32 v36, 8, v31
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v31, vcc, v31, v36            // 16 bytes skew per 256
    v_add_u32 v31, vcc, s45, v31
    ds_write_b128 v31, v[21:24]
    v_lshrrev_b32 v36, 8, v37
    v_lshlrev_b32 v36, 4, v36
    v_add_u32 v37, vcc, v37, v36            // 16 bytes skew per 256
    v_add_u32 v37, vcc, s45, v37
    ds_write_b128 v37, v[25:28]
    s_add_u32 s42, s42, 16384
    s_cmp_lt_u32 s42, s40
    s_cbranch_scc1 .Lxb3_k_gemv_q5k_bt
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s48, 2
    s_cbranch_scc1 .Lk_gemv_q5k_bt_k512
    s_cmp_eq_u32 s48, 1
    s_cbranch_scc1 .Lk_gemv_q5k_bt_k256
    v_lshrrev_b32 v2, 2, v1                     // its super-block in the step
    v_mul_u32_u24 v9, 176, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_lshlrev_b32 v67, 8, v4
    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q5k_bt_grp:
    s_lshl_b32 s36, s46, 4                      // rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q5k_bt_end
    v_lshrrev_b32 v3, 5, v0
    v_mul_u32_u24 v3, 2, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's rows
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 1, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v94, 0
    v_mov_b32 v95, 0
    v_mov_b32 v99, 0
    v_mov_b32 v100, 0
    v_mov_b32 v104, 0
    v_mov_b32 v105, 0
    v_mov_b32 v109, 0
    v_mov_b32 v110, 0
    s_mov_b32 s39, 0                            // first super-block of the step
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 176
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[25:28], v73, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[29:32], v73, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[45:48], v74, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[49:52], v74, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
.Lk_gemv_q5k_bt_step:
    // step s39 from bank 0; the next step's loads into bank 1
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    v_lshrrev_b32 v66, 4, v67
    v_add_u32 v67, vcc, v67, v66                // skewed: + 16 bytes per 256
    v_add_u32 v111, vcc, s55, v67   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_add_u32 s47, s39, 8
    s_cmp_lt_u32 s47, s48
    s_cselect_b32 s47, s47, s39                 // past the last: a dummy read
    v_add_u32 v66, vcc, s47, v2
    v_cmp_gt_u32 s[56:57], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[56:57]          // else read the step's first
    s_mul_i32 s49, s47, 176
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v116, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[120:123], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[124:127], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[128:131], v73, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[132:135], v73, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v117, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v118, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v119, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v136, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[140:143], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[144:147], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[148:151], v74, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[152:155], v74, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v137, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v138, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v139, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    s_waitcnt vmcnt(15)                     // bank 0 in
    v_cndmask_b32 v13, 0, v13, s[50:51]   // past K: d = dmin = 0
    v_cndmask_b32 v33, 0, v33, s[50:51]
    // sub-block j = 2m + 0
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_lshrrev_b32 v70, v5, v25
    v_lshrrev_b32 v71, v5, v26
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_lshrrev_b32 v70, v5, v45
    v_lshrrev_b32 v71, v5, v46
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_lshrrev_b32 v70, v5, v27
    v_lshrrev_b32 v71, v5, v28
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_lshrrev_b32 v70, v5, v47
    v_lshrrev_b32 v71, v5, v48
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v21
    v_and_b32 v66, 0x0f0f0f0f, v22
    v_lshrrev_b32 v70, v5, v29
    v_lshrrev_b32 v71, v5, v30
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v41
    v_and_b32 v66, 0x0f0f0f0f, v42
    v_lshrrev_b32 v70, v5, v49
    v_lshrrev_b32 v71, v5, v50
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:64
    ds_read_b128 v[57:60], v111 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:64
    ds_read_b128 v[57:60], v112 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:64
    ds_read_b128 v[57:60], v113 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v23
    v_and_b32 v66, 0x0f0f0f0f, v24
    v_lshrrev_b32 v70, v5, v31
    v_lshrrev_b32 v71, v5, v32
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v43
    v_and_b32 v66, 0x0f0f0f0f, v44
    v_lshrrev_b32 v70, v5, v51
    v_lshrrev_b32 v71, v5, v52
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:96
    ds_read_b128 v[57:60], v111 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:96
    ds_read_b128 v[57:60], v112 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:96
    ds_read_b128 v[57:60], v113 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v14, 0, 8
    v_bfe_u32 v66, v15, 0, 8
    v_bfe_u32 v70, v16, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v34, 0, 8
    v_bfe_u32 v66, v35, 0, 8
    v_bfe_u32 v70, v36, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    // sub-block j = 2m + 1
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v17
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v25
    v_lshrrev_b32 v71, v68, v26
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v37
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v45
    v_lshrrev_b32 v71, v68, v46
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v19
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v27
    v_lshrrev_b32 v71, v68, v28
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v39
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v47
    v_lshrrev_b32 v71, v68, v48
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v21
    v_lshrrev_b32 v66, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v29
    v_lshrrev_b32 v71, v68, v30
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v41
    v_lshrrev_b32 v66, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v49
    v_lshrrev_b32 v71, v68, v50
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:192
    ds_read_b128 v[57:60], v111 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:192
    ds_read_b128 v[57:60], v112 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:192
    ds_read_b128 v[57:60], v113 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v23
    v_lshrrev_b32 v66, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v31
    v_lshrrev_b32 v71, v68, v32
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v43
    v_lshrrev_b32 v66, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v51
    v_lshrrev_b32 v71, v68, v52
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:224
    ds_read_b128 v[57:60], v111 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:224
    ds_read_b128 v[57:60], v112 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:224
    ds_read_b128 v[57:60], v113 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v14, 8, 8
    v_bfe_u32 v66, v15, 8, 8
    v_bfe_u32 v70, v16, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v34, 8, 8
    v_bfe_u32 v66, v35, 8, 8
    v_bfe_u32 v70, v36, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc0 .Lk_gemv_q5k_bt_done
    // step s39 from bank 1; the next step's loads into bank 0
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[56:57]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    v_lshrrev_b32 v66, 4, v67
    v_add_u32 v67, vcc, v67, v66                // skewed: + 16 bytes per 256
    v_add_u32 v111, vcc, s55, v67   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_add_u32 s47, s39, 8
    s_cmp_lt_u32 s47, s48
    s_cselect_b32 s47, s47, s39                 // past the last: a dummy read
    v_add_u32 v66, vcc, s47, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s47, 176
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[25:28], v73, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[29:32], v73, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[45:48], v74, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[49:52], v74, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    s_waitcnt vmcnt(15)                     // bank 1 in
    v_cndmask_b32 v116, 0, v116, s[56:57]   // past K: d = dmin = 0
    v_cndmask_b32 v136, 0, v136, s[56:57]
    // sub-block j = 2m + 0
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v120
    v_and_b32 v66, 0x0f0f0f0f, v121
    v_lshrrev_b32 v70, v5, v128
    v_lshrrev_b32 v71, v5, v129
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v140
    v_and_b32 v66, 0x0f0f0f0f, v141
    v_lshrrev_b32 v70, v5, v148
    v_lshrrev_b32 v71, v5, v149
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v122
    v_and_b32 v66, 0x0f0f0f0f, v123
    v_lshrrev_b32 v70, v5, v130
    v_lshrrev_b32 v71, v5, v131
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v142
    v_and_b32 v66, 0x0f0f0f0f, v143
    v_lshrrev_b32 v70, v5, v150
    v_lshrrev_b32 v71, v5, v151
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v124
    v_and_b32 v66, 0x0f0f0f0f, v125
    v_lshrrev_b32 v70, v5, v132
    v_lshrrev_b32 v71, v5, v133
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v144
    v_and_b32 v66, 0x0f0f0f0f, v145
    v_lshrrev_b32 v70, v5, v152
    v_lshrrev_b32 v71, v5, v153
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:64
    ds_read_b128 v[57:60], v111 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:64
    ds_read_b128 v[57:60], v112 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:64
    ds_read_b128 v[57:60], v113 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v126
    v_and_b32 v66, 0x0f0f0f0f, v127
    v_lshrrev_b32 v70, v5, v134
    v_lshrrev_b32 v71, v5, v135
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v146
    v_and_b32 v66, 0x0f0f0f0f, v147
    v_lshrrev_b32 v70, v5, v154
    v_lshrrev_b32 v71, v5, v155
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:96
    ds_read_b128 v[57:60], v111 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:96
    ds_read_b128 v[57:60], v112 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:96
    ds_read_b128 v[57:60], v113 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v117, 0, 8
    v_bfe_u32 v66, v118, 0, 8
    v_bfe_u32 v70, v119, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v116
    v_lshrrev_b32 v66, 16, v116
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v137, 0, 8
    v_bfe_u32 v66, v138, 0, 8
    v_bfe_u32 v70, v139, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v136
    v_lshrrev_b32 v66, 16, v136
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    // sub-block j = 2m + 1
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v120
    v_lshrrev_b32 v66, 4, v121
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v128
    v_lshrrev_b32 v71, v68, v129
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v140
    v_lshrrev_b32 v66, 4, v141
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v148
    v_lshrrev_b32 v71, v68, v149
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v122
    v_lshrrev_b32 v66, 4, v123
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v130
    v_lshrrev_b32 v71, v68, v131
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v142
    v_lshrrev_b32 v66, 4, v143
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v150
    v_lshrrev_b32 v71, v68, v151
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v124
    v_lshrrev_b32 v66, 4, v125
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v132
    v_lshrrev_b32 v71, v68, v133
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v144
    v_lshrrev_b32 v66, 4, v145
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v152
    v_lshrrev_b32 v71, v68, v153
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:192
    ds_read_b128 v[57:60], v111 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:192
    ds_read_b128 v[57:60], v112 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:192
    ds_read_b128 v[57:60], v113 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v126
    v_lshrrev_b32 v66, 4, v127
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v134
    v_lshrrev_b32 v71, v68, v135
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v146
    v_lshrrev_b32 v66, 4, v147
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v154
    v_lshrrev_b32 v71, v68, v155
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:224
    ds_read_b128 v[57:60], v111 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:224
    ds_read_b128 v[57:60], v112 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:224
    ds_read_b128 v[57:60], v113 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v117, 8, 8
    v_bfe_u32 v66, v118, 8, 8
    v_bfe_u32 v70, v119, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v116
    v_lshrrev_b32 v66, 16, v116
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v137, 8, 8
    v_bfe_u32 v66, v138, 8, 8
    v_bfe_u32 v70, v139, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v136
    v_lshrrev_b32 v66, 16, v136
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc0 .Lk_gemv_q5k_bt_done
    s_branch .Lk_gemv_q5k_bt_step
.Lk_gemv_q5k_bt_done:
    s_waitcnt vmcnt(0)                          // the dummy reads
    HSUM32 v94, v72
    HSUM32 v95, v72
    HSUM32 v99, v72
    HSUM32 v100, v72
    HSUM32 v104, v72
    HSUM32 v105, v72
    HSUM32 v109, v72
    HSUM32 v110, v72
    s_mov_b64 s[44:45], exec
    v_cmp_eq_u32 vcc, 0, v1
    s_and_b64 exec, exec, vcc
    s_cmp_le_u32 s53, 0
    s_cbranch_scc1 .Lk_gemv_q5k_bt_st0
    s_add_u32 s47, s54, 0
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v94, 0, s47
    KST1 v95, 1, s47
.Lk_gemv_q5k_bt_st0:
    s_cmp_le_u32 s53, 1
    s_cbranch_scc1 .Lk_gemv_q5k_bt_st1
    s_add_u32 s47, s54, 1
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v99, 0, s47
    KST1 v100, 1, s47
.Lk_gemv_q5k_bt_st1:
    s_cmp_le_u32 s53, 2
    s_cbranch_scc1 .Lk_gemv_q5k_bt_st2
    s_add_u32 s47, s54, 2
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v104, 0, s47
    KST1 v105, 1, s47
.Lk_gemv_q5k_bt_st2:
    s_cmp_le_u32 s53, 3
    s_cbranch_scc1 .Lk_gemv_q5k_bt_st3
    s_add_u32 s47, s54, 3
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v109, 0, s47
    KST1 v110, 1, s47
.Lk_gemv_q5k_bt_st3:
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q5k_bt_grp
.Lk_gemv_q5k_bt_k512:
    v_bfe_u32 v2, v1, 2, 1                      // its super-block (K = 512)
    v_mul_u32_u24 v9, 176, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_lshlrev_b32 v67, 8, v4
    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q5k_bt_k512_grp:
    s_lshl_b32 s36, s46, 6                      // rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q5k_bt_end
    v_lshrrev_b32 v3, 5, v0
    v_mul_u32_u24 v3, 8, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's rows
    v_lshrrev_b32 v66, 3, v1
    v_add_u32 v3, vcc, v66, v3                  // the lane's row pair
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 4, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v94, 0
    v_mov_b32 v95, 0
    v_mov_b32 v99, 0
    v_mov_b32 v100, 0
    v_mov_b32 v104, 0
    v_mov_b32 v105, 0
    v_mov_b32 v109, 0
    v_mov_b32 v110, 0
    s_mov_b32 s39, 0                            // first super-block of the step
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 176
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[25:28], v73, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[29:32], v73, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[45:48], v74, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[49:52], v74, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
.Lk_gemv_q5k_bt_k512_step:
    // step s39 from bank 0; the next step's loads into bank 1
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    v_lshrrev_b32 v66, 4, v67
    v_add_u32 v67, vcc, v67, v66                // skewed: + 16 bytes per 256
    v_add_u32 v111, vcc, s55, v67   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_add_u32 s47, s39, 8
    s_cmp_lt_u32 s47, s48
    s_cselect_b32 s47, s47, s39                 // past the last: a dummy read
    v_add_u32 v66, vcc, s47, v2
    v_cmp_gt_u32 s[56:57], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[56:57]          // else read the step's first
    s_mul_i32 s49, s47, 176
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v116, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[120:123], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[124:127], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[128:131], v73, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[132:135], v73, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v117, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v118, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v119, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v136, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[140:143], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[144:147], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[148:151], v74, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[152:155], v74, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v137, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v138, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v139, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    s_waitcnt vmcnt(15)                     // bank 0 in
    v_cndmask_b32 v13, 0, v13, s[50:51]   // past K: d = dmin = 0
    v_cndmask_b32 v33, 0, v33, s[50:51]
    // sub-block j = 2m + 0
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_lshrrev_b32 v70, v5, v25
    v_lshrrev_b32 v71, v5, v26
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_lshrrev_b32 v70, v5, v45
    v_lshrrev_b32 v71, v5, v46
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_lshrrev_b32 v70, v5, v27
    v_lshrrev_b32 v71, v5, v28
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_lshrrev_b32 v70, v5, v47
    v_lshrrev_b32 v71, v5, v48
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v21
    v_and_b32 v66, 0x0f0f0f0f, v22
    v_lshrrev_b32 v70, v5, v29
    v_lshrrev_b32 v71, v5, v30
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v41
    v_and_b32 v66, 0x0f0f0f0f, v42
    v_lshrrev_b32 v70, v5, v49
    v_lshrrev_b32 v71, v5, v50
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:64
    ds_read_b128 v[57:60], v111 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:64
    ds_read_b128 v[57:60], v112 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:64
    ds_read_b128 v[57:60], v113 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v23
    v_and_b32 v66, 0x0f0f0f0f, v24
    v_lshrrev_b32 v70, v5, v31
    v_lshrrev_b32 v71, v5, v32
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v43
    v_and_b32 v66, 0x0f0f0f0f, v44
    v_lshrrev_b32 v70, v5, v51
    v_lshrrev_b32 v71, v5, v52
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:96
    ds_read_b128 v[57:60], v111 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:96
    ds_read_b128 v[57:60], v112 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:96
    ds_read_b128 v[57:60], v113 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v14, 0, 8
    v_bfe_u32 v66, v15, 0, 8
    v_bfe_u32 v70, v16, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v34, 0, 8
    v_bfe_u32 v66, v35, 0, 8
    v_bfe_u32 v70, v36, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    // sub-block j = 2m + 1
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v17
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v25
    v_lshrrev_b32 v71, v68, v26
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v37
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v45
    v_lshrrev_b32 v71, v68, v46
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v19
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v27
    v_lshrrev_b32 v71, v68, v28
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v39
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v47
    v_lshrrev_b32 v71, v68, v48
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v21
    v_lshrrev_b32 v66, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v29
    v_lshrrev_b32 v71, v68, v30
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v41
    v_lshrrev_b32 v66, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v49
    v_lshrrev_b32 v71, v68, v50
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:192
    ds_read_b128 v[57:60], v111 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:192
    ds_read_b128 v[57:60], v112 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:192
    ds_read_b128 v[57:60], v113 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v23
    v_lshrrev_b32 v66, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v31
    v_lshrrev_b32 v71, v68, v32
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v43
    v_lshrrev_b32 v66, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v51
    v_lshrrev_b32 v71, v68, v52
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:224
    ds_read_b128 v[57:60], v111 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:224
    ds_read_b128 v[57:60], v112 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:224
    ds_read_b128 v[57:60], v113 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v14, 8, 8
    v_bfe_u32 v66, v15, 8, 8
    v_bfe_u32 v70, v16, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v34, 8, 8
    v_bfe_u32 v66, v35, 8, 8
    v_bfe_u32 v70, v36, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc0 .Lk_gemv_q5k_bt_k512_done
    // step s39 from bank 1; the next step's loads into bank 0
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[56:57]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    v_lshrrev_b32 v66, 4, v67
    v_add_u32 v67, vcc, v67, v66                // skewed: + 16 bytes per 256
    v_add_u32 v111, vcc, s55, v67   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_add_u32 s47, s39, 8
    s_cmp_lt_u32 s47, s48
    s_cselect_b32 s47, s47, s39                 // past the last: a dummy read
    v_add_u32 v66, vcc, s47, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s47, 176
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[25:28], v73, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[29:32], v73, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[45:48], v74, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[49:52], v74, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    s_waitcnt vmcnt(15)                     // bank 1 in
    v_cndmask_b32 v116, 0, v116, s[56:57]   // past K: d = dmin = 0
    v_cndmask_b32 v136, 0, v136, s[56:57]
    // sub-block j = 2m + 0
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v120
    v_and_b32 v66, 0x0f0f0f0f, v121
    v_lshrrev_b32 v70, v5, v128
    v_lshrrev_b32 v71, v5, v129
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v140
    v_and_b32 v66, 0x0f0f0f0f, v141
    v_lshrrev_b32 v70, v5, v148
    v_lshrrev_b32 v71, v5, v149
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v122
    v_and_b32 v66, 0x0f0f0f0f, v123
    v_lshrrev_b32 v70, v5, v130
    v_lshrrev_b32 v71, v5, v131
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v142
    v_and_b32 v66, 0x0f0f0f0f, v143
    v_lshrrev_b32 v70, v5, v150
    v_lshrrev_b32 v71, v5, v151
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v124
    v_and_b32 v66, 0x0f0f0f0f, v125
    v_lshrrev_b32 v70, v5, v132
    v_lshrrev_b32 v71, v5, v133
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v144
    v_and_b32 v66, 0x0f0f0f0f, v145
    v_lshrrev_b32 v70, v5, v152
    v_lshrrev_b32 v71, v5, v153
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:64
    ds_read_b128 v[57:60], v111 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:64
    ds_read_b128 v[57:60], v112 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:64
    ds_read_b128 v[57:60], v113 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v126
    v_and_b32 v66, 0x0f0f0f0f, v127
    v_lshrrev_b32 v70, v5, v134
    v_lshrrev_b32 v71, v5, v135
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v146
    v_and_b32 v66, 0x0f0f0f0f, v147
    v_lshrrev_b32 v70, v5, v154
    v_lshrrev_b32 v71, v5, v155
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:96
    ds_read_b128 v[57:60], v111 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:96
    ds_read_b128 v[57:60], v112 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:96
    ds_read_b128 v[57:60], v113 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v117, 0, 8
    v_bfe_u32 v66, v118, 0, 8
    v_bfe_u32 v70, v119, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v116
    v_lshrrev_b32 v66, 16, v116
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v137, 0, 8
    v_bfe_u32 v66, v138, 0, 8
    v_bfe_u32 v70, v139, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v136
    v_lshrrev_b32 v66, 16, v136
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    // sub-block j = 2m + 1
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v120
    v_lshrrev_b32 v66, 4, v121
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v128
    v_lshrrev_b32 v71, v68, v129
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v140
    v_lshrrev_b32 v66, 4, v141
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v148
    v_lshrrev_b32 v71, v68, v149
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v122
    v_lshrrev_b32 v66, 4, v123
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v130
    v_lshrrev_b32 v71, v68, v131
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v142
    v_lshrrev_b32 v66, 4, v143
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v150
    v_lshrrev_b32 v71, v68, v151
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v124
    v_lshrrev_b32 v66, 4, v125
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v132
    v_lshrrev_b32 v71, v68, v133
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v144
    v_lshrrev_b32 v66, 4, v145
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v152
    v_lshrrev_b32 v71, v68, v153
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:192
    ds_read_b128 v[57:60], v111 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:192
    ds_read_b128 v[57:60], v112 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:192
    ds_read_b128 v[57:60], v113 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v126
    v_lshrrev_b32 v66, 4, v127
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v134
    v_lshrrev_b32 v71, v68, v135
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v146
    v_lshrrev_b32 v66, 4, v147
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v154
    v_lshrrev_b32 v71, v68, v155
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:224
    ds_read_b128 v[57:60], v111 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:224
    ds_read_b128 v[57:60], v112 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:224
    ds_read_b128 v[57:60], v113 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v117, 8, 8
    v_bfe_u32 v66, v118, 8, 8
    v_bfe_u32 v70, v119, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v116
    v_lshrrev_b32 v66, 16, v116
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v137, 8, 8
    v_bfe_u32 v66, v138, 8, 8
    v_bfe_u32 v70, v139, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v136
    v_lshrrev_b32 v66, 16, v136
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc0 .Lk_gemv_q5k_bt_k512_done
    s_branch .Lk_gemv_q5k_bt_k512_step
.Lk_gemv_q5k_bt_k512_done:
    s_waitcnt vmcnt(0)                          // the dummy reads
    ds_swizzle_b32 v72, v94 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v94, v94, v72
    ds_swizzle_b32 v72, v94 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v94, v94, v72
    ds_swizzle_b32 v72, v94 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v94, v94, v72
    ds_swizzle_b32 v72, v95 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v95, v95, v72
    ds_swizzle_b32 v72, v95 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v95, v95, v72
    ds_swizzle_b32 v72, v95 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v95, v95, v72
    ds_swizzle_b32 v72, v99 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v99, v99, v72
    ds_swizzle_b32 v72, v99 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v99, v99, v72
    ds_swizzle_b32 v72, v99 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v99, v99, v72
    ds_swizzle_b32 v72, v100 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v100, v100, v72
    ds_swizzle_b32 v72, v100 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v100, v100, v72
    ds_swizzle_b32 v72, v100 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v100, v100, v72
    ds_swizzle_b32 v72, v104 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v104, v104, v72
    ds_swizzle_b32 v72, v104 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v104, v104, v72
    ds_swizzle_b32 v72, v104 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v104, v104, v72
    ds_swizzle_b32 v72, v105 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v105, v105, v72
    ds_swizzle_b32 v72, v105 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v105, v105, v72
    ds_swizzle_b32 v72, v105 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v105, v105, v72
    ds_swizzle_b32 v72, v109 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v109, v109, v72
    ds_swizzle_b32 v72, v109 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v109, v109, v72
    ds_swizzle_b32 v72, v109 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v109, v109, v72
    ds_swizzle_b32 v72, v110 offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v110, v110, v72
    ds_swizzle_b32 v72, v110 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v110, v110, v72
    ds_swizzle_b32 v72, v110 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v110, v110, v72
    s_mov_b64 s[44:45], exec
    v_and_b32 v66, 7, v1
    v_cmp_eq_u32 vcc, 0, v66                    // the row's first lane stores
    s_and_b64 exec, exec, vcc
    s_cmp_le_u32 s53, 0
    s_cbranch_scc1 .Lk_gemv_q5k_bt_k512_st0
    s_add_u32 s47, s54, 0
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v94, 0, s47
    KST1 v95, 4, s47
.Lk_gemv_q5k_bt_k512_st0:
    s_cmp_le_u32 s53, 1
    s_cbranch_scc1 .Lk_gemv_q5k_bt_k512_st1
    s_add_u32 s47, s54, 1
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v99, 0, s47
    KST1 v100, 4, s47
.Lk_gemv_q5k_bt_k512_st1:
    s_cmp_le_u32 s53, 2
    s_cbranch_scc1 .Lk_gemv_q5k_bt_k512_st2
    s_add_u32 s47, s54, 2
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v104, 0, s47
    KST1 v105, 4, s47
.Lk_gemv_q5k_bt_k512_st2:
    s_cmp_le_u32 s53, 3
    s_cbranch_scc1 .Lk_gemv_q5k_bt_k512_st3
    s_add_u32 s47, s54, 3
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v109, 0, s47
    KST1 v110, 4, s47
.Lk_gemv_q5k_bt_k512_st3:
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q5k_bt_k512_grp
.Lk_gemv_q5k_bt_k256:
    v_mov_b32 v2, 0                             // one super-block (K = 256)
    v_mul_u32_u24 v9, 176, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_lshlrev_b32 v67, 8, v4
    v_add_u32 v10, vcc, v10, v67                // its x bytes in LDS
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q5k_bt_k256_grp:
    s_lshl_b32 s36, s46, 7                      // rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q5k_bt_end
    v_lshrrev_b32 v3, 5, v0
    v_mul_u32_u24 v3, 16, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's rows
    v_lshrrev_b32 v66, 2, v1
    v_add_u32 v3, vcc, v66, v3                  // the lane's row pair
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 8, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v94, 0
    v_mov_b32 v95, 0
    v_mov_b32 v99, 0
    v_mov_b32 v100, 0
    v_mov_b32 v104, 0
    v_mov_b32 v105, 0
    v_mov_b32 v109, 0
    v_mov_b32 v110, 0
    s_mov_b32 s39, 0                            // first super-block of the step
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 176
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[25:28], v73, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[29:32], v73, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[45:48], v74, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[49:52], v74, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
.Lk_gemv_q5k_bt_k256_step:
    // step s39 from bank 0; the next step's loads into bank 1
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    v_lshrrev_b32 v66, 4, v67
    v_add_u32 v67, vcc, v67, v66                // skewed: + 16 bytes per 256
    v_add_u32 v111, vcc, s55, v67   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_add_u32 s47, s39, 8
    s_cmp_lt_u32 s47, s48
    s_cselect_b32 s47, s47, s39                 // past the last: a dummy read
    v_add_u32 v66, vcc, s47, v2
    v_cmp_gt_u32 s[56:57], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[56:57]          // else read the step's first
    s_mul_i32 s49, s47, 176
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v116, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[120:123], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[124:127], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[128:131], v73, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[132:135], v73, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v117, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v118, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v119, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v136, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[140:143], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[144:147], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[148:151], v74, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[152:155], v74, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v137, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v138, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v139, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    s_waitcnt vmcnt(15)                     // bank 0 in
    v_cndmask_b32 v13, 0, v13, s[50:51]   // past K: d = dmin = 0
    v_cndmask_b32 v33, 0, v33, s[50:51]
    // sub-block j = 2m + 0
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_lshrrev_b32 v70, v5, v25
    v_lshrrev_b32 v71, v5, v26
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_lshrrev_b32 v70, v5, v45
    v_lshrrev_b32 v71, v5, v46
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_lshrrev_b32 v70, v5, v27
    v_lshrrev_b32 v71, v5, v28
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_lshrrev_b32 v70, v5, v47
    v_lshrrev_b32 v71, v5, v48
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v21
    v_and_b32 v66, 0x0f0f0f0f, v22
    v_lshrrev_b32 v70, v5, v29
    v_lshrrev_b32 v71, v5, v30
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v41
    v_and_b32 v66, 0x0f0f0f0f, v42
    v_lshrrev_b32 v70, v5, v49
    v_lshrrev_b32 v71, v5, v50
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:64
    ds_read_b128 v[57:60], v111 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:64
    ds_read_b128 v[57:60], v112 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:64
    ds_read_b128 v[57:60], v113 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v23
    v_and_b32 v66, 0x0f0f0f0f, v24
    v_lshrrev_b32 v70, v5, v31
    v_lshrrev_b32 v71, v5, v32
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v43
    v_and_b32 v66, 0x0f0f0f0f, v44
    v_lshrrev_b32 v70, v5, v51
    v_lshrrev_b32 v71, v5, v52
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:96
    ds_read_b128 v[57:60], v111 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:96
    ds_read_b128 v[57:60], v112 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:96
    ds_read_b128 v[57:60], v113 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v14, 0, 8
    v_bfe_u32 v66, v15, 0, 8
    v_bfe_u32 v70, v16, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v34, 0, 8
    v_bfe_u32 v66, v35, 0, 8
    v_bfe_u32 v70, v36, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    // sub-block j = 2m + 1
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v17
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v25
    v_lshrrev_b32 v71, v68, v26
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v37
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v45
    v_lshrrev_b32 v71, v68, v46
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v19
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v27
    v_lshrrev_b32 v71, v68, v28
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v39
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v47
    v_lshrrev_b32 v71, v68, v48
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v21
    v_lshrrev_b32 v66, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v29
    v_lshrrev_b32 v71, v68, v30
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v41
    v_lshrrev_b32 v66, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v49
    v_lshrrev_b32 v71, v68, v50
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:192
    ds_read_b128 v[57:60], v111 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:192
    ds_read_b128 v[57:60], v112 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:192
    ds_read_b128 v[57:60], v113 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v23
    v_lshrrev_b32 v66, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v31
    v_lshrrev_b32 v71, v68, v32
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v43
    v_lshrrev_b32 v66, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v51
    v_lshrrev_b32 v71, v68, v52
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:224
    ds_read_b128 v[57:60], v111 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:224
    ds_read_b128 v[57:60], v112 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:224
    ds_read_b128 v[57:60], v113 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v14, 8, 8
    v_bfe_u32 v66, v15, 8, 8
    v_bfe_u32 v70, v16, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v13
    v_lshrrev_b32 v66, 16, v13
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v34, 8, 8
    v_bfe_u32 v66, v35, 8, 8
    v_bfe_u32 v70, v36, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v33
    v_lshrrev_b32 v66, 16, v33
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc0 .Lk_gemv_q5k_bt_k256_done
    // step s39 from bank 1; the next step's loads into bank 0
    v_lshlrev_b32 v67, 8, v4
    v_cndmask_b32 v67, v67, v10, s[56:57]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v67, vcc, s49, v67                // x of the lane's super-block
    v_lshrrev_b32 v66, 4, v67
    v_add_u32 v67, vcc, v67, v66                // skewed: + 16 bytes per 256
    v_add_u32 v111, vcc, s55, v67   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_add_u32 s47, s39, 8
    s_cmp_lt_u32 s47, s48
    s_cselect_b32 s47, s47, s39                 // past the last: a dummy read
    v_add_u32 v66, vcc, s47, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s47, 176
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65
    buffer_load_dword v13, v73, s[4:7], 0 offen
    v_add_u32 v66, vcc, v73, v69
    buffer_load_dwordx4 v[17:20], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[21:24], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[25:28], v73, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[29:32], v73, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v73, v5
    buffer_load_ushort v14, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v15, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v16, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    v_add_u32 v74, vcc, v8, v65
    buffer_load_dword v33, v74, s[4:7], 0 offen
    v_add_u32 v66, vcc, v74, v69
    buffer_load_dwordx4 v[37:40], v66, s[4:7], 0 offen offset:48
    buffer_load_dwordx4 v[41:44], v66, s[4:7], 0 offen offset:64
    buffer_load_dwordx4 v[45:48], v74, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[49:52], v74, s[4:7], 0 offen offset:32
    v_add_u32 v66, vcc, v74, v5
    buffer_load_ushort v34, v66, s[4:7], 0 offen offset:4     // s[2m], s[2m+1]
    buffer_load_ushort v35, v66, s[4:7], 0 offen offset:8     // s[2m+4], s[2m+5]
    buffer_load_ushort v36, v66, s[4:7], 0 offen offset:0     // s[2m-4], s[2m-3]
    s_waitcnt vmcnt(15)                     // bank 1 in
    v_cndmask_b32 v116, 0, v116, s[56:57]   // past K: d = dmin = 0
    v_cndmask_b32 v136, 0, v136, s[56:57]
    // sub-block j = 2m + 0
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v120
    v_and_b32 v66, 0x0f0f0f0f, v121
    v_lshrrev_b32 v70, v5, v128
    v_lshrrev_b32 v71, v5, v129
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v140
    v_and_b32 v66, 0x0f0f0f0f, v141
    v_lshrrev_b32 v70, v5, v148
    v_lshrrev_b32 v71, v5, v149
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:0
    ds_read_b128 v[57:60], v67 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v122
    v_and_b32 v66, 0x0f0f0f0f, v123
    v_lshrrev_b32 v70, v5, v130
    v_lshrrev_b32 v71, v5, v131
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v142
    v_and_b32 v66, 0x0f0f0f0f, v143
    v_lshrrev_b32 v70, v5, v150
    v_lshrrev_b32 v71, v5, v151
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:32
    ds_read_b128 v[57:60], v67 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v124
    v_and_b32 v66, 0x0f0f0f0f, v125
    v_lshrrev_b32 v70, v5, v132
    v_lshrrev_b32 v71, v5, v133
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v144
    v_and_b32 v66, 0x0f0f0f0f, v145
    v_lshrrev_b32 v70, v5, v152
    v_lshrrev_b32 v71, v5, v153
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:64
    ds_read_b128 v[57:60], v67 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:64
    ds_read_b128 v[57:60], v111 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:64
    ds_read_b128 v[57:60], v112 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:64
    ds_read_b128 v[57:60], v113 offset:80
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v126
    v_and_b32 v66, 0x0f0f0f0f, v127
    v_lshrrev_b32 v70, v5, v134
    v_lshrrev_b32 v71, v5, v135
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v146
    v_and_b32 v66, 0x0f0f0f0f, v147
    v_lshrrev_b32 v70, v5, v154
    v_lshrrev_b32 v71, v5, v155
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:96
    ds_read_b128 v[57:60], v67 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:96
    ds_read_b128 v[57:60], v111 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:96
    ds_read_b128 v[57:60], v112 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:96
    ds_read_b128 v[57:60], v113 offset:112
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v117, 0, 8
    v_bfe_u32 v66, v118, 0, 8
    v_bfe_u32 v70, v119, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v116
    v_lshrrev_b32 v66, 16, v116
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v137, 0, 8
    v_bfe_u32 v66, v138, 0, 8
    v_bfe_u32 v70, v139, 0, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v136
    v_lshrrev_b32 v66, 16, v136
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    // sub-block j = 2m + 1
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v120
    v_lshrrev_b32 v66, 4, v121
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v128
    v_lshrrev_b32 v71, v68, v129
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v140
    v_lshrrev_b32 v66, 4, v141
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v148
    v_lshrrev_b32 v71, v68, v149
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:128
    ds_read_b128 v[57:60], v67 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v122
    v_lshrrev_b32 v66, 4, v123
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v130
    v_lshrrev_b32 v71, v68, v131
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v142
    v_lshrrev_b32 v66, 4, v143
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v150
    v_lshrrev_b32 v71, v68, v151
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:160
    ds_read_b128 v[57:60], v67 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v124
    v_lshrrev_b32 v66, 4, v125
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v132
    v_lshrrev_b32 v71, v68, v133
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v144
    v_lshrrev_b32 v66, 4, v145
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v152
    v_lshrrev_b32 v71, v68, v153
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:192
    ds_read_b128 v[57:60], v67 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:192
    ds_read_b128 v[57:60], v111 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:192
    ds_read_b128 v[57:60], v112 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:192
    ds_read_b128 v[57:60], v113 offset:208
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v126
    v_lshrrev_b32 v66, 4, v127
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v134
    v_lshrrev_b32 v71, v68, v135
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v146
    v_lshrrev_b32 v66, 4, v147
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, v68, v154
    v_lshrrev_b32 v71, v68, v155
    v_and_b32 v70, 0x01010101, v70
    v_and_b32 v71, 0x01010101, v71
    v_lshlrev_b32 v70, 4, v70
    v_lshlrev_b32 v71, 4, v71
    v_or_b32 v65, v65, v70
    v_or_b32 v66, v66, v71
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v67 offset:224
    ds_read_b128 v[57:60], v67 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:224
    ds_read_b128 v[57:60], v111 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:224
    ds_read_b128 v[57:60], v112 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:224
    ds_read_b128 v[57:60], v113 offset:240
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_u32 v65, v117, 8, 8
    v_bfe_u32 v66, v118, 8, 8
    v_bfe_u32 v70, v119, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v116
    v_lshrrev_b32 v66, 16, v116
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v62, v71, v65
    v_mul_f32 v63, v72, v66
    v_bfe_u32 v65, v137, 8, 8
    v_bfe_u32 v66, v138, 8, 8
    v_bfe_u32 v70, v139, 8, 8
    v_and_b32 v71, 63, v65
    v_and_b32 v72, 63, v66
    v_and_b32 v53, 15, v66
    v_lshrrev_b32 v70, 6, v70
    v_lshlrev_b32 v70, 4, v70
    v_or_b32 v53, v53, v70
    v_cndmask_b32 v71, v71, v53, s[34:35]
    v_lshrrev_b32 v53, 4, v66
    v_lshrrev_b32 v65, 6, v65
    v_lshlrev_b32 v65, 4, v65
    v_or_b32 v53, v53, v65
    v_cndmask_b32 v72, v72, v53, s[34:35]
    v_cvt_f32_u32 v71, v71
    v_cvt_f32_u32 v72, v72
    v_cvt_f32_f16 v65, v136
    v_lshrrev_b32 v66, 16, v136
    v_cvt_f32_f16 v66, v66
    v_mul_f32 v64, v71, v65
    v_mul_f32 v61, v72, v66
    v_mac_f32 v94, v62, v91
    v_mul_f32 v72, v63, v93
    v_sub_f32 v94, v94, v72
    v_mac_f32 v95, v64, v92
    v_mul_f32 v72, v61, v93
    v_sub_f32 v95, v95, v72
    v_mac_f32 v99, v62, v96
    v_mul_f32 v72, v63, v98
    v_sub_f32 v99, v99, v72
    v_mac_f32 v100, v64, v97
    v_mul_f32 v72, v61, v98
    v_sub_f32 v100, v100, v72
    v_mac_f32 v104, v62, v101
    v_mul_f32 v72, v63, v103
    v_sub_f32 v104, v104, v72
    v_mac_f32 v105, v64, v102
    v_mul_f32 v72, v61, v103
    v_sub_f32 v105, v105, v72
    v_mac_f32 v109, v62, v106
    v_mul_f32 v72, v63, v108
    v_sub_f32 v109, v109, v72
    v_mac_f32 v110, v64, v107
    v_mul_f32 v72, v61, v108
    v_sub_f32 v110, v110, v72
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc0 .Lk_gemv_q5k_bt_k256_done
    s_branch .Lk_gemv_q5k_bt_k256_step
.Lk_gemv_q5k_bt_k256_done:
    s_waitcnt vmcnt(0)                          // the dummy reads
    ds_swizzle_b32 v72, v94 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v94, v94, v72
    ds_swizzle_b32 v72, v94 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v94, v94, v72
    ds_swizzle_b32 v72, v95 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v95, v95, v72
    ds_swizzle_b32 v72, v95 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v95, v95, v72
    ds_swizzle_b32 v72, v99 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v99, v99, v72
    ds_swizzle_b32 v72, v99 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v99, v99, v72
    ds_swizzle_b32 v72, v100 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v100, v100, v72
    ds_swizzle_b32 v72, v100 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v100, v100, v72
    ds_swizzle_b32 v72, v104 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v104, v104, v72
    ds_swizzle_b32 v72, v104 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v104, v104, v72
    ds_swizzle_b32 v72, v105 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v105, v105, v72
    ds_swizzle_b32 v72, v105 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v105, v105, v72
    ds_swizzle_b32 v72, v109 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v109, v109, v72
    ds_swizzle_b32 v72, v109 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v109, v109, v72
    ds_swizzle_b32 v72, v110 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v110, v110, v72
    ds_swizzle_b32 v72, v110 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v110, v110, v72
    s_mov_b64 s[44:45], exec
    v_and_b32 v66, 3, v1
    v_cmp_eq_u32 vcc, 0, v66                    // the row's first lane stores
    s_and_b64 exec, exec, vcc
    s_cmp_le_u32 s53, 0
    s_cbranch_scc1 .Lk_gemv_q5k_bt_k256_st0
    s_add_u32 s47, s54, 0
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v94, 0, s47
    KST1 v95, 8, s47
.Lk_gemv_q5k_bt_k256_st0:
    s_cmp_le_u32 s53, 1
    s_cbranch_scc1 .Lk_gemv_q5k_bt_k256_st1
    s_add_u32 s47, s54, 1
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v99, 0, s47
    KST1 v100, 8, s47
.Lk_gemv_q5k_bt_k256_st1:
    s_cmp_le_u32 s53, 2
    s_cbranch_scc1 .Lk_gemv_q5k_bt_k256_st2
    s_add_u32 s47, s54, 2
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v104, 0, s47
    KST1 v105, 8, s47
.Lk_gemv_q5k_bt_k256_st2:
    s_cmp_le_u32 s53, 3
    s_cbranch_scc1 .Lk_gemv_q5k_bt_k256_st3
    s_add_u32 s47, s54, 3
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14                   // y of token t0 + t, first row
    KST1 v109, 0, s47
    KST1 v110, 8, s47
.Lk_gemv_q5k_bt_k256_st3:
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q5k_bt_k256_grp
.Lk_gemv_q5k_bt_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// k_gemv_q6k_bt: k_gemv_q6k_1w for a batch, 4 tokens and 256 threads per
// workgroup (groups of 16 rows, 128 with K = 256), x of token t at LDS t K 4
// (no skew), LDS 4 K * 4. T at +0xf8.
// @k k_gemv_q6k_bt vgpr=116 sgpr=64 lds=0 block=256
.p2align 8
k_gemv_q6k_bt:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_load_dwordx2 s[32:33], s[0:1], 0x20
    s_load_dword s38, s[0:1], 0x2c                // workgroups in the grid
    s_load_dword s52, s[0:1], 0xf8                // T
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    s_lshr_b32 s48, s31, 8                     // super-blocks per row
    v_and_b32 v1, 31, v0                        // lane
    v_lshrrev_b32 v2, 2, v1                     // its super-block in the step
    v_and_b32 v4, 3, v1                         // m
    v_lshrrev_b32 v66, 1, v4                    // h
    v_and_b32 v65, 1, v4                        // m & 1
    v_lshlrev_b32 v67, 3, v65                   // bit of its scales
    v_lshlrev_b32 v5, 6, v66
    v_lshlrev_b32 v70, 4, v65
    v_add_u32 v5, vcc, v5, v70                  // ql bytes 64h + 16(m & 1)
    v_lshlrev_b32 v6, 5, v66
    v_add_u32 v6, vcc, v6, v70
    v_add_u32 v6, vcc, 128, v6                  // qh bytes 128 + 32h + 16(m & 1)
    v_lshlrev_b32 v68, 3, v66
    v_add_u32 v68, vcc, 192, v68                // scales 192 + 8h
    v_lshlrev_b32 v32, 9, v66
    v_lshlrev_b32 v70, 6, v65
    v_add_u32 v32, vcc, v32, v70                // x bytes 4(128h + 16(m & 1))
    v_mul_u32_u24 v9, 210, v2                   // its super-block's bytes
    v_lshlrev_b32 v10, 10, v2
    v_add_u32 v10, vcc, v10, v32                // its x bytes in LDS
    s_lshl_b32 s40, s31, 2                      // K * 4
    s_mov_b32 s55, s40                          // token stride in LDS: K * 4
    s_lshl_b32 s54, s3, 2                       // first token t0
    s_sub_u32 s53, s52, s54
    s_min_u32 s53, s53, 4                     // tokens of this workgroup
    s_sub_u32 s43, s40, 16
    s_add_u32 s41, s54, 0
    s_sub_u32 s42, s52, 1
    s_min_u32 s41, s41, s42                     // past T: token T - 1
    s_mul_i32 s41, s41, s40                     // its x
    s_mul_i32 s45, s55, 0                      // its LDS
    s_mov_b32 s42, 0
.Lxb0_k_gemv_q6k_bt:
    v_lshlrev_b32 v36, 4, v0
    v_add_u32 v29, vcc, s42, v36
    v_add_u32 v30, vcc, 4096, v29               // 256 threads x 16 bytes apart
    v_add_u32 v31, vcc, 8192, v29
    v_add_u32 v37, vcc, 12288, v29
    v_min_u32 v29, s43, v29
    v_min_u32 v30, s43, v30
    v_min_u32 v31, s43, v31
    v_min_u32 v37, s43, v37
    buffer_load_dwordx4 v[13:16], v29, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[17:20], v30, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[21:24], v31, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[25:28], v37, s[8:11], s41 offen glc
    s_waitcnt vmcnt(0)
    v_add_u32 v29, vcc, s45, v29
    ds_write_b128 v29, v[13:16]
    v_add_u32 v30, vcc, s45, v30
    ds_write_b128 v30, v[17:20]
    v_add_u32 v31, vcc, s45, v31
    ds_write_b128 v31, v[21:24]
    v_add_u32 v37, vcc, s45, v37
    ds_write_b128 v37, v[25:28]
    s_add_u32 s42, s42, 16384
    s_cmp_lt_u32 s42, s40
    s_cbranch_scc1 .Lxb0_k_gemv_q6k_bt
    s_add_u32 s41, s54, 1
    s_sub_u32 s42, s52, 1
    s_min_u32 s41, s41, s42                     // past T: token T - 1
    s_mul_i32 s41, s41, s40                     // its x
    s_mul_i32 s45, s55, 1                      // its LDS
    s_mov_b32 s42, 0
.Lxb1_k_gemv_q6k_bt:
    v_lshlrev_b32 v36, 4, v0
    v_add_u32 v29, vcc, s42, v36
    v_add_u32 v30, vcc, 4096, v29               // 256 threads x 16 bytes apart
    v_add_u32 v31, vcc, 8192, v29
    v_add_u32 v37, vcc, 12288, v29
    v_min_u32 v29, s43, v29
    v_min_u32 v30, s43, v30
    v_min_u32 v31, s43, v31
    v_min_u32 v37, s43, v37
    buffer_load_dwordx4 v[13:16], v29, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[17:20], v30, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[21:24], v31, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[25:28], v37, s[8:11], s41 offen glc
    s_waitcnt vmcnt(0)
    v_add_u32 v29, vcc, s45, v29
    ds_write_b128 v29, v[13:16]
    v_add_u32 v30, vcc, s45, v30
    ds_write_b128 v30, v[17:20]
    v_add_u32 v31, vcc, s45, v31
    ds_write_b128 v31, v[21:24]
    v_add_u32 v37, vcc, s45, v37
    ds_write_b128 v37, v[25:28]
    s_add_u32 s42, s42, 16384
    s_cmp_lt_u32 s42, s40
    s_cbranch_scc1 .Lxb1_k_gemv_q6k_bt
    s_add_u32 s41, s54, 2
    s_sub_u32 s42, s52, 1
    s_min_u32 s41, s41, s42                     // past T: token T - 1
    s_mul_i32 s41, s41, s40                     // its x
    s_mul_i32 s45, s55, 2                      // its LDS
    s_mov_b32 s42, 0
.Lxb2_k_gemv_q6k_bt:
    v_lshlrev_b32 v36, 4, v0
    v_add_u32 v29, vcc, s42, v36
    v_add_u32 v30, vcc, 4096, v29               // 256 threads x 16 bytes apart
    v_add_u32 v31, vcc, 8192, v29
    v_add_u32 v37, vcc, 12288, v29
    v_min_u32 v29, s43, v29
    v_min_u32 v30, s43, v30
    v_min_u32 v31, s43, v31
    v_min_u32 v37, s43, v37
    buffer_load_dwordx4 v[13:16], v29, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[17:20], v30, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[21:24], v31, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[25:28], v37, s[8:11], s41 offen glc
    s_waitcnt vmcnt(0)
    v_add_u32 v29, vcc, s45, v29
    ds_write_b128 v29, v[13:16]
    v_add_u32 v30, vcc, s45, v30
    ds_write_b128 v30, v[17:20]
    v_add_u32 v31, vcc, s45, v31
    ds_write_b128 v31, v[21:24]
    v_add_u32 v37, vcc, s45, v37
    ds_write_b128 v37, v[25:28]
    s_add_u32 s42, s42, 16384
    s_cmp_lt_u32 s42, s40
    s_cbranch_scc1 .Lxb2_k_gemv_q6k_bt
    s_add_u32 s41, s54, 3
    s_sub_u32 s42, s52, 1
    s_min_u32 s41, s41, s42                     // past T: token T - 1
    s_mul_i32 s41, s41, s40                     // its x
    s_mul_i32 s45, s55, 3                      // its LDS
    s_mov_b32 s42, 0
.Lxb3_k_gemv_q6k_bt:
    v_lshlrev_b32 v36, 4, v0
    v_add_u32 v29, vcc, s42, v36
    v_add_u32 v30, vcc, 4096, v29               // 256 threads x 16 bytes apart
    v_add_u32 v31, vcc, 8192, v29
    v_add_u32 v37, vcc, 12288, v29
    v_min_u32 v29, s43, v29
    v_min_u32 v30, s43, v30
    v_min_u32 v31, s43, v31
    v_min_u32 v37, s43, v37
    buffer_load_dwordx4 v[13:16], v29, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[17:20], v30, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[21:24], v31, s[8:11], s41 offen glc
    buffer_load_dwordx4 v[25:28], v37, s[8:11], s41 offen glc
    s_waitcnt vmcnt(0)
    v_add_u32 v29, vcc, s45, v29
    ds_write_b128 v29, v[13:16]
    v_add_u32 v30, vcc, s45, v30
    ds_write_b128 v30, v[17:20]
    v_add_u32 v31, vcc, s45, v31
    ds_write_b128 v31, v[21:24]
    v_add_u32 v37, vcc, s45, v37
    ds_write_b128 v37, v[25:28]
    s_add_u32 s42, s42, 16384
    s_cmp_lt_u32 s42, s40
    s_cbranch_scc1 .Lxb3_k_gemv_q6k_bt
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s48, 1
    s_cbranch_scc1 .Lk_gemv_q6k_bt_n
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q6k_bt_w_grp:
    s_lshl_b32 s36, s46, 4                      // 16 rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q6k_bt_end
    v_lshrrev_b32 v3, 5, v0
    v_lshlrev_b32 v3, 1, v3
    v_add_u32 v3, vcc, s36, v3                  // this half-wave's 2 rows
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 1, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v94, 0
    v_mov_b32 v95, 0
    v_mov_b32 v99, 0
    v_mov_b32 v100, 0
    v_mov_b32 v104, 0
    v_mov_b32 v105, 0
    v_mov_b32 v109, 0
    v_mov_b32 v110, 0
    s_mov_b32 s39, 0                            // first super-block of the step
.Lk_gemv_q6k_bt_w_step:
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 210
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65         // super-block address
    buffer_load_ushort v13, v73, s[4:7], 0 offen offset:208
    v_and_b32 v66, -4, v73
    v_add_u32 v70, vcc, v66, v5
    buffer_load_dwordx4 v[17:20], v70, s[4:7], 0 offen
    buffer_load_dword v21, v70, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[22:25], v70, s[4:7], 0 offen offset:32
    buffer_load_dword v26, v70, s[4:7], 0 offen offset:48
    v_add_u32 v70, vcc, v66, v6
    buffer_load_dwordx4 v[27:30], v70, s[4:7], 0 offen
    buffer_load_dword v31, v70, s[4:7], 0 offen offset:16
    v_add_u32 v70, vcc, v66, v68
    buffer_load_dwordx3 v[14:16], v70, s[4:7], 0 offen
    v_add_u32 v74, vcc, v8, v65         // super-block address
    buffer_load_ushort v33, v74, s[4:7], 0 offen offset:208
    v_and_b32 v66, -4, v74
    v_add_u32 v70, vcc, v66, v5
    buffer_load_dwordx4 v[37:40], v70, s[4:7], 0 offen
    buffer_load_dword v41, v70, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[42:45], v70, s[4:7], 0 offen offset:32
    buffer_load_dword v46, v70, s[4:7], 0 offen offset:48
    v_add_u32 v70, vcc, v66, v6
    buffer_load_dwordx4 v[47:50], v70, s[4:7], 0 offen
    buffer_load_dword v51, v70, s[4:7], 0 offen offset:16
    v_add_u32 v70, vcc, v66, v68
    buffer_load_dwordx3 v[34:36], v70, s[4:7], 0 offen
    v_cndmask_b32 v69, v32, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v69, vcc, s49, v69                // x of the lane's values
    v_add_u32 v111, vcc, s55, v69   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_waitcnt vmcnt(0)
    v_alignbyte_b32 v17, v18, v17, v73
    v_alignbyte_b32 v18, v19, v18, v73
    v_alignbyte_b32 v19, v20, v19, v73
    v_alignbyte_b32 v20, v21, v20, v73
    v_alignbyte_b32 v22, v23, v22, v73
    v_alignbyte_b32 v23, v24, v23, v73
    v_alignbyte_b32 v24, v25, v24, v73
    v_alignbyte_b32 v25, v26, v25, v73
    v_alignbyte_b32 v27, v28, v27, v73
    v_alignbyte_b32 v28, v29, v28, v73
    v_alignbyte_b32 v29, v30, v29, v73
    v_alignbyte_b32 v30, v31, v30, v73
    v_alignbyte_b32 v14, v15, v14, v73
    v_alignbyte_b32 v15, v16, v15, v73
    v_cndmask_b32 v13, 0, v13, s[50:51]   // past K: d = 0
    v_cvt_f32_f16 v13, v13
    v_alignbyte_b32 v37, v38, v37, v74
    v_alignbyte_b32 v38, v39, v38, v74
    v_alignbyte_b32 v39, v40, v39, v74
    v_alignbyte_b32 v40, v41, v40, v74
    v_alignbyte_b32 v42, v43, v42, v74
    v_alignbyte_b32 v43, v44, v43, v74
    v_alignbyte_b32 v44, v45, v44, v74
    v_alignbyte_b32 v45, v46, v45, v74
    v_alignbyte_b32 v47, v48, v47, v74
    v_alignbyte_b32 v48, v49, v48, v74
    v_alignbyte_b32 v49, v50, v49, v74
    v_alignbyte_b32 v50, v51, v50, v74
    v_alignbyte_b32 v34, v35, v34, v74
    v_alignbyte_b32 v35, v36, v35, v74
    v_cndmask_b32 v33, 0, v33, s[50:51]   // past K: d = 0
    v_cvt_f32_f16 v33, v33
    // group j = 0: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_lshlrev_b32 v70, 4, v27
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_lshlrev_b32 v70, 4, v28
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_lshlrev_b32 v70, 4, v47
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_lshlrev_b32 v70, 4, v48
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:0
    ds_read_b128 v[57:60], v69 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_lshlrev_b32 v70, 4, v29
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_lshlrev_b32 v70, 4, v30
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_lshlrev_b32 v70, 4, v49
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_lshlrev_b32 v70, 4, v50
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:32
    ds_read_b128 v[57:60], v69 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_i32 v62, v14, v67, 8
    v_cvt_f32_i32 v62, v62
    v_mul_f32 v62, v62, v13
    v_bfe_i32 v64, v34, v67, 8
    v_cvt_f32_i32 v64, v64
    v_mul_f32 v64, v64, v33
    v_mac_f32 v91, -32.0, v93          // sum (q - 32) x
    v_mac_f32 v94, v62, v91
    v_mac_f32 v92, -32.0, v93
    v_mac_f32 v95, v64, v92
    v_mac_f32 v96, -32.0, v98          // sum (q - 32) x
    v_mac_f32 v99, v62, v96
    v_mac_f32 v97, -32.0, v98
    v_mac_f32 v100, v64, v97
    v_mac_f32 v101, -32.0, v103          // sum (q - 32) x
    v_mac_f32 v104, v62, v101
    v_mac_f32 v102, -32.0, v103
    v_mac_f32 v105, v64, v102
    v_mac_f32 v106, -32.0, v108          // sum (q - 32) x
    v_mac_f32 v109, v62, v106
    v_mac_f32 v107, -32.0, v108
    v_mac_f32 v110, v64, v107
    // group j = 1: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v22
    v_lshlrev_b32 v70, 2, v27
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v23
    v_lshlrev_b32 v70, 2, v28
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v42
    v_lshlrev_b32 v70, 2, v47
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v43
    v_lshlrev_b32 v70, 2, v48
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:128
    ds_read_b128 v[57:60], v69 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v24
    v_lshlrev_b32 v70, 2, v29
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v25
    v_lshlrev_b32 v70, 2, v30
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v44
    v_lshlrev_b32 v70, 2, v49
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v45
    v_lshlrev_b32 v70, 2, v50
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:160
    ds_read_b128 v[57:60], v69 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v62, v14, v70, 8
    v_cvt_f32_i32 v62, v62
    v_mul_f32 v62, v62, v13
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v64, v34, v70, 8
    v_cvt_f32_i32 v64, v64
    v_mul_f32 v64, v64, v33
    v_mac_f32 v91, -32.0, v93          // sum (q - 32) x
    v_mac_f32 v94, v62, v91
    v_mac_f32 v92, -32.0, v93
    v_mac_f32 v95, v64, v92
    v_mac_f32 v96, -32.0, v98          // sum (q - 32) x
    v_mac_f32 v99, v62, v96
    v_mac_f32 v97, -32.0, v98
    v_mac_f32 v100, v64, v97
    v_mac_f32 v101, -32.0, v103          // sum (q - 32) x
    v_mac_f32 v104, v62, v101
    v_mac_f32 v102, -32.0, v103
    v_mac_f32 v105, v64, v102
    v_mac_f32 v106, -32.0, v108          // sum (q - 32) x
    v_mac_f32 v109, v62, v106
    v_mac_f32 v107, -32.0, v108
    v_mac_f32 v110, v64, v107
    // group j = 2: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v17
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v27
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v28
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v37
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v47
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v48
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:256
    ds_read_b128 v[57:60], v69 offset:272
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:256
    ds_read_b128 v[57:60], v111 offset:272
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:256
    ds_read_b128 v[57:60], v112 offset:272
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:256
    ds_read_b128 v[57:60], v113 offset:272
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v19
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v29
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v30
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v39
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v49
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v50
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:288
    ds_read_b128 v[57:60], v69 offset:304
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:288
    ds_read_b128 v[57:60], v111 offset:304
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:288
    ds_read_b128 v[57:60], v112 offset:304
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:288
    ds_read_b128 v[57:60], v113 offset:304
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_i32 v62, v15, v67, 8
    v_cvt_f32_i32 v62, v62
    v_mul_f32 v62, v62, v13
    v_bfe_i32 v64, v35, v67, 8
    v_cvt_f32_i32 v64, v64
    v_mul_f32 v64, v64, v33
    v_mac_f32 v91, -32.0, v93          // sum (q - 32) x
    v_mac_f32 v94, v62, v91
    v_mac_f32 v92, -32.0, v93
    v_mac_f32 v95, v64, v92
    v_mac_f32 v96, -32.0, v98          // sum (q - 32) x
    v_mac_f32 v99, v62, v96
    v_mac_f32 v97, -32.0, v98
    v_mac_f32 v100, v64, v97
    v_mac_f32 v101, -32.0, v103          // sum (q - 32) x
    v_mac_f32 v104, v62, v101
    v_mac_f32 v102, -32.0, v103
    v_mac_f32 v105, v64, v102
    v_mac_f32 v106, -32.0, v108          // sum (q - 32) x
    v_mac_f32 v109, v62, v106
    v_mac_f32 v107, -32.0, v108
    v_mac_f32 v110, v64, v107
    // group j = 3: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v27
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v23
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v28
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v47
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v43
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v48
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:384
    ds_read_b128 v[57:60], v69 offset:400
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:384
    ds_read_b128 v[57:60], v111 offset:400
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:384
    ds_read_b128 v[57:60], v112 offset:400
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:384
    ds_read_b128 v[57:60], v113 offset:400
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v29
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v25
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v30
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v49
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v45
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v50
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:416
    ds_read_b128 v[57:60], v69 offset:432
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:416
    ds_read_b128 v[57:60], v111 offset:432
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:416
    ds_read_b128 v[57:60], v112 offset:432
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:416
    ds_read_b128 v[57:60], v113 offset:432
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v62, v15, v70, 8
    v_cvt_f32_i32 v62, v62
    v_mul_f32 v62, v62, v13
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v64, v35, v70, 8
    v_cvt_f32_i32 v64, v64
    v_mul_f32 v64, v64, v33
    v_mac_f32 v91, -32.0, v93          // sum (q - 32) x
    v_mac_f32 v94, v62, v91
    v_mac_f32 v92, -32.0, v93
    v_mac_f32 v95, v64, v92
    v_mac_f32 v96, -32.0, v98          // sum (q - 32) x
    v_mac_f32 v99, v62, v96
    v_mac_f32 v97, -32.0, v98
    v_mac_f32 v100, v64, v97
    v_mac_f32 v101, -32.0, v103          // sum (q - 32) x
    v_mac_f32 v104, v62, v101
    v_mac_f32 v102, -32.0, v103
    v_mac_f32 v105, v64, v102
    v_mac_f32 v106, -32.0, v108          // sum (q - 32) x
    v_mac_f32 v109, v62, v106
    v_mac_f32 v107, -32.0, v108
    v_mac_f32 v110, v64, v107
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc1 .Lk_gemv_q6k_bt_w_step
    HSUM32 v94, v72
    HSUM32 v95, v72
    HSUM32 v99, v72
    HSUM32 v100, v72
    HSUM32 v104, v72
    HSUM32 v105, v72
    HSUM32 v109, v72
    HSUM32 v110, v72
    s_mov_b64 s[44:45], exec
    v_cmp_eq_u32 vcc, 0, v1
    s_and_b64 exec, exec, vcc
    s_cmp_le_u32 s53, 0
    s_cbranch_scc1 .Lk_gemv_q6k_bt_w_st0
    s_add_u32 s47, s54, 0
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14
    KST1 v94, 0, s47
    KST1 v95, 1, s47
.Lk_gemv_q6k_bt_w_st0:
    s_cmp_le_u32 s53, 1
    s_cbranch_scc1 .Lk_gemv_q6k_bt_w_st1
    s_add_u32 s47, s54, 1
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14
    KST1 v99, 0, s47
    KST1 v100, 1, s47
.Lk_gemv_q6k_bt_w_st1:
    s_cmp_le_u32 s53, 2
    s_cbranch_scc1 .Lk_gemv_q6k_bt_w_st2
    s_add_u32 s47, s54, 2
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14
    KST1 v104, 0, s47
    KST1 v105, 1, s47
.Lk_gemv_q6k_bt_w_st2:
    s_cmp_le_u32 s53, 3
    s_cbranch_scc1 .Lk_gemv_q6k_bt_w_st3
    s_add_u32 s47, s54, 3
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14
    KST1 v109, 0, s47
    KST1 v110, 1, s47
.Lk_gemv_q6k_bt_w_st3:
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q6k_bt_w_grp
.Lk_gemv_q6k_bt_n:
    v_mov_b32 v2, 0                             // K = 256: one super-block,
    v_mov_b32 v9, 0                             // 4 lanes per row
    v_mov_b32 v10, v32
    s_mov_b32 s46, s2                           // row groups s2, s2 + N, ...
.Lk_gemv_q6k_bt_n_grp:
    s_lshl_b32 s36, s46, 7                      // 128 rows per group
    s_cmp_ge_u32 s36, s30
    s_cbranch_scc1 .Lk_gemv_q6k_bt_end
    v_lshrrev_b32 v3, 5, v0
    v_lshlrev_b32 v3, 4, v3
    v_add_u32 v3, vcc, s36, v3
    v_lshrrev_b32 v66, 2, v1
    v_add_u32 v3, vcc, v66, v3                  // rows v3 and v3 + 8
    s_sub_u32 s37, s30, 1                       // rows past M read row M - 1
    v_min_u32 v66, s37, v3
    v_mul_lo_u32 v7, v66, s32
    v_add_u32 v66, vcc, 8, v3
    v_min_u32 v66, s37, v66
    v_mul_lo_u32 v8, v66, s32
    v_mov_b32 v94, 0
    v_mov_b32 v95, 0
    v_mov_b32 v99, 0
    v_mov_b32 v100, 0
    v_mov_b32 v104, 0
    v_mov_b32 v105, 0
    v_mov_b32 v109, 0
    v_mov_b32 v110, 0
    s_mov_b32 s39, 0                            // first super-block of the step
.Lk_gemv_q6k_bt_n_step:
    v_add_u32 v66, vcc, s39, v2
    v_cmp_gt_u32 s[50:51], s48, v66             // lane's super-block < K / 256
    v_cndmask_b32 v65, 0, v9, s[50:51]          // else read the step's first
    s_mul_i32 s49, s39, 210
    v_add_u32 v65, vcc, s49, v65
    v_add_u32 v73, vcc, v7, v65         // super-block address
    buffer_load_ushort v13, v73, s[4:7], 0 offen offset:208
    v_and_b32 v66, -4, v73
    v_add_u32 v70, vcc, v66, v5
    buffer_load_dwordx4 v[17:20], v70, s[4:7], 0 offen
    buffer_load_dword v21, v70, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[22:25], v70, s[4:7], 0 offen offset:32
    buffer_load_dword v26, v70, s[4:7], 0 offen offset:48
    v_add_u32 v70, vcc, v66, v6
    buffer_load_dwordx4 v[27:30], v70, s[4:7], 0 offen
    buffer_load_dword v31, v70, s[4:7], 0 offen offset:16
    v_add_u32 v70, vcc, v66, v68
    buffer_load_dwordx3 v[14:16], v70, s[4:7], 0 offen
    v_add_u32 v74, vcc, v8, v65         // super-block address
    buffer_load_ushort v33, v74, s[4:7], 0 offen offset:208
    v_and_b32 v66, -4, v74
    v_add_u32 v70, vcc, v66, v5
    buffer_load_dwordx4 v[37:40], v70, s[4:7], 0 offen
    buffer_load_dword v41, v70, s[4:7], 0 offen offset:16
    buffer_load_dwordx4 v[42:45], v70, s[4:7], 0 offen offset:32
    buffer_load_dword v46, v70, s[4:7], 0 offen offset:48
    v_add_u32 v70, vcc, v66, v6
    buffer_load_dwordx4 v[47:50], v70, s[4:7], 0 offen
    buffer_load_dword v51, v70, s[4:7], 0 offen offset:16
    v_add_u32 v70, vcc, v66, v68
    buffer_load_dwordx3 v[34:36], v70, s[4:7], 0 offen
    v_cndmask_b32 v69, v32, v10, s[50:51]
    s_lshl_b32 s49, s39, 10
    v_add_u32 v69, vcc, s49, v69                // x of the lane's values
    v_add_u32 v111, vcc, s55, v69   // token 1
    v_add_u32 v112, vcc, s55, v111   // token 2
    v_add_u32 v113, vcc, s55, v112   // token 3
    s_waitcnt vmcnt(0)
    v_alignbyte_b32 v17, v18, v17, v73
    v_alignbyte_b32 v18, v19, v18, v73
    v_alignbyte_b32 v19, v20, v19, v73
    v_alignbyte_b32 v20, v21, v20, v73
    v_alignbyte_b32 v22, v23, v22, v73
    v_alignbyte_b32 v23, v24, v23, v73
    v_alignbyte_b32 v24, v25, v24, v73
    v_alignbyte_b32 v25, v26, v25, v73
    v_alignbyte_b32 v27, v28, v27, v73
    v_alignbyte_b32 v28, v29, v28, v73
    v_alignbyte_b32 v29, v30, v29, v73
    v_alignbyte_b32 v30, v31, v30, v73
    v_alignbyte_b32 v14, v15, v14, v73
    v_alignbyte_b32 v15, v16, v15, v73
    v_cndmask_b32 v13, 0, v13, s[50:51]   // past K: d = 0
    v_cvt_f32_f16 v13, v13
    v_alignbyte_b32 v37, v38, v37, v74
    v_alignbyte_b32 v38, v39, v38, v74
    v_alignbyte_b32 v39, v40, v39, v74
    v_alignbyte_b32 v40, v41, v40, v74
    v_alignbyte_b32 v42, v43, v42, v74
    v_alignbyte_b32 v43, v44, v43, v74
    v_alignbyte_b32 v44, v45, v44, v74
    v_alignbyte_b32 v45, v46, v45, v74
    v_alignbyte_b32 v47, v48, v47, v74
    v_alignbyte_b32 v48, v49, v48, v74
    v_alignbyte_b32 v49, v50, v49, v74
    v_alignbyte_b32 v50, v51, v50, v74
    v_alignbyte_b32 v34, v35, v34, v74
    v_alignbyte_b32 v35, v36, v35, v74
    v_cndmask_b32 v33, 0, v33, s[50:51]   // past K: d = 0
    v_cvt_f32_f16 v33, v33
    // group j = 0: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v17
    v_lshlrev_b32 v70, 4, v27
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v18
    v_lshlrev_b32 v70, 4, v28
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v37
    v_lshlrev_b32 v70, 4, v47
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v38
    v_lshlrev_b32 v70, 4, v48
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:0
    ds_read_b128 v[57:60], v69 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:0
    ds_read_b128 v[57:60], v111 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:0
    ds_read_b128 v[57:60], v112 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:0
    ds_read_b128 v[57:60], v113 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v19
    v_lshlrev_b32 v70, 4, v29
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v20
    v_lshlrev_b32 v70, 4, v30
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v39
    v_lshlrev_b32 v70, 4, v49
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v40
    v_lshlrev_b32 v70, 4, v50
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:32
    ds_read_b128 v[57:60], v69 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:32
    ds_read_b128 v[57:60], v111 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:32
    ds_read_b128 v[57:60], v112 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:32
    ds_read_b128 v[57:60], v113 offset:48
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_i32 v62, v14, v67, 8
    v_cvt_f32_i32 v62, v62
    v_mul_f32 v62, v62, v13
    v_bfe_i32 v64, v34, v67, 8
    v_cvt_f32_i32 v64, v64
    v_mul_f32 v64, v64, v33
    v_mac_f32 v91, -32.0, v93          // sum (q - 32) x
    v_mac_f32 v94, v62, v91
    v_mac_f32 v92, -32.0, v93
    v_mac_f32 v95, v64, v92
    v_mac_f32 v96, -32.0, v98          // sum (q - 32) x
    v_mac_f32 v99, v62, v96
    v_mac_f32 v97, -32.0, v98
    v_mac_f32 v100, v64, v97
    v_mac_f32 v101, -32.0, v103          // sum (q - 32) x
    v_mac_f32 v104, v62, v101
    v_mac_f32 v102, -32.0, v103
    v_mac_f32 v105, v64, v102
    v_mac_f32 v106, -32.0, v108          // sum (q - 32) x
    v_mac_f32 v109, v62, v106
    v_mac_f32 v107, -32.0, v108
    v_mac_f32 v110, v64, v107
    // group j = 1: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_and_b32 v65, 0x0f0f0f0f, v22
    v_lshlrev_b32 v70, 2, v27
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v23
    v_lshlrev_b32 v70, 2, v28
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v42
    v_lshlrev_b32 v70, 2, v47
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v43
    v_lshlrev_b32 v70, 2, v48
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:128
    ds_read_b128 v[57:60], v69 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:128
    ds_read_b128 v[57:60], v111 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:128
    ds_read_b128 v[57:60], v112 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:128
    ds_read_b128 v[57:60], v113 offset:144
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_and_b32 v65, 0x0f0f0f0f, v24
    v_lshlrev_b32 v70, 2, v29
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v25
    v_lshlrev_b32 v70, 2, v30
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_and_b32 v65, 0x0f0f0f0f, v44
    v_lshlrev_b32 v70, 2, v49
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_and_b32 v66, 0x0f0f0f0f, v45
    v_lshlrev_b32 v70, 2, v50
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:160
    ds_read_b128 v[57:60], v69 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:160
    ds_read_b128 v[57:60], v111 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:160
    ds_read_b128 v[57:60], v112 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:160
    ds_read_b128 v[57:60], v113 offset:176
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v62, v14, v70, 8
    v_cvt_f32_i32 v62, v62
    v_mul_f32 v62, v62, v13
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v64, v34, v70, 8
    v_cvt_f32_i32 v64, v64
    v_mul_f32 v64, v64, v33
    v_mac_f32 v91, -32.0, v93          // sum (q - 32) x
    v_mac_f32 v94, v62, v91
    v_mac_f32 v92, -32.0, v93
    v_mac_f32 v95, v64, v92
    v_mac_f32 v96, -32.0, v98          // sum (q - 32) x
    v_mac_f32 v99, v62, v96
    v_mac_f32 v97, -32.0, v98
    v_mac_f32 v100, v64, v97
    v_mac_f32 v101, -32.0, v103          // sum (q - 32) x
    v_mac_f32 v104, v62, v101
    v_mac_f32 v102, -32.0, v103
    v_mac_f32 v105, v64, v102
    v_mac_f32 v106, -32.0, v108          // sum (q - 32) x
    v_mac_f32 v109, v62, v106
    v_mac_f32 v107, -32.0, v108
    v_mac_f32 v110, v64, v107
    // group j = 2: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v17
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v27
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v18
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v28
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v37
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v47
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v38
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v48
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:256
    ds_read_b128 v[57:60], v69 offset:272
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:256
    ds_read_b128 v[57:60], v111 offset:272
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:256
    ds_read_b128 v[57:60], v112 offset:272
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:256
    ds_read_b128 v[57:60], v113 offset:272
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v19
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v29
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v20
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v30
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v39
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_and_b32 v70, 0x30303030, v49
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v40
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_and_b32 v70, 0x30303030, v50
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:288
    ds_read_b128 v[57:60], v69 offset:304
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:288
    ds_read_b128 v[57:60], v111 offset:304
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:288
    ds_read_b128 v[57:60], v112 offset:304
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:288
    ds_read_b128 v[57:60], v113 offset:304
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_bfe_i32 v62, v15, v67, 8
    v_cvt_f32_i32 v62, v62
    v_mul_f32 v62, v62, v13
    v_bfe_i32 v64, v35, v67, 8
    v_cvt_f32_i32 v64, v64
    v_mul_f32 v64, v64, v33
    v_mac_f32 v91, -32.0, v93          // sum (q - 32) x
    v_mac_f32 v94, v62, v91
    v_mac_f32 v92, -32.0, v93
    v_mac_f32 v95, v64, v92
    v_mac_f32 v96, -32.0, v98          // sum (q - 32) x
    v_mac_f32 v99, v62, v96
    v_mac_f32 v97, -32.0, v98
    v_mac_f32 v100, v64, v97
    v_mac_f32 v101, -32.0, v103          // sum (q - 32) x
    v_mac_f32 v104, v62, v101
    v_mac_f32 v102, -32.0, v103
    v_mac_f32 v105, v64, v102
    v_mac_f32 v106, -32.0, v108          // sum (q - 32) x
    v_mac_f32 v109, v62, v106
    v_mac_f32 v107, -32.0, v108
    v_mac_f32 v110, v64, v107
    // group j = 3: values 32j + 16(m & 1) .. +15 of half h
    v_mov_b32 v91, 0
    v_mov_b32 v92, 0
    v_mov_b32 v93, 0
    v_mov_b32 v96, 0
    v_mov_b32 v97, 0
    v_mov_b32 v98, 0
    v_mov_b32 v101, 0
    v_mov_b32 v102, 0
    v_mov_b32 v103, 0
    v_mov_b32 v106, 0
    v_mov_b32 v107, 0
    v_mov_b32 v108, 0
    v_lshrrev_b32 v65, 4, v22
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v27
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v23
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v28
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v42
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v47
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v43
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v48
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:384
    ds_read_b128 v[57:60], v69 offset:400
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:384
    ds_read_b128 v[57:60], v111 offset:400
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:384
    ds_read_b128 v[57:60], v112 offset:400
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:384
    ds_read_b128 v[57:60], v113 offset:400
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_lshrrev_b32 v65, 4, v24
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v29
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v25
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v30
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v75, v65
    v_cvt_f32_ubyte1 v76, v65
    v_cvt_f32_ubyte2 v77, v65
    v_cvt_f32_ubyte3 v78, v65
    v_cvt_f32_ubyte0 v79, v66
    v_cvt_f32_ubyte1 v80, v66
    v_cvt_f32_ubyte2 v81, v66
    v_cvt_f32_ubyte3 v82, v66
    v_lshrrev_b32 v65, 4, v44
    v_and_b32 v65, 0x0f0f0f0f, v65
    v_lshrrev_b32 v70, 2, v49
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v65, v65, v70
    v_lshrrev_b32 v66, 4, v45
    v_and_b32 v66, 0x0f0f0f0f, v66
    v_lshrrev_b32 v70, 2, v50
    v_and_b32 v70, 0x30303030, v70
    v_or_b32 v66, v66, v70
    v_cvt_f32_ubyte0 v83, v65
    v_cvt_f32_ubyte1 v84, v65
    v_cvt_f32_ubyte2 v85, v65
    v_cvt_f32_ubyte3 v86, v65
    v_cvt_f32_ubyte0 v87, v66
    v_cvt_f32_ubyte1 v88, v66
    v_cvt_f32_ubyte2 v89, v66
    v_cvt_f32_ubyte3 v90, v66
    ds_read_b128 v[53:56], v69 offset:416
    ds_read_b128 v[57:60], v69 offset:432
    s_waitcnt lgkmcnt(0)
    v_add_f32 v93, v93, v53
    v_add_f32 v93, v93, v54
    v_add_f32 v93, v93, v55
    v_add_f32 v93, v93, v56
    v_add_f32 v93, v93, v57
    v_add_f32 v93, v93, v58
    v_add_f32 v93, v93, v59
    v_add_f32 v93, v93, v60
    v_mac_f32 v91, v75, v53
    v_mac_f32 v91, v76, v54
    v_mac_f32 v91, v77, v55
    v_mac_f32 v91, v78, v56
    v_mac_f32 v91, v79, v57
    v_mac_f32 v91, v80, v58
    v_mac_f32 v91, v81, v59
    v_mac_f32 v91, v82, v60
    v_mac_f32 v92, v83, v53
    v_mac_f32 v92, v84, v54
    v_mac_f32 v92, v85, v55
    v_mac_f32 v92, v86, v56
    v_mac_f32 v92, v87, v57
    v_mac_f32 v92, v88, v58
    v_mac_f32 v92, v89, v59
    v_mac_f32 v92, v90, v60
    ds_read_b128 v[53:56], v111 offset:416
    ds_read_b128 v[57:60], v111 offset:432
    s_waitcnt lgkmcnt(0)
    v_add_f32 v98, v98, v53
    v_add_f32 v98, v98, v54
    v_add_f32 v98, v98, v55
    v_add_f32 v98, v98, v56
    v_add_f32 v98, v98, v57
    v_add_f32 v98, v98, v58
    v_add_f32 v98, v98, v59
    v_add_f32 v98, v98, v60
    v_mac_f32 v96, v75, v53
    v_mac_f32 v96, v76, v54
    v_mac_f32 v96, v77, v55
    v_mac_f32 v96, v78, v56
    v_mac_f32 v96, v79, v57
    v_mac_f32 v96, v80, v58
    v_mac_f32 v96, v81, v59
    v_mac_f32 v96, v82, v60
    v_mac_f32 v97, v83, v53
    v_mac_f32 v97, v84, v54
    v_mac_f32 v97, v85, v55
    v_mac_f32 v97, v86, v56
    v_mac_f32 v97, v87, v57
    v_mac_f32 v97, v88, v58
    v_mac_f32 v97, v89, v59
    v_mac_f32 v97, v90, v60
    ds_read_b128 v[53:56], v112 offset:416
    ds_read_b128 v[57:60], v112 offset:432
    s_waitcnt lgkmcnt(0)
    v_add_f32 v103, v103, v53
    v_add_f32 v103, v103, v54
    v_add_f32 v103, v103, v55
    v_add_f32 v103, v103, v56
    v_add_f32 v103, v103, v57
    v_add_f32 v103, v103, v58
    v_add_f32 v103, v103, v59
    v_add_f32 v103, v103, v60
    v_mac_f32 v101, v75, v53
    v_mac_f32 v101, v76, v54
    v_mac_f32 v101, v77, v55
    v_mac_f32 v101, v78, v56
    v_mac_f32 v101, v79, v57
    v_mac_f32 v101, v80, v58
    v_mac_f32 v101, v81, v59
    v_mac_f32 v101, v82, v60
    v_mac_f32 v102, v83, v53
    v_mac_f32 v102, v84, v54
    v_mac_f32 v102, v85, v55
    v_mac_f32 v102, v86, v56
    v_mac_f32 v102, v87, v57
    v_mac_f32 v102, v88, v58
    v_mac_f32 v102, v89, v59
    v_mac_f32 v102, v90, v60
    ds_read_b128 v[53:56], v113 offset:416
    ds_read_b128 v[57:60], v113 offset:432
    s_waitcnt lgkmcnt(0)
    v_add_f32 v108, v108, v53
    v_add_f32 v108, v108, v54
    v_add_f32 v108, v108, v55
    v_add_f32 v108, v108, v56
    v_add_f32 v108, v108, v57
    v_add_f32 v108, v108, v58
    v_add_f32 v108, v108, v59
    v_add_f32 v108, v108, v60
    v_mac_f32 v106, v75, v53
    v_mac_f32 v106, v76, v54
    v_mac_f32 v106, v77, v55
    v_mac_f32 v106, v78, v56
    v_mac_f32 v106, v79, v57
    v_mac_f32 v106, v80, v58
    v_mac_f32 v106, v81, v59
    v_mac_f32 v106, v82, v60
    v_mac_f32 v107, v83, v53
    v_mac_f32 v107, v84, v54
    v_mac_f32 v107, v85, v55
    v_mac_f32 v107, v86, v56
    v_mac_f32 v107, v87, v57
    v_mac_f32 v107, v88, v58
    v_mac_f32 v107, v89, v59
    v_mac_f32 v107, v90, v60
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v62, v15, v70, 8
    v_cvt_f32_i32 v62, v62
    v_mul_f32 v62, v62, v13
    v_add_u32 v70, vcc, 16, v67
    v_bfe_i32 v64, v35, v70, 8
    v_cvt_f32_i32 v64, v64
    v_mul_f32 v64, v64, v33
    v_mac_f32 v91, -32.0, v93          // sum (q - 32) x
    v_mac_f32 v94, v62, v91
    v_mac_f32 v92, -32.0, v93
    v_mac_f32 v95, v64, v92
    v_mac_f32 v96, -32.0, v98          // sum (q - 32) x
    v_mac_f32 v99, v62, v96
    v_mac_f32 v97, -32.0, v98
    v_mac_f32 v100, v64, v97
    v_mac_f32 v101, -32.0, v103          // sum (q - 32) x
    v_mac_f32 v104, v62, v101
    v_mac_f32 v102, -32.0, v103
    v_mac_f32 v105, v64, v102
    v_mac_f32 v106, -32.0, v108          // sum (q - 32) x
    v_mac_f32 v109, v62, v106
    v_mac_f32 v107, -32.0, v108
    v_mac_f32 v110, v64, v107
    s_add_u32 s39, s39, 8
    s_cmp_lt_u32 s39, s48
    s_cbranch_scc1 .Lk_gemv_q6k_bt_n_step
    ds_swizzle_b32 v72, v94 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v94, v94, v72
    ds_swizzle_b32 v72, v94 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v94, v94, v72
    ds_swizzle_b32 v72, v95 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v95, v95, v72
    ds_swizzle_b32 v72, v95 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v95, v95, v72
    ds_swizzle_b32 v72, v99 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v99, v99, v72
    ds_swizzle_b32 v72, v99 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v99, v99, v72
    ds_swizzle_b32 v72, v100 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v100, v100, v72
    ds_swizzle_b32 v72, v100 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v100, v100, v72
    ds_swizzle_b32 v72, v104 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v104, v104, v72
    ds_swizzle_b32 v72, v104 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v104, v104, v72
    ds_swizzle_b32 v72, v105 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v105, v105, v72
    ds_swizzle_b32 v72, v105 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v105, v105, v72
    ds_swizzle_b32 v72, v109 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v109, v109, v72
    ds_swizzle_b32 v72, v109 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v109, v109, v72
    ds_swizzle_b32 v72, v110 offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v110, v110, v72
    ds_swizzle_b32 v72, v110 offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 v110, v110, v72
    s_mov_b64 s[44:45], exec
    v_cmp_eq_u32 vcc, 0, v4                     // m = 0 stores the row
    s_and_b64 exec, exec, vcc
    s_cmp_le_u32 s53, 0
    s_cbranch_scc1 .Lk_gemv_q6k_bt_n_st0
    s_add_u32 s47, s54, 0
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14
    KST1 v94, 0, s47
    KST1 v95, 8, s47
.Lk_gemv_q6k_bt_n_st0:
    s_cmp_le_u32 s53, 1
    s_cbranch_scc1 .Lk_gemv_q6k_bt_n_st1
    s_add_u32 s47, s54, 1
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14
    KST1 v99, 0, s47
    KST1 v100, 8, s47
.Lk_gemv_q6k_bt_n_st1:
    s_cmp_le_u32 s53, 2
    s_cbranch_scc1 .Lk_gemv_q6k_bt_n_st2
    s_add_u32 s47, s54, 2
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14
    KST1 v104, 0, s47
    KST1 v105, 8, s47
.Lk_gemv_q6k_bt_n_st2:
    s_cmp_le_u32 s53, 3
    s_cbranch_scc1 .Lk_gemv_q6k_bt_n_st3
    s_add_u32 s47, s54, 3
    s_mul_i32 s36, s47, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14
    KST1 v109, 0, s47
    KST1 v110, 8, s47
.Lk_gemv_q6k_bt_n_st3:
    s_mov_b64 exec, s[44:45]
    s_add_u32 s46, s46, s38
    s_branch .Lk_gemv_q6k_bt_n_grp
.Lk_gemv_q6k_bt_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// <<< K45W
// @k k_gemv_q4k vgpr=52 sgpr=48 lds=0 block=32
KGEMV_GEN k_gemv_q4k, K45_LANE, Q4K_SB, 144, 0
// @k k_gemv_q5k vgpr=52 sgpr=48 lds=0 block=32
KGEMV_GEN k_gemv_q5k, K45_LANE, Q5K_SB, 176, 0
// @k k_gemv_q6k vgpr=52 sgpr=48 lds=0 block=32
KGEMV_GEN k_gemv_q6k, K6_LANE, Q6K_SB, 210, 0
// @k k_gemv_bf16 vgpr=52 sgpr=48 lds=0 block=32
KGEMV_GEN k_gemv_bf16, NOLANE, BF16_SB, 512, 1

// ----------------------------------------------------------------------------
// Elementwise (SASS VEC kernels): i = group_x * 32 + lane < n, token y:
//   k_swiglu:      out[y*n + i] = a[y*n + i] * silu(b[y*bs + i])
//   k_shared_gate: out[y*n + i] = a[y*n + i] * sigmoid(b[y*bs])
// grid = ((n + 31) / 32, tokens, 1), block = 32
// +0 a, +8 b, +0x10 out, +0x18 u32 n, +0x20 u32 bs (b's token stride)
.macro VEC_GATE name, silu
.p2align 8
\name:
    s_load_dwordx4 s[24:27], s[0:1], 0x0
    s_load_dwordx2 s[28:29], s[0:1], 0x10
    s_load_dword s30, s[0:1], 0x18
    s_load_dword s31, s[0:1], 0x20
    s_waitcnt lgkmcnt(0)
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    s_lshl_b32 s36, s2, 5
    v_add_u32 v1, vcc, s36, v0                  // i
    v_cmp_gt_u32 vcc, s30, v1
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .L\name\()_end
    s_mul_i32 s36, s3, s30
    v_add_u32 v2, vcc, s36, v1
    v_lshlrev_b32 v2, 2, v2
    s_mul_i32 s37, s3, s31
.if \silu
    v_add_u32 v3, vcc, s37, v1
.else
    v_mov_b32 v3, s37
.endif
    v_lshlrev_b32 v3, 2, v3
    buffer_load_dword v4, v2, s[4:7], 0 offen glc
    buffer_load_dword v5, v3, s[8:11], 0 offen glc
    s_waitcnt vmcnt(0)
.if \silu
    SILU v5, v6
.else
    SIGMOID v5
.endif
    v_mul_f32 v4, v4, v5
    buffer_store_dword v4, v2, s[12:15], 0 offen
.L\name\()_end:
    s_waitcnt vmcnt(0)
    s_endpgm
.endm

// @k k_swiglu vgpr=8 sgpr=40 lds=0 block=32
VEC_GATE k_swiglu, 1
// @k k_shared_gate vgpr=8 sgpr=40 lds=0 block=32
VEC_GATE k_shared_gate, 0

// ============================================================================
// Qwen4 Hyper-Connections, PLE block, IQ4_NL embedding, GDN output norm
// (SASS kernels of the same name in kernels/sm86/qwen35-moe/kernels_qwen4.asm)
// ============================================================================

// s[\d:\d+3] <- buffer from the 64-bit kernarg pointer pair s[\p:\p+1]
.macro BUF d0, d1, d2, d3, p0, p1
    s_mov_b32 \d0, \p0
    s_mov_b32 \d1, \p1
    MKV \d1, \d2, \d3
.endm

// \acc = sum of \acc over the 256-thread group; v3 = tid * 4; LDS [0, 1024)
.macro BSUM256 acc
    ds_write_b32 v3, \acc
    s_waitcnt lgkmcnt(0)
    s_barrier
    LDS_SUM_STEP 128, \acc
    LDS_SUM_STEP 64, \acc
    LDS_SUM_STEP 32, \acc
    LDS_SUM_STEP 16, \acc
    LDS_SUM_STEP 8, \acc
    LDS_SUM_STEP 4, \acc
    LDS_SUM_STEP 2, \acc
    LDS_SUM_STEP 1, \acc
    v_mov_b32 \acc, 0
    ds_read_b32 \acc, \acc
    s_waitcnt lgkmcnt(0)
    s_barrier
.endm

// ----------------------------------------------------------------------------
// k_hc_broadcast: dst[b, c, d] = src[b, d], c = 0..3
// grid = ((dim + 255) / 256, batch, 1), block = 256
// +0 src, +8 dst, +0x10 u32 dim
// @k k_hc_broadcast vgpr=8 sgpr=40 lds=0 block=256
.p2align 8
k_hc_broadcast:
    s_load_dwordx4 s[24:27], s[0:1], 0x0
    s_load_dword s28, s[0:1], 0x10
    s_waitcnt lgkmcnt(0)
    BUF s4, s5, s6, s7, s24, s25
    BUF s8, s9, s10, s11, s26, s27
    s_lshl_b32 s30, s2, 8
    v_add_u32 v1, vcc, s30, v0                  // d
    v_cmp_gt_u32 vcc, s28, v1
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lq4hb_end
    s_mul_i32 s30, s3, s28
    v_add_u32 v2, vcc, s30, v1
    v_lshlrev_b32 v2, 2, v2
    buffer_load_dword v4, v2, s[4:7], 0 offen glc
    s_lshl_b32 s31, s30, 2                      // b*4*dim
    v_add_u32 v3, vcc, s31, v1
    v_lshlrev_b32 v3, 2, v3
    s_lshl_b32 s32, s28, 2                      // dim bytes
    s_waitcnt vmcnt(0)
    buffer_store_dword v4, v3, s[8:11], 0 offen
    v_add_u32 v3, vcc, s32, v3
    buffer_store_dword v4, v3, s[8:11], 0 offen
    v_add_u32 v3, vcc, s32, v3
    buffer_store_dword v4, v3, s[8:11], 0 offen
    v_add_u32 v3, vcc, s32, v3
    buffer_store_dword v4, v3, s[8:11], 0 offen
.Lq4hb_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_hc_norm4: y[b, c, :] = x[b, c, :] * rsqrt(mean(x^2) + eps) * w[c, :]
// grid = (4, batch, 1), block = 256
// +0 x, +8 w ([4, dim]), +0x10 y, +0x18 u32 dim, +0x1c f32 eps, +0x20 f32 1/dim
// @k k_hc_norm4 vgpr=36 sgpr=48 lds=1024 block=256
.p2align 8
k_hc_norm4:
    s_load_dwordx8 s[24:31], s[0:1], 0x0        // x w y dim eps
    s_load_dword s32, s[0:1], 0x20
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    BUF s4, s5, s6, s7, s24, s25
    BUF s8, s9, s10, s11, s26, s27
    BUF s12, s13, s14, s15, s28, s29
    s_lshl_b32 s34, s3, 2
    s_add_u32 s34, s34, s2
    s_mul_i32 s34, s34, s30                     // (b*4 + c) * dim
    s_lshl_b32 s34, s34, 2
    s_mul_i32 s35, s2, s30
    s_lshl_b32 s35, s35, 2                      // w + c*dim*4
    v_lshlrev_b32 v3, 2, v0
    v_mov_b32 v5, 0
    v_mov_b32 v1, v0
.Lq4hn_sq:
    v_cmp_gt_u32 vcc, s30, v1
    s_and_saveexec_b64 s[36:37], vcc
    s_cbranch_execz .Lq4hn_sq_done
    v_lshlrev_b32 v2, 2, v1
    v_add_u32 v2, vcc, s34, v2
    buffer_load_dword v4, v2, s[4:7], 0 offen glc
    s_waitcnt vmcnt(0)
    v_mac_f32 v5, v4, v4
    v_add_u32 v1, vcc, 256, v1
    s_mov_b64 exec, s[36:37]
    s_branch .Lq4hn_sq
.Lq4hn_sq_done:
    s_mov_b64 exec, s[36:37]
    s_mov_b64 exec, -1
    BSUM256 v5
    v_mul_f32 v5, s32, v5
    v_add_f32 v5, s31, v5
    v_rsq_f32 v5, v5
    v_mov_b32 v1, v0
.Lq4hn_out:
    v_cmp_gt_u32 vcc, s30, v1
    s_and_saveexec_b64 s[36:37], vcc
    s_cbranch_execz .Lq4hn_end
    v_lshlrev_b32 v6, 2, v1
    v_add_u32 v2, vcc, s34, v6
    v_add_u32 v6, vcc, s35, v6
    buffer_load_dword v4, v2, s[4:7], 0 offen glc
    buffer_load_dword v7, v6, s[8:11], 0 offen
    s_waitcnt vmcnt(0)
    v_mul_f32 v4, v4, v5
    v_mul_f32 v4, v4, v7
    buffer_store_dword v4, v2, s[12:15], 0 offen
    v_add_u32 v1, vcc, 256, v1
    s_mov_b64 exec, s[36:37]
    s_branch .Lq4hn_out
.Lq4hn_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_hc_down_silu: lo[i] = silu(lo[i] * inv_hc), i < count
// grid = ((count + 255) / 256, 1, 1), block = 256
// +0 lo, +8 u32 count, +0xc f32 inv_hc
// @k k_hc_down_silu vgpr=8 sgpr=40 lds=0 block=256
.p2align 8
k_hc_down_silu:
    s_load_dwordx4 s[24:27], s[0:1], 0x0
    s_waitcnt lgkmcnt(0)
    BUF s4, s5, s6, s7, s24, s25
    s_lshl_b32 s30, s2, 8
    v_add_u32 v1, vcc, s30, v0
    v_cmp_gt_u32 vcc, s26, v1
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lq4hd_end
    v_lshlrev_b32 v2, 2, v1
    buffer_load_dword v4, v2, s[4:7], 0 offen glc
    s_waitcnt vmcnt(0)
    v_mul_f32 v4, s27, v4
    SILU v4, v5
    buffer_store_dword v4, v2, s[4:7], 0 offen
.Lq4hd_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_hc_gate_mean: out[b, d] = 0.25 * sum_c xn[b, c, d] * sigmoid(gr[b, c, d])
// grid = ((dim + 255) / 256, batch, 1), block = 256
// +0 xn, +8 gr, +0x10 out, +0x18 u32 dim
// @k k_hc_gate_mean vgpr=12 sgpr=40 lds=0 block=256
.p2align 8
k_hc_gate_mean:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_waitcnt lgkmcnt(0)
    BUF s4, s5, s6, s7, s24, s25
    BUF s8, s9, s10, s11, s26, s27
    BUF s12, s13, s14, s15, s28, s29
    s_lshl_b32 s32, s2, 8
    v_add_u32 v1, vcc, s32, v0
    v_cmp_gt_u32 vcc, s30, v1
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lq4gm_end
    s_mul_i32 s32, s3, s30
    s_lshl_b32 s33, s32, 2                      // b*4*dim
    v_add_u32 v2, vcc, s33, v1
    v_lshlrev_b32 v2, 2, v2
    s_lshl_b32 s34, s30, 2
    v_mov_b32 v8, 0
    s_mov_b32 s35, 4
.Lq4gm_c:
    buffer_load_dword v4, v2, s[4:7], 0 offen glc
    buffer_load_dword v5, v2, s[8:11], 0 offen glc
    s_waitcnt vmcnt(0)
    SIGMOID v5
    v_mac_f32 v8, v4, v5
    v_add_u32 v2, vcc, s34, v2
    s_sub_u32 s35, s35, 1
    s_cmp_lg_u32 s35, 0
    s_cbranch_scc1 .Lq4gm_c
    v_mul_f32 v8, 0.25, v8
    v_add_u32 v2, vcc, s32, v1
    v_lshlrev_b32 v2, 2, v2
    buffer_store_dword v8, v2, s[12:15], 0 offen
.Lq4gm_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_hc_write: R[b, c, d] += bo[b, d] * 2 * sigmoid(inj[b, c] * 0.25)
// grid = ((dim + 255) / 256, batch, 1), block = 256
// +0 R, +8 bo, +0x10 inj ([batch, 4]), +0x18 u32 dim
// @k k_hc_write vgpr=12 sgpr=40 lds=0 block=256
.p2align 8
k_hc_write:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_waitcnt lgkmcnt(0)
    BUF s4, s5, s6, s7, s24, s25
    BUF s8, s9, s10, s11, s26, s27
    BUF s12, s13, s14, s15, s28, s29
    s_lshl_b32 s32, s2, 8
    v_add_u32 v1, vcc, s32, v0
    v_cmp_gt_u32 vcc, s30, v1
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lq4hw_end
    s_mul_i32 s32, s3, s30
    v_add_u32 v2, vcc, s32, v1
    v_lshlrev_b32 v2, 2, v2
    buffer_load_dword v6, v2, s[8:11], 0 offen glc   // bo
    s_lshl_b32 s33, s32, 2
    v_add_u32 v2, vcc, s33, v1
    v_lshlrev_b32 v2, 2, v2                     // R[b, 0, d]
    s_lshl_b32 s34, s30, 2
    s_lshl_b32 s35, s3, 4                       // inj + b*16
    s_mov_b32 s36, 0
.Lq4hw_c:
    v_mov_b32 v3, s35
    buffer_load_dword v5, v3, s[12:15], 0 offen glc
    buffer_load_dword v4, v2, s[4:7], 0 offen glc
    s_waitcnt vmcnt(0)
    v_mul_f32 v5, 0.25, v5
    SIGMOID v5
    v_add_f32 v5, v5, v5
    v_mac_f32 v4, v6, v5
    buffer_store_dword v4, v2, s[4:7], 0 offen
    v_add_u32 v2, vcc, s34, v2
    s_add_u32 s35, s35, 4
    s_add_u32 s36, s36, 1
    s_cmp_lt_u32 s36, 4
    s_cbranch_scc1 .Lq4hw_c
.Lq4hw_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_ple_gate_bcast: per (b, c): s = key[b, c, :] . qry[b, c, :] * inv_sqrt_dim,
// g = sigmoid(sign(s) * sqrt(max(|s|, 1e-6))); gated[b, c, d] = val[b, d] * g
// grid = (4, batch, 1), block = 256
// +0 key, +8 qry, +0x10 val, +0x18 gated, +0x20 u32 dim, +0x24 f32 inv_sqrt_dim
// @k k_ple_gate_bcast vgpr=36 sgpr=56 lds=1024 block=256
.p2align 8
k_ple_gate_bcast:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_load_dwordx2 s[32:33], s[0:1], 0x20
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    BUF s4, s5, s6, s7, s24, s25
    BUF s8, s9, s10, s11, s26, s27
    BUF s12, s13, s14, s15, s28, s29
    BUF s16, s17, s18, s19, s30, s31
    s_lshl_b32 s34, s3, 2
    s_add_u32 s34, s34, s2
    s_mul_i32 s34, s34, s32
    s_lshl_b32 s34, s34, 2                      // (b*4 + c) * dim * 4
    s_mul_i32 s35, s3, s32
    s_lshl_b32 s35, s35, 2                      // val + b*dim*4
    v_lshlrev_b32 v3, 2, v0
    v_mov_b32 v5, 0
    v_mov_b32 v1, v0
.Lq4pg_dot:
    v_cmp_gt_u32 vcc, s32, v1
    s_and_saveexec_b64 s[36:37], vcc
    s_cbranch_execz .Lq4pg_dot_done
    v_lshlrev_b32 v2, 2, v1
    v_add_u32 v2, vcc, s34, v2
    buffer_load_dword v4, v2, s[4:7], 0 offen glc
    buffer_load_dword v6, v2, s[8:11], 0 offen glc
    s_waitcnt vmcnt(0)
    v_mac_f32 v5, v4, v6
    v_add_u32 v1, vcc, 256, v1
    s_mov_b64 exec, s[36:37]
    s_branch .Lq4pg_dot
.Lq4pg_dot_done:
    s_mov_b64 exec, -1
    BSUM256 v5
    v_mul_f32 v5, s33, v5
    v_mov_b32 v7, 0x358637bd                    // 1e-6
    v_max_f32 v6, |v5|, v7
    v_sqrt_f32 v6, v6
    s_mov_b32 s38, 0x7fffffff
    v_bfi_b32 v5, s38, v6, v5                   // sqrt(.) with the sign of s
    SIGMOID v5
    v_mov_b32 v1, v0
.Lq4pg_out:
    v_cmp_gt_u32 vcc, s32, v1
    s_and_saveexec_b64 s[36:37], vcc
    s_cbranch_execz .Lq4pg_end
    v_lshlrev_b32 v6, 2, v1
    v_add_u32 v2, vcc, s35, v6
    buffer_load_dword v4, v2, s[12:15], 0 offen glc
    v_add_u32 v2, vcc, s34, v6
    s_waitcnt vmcnt(0)
    v_mul_f32 v4, v4, v5
    buffer_store_dword v4, v2, s[16:19], 0 offen
    v_add_u32 v1, vcc, 256, v1
    s_mov_b64 exec, s[36:37]
    s_branch .Lq4pg_out
.Lq4pg_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_ple_conv_add: per channel ch, tokens in order:
//   conv = w0*h0 + w1*h3 + w2*h6 + w3*norm[b, ch]; R[b, ch] += gated[b, ch] +
//   silu(conv); history h0..h8 <- h1..h8, norm[b, ch]
// grid = ((hc_dim + 255) / 256, 1, 1), block = 256
// +0 R, +8 gated, +0x10 norm, +0x18 hist ([hc_dim, 9]), +0x20 kw ([hc_dim, 4] f16),
// +0x28 u32 hc_dim, +0x2c u32 batch
// @k k_ple_conv_add vgpr=40 sgpr=56 lds=0 block=256
.p2align 8
k_ple_conv_add:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_load_dwordx4 s[32:35], s[0:1], 0x20
    s_waitcnt lgkmcnt(0)
    BUF s4, s5, s6, s7, s24, s25
    BUF s8, s9, s10, s11, s26, s27
    BUF s12, s13, s14, s15, s28, s29
    BUF s16, s17, s18, s19, s30, s31
    BUF s20, s21, s22, s23, s32, s33
    s_lshl_b32 s36, s2, 8
    v_add_u32 v1, vcc, s36, v0                  // ch
    v_cmp_gt_u32 vcc, s34, v1
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lq4pc_end
    v_lshlrev_b32 v2, 3, v1
    buffer_load_dwordx2 v[30:31], v2, s[20:23], 0 offen
    v_mul_u32_u24 v2, 36, v1                    // hist byte offset
    buffer_load_dwordx4 v[20:23], v2, s[16:19], 0 offen glc
    buffer_load_dwordx4 v[24:27], v2, s[16:19], 0 offen offset:16 glc
    buffer_load_dword v28, v2, s[16:19], 0 offen offset:32 glc
    s_waitcnt vmcnt(0)
    v_cvt_f32_f16 v32, v30
    v_lshrrev_b32 v30, 16, v30
    v_cvt_f32_f16 v33, v30
    v_cvt_f32_f16 v34, v31
    v_lshrrev_b32 v31, 16, v31
    v_cvt_f32_f16 v35, v31
    v_lshlrev_b32 v3, 2, v1                     // [b, ch] byte offset
    s_lshl_b32 s37, s34, 2
    s_mov_b32 s38, 0
.Lq4pc_b:
    buffer_load_dword v29, v3, s[12:15], 0 offen glc   // norm = h9
    buffer_load_dword v5, v3, s[8:11], 0 offen glc     // gated
    buffer_load_dword v6, v3, s[4:7], 0 offen glc      // R
    s_waitcnt vmcnt(0)
    v_mul_f32 v7, v32, v20
    v_mac_f32 v7, v33, v23
    v_mac_f32 v7, v34, v26
    v_mac_f32 v7, v35, v29
    SILU v7, v8
    v_add_f32 v6, v6, v5
    v_add_f32 v6, v6, v7
    buffer_store_dword v6, v3, s[4:7], 0 offen
    v_mov_b32 v20, v21
    v_mov_b32 v21, v22
    v_mov_b32 v22, v23
    v_mov_b32 v23, v24
    v_mov_b32 v24, v25
    v_mov_b32 v25, v26
    v_mov_b32 v26, v27
    v_mov_b32 v27, v28
    v_mov_b32 v28, v29
    v_add_u32 v3, vcc, s37, v3
    s_add_u32 s38, s38, 1
    s_cmp_lt_u32 s38, s35
    s_cbranch_scc1 .Lq4pc_b
    buffer_store_dwordx4 v[20:23], v2, s[16:19], 0 offen
    buffer_store_dwordx4 v[24:27], v2, s[16:19], 0 offen offset:16
    buffer_store_dword v28, v2, s[16:19], 0 offen offset:32
.Lq4pc_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_vram_copy_128: dst[i] = src[i], 4 floats per thread
// grid = ((n + 1023) / 1024, 1, 1), block = 256
// +0 dst, +8 src, +0x10 u32 n (multiple of 4)
// @k k_vram_copy_128 vgpr=8 sgpr=40 lds=0 block=256
.p2align 8
k_vram_copy_128:
    s_load_dwordx4 s[24:27], s[0:1], 0x0
    s_load_dword s28, s[0:1], 0x10
    s_waitcnt lgkmcnt(0)
    BUF s4, s5, s6, s7, s24, s25
    BUF s8, s9, s10, s11, s26, s27
    s_lshl_b32 s30, s2, 8
    v_add_u32 v1, vcc, s30, v0
    v_lshlrev_b32 v1, 2, v1                     // first float
    v_cmp_gt_u32 vcc, s28, v1
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lq4vc_end
    v_lshlrev_b32 v1, 2, v1
    buffer_load_dwordx4 v[4:7], v1, s[8:11], 0 offen glc
    s_waitcnt vmcnt(0)
    buffer_store_dwordx4 v[4:7], v1, s[4:7], 0 offen
.Lq4vc_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_embed_iq4nl: y[b, :] = dequant(W[ids[b]]) (IQ4_NL, 18-byte blocks of 32)
// grid = (1, batch, 1), block = 64; thread t takes blocks t, t + 64, ...
// +0 w, +0x10 y, +0x18 ids (u32), +0x20 u64 K, +0x28 u64 row bytes
// @k k_embed_iq4nl vgpr=48 sgpr=64 lds=0 block=64
.p2align 8
k_embed_iq4nl:
    s_load_dwordx8 s[24:31], s[0:1], 0x0        // w - y ids
    s_load_dwordx4 s[32:35], s[0:1], 0x20       // K, row
    s_waitcnt lgkmcnt(0)
    BUF s4, s5, s6, s7, s24, s25
    BUF s12, s13, s14, s15, s28, s29
    BUF s16, s17, s18, s19, s30, s31
    TABLE_DESC 52, 53, 54, 55, kvalues_iq4nl
    s_lshl_b32 s36, s3, 2
    v_mov_b32 v1, s36
    buffer_load_dword v1, v1, s[16:19], 0 offen glc
    s_waitcnt vmcnt(0)
    v_readfirstlane_b32 s36, v1
    s_mul_i32 s36, s36, s34                     // row base
    s_mul_i32 s37, s3, s32
    s_lshl_b32 s37, s37, 2                      // y + b*K*4
    s_lshr_b32 s38, s32, 5                      // blocks per row
    v_mov_b32 v40, v0                           // block
.Lq4ei_blk:
    v_cmp_gt_u32 vcc, s38, v40
    s_and_saveexec_b64 s[40:41], vcc
    s_cbranch_execz .Lq4ei_end
    v_mul_u32_u24 v41, 18, v40
    v_add_u32 v41, vcc, s36, v41
    buffer_load_ushort v42, v41, s[4:7], 0 offen
    v_add_u32 v43, vcc, 2, v41
    LOAD8U v43, v10, v11
    v_add_u32 v43, vcc, 10, v41
    LOAD8U v43, v12, v13
    v_cvt_f32_f16 v42, v42
    v_lshlrev_b32 v44, 7, v40
    v_add_u32 v44, vcc, s37, v44                // y offset of the block
    s_mov_b32 s42, 0
.Lq4ei_q:
    s_cmp_eq_u32 s42, 0
    s_cbranch_scc0 .Lq4ei_q1
    v_mov_b32 v14, v10
    s_branch .Lq4ei_go
.Lq4ei_q1:
    s_cmp_eq_u32 s42, 1
    s_cbranch_scc0 .Lq4ei_q2
    v_mov_b32 v14, v11
    s_branch .Lq4ei_go
.Lq4ei_q2:
    s_cmp_eq_u32 s42, 2
    s_cbranch_scc0 .Lq4ei_q3
    v_mov_b32 v14, v12
    s_branch .Lq4ei_go
.Lq4ei_q3:
    v_mov_b32 v14, v13
.Lq4ei_go:
.irp t, 0, 1, 2, 3
    v_bfe_u32 v15, v14, 8 * \t, 4
    buffer_load_sbyte v16, v15, s[52:55], 0 offen
    v_bfe_u32 v15, v14, 8 * \t + 4, 4
    buffer_load_sbyte v17, v15, s[52:55], 0 offen
    s_waitcnt vmcnt(0)
    v_cvt_f32_i32 v16, v16
    v_cvt_f32_i32 v17, v17
    v_mul_f32 v16, v16, v42
    v_mul_f32 v17, v17, v42
    buffer_store_dword v16, v44, s[12:15], 0 offen offset:4 * \t
    buffer_store_dword v17, v44, s[12:15], 0 offen offset:64 + 4 * \t
.endr
    v_add_u32 v44, vcc, 16, v44
    s_add_u32 s42, s42, 1
    s_cmp_lt_u32 s42, 4
    s_cbranch_scc1 .Lq4ei_q
    v_add_u32 v40, vcc, 64, v40
    s_mov_b64 exec, s[40:41]
    s_branch .Lq4ei_blk
.Lq4ei_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_rmsnorm_sigmoid_heads: per 128-wide head, y = x * rsqrt(mean(x^2) + eps)
// * w * sigmoid(z)  (Qwen4 GDN output norm)
// grid = (hvalue, T, 1), block = 128
// +0 sout, +8 w (128 f32), +0x10 sz, +0x18 snorm, +0x20 u32 valuewidth, +0x24 f32 eps
// @k k_rmsnorm_sigmoid_heads vgpr=72 sgpr=64 lds=16 block=128
.p2align 8
k_rmsnorm_sigmoid_heads:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_load_dwordx2 s[32:33], s[0:1], 0x20
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    BUF s4, s5, s6, s7, s24, s25
    BUF s8, s9, s10, s11, s26, s27
    BUF s12, s13, s14, s15, s28, s29
    BUF s16, s17, s18, s19, s30, s31
    s_mul_i32 s34, s3, s32
    s_lshl_b32 s35, s2, 7
    s_add_u32 s34, s34, s35
    v_add_u32 v1, vcc, s34, v0
    v_lshlrev_b32 v1, 2, v1
    v_lshlrev_b32 v2, 2, v0
    buffer_load_dword v4, v1, s[4:7], 0 offen glc
    buffer_load_dword v5, v2, s[8:11], 0 offen
    buffer_load_dword v6, v1, s[12:15], 0 offen glc
    s_waitcnt vmcnt(0)
    v_mul_f32 v7, v4, v4
    BSUM128 v7, v8
    v_mul_f32 v7, 0x3c000000, v7                // / 128
    v_add_f32 v7, s33, v7
    v_rsq_f32 v7, v7
    SIGMOID v6
    v_mul_f32 v4, v4, v7
    v_mul_f32 v4, v4, v5
    v_mul_f32 v4, v4, v6
    buffer_store_dword v4, v1, s[16:19], 0 offen
    s_waitcnt vmcnt(0)
    s_endpgm

// >>> Q8SK (generated by tools/gen_q8sk.py: edit that, not this)
// k_gemv_q8_sk: y[b*M + r] (+)= W[r] . x[b] for Q8_0 with few rows (flags
// bit0: add). The 128 threads of a workgroup split K: thread t takes the
// half-blocks (16 values each) t + 128 i, i < nh = K / 2048 (neighbouring
// threads read neighbouring bytes), keeps their x (copied to LDS once per
// workgroup) in registers for all its rows, and reads 2 rows at once
// (A = r, B = r + N).
// Q8_0 blocks are 34 bytes: the quants are read from the dword below and
// shifted with v_alignbyte. Sums meet in LDS; thread 0 stores.
// K = 2048, 4096 or 8192. grid = (N, batch, 1), block = 128
// +0 w, +8 x, +0x10 y, +0x18 u32 M, +0x1c u32 K, +0x20 u32 row_stride,
// +0x24 u32 flags, +0x2c u32 N (launch_ex). LDS K*4 + 32 (sized by launch_ex)
// v2.. quant bytes, v6.. d bytes of the thread's half-blocks, v10-73 x,
// rows A/B: quants v74-93/v98-117, d v94-97/v118-121, sums v122/v123
// @k k_gemv_q8_sk vgpr=128 sgpr=56 lds=64 block=128
.p2align 8
k_gemv_q8_sk:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_load_dwordx2 s[32:33], s[0:1], 0x20
    s_load_dword s38, s[0:1], 0x2c
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    s_sub_u32 s37, s30, 1
    s_cmp_eq_u32 s31, 2048
    s_cbranch_scc1 .Lq8sk1
    s_cmp_eq_u32 s31, 4096
    s_cbranch_scc1 .Lq8sk2
    s_branch .Lq8sk4
.Lq8sk1:
    v_add_u32 v127, vcc, 0, v0           // half-block t + 128 i
    v_lshrrev_b32 v126, 1, v127                 // its block
    v_mul_u32_u24 v6, 34, v126             // d bytes
    v_and_b32 v125, 1, v127
    v_lshlrev_b32 v125, 4, v125
    v_add_u32 v125, vcc, v125, v6
    v_add_u32 v125, vcc, 2, v125                // its 16 quants
    v_and_b32 v2, -4, v125                 // from the dword below
    s_lshl_b32 s40, s31, 2                      // K * 4
    s_mul_i32 s41, s3, s40                      // x of the batch row
    v_lshlrev_b32 v127, 4, v0
    buffer_load_dwordx4 v[10:13], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[14:17], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    buffer_load_dwordx4 v[18:21], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[22:25], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    v_lshlrev_b32 v127, 4, v0
    s_waitcnt vmcnt(0)
    ds_write_b128 v127, v[10:13] offset:0
    ds_write_b128 v127, v[14:17] offset:2048
    ds_write_b128 v127, v[18:21] offset:4096
    ds_write_b128 v127, v[22:25] offset:6144
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_lshlrev_b32 v127, 6, v0                   // x bytes of half-block t in LDS
    ds_read_b128 v[10:13], v127 offset:0
    ds_read_b128 v[14:17], v127 offset:16
    ds_read_b128 v[18:21], v127 offset:32
    ds_read_b128 v[22:25], v127 offset:48
    s_waitcnt lgkmcnt(0)
    s_mov_b32 s46, s2                           // rows s2, s2 + N (A, B), then + 2N
.Lq8sk1_row:
    s_cmp_ge_u32 s46, s30
    s_cbranch_scc1 .Lq8sk_end
    s_add_u32 s47, s46, s38
    s_min_u32 s36, s47, s37                     // B past M reads row M - 1
    s_mul_i32 s44, s46, s32
    s_mul_i32 s45, s36, s32
    v_mov_b32 v123, 0                           // B stays 0 past M
    buffer_load_dwordx4 v[74:77], v2, s[4:7], s44 offen
    buffer_load_dword v78, v2, s[4:7], s44 offen offset:16
    buffer_load_ushort v94, v6, s[4:7], s44 offen
    s_cmp_ge_u32 s47, s30
    s_cbranch_scc1 .Lq8sk1_noB_ld
    buffer_load_dwordx4 v[98:101], v2, s[4:7], s45 offen
    buffer_load_dword v102, v2, s[4:7], s45 offen offset:16
    buffer_load_ushort v118, v6, s[4:7], s45 offen
.Lq8sk1_noB_ld:
    s_waitcnt vmcnt(0)
    v_mov_b32 v122, 0
    v_add_u32 v127, vcc, 2, v6           // low bits: the quants' shift
    v_alignbyte_b32 v74, v75, v74, v127
    v_alignbyte_b32 v75, v76, v75, v127
    v_alignbyte_b32 v76, v77, v76, v127
    v_alignbyte_b32 v77, v78, v77, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v74, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v10
    v_bfe_i32 v125, v74, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v11
    v_bfe_i32 v125, v74, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v12
    v_bfe_i32 v125, v74, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v13
    v_bfe_i32 v125, v75, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v14
    v_bfe_i32 v125, v75, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v15
    v_bfe_i32 v125, v75, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v16
    v_bfe_i32 v125, v75, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v17
    v_bfe_i32 v125, v76, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v18
    v_bfe_i32 v125, v76, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v19
    v_bfe_i32 v125, v76, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v20
    v_bfe_i32 v125, v76, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v21
    v_bfe_i32 v125, v77, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v22
    v_bfe_i32 v125, v77, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v23
    v_bfe_i32 v125, v77, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v24
    v_bfe_i32 v125, v77, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v25
    v_cvt_f32_f16 v125, v94
    v_mac_f32 v122, v125, v124
    s_cmp_ge_u32 s47, s30
    s_cbranch_scc1 .Lq8sk1_noB
    v_mov_b32 v123, 0
    v_add_u32 v127, vcc, 2, v6           // low bits: the quants' shift
    v_alignbyte_b32 v98, v99, v98, v127
    v_alignbyte_b32 v99, v100, v99, v127
    v_alignbyte_b32 v100, v101, v100, v127
    v_alignbyte_b32 v101, v102, v101, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v98, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v10
    v_bfe_i32 v125, v98, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v11
    v_bfe_i32 v125, v98, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v12
    v_bfe_i32 v125, v98, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v13
    v_bfe_i32 v125, v99, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v14
    v_bfe_i32 v125, v99, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v15
    v_bfe_i32 v125, v99, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v16
    v_bfe_i32 v125, v99, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v17
    v_bfe_i32 v125, v100, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v18
    v_bfe_i32 v125, v100, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v19
    v_bfe_i32 v125, v100, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v20
    v_bfe_i32 v125, v100, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v21
    v_bfe_i32 v125, v101, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v22
    v_bfe_i32 v125, v101, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v23
    v_bfe_i32 v125, v101, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v24
    v_bfe_i32 v125, v101, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v25
    v_cvt_f32_f16 v125, v118
    v_mac_f32 v123, v125, v124
.Lq8sk1_noB:
    HSUM32 v122, v127
    HSUM32 v123, v127
    v_and_b32 v127, 31, v0
    v_cmp_eq_u32 vcc, 0, v127
    s_and_saveexec_b64 s[42:43], vcc
    v_lshrrev_b32 v126, 5, v0
    v_lshlrev_b32 v126, 3, v126
    v_add_u32 v126, vcc, s40, v126              // half-wave h: LDS K*4 + 8h (A, B)
    ds_write2_b32 v126, v122, v123 offset1:1
    s_mov_b64 exec, s[42:43]
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_cmp_eq_u32 vcc, 0, v0
    s_and_saveexec_b64 s[42:43], vcc
    s_cbranch_execz .Lq8sk1_next
    v_mov_b32 v126, s40
    ds_read_b128 v[74:77], v126
    ds_read_b128 v[78:81], v126 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v74, v74, v76
    v_add_f32 v78, v78, v80
    v_add_f32 v74, v74, v78                     // A
    v_add_f32 v75, v75, v77
    v_add_f32 v79, v79, v81
    v_add_f32 v75, v75, v79                     // B
    s_mul_i32 s36, s3, s30
    s_add_u32 s36, s36, s46
    s_lshl_b32 s36, s36, 2                      // y bytes of row A
    s_lshl_b32 s39, s38, 2                      // B: N rows on
    s_bitcmp1_b32 s33, 0
    s_cbranch_scc0 .Lq8sk1_stA
    v_mov_b32 v126, 0
    buffer_load_dword v125, v126, s[12:15], s36 offen glc
    s_waitcnt vmcnt(0)
    v_add_f32 v74, v74, v125
.Lq8sk1_stA:
    v_mov_b32 v126, 0
    buffer_store_dword v74, v126, s[12:15], s36 offen
    s_cmp_ge_u32 s47, s30
    s_cbranch_scc1 .Lq8sk1_next
    s_add_u32 s36, s36, s39
    s_bitcmp1_b32 s33, 0
    s_cbranch_scc0 .Lq8sk1_stB
    v_mov_b32 v126, 0
    buffer_load_dword v125, v126, s[12:15], s36 offen glc
    s_waitcnt vmcnt(0)
    v_add_f32 v75, v75, v125
.Lq8sk1_stB:
    v_mov_b32 v126, 0
    buffer_store_dword v75, v126, s[12:15], s36 offen
.Lq8sk1_next:
    s_mov_b64 exec, s[42:43]
    s_barrier                                   // LDS free again
    s_lshl_b32 s36, s38, 1
    s_add_u32 s46, s46, s36
    s_branch .Lq8sk1_row
.Lq8sk2:
    v_add_u32 v127, vcc, 0, v0           // half-block t + 128 i
    v_lshrrev_b32 v126, 1, v127                 // its block
    v_mul_u32_u24 v6, 34, v126             // d bytes
    v_and_b32 v125, 1, v127
    v_lshlrev_b32 v125, 4, v125
    v_add_u32 v125, vcc, v125, v6
    v_add_u32 v125, vcc, 2, v125                // its 16 quants
    v_and_b32 v2, -4, v125                 // from the dword below
    v_add_u32 v127, vcc, 128, v0           // half-block t + 128 i
    v_lshrrev_b32 v126, 1, v127                 // its block
    v_mul_u32_u24 v7, 34, v126             // d bytes
    v_and_b32 v125, 1, v127
    v_lshlrev_b32 v125, 4, v125
    v_add_u32 v125, vcc, v125, v7
    v_add_u32 v125, vcc, 2, v125                // its 16 quants
    v_and_b32 v3, -4, v125                 // from the dword below
    s_lshl_b32 s40, s31, 2                      // K * 4
    s_mul_i32 s41, s3, s40                      // x of the batch row
    v_lshlrev_b32 v127, 4, v0
    buffer_load_dwordx4 v[10:13], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[14:17], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    buffer_load_dwordx4 v[18:21], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[22:25], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    buffer_load_dwordx4 v[26:29], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[30:33], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    buffer_load_dwordx4 v[34:37], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[38:41], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    v_lshlrev_b32 v127, 4, v0
    s_waitcnt vmcnt(0)
    ds_write_b128 v127, v[10:13] offset:0
    ds_write_b128 v127, v[14:17] offset:2048
    ds_write_b128 v127, v[18:21] offset:4096
    ds_write_b128 v127, v[22:25] offset:6144
    ds_write_b128 v127, v[26:29] offset:8192
    ds_write_b128 v127, v[30:33] offset:10240
    ds_write_b128 v127, v[34:37] offset:12288
    ds_write_b128 v127, v[38:41] offset:14336
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_lshlrev_b32 v127, 6, v0                   // x bytes of half-block t in LDS
    ds_read_b128 v[10:13], v127 offset:0
    ds_read_b128 v[14:17], v127 offset:16
    ds_read_b128 v[18:21], v127 offset:32
    ds_read_b128 v[22:25], v127 offset:48
    ds_read_b128 v[26:29], v127 offset:8192
    ds_read_b128 v[30:33], v127 offset:8208
    ds_read_b128 v[34:37], v127 offset:8224
    ds_read_b128 v[38:41], v127 offset:8240
    s_waitcnt lgkmcnt(0)
    s_mov_b32 s46, s2                           // rows s2, s2 + N (A, B), then + 2N
.Lq8sk2_row:
    s_cmp_ge_u32 s46, s30
    s_cbranch_scc1 .Lq8sk_end
    s_add_u32 s47, s46, s38
    s_min_u32 s36, s47, s37                     // B past M reads row M - 1
    s_mul_i32 s44, s46, s32
    s_mul_i32 s45, s36, s32
    v_mov_b32 v123, 0                           // B stays 0 past M
    buffer_load_dwordx4 v[74:77], v2, s[4:7], s44 offen
    buffer_load_dword v78, v2, s[4:7], s44 offen offset:16
    buffer_load_ushort v94, v6, s[4:7], s44 offen
    buffer_load_dwordx4 v[79:82], v3, s[4:7], s44 offen
    buffer_load_dword v83, v3, s[4:7], s44 offen offset:16
    buffer_load_ushort v95, v7, s[4:7], s44 offen
    s_cmp_ge_u32 s47, s30
    s_cbranch_scc1 .Lq8sk2_noB_ld
    buffer_load_dwordx4 v[98:101], v2, s[4:7], s45 offen
    buffer_load_dword v102, v2, s[4:7], s45 offen offset:16
    buffer_load_ushort v118, v6, s[4:7], s45 offen
    buffer_load_dwordx4 v[103:106], v3, s[4:7], s45 offen
    buffer_load_dword v107, v3, s[4:7], s45 offen offset:16
    buffer_load_ushort v119, v7, s[4:7], s45 offen
.Lq8sk2_noB_ld:
    s_waitcnt vmcnt(0)
    v_mov_b32 v122, 0
    v_add_u32 v127, vcc, 2, v6           // low bits: the quants' shift
    v_alignbyte_b32 v74, v75, v74, v127
    v_alignbyte_b32 v75, v76, v75, v127
    v_alignbyte_b32 v76, v77, v76, v127
    v_alignbyte_b32 v77, v78, v77, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v74, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v10
    v_bfe_i32 v125, v74, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v11
    v_bfe_i32 v125, v74, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v12
    v_bfe_i32 v125, v74, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v13
    v_bfe_i32 v125, v75, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v14
    v_bfe_i32 v125, v75, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v15
    v_bfe_i32 v125, v75, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v16
    v_bfe_i32 v125, v75, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v17
    v_bfe_i32 v125, v76, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v18
    v_bfe_i32 v125, v76, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v19
    v_bfe_i32 v125, v76, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v20
    v_bfe_i32 v125, v76, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v21
    v_bfe_i32 v125, v77, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v22
    v_bfe_i32 v125, v77, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v23
    v_bfe_i32 v125, v77, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v24
    v_bfe_i32 v125, v77, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v25
    v_cvt_f32_f16 v125, v94
    v_mac_f32 v122, v125, v124
    v_add_u32 v127, vcc, 2, v7           // low bits: the quants' shift
    v_alignbyte_b32 v79, v80, v79, v127
    v_alignbyte_b32 v80, v81, v80, v127
    v_alignbyte_b32 v81, v82, v81, v127
    v_alignbyte_b32 v82, v83, v82, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v79, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v26
    v_bfe_i32 v125, v79, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v27
    v_bfe_i32 v125, v79, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v28
    v_bfe_i32 v125, v79, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v29
    v_bfe_i32 v125, v80, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v30
    v_bfe_i32 v125, v80, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v31
    v_bfe_i32 v125, v80, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v32
    v_bfe_i32 v125, v80, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v33
    v_bfe_i32 v125, v81, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v34
    v_bfe_i32 v125, v81, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v35
    v_bfe_i32 v125, v81, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v36
    v_bfe_i32 v125, v81, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v37
    v_bfe_i32 v125, v82, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v38
    v_bfe_i32 v125, v82, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v39
    v_bfe_i32 v125, v82, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v40
    v_bfe_i32 v125, v82, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v41
    v_cvt_f32_f16 v125, v95
    v_mac_f32 v122, v125, v124
    s_cmp_ge_u32 s47, s30
    s_cbranch_scc1 .Lq8sk2_noB
    v_mov_b32 v123, 0
    v_add_u32 v127, vcc, 2, v6           // low bits: the quants' shift
    v_alignbyte_b32 v98, v99, v98, v127
    v_alignbyte_b32 v99, v100, v99, v127
    v_alignbyte_b32 v100, v101, v100, v127
    v_alignbyte_b32 v101, v102, v101, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v98, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v10
    v_bfe_i32 v125, v98, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v11
    v_bfe_i32 v125, v98, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v12
    v_bfe_i32 v125, v98, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v13
    v_bfe_i32 v125, v99, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v14
    v_bfe_i32 v125, v99, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v15
    v_bfe_i32 v125, v99, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v16
    v_bfe_i32 v125, v99, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v17
    v_bfe_i32 v125, v100, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v18
    v_bfe_i32 v125, v100, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v19
    v_bfe_i32 v125, v100, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v20
    v_bfe_i32 v125, v100, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v21
    v_bfe_i32 v125, v101, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v22
    v_bfe_i32 v125, v101, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v23
    v_bfe_i32 v125, v101, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v24
    v_bfe_i32 v125, v101, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v25
    v_cvt_f32_f16 v125, v118
    v_mac_f32 v123, v125, v124
    v_add_u32 v127, vcc, 2, v7           // low bits: the quants' shift
    v_alignbyte_b32 v103, v104, v103, v127
    v_alignbyte_b32 v104, v105, v104, v127
    v_alignbyte_b32 v105, v106, v105, v127
    v_alignbyte_b32 v106, v107, v106, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v103, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v26
    v_bfe_i32 v125, v103, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v27
    v_bfe_i32 v125, v103, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v28
    v_bfe_i32 v125, v103, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v29
    v_bfe_i32 v125, v104, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v30
    v_bfe_i32 v125, v104, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v31
    v_bfe_i32 v125, v104, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v32
    v_bfe_i32 v125, v104, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v33
    v_bfe_i32 v125, v105, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v34
    v_bfe_i32 v125, v105, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v35
    v_bfe_i32 v125, v105, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v36
    v_bfe_i32 v125, v105, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v37
    v_bfe_i32 v125, v106, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v38
    v_bfe_i32 v125, v106, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v39
    v_bfe_i32 v125, v106, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v40
    v_bfe_i32 v125, v106, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v41
    v_cvt_f32_f16 v125, v119
    v_mac_f32 v123, v125, v124
.Lq8sk2_noB:
    HSUM32 v122, v127
    HSUM32 v123, v127
    v_and_b32 v127, 31, v0
    v_cmp_eq_u32 vcc, 0, v127
    s_and_saveexec_b64 s[42:43], vcc
    v_lshrrev_b32 v126, 5, v0
    v_lshlrev_b32 v126, 3, v126
    v_add_u32 v126, vcc, s40, v126              // half-wave h: LDS K*4 + 8h (A, B)
    ds_write2_b32 v126, v122, v123 offset1:1
    s_mov_b64 exec, s[42:43]
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_cmp_eq_u32 vcc, 0, v0
    s_and_saveexec_b64 s[42:43], vcc
    s_cbranch_execz .Lq8sk2_next
    v_mov_b32 v126, s40
    ds_read_b128 v[74:77], v126
    ds_read_b128 v[78:81], v126 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v74, v74, v76
    v_add_f32 v78, v78, v80
    v_add_f32 v74, v74, v78                     // A
    v_add_f32 v75, v75, v77
    v_add_f32 v79, v79, v81
    v_add_f32 v75, v75, v79                     // B
    s_mul_i32 s36, s3, s30
    s_add_u32 s36, s36, s46
    s_lshl_b32 s36, s36, 2                      // y bytes of row A
    s_lshl_b32 s39, s38, 2                      // B: N rows on
    s_bitcmp1_b32 s33, 0
    s_cbranch_scc0 .Lq8sk2_stA
    v_mov_b32 v126, 0
    buffer_load_dword v125, v126, s[12:15], s36 offen glc
    s_waitcnt vmcnt(0)
    v_add_f32 v74, v74, v125
.Lq8sk2_stA:
    v_mov_b32 v126, 0
    buffer_store_dword v74, v126, s[12:15], s36 offen
    s_cmp_ge_u32 s47, s30
    s_cbranch_scc1 .Lq8sk2_next
    s_add_u32 s36, s36, s39
    s_bitcmp1_b32 s33, 0
    s_cbranch_scc0 .Lq8sk2_stB
    v_mov_b32 v126, 0
    buffer_load_dword v125, v126, s[12:15], s36 offen glc
    s_waitcnt vmcnt(0)
    v_add_f32 v75, v75, v125
.Lq8sk2_stB:
    v_mov_b32 v126, 0
    buffer_store_dword v75, v126, s[12:15], s36 offen
.Lq8sk2_next:
    s_mov_b64 exec, s[42:43]
    s_barrier                                   // LDS free again
    s_lshl_b32 s36, s38, 1
    s_add_u32 s46, s46, s36
    s_branch .Lq8sk2_row
.Lq8sk4:
    v_add_u32 v127, vcc, 0, v0           // half-block t + 128 i
    v_lshrrev_b32 v126, 1, v127                 // its block
    v_mul_u32_u24 v6, 34, v126             // d bytes
    v_and_b32 v125, 1, v127
    v_lshlrev_b32 v125, 4, v125
    v_add_u32 v125, vcc, v125, v6
    v_add_u32 v125, vcc, 2, v125                // its 16 quants
    v_and_b32 v2, -4, v125                 // from the dword below
    v_add_u32 v127, vcc, 128, v0           // half-block t + 128 i
    v_lshrrev_b32 v126, 1, v127                 // its block
    v_mul_u32_u24 v7, 34, v126             // d bytes
    v_and_b32 v125, 1, v127
    v_lshlrev_b32 v125, 4, v125
    v_add_u32 v125, vcc, v125, v7
    v_add_u32 v125, vcc, 2, v125                // its 16 quants
    v_and_b32 v3, -4, v125                 // from the dword below
    v_add_u32 v127, vcc, 256, v0           // half-block t + 128 i
    v_lshrrev_b32 v126, 1, v127                 // its block
    v_mul_u32_u24 v8, 34, v126             // d bytes
    v_and_b32 v125, 1, v127
    v_lshlrev_b32 v125, 4, v125
    v_add_u32 v125, vcc, v125, v8
    v_add_u32 v125, vcc, 2, v125                // its 16 quants
    v_and_b32 v4, -4, v125                 // from the dword below
    v_add_u32 v127, vcc, 384, v0           // half-block t + 128 i
    v_lshrrev_b32 v126, 1, v127                 // its block
    v_mul_u32_u24 v9, 34, v126             // d bytes
    v_and_b32 v125, 1, v127
    v_lshlrev_b32 v125, 4, v125
    v_add_u32 v125, vcc, v125, v9
    v_add_u32 v125, vcc, 2, v125                // its 16 quants
    v_and_b32 v5, -4, v125                 // from the dword below
    s_lshl_b32 s40, s31, 2                      // K * 4
    s_mul_i32 s41, s3, s40                      // x of the batch row
    v_lshlrev_b32 v127, 4, v0
    buffer_load_dwordx4 v[10:13], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[14:17], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    buffer_load_dwordx4 v[18:21], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[22:25], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    buffer_load_dwordx4 v[26:29], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[30:33], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    buffer_load_dwordx4 v[34:37], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[38:41], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    buffer_load_dwordx4 v[42:45], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[46:49], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    buffer_load_dwordx4 v[50:53], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[54:57], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    buffer_load_dwordx4 v[58:61], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[62:65], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    buffer_load_dwordx4 v[66:69], v127, s[8:11], s41 offen offset:0 glc
    buffer_load_dwordx4 v[70:73], v127, s[8:11], s41 offen offset:2048 glc
    v_add_u32 v127, vcc, 4096, v127
    v_lshlrev_b32 v127, 4, v0
    s_waitcnt vmcnt(0)
    ds_write_b128 v127, v[10:13] offset:0
    ds_write_b128 v127, v[14:17] offset:2048
    ds_write_b128 v127, v[18:21] offset:4096
    ds_write_b128 v127, v[22:25] offset:6144
    ds_write_b128 v127, v[26:29] offset:8192
    ds_write_b128 v127, v[30:33] offset:10240
    ds_write_b128 v127, v[34:37] offset:12288
    ds_write_b128 v127, v[38:41] offset:14336
    ds_write_b128 v127, v[42:45] offset:16384
    ds_write_b128 v127, v[46:49] offset:18432
    ds_write_b128 v127, v[50:53] offset:20480
    ds_write_b128 v127, v[54:57] offset:22528
    ds_write_b128 v127, v[58:61] offset:24576
    ds_write_b128 v127, v[62:65] offset:26624
    ds_write_b128 v127, v[66:69] offset:28672
    ds_write_b128 v127, v[70:73] offset:30720
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_lshlrev_b32 v127, 6, v0                   // x bytes of half-block t in LDS
    ds_read_b128 v[10:13], v127 offset:0
    ds_read_b128 v[14:17], v127 offset:16
    ds_read_b128 v[18:21], v127 offset:32
    ds_read_b128 v[22:25], v127 offset:48
    ds_read_b128 v[26:29], v127 offset:8192
    ds_read_b128 v[30:33], v127 offset:8208
    ds_read_b128 v[34:37], v127 offset:8224
    ds_read_b128 v[38:41], v127 offset:8240
    ds_read_b128 v[42:45], v127 offset:16384
    ds_read_b128 v[46:49], v127 offset:16400
    ds_read_b128 v[50:53], v127 offset:16416
    ds_read_b128 v[54:57], v127 offset:16432
    ds_read_b128 v[58:61], v127 offset:24576
    ds_read_b128 v[62:65], v127 offset:24592
    ds_read_b128 v[66:69], v127 offset:24608
    ds_read_b128 v[70:73], v127 offset:24624
    s_waitcnt lgkmcnt(0)
    s_mov_b32 s46, s2                           // rows s2, s2 + N (A, B), then + 2N
.Lq8sk4_row:
    s_cmp_ge_u32 s46, s30
    s_cbranch_scc1 .Lq8sk_end
    s_add_u32 s47, s46, s38
    s_min_u32 s36, s47, s37                     // B past M reads row M - 1
    s_mul_i32 s44, s46, s32
    s_mul_i32 s45, s36, s32
    v_mov_b32 v123, 0                           // B stays 0 past M
    buffer_load_dwordx4 v[74:77], v2, s[4:7], s44 offen
    buffer_load_dword v78, v2, s[4:7], s44 offen offset:16
    buffer_load_ushort v94, v6, s[4:7], s44 offen
    buffer_load_dwordx4 v[79:82], v3, s[4:7], s44 offen
    buffer_load_dword v83, v3, s[4:7], s44 offen offset:16
    buffer_load_ushort v95, v7, s[4:7], s44 offen
    buffer_load_dwordx4 v[84:87], v4, s[4:7], s44 offen
    buffer_load_dword v88, v4, s[4:7], s44 offen offset:16
    buffer_load_ushort v96, v8, s[4:7], s44 offen
    buffer_load_dwordx4 v[89:92], v5, s[4:7], s44 offen
    buffer_load_dword v93, v5, s[4:7], s44 offen offset:16
    buffer_load_ushort v97, v9, s[4:7], s44 offen
    s_cmp_ge_u32 s47, s30
    s_cbranch_scc1 .Lq8sk4_noB_ld
    buffer_load_dwordx4 v[98:101], v2, s[4:7], s45 offen
    buffer_load_dword v102, v2, s[4:7], s45 offen offset:16
    buffer_load_ushort v118, v6, s[4:7], s45 offen
    buffer_load_dwordx4 v[103:106], v3, s[4:7], s45 offen
    buffer_load_dword v107, v3, s[4:7], s45 offen offset:16
    buffer_load_ushort v119, v7, s[4:7], s45 offen
    buffer_load_dwordx4 v[108:111], v4, s[4:7], s45 offen
    buffer_load_dword v112, v4, s[4:7], s45 offen offset:16
    buffer_load_ushort v120, v8, s[4:7], s45 offen
    buffer_load_dwordx4 v[113:116], v5, s[4:7], s45 offen
    buffer_load_dword v117, v5, s[4:7], s45 offen offset:16
    buffer_load_ushort v121, v9, s[4:7], s45 offen
.Lq8sk4_noB_ld:
    s_waitcnt vmcnt(0)
    v_mov_b32 v122, 0
    v_add_u32 v127, vcc, 2, v6           // low bits: the quants' shift
    v_alignbyte_b32 v74, v75, v74, v127
    v_alignbyte_b32 v75, v76, v75, v127
    v_alignbyte_b32 v76, v77, v76, v127
    v_alignbyte_b32 v77, v78, v77, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v74, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v10
    v_bfe_i32 v125, v74, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v11
    v_bfe_i32 v125, v74, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v12
    v_bfe_i32 v125, v74, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v13
    v_bfe_i32 v125, v75, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v14
    v_bfe_i32 v125, v75, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v15
    v_bfe_i32 v125, v75, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v16
    v_bfe_i32 v125, v75, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v17
    v_bfe_i32 v125, v76, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v18
    v_bfe_i32 v125, v76, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v19
    v_bfe_i32 v125, v76, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v20
    v_bfe_i32 v125, v76, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v21
    v_bfe_i32 v125, v77, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v22
    v_bfe_i32 v125, v77, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v23
    v_bfe_i32 v125, v77, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v24
    v_bfe_i32 v125, v77, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v25
    v_cvt_f32_f16 v125, v94
    v_mac_f32 v122, v125, v124
    v_add_u32 v127, vcc, 2, v7           // low bits: the quants' shift
    v_alignbyte_b32 v79, v80, v79, v127
    v_alignbyte_b32 v80, v81, v80, v127
    v_alignbyte_b32 v81, v82, v81, v127
    v_alignbyte_b32 v82, v83, v82, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v79, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v26
    v_bfe_i32 v125, v79, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v27
    v_bfe_i32 v125, v79, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v28
    v_bfe_i32 v125, v79, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v29
    v_bfe_i32 v125, v80, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v30
    v_bfe_i32 v125, v80, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v31
    v_bfe_i32 v125, v80, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v32
    v_bfe_i32 v125, v80, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v33
    v_bfe_i32 v125, v81, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v34
    v_bfe_i32 v125, v81, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v35
    v_bfe_i32 v125, v81, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v36
    v_bfe_i32 v125, v81, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v37
    v_bfe_i32 v125, v82, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v38
    v_bfe_i32 v125, v82, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v39
    v_bfe_i32 v125, v82, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v40
    v_bfe_i32 v125, v82, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v41
    v_cvt_f32_f16 v125, v95
    v_mac_f32 v122, v125, v124
    v_add_u32 v127, vcc, 2, v8           // low bits: the quants' shift
    v_alignbyte_b32 v84, v85, v84, v127
    v_alignbyte_b32 v85, v86, v85, v127
    v_alignbyte_b32 v86, v87, v86, v127
    v_alignbyte_b32 v87, v88, v87, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v84, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v42
    v_bfe_i32 v125, v84, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v43
    v_bfe_i32 v125, v84, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v44
    v_bfe_i32 v125, v84, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v45
    v_bfe_i32 v125, v85, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v46
    v_bfe_i32 v125, v85, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v47
    v_bfe_i32 v125, v85, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v48
    v_bfe_i32 v125, v85, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v49
    v_bfe_i32 v125, v86, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v50
    v_bfe_i32 v125, v86, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v51
    v_bfe_i32 v125, v86, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v52
    v_bfe_i32 v125, v86, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v53
    v_bfe_i32 v125, v87, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v54
    v_bfe_i32 v125, v87, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v55
    v_bfe_i32 v125, v87, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v56
    v_bfe_i32 v125, v87, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v57
    v_cvt_f32_f16 v125, v96
    v_mac_f32 v122, v125, v124
    v_add_u32 v127, vcc, 2, v9           // low bits: the quants' shift
    v_alignbyte_b32 v89, v90, v89, v127
    v_alignbyte_b32 v90, v91, v90, v127
    v_alignbyte_b32 v91, v92, v91, v127
    v_alignbyte_b32 v92, v93, v92, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v89, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v58
    v_bfe_i32 v125, v89, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v59
    v_bfe_i32 v125, v89, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v60
    v_bfe_i32 v125, v89, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v61
    v_bfe_i32 v125, v90, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v62
    v_bfe_i32 v125, v90, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v63
    v_bfe_i32 v125, v90, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v64
    v_bfe_i32 v125, v90, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v65
    v_bfe_i32 v125, v91, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v66
    v_bfe_i32 v125, v91, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v67
    v_bfe_i32 v125, v91, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v68
    v_bfe_i32 v125, v91, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v69
    v_bfe_i32 v125, v92, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v70
    v_bfe_i32 v125, v92, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v71
    v_bfe_i32 v125, v92, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v72
    v_bfe_i32 v125, v92, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v73
    v_cvt_f32_f16 v125, v97
    v_mac_f32 v122, v125, v124
    s_cmp_ge_u32 s47, s30
    s_cbranch_scc1 .Lq8sk4_noB
    v_mov_b32 v123, 0
    v_add_u32 v127, vcc, 2, v6           // low bits: the quants' shift
    v_alignbyte_b32 v98, v99, v98, v127
    v_alignbyte_b32 v99, v100, v99, v127
    v_alignbyte_b32 v100, v101, v100, v127
    v_alignbyte_b32 v101, v102, v101, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v98, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v10
    v_bfe_i32 v125, v98, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v11
    v_bfe_i32 v125, v98, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v12
    v_bfe_i32 v125, v98, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v13
    v_bfe_i32 v125, v99, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v14
    v_bfe_i32 v125, v99, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v15
    v_bfe_i32 v125, v99, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v16
    v_bfe_i32 v125, v99, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v17
    v_bfe_i32 v125, v100, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v18
    v_bfe_i32 v125, v100, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v19
    v_bfe_i32 v125, v100, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v20
    v_bfe_i32 v125, v100, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v21
    v_bfe_i32 v125, v101, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v22
    v_bfe_i32 v125, v101, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v23
    v_bfe_i32 v125, v101, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v24
    v_bfe_i32 v125, v101, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v25
    v_cvt_f32_f16 v125, v118
    v_mac_f32 v123, v125, v124
    v_add_u32 v127, vcc, 2, v7           // low bits: the quants' shift
    v_alignbyte_b32 v103, v104, v103, v127
    v_alignbyte_b32 v104, v105, v104, v127
    v_alignbyte_b32 v105, v106, v105, v127
    v_alignbyte_b32 v106, v107, v106, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v103, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v26
    v_bfe_i32 v125, v103, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v27
    v_bfe_i32 v125, v103, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v28
    v_bfe_i32 v125, v103, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v29
    v_bfe_i32 v125, v104, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v30
    v_bfe_i32 v125, v104, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v31
    v_bfe_i32 v125, v104, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v32
    v_bfe_i32 v125, v104, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v33
    v_bfe_i32 v125, v105, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v34
    v_bfe_i32 v125, v105, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v35
    v_bfe_i32 v125, v105, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v36
    v_bfe_i32 v125, v105, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v37
    v_bfe_i32 v125, v106, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v38
    v_bfe_i32 v125, v106, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v39
    v_bfe_i32 v125, v106, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v40
    v_bfe_i32 v125, v106, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v41
    v_cvt_f32_f16 v125, v119
    v_mac_f32 v123, v125, v124
    v_add_u32 v127, vcc, 2, v8           // low bits: the quants' shift
    v_alignbyte_b32 v108, v109, v108, v127
    v_alignbyte_b32 v109, v110, v109, v127
    v_alignbyte_b32 v110, v111, v110, v127
    v_alignbyte_b32 v111, v112, v111, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v108, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v42
    v_bfe_i32 v125, v108, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v43
    v_bfe_i32 v125, v108, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v44
    v_bfe_i32 v125, v108, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v45
    v_bfe_i32 v125, v109, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v46
    v_bfe_i32 v125, v109, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v47
    v_bfe_i32 v125, v109, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v48
    v_bfe_i32 v125, v109, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v49
    v_bfe_i32 v125, v110, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v50
    v_bfe_i32 v125, v110, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v51
    v_bfe_i32 v125, v110, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v52
    v_bfe_i32 v125, v110, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v53
    v_bfe_i32 v125, v111, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v54
    v_bfe_i32 v125, v111, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v55
    v_bfe_i32 v125, v111, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v56
    v_bfe_i32 v125, v111, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v57
    v_cvt_f32_f16 v125, v120
    v_mac_f32 v123, v125, v124
    v_add_u32 v127, vcc, 2, v9           // low bits: the quants' shift
    v_alignbyte_b32 v113, v114, v113, v127
    v_alignbyte_b32 v114, v115, v114, v127
    v_alignbyte_b32 v115, v116, v115, v127
    v_alignbyte_b32 v116, v117, v116, v127
    v_mov_b32 v124, 0
    v_bfe_i32 v125, v113, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v58
    v_bfe_i32 v125, v113, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v59
    v_bfe_i32 v125, v113, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v60
    v_bfe_i32 v125, v113, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v61
    v_bfe_i32 v125, v114, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v62
    v_bfe_i32 v125, v114, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v63
    v_bfe_i32 v125, v114, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v64
    v_bfe_i32 v125, v114, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v65
    v_bfe_i32 v125, v115, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v66
    v_bfe_i32 v125, v115, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v67
    v_bfe_i32 v125, v115, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v68
    v_bfe_i32 v125, v115, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v69
    v_bfe_i32 v125, v116, 0, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v70
    v_bfe_i32 v125, v116, 8, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v71
    v_bfe_i32 v125, v116, 16, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v72
    v_bfe_i32 v125, v116, 24, 8
    v_cvt_f32_i32 v125, v125
    v_mac_f32 v124, v125, v73
    v_cvt_f32_f16 v125, v121
    v_mac_f32 v123, v125, v124
.Lq8sk4_noB:
    HSUM32 v122, v127
    HSUM32 v123, v127
    v_and_b32 v127, 31, v0
    v_cmp_eq_u32 vcc, 0, v127
    s_and_saveexec_b64 s[42:43], vcc
    v_lshrrev_b32 v126, 5, v0
    v_lshlrev_b32 v126, 3, v126
    v_add_u32 v126, vcc, s40, v126              // half-wave h: LDS K*4 + 8h (A, B)
    ds_write2_b32 v126, v122, v123 offset1:1
    s_mov_b64 exec, s[42:43]
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_cmp_eq_u32 vcc, 0, v0
    s_and_saveexec_b64 s[42:43], vcc
    s_cbranch_execz .Lq8sk4_next
    v_mov_b32 v126, s40
    ds_read_b128 v[74:77], v126
    ds_read_b128 v[78:81], v126 offset:16
    s_waitcnt lgkmcnt(0)
    v_add_f32 v74, v74, v76
    v_add_f32 v78, v78, v80
    v_add_f32 v74, v74, v78                     // A
    v_add_f32 v75, v75, v77
    v_add_f32 v79, v79, v81
    v_add_f32 v75, v75, v79                     // B
    s_mul_i32 s36, s3, s30
    s_add_u32 s36, s36, s46
    s_lshl_b32 s36, s36, 2                      // y bytes of row A
    s_lshl_b32 s39, s38, 2                      // B: N rows on
    s_bitcmp1_b32 s33, 0
    s_cbranch_scc0 .Lq8sk4_stA
    v_mov_b32 v126, 0
    buffer_load_dword v125, v126, s[12:15], s36 offen glc
    s_waitcnt vmcnt(0)
    v_add_f32 v74, v74, v125
.Lq8sk4_stA:
    v_mov_b32 v126, 0
    buffer_store_dword v74, v126, s[12:15], s36 offen
    s_cmp_ge_u32 s47, s30
    s_cbranch_scc1 .Lq8sk4_next
    s_add_u32 s36, s36, s39
    s_bitcmp1_b32 s33, 0
    s_cbranch_scc0 .Lq8sk4_stB
    v_mov_b32 v126, 0
    buffer_load_dword v125, v126, s[12:15], s36 offen glc
    s_waitcnt vmcnt(0)
    v_add_f32 v75, v75, v125
.Lq8sk4_stB:
    v_mov_b32 v126, 0
    buffer_store_dword v75, v126, s[12:15], s36 offen
.Lq8sk4_next:
    s_mov_b64 exec, s[42:43]
    s_barrier                                   // LDS free again
    s_lshl_b32 s36, s38, 1
    s_add_u32 s46, s46, s36
    s_branch .Lq8sk4_row
.Lq8sk_end:
    s_endpgm
// <<< Q8SK

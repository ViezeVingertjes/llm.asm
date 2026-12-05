// ============================================================================
// kernels/gfx803/decode_qwen35.s - GCN3 (gfx803) Qwen3.5 decode kernels
//
// Assembled after decode_base.s (same file for llvm-mc: MKV and friends).
// Same kernarg layout and grid geometry as the SASS kernels of the same name
// in kernels/sm86/qwen35-moe/kernels_decode.asm. Where SASS uses one 32-lane
// warp, these kernels use one 32-lane half of a wave64: thread t of the
// 128-thread group is "warp" t >> 5, lane t & 31, and warp reductions are
// ds_swizzle butterflies inside the half (SWAP 16, 8, 4, 2, 1).
// Data written by an earlier dispatch is read with glc (skips the vector L1).
//
// SGPR use: s[0:1] kernarg, s2/s3 group id x/y, s[60:63] macro scratch.
// LDS bytes [0, 16) are the 4-warp partials of BSUM128.
// ============================================================================

// \v = sum of \v over the 32-lane half (every lane gets it); \t clobbered
.macro HSUM32 v, t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,16)
    s_waitcnt lgkmcnt(0)
    v_add_f32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,8)
    s_waitcnt lgkmcnt(0)
    v_add_f32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 \v, \v, \t
.endm

// \v = sum of \v over the 128-thread group (all threads, full exec needed);
// \t clobbered, v[62:65] clobbered, LDS [0, 16)
.macro BSUM128 v, t
    HSUM32 \v, \t
    v_lshrrev_b32 \t, 5, v0
    v_lshlrev_b32 \t, 2, \t
    ds_write_b32 \t, \v
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_mov_b32 \t, 0
    ds_read2_b32 v[62:63], \t offset1:1
    ds_read2_b32 v[64:65], \t offset0:2 offset1:3
    s_waitcnt lgkmcnt(0)
    v_add_f32 \v, v62, v63
    v_add_f32 \v, \v, v64
    v_add_f32 \v, \v, v65
    s_barrier
.endm

// \v = silu(\v) = v / (1 + exp(-v)); \t clobbered
.macro SILU v, t
    v_mul_f32 \t, 0xbfb8aa3b, \v
    v_exp_f32 \t, \t
    v_add_f32 \t, 1.0, \t
    v_rcp_f32 \t, \t
    v_mul_f32 \v, \v, \t
.endm

// \v = sigmoid(\v)
.macro SIGMOID v
    v_mul_f32 \v, 0xbfb8aa3b, \v
    v_exp_f32 \v, \v
    v_add_f32 \v, 1.0, \v
    v_rcp_f32 \v, \v
.endm

// s[\d:\d+3] = raw buffer at the 64-bit pointer s[\p:\p+1] + 32-bit \off
.macro MKVO d0, d1, d2, d3, p0, p1, off
    s_add_u32 \d0, \p0, \off
    s_addc_u32 \d1, \p1, 0
    MKV \d1, \d2, \d3
.endm

// x[8] of the current 256-column chunk -> v[18:25] (x buffer s[8:11], offset v13)
.macro Q8X
    buffer_load_dwordx4 v[18:21], v13, s[8:11], 0 offen
    buffer_load_dwordx4 v[22:25], v13, s[8:11], 0 offen offset:16
.endm

// \acc += d * dot(q[8], x[8]) for this lane's 8 quants of a Q8_0 block.
// \w = weight buffer, \qo = byte offset of the quants (any alignment),
// \do = byte offset of the f16 scale. Clobbers v14..v17, v26..v29.
.macro Q8W w, qo, do, acc
    v_and_b32 v26, -4, \qo
    buffer_load_dwordx3 v[14:16], v26, \w, 0 offen
    buffer_load_ushort v17, \do, \w, 0 offen
    v_and_b32 v27, 3, \qo
    s_waitcnt vmcnt(0)
    v_alignbyte_b32 v26, v15, v14, v27
    v_alignbyte_b32 v27, v16, v15, v27
    v_cvt_f32_f16 v17, v17
    v_bfe_i32 v28, v26, 0, 8
    v_cvt_f32_i32 v28, v28
    v_mul_f32 v29, v28, v18
    v_bfe_i32 v28, v26, 8, 8
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v19
    v_bfe_i32 v28, v26, 16, 8
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v20
    v_ashrrev_i32 v28, 24, v26
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v21
    v_bfe_i32 v28, v27, 0, 8
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v22
    v_bfe_i32 v28, v27, 8, 8
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v23
    v_bfe_i32 v28, v27, 16, 8
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v24
    v_ashrrev_i32 v28, 24, v27
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v25
    v_mac_f32 \acc, v17, v29
.endm

// Per-lane Q8_0 constants: v1 lane, v6 blk*34, v7 blk*34 + 2 + sub*8, v8 lane*32
.macro Q8_LANE_SETUP
    v_and_b32 v1, 31, v0
    v_lshrrev_b32 v6, 2, v1
    v_mul_u32_u24 v6, 34, v6
    v_and_b32 v7, 3, v1
    v_lshlrev_b32 v7, 3, v7
    v_add_u32 v7, vcc, v6, v7
    v_add_u32 v7, vcc, 2, v7
    v_lshlrev_b32 v8, 5, v1
.endm

.text

// ----------------------------------------------------------------------------
// k_embed_q8_fast: out[b, col] = dequant(emb[ids[b]])[col]
// grid = (dim / 256, T, 1), block = 256
// +0 emb, +8 out, +0x10 ids (u32 per token), +0x18 u32 dim, +0x1c u32 row_stride
// @k k_embed_q8_fast vgpr=16 sgpr=48 lds=0 block=256
.p2align 8
k_embed_q8_fast:
    s_load_dwordx8 s[8:15], s[0:1], 0x0
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s20, s3, 2
    MKVO s16, s17, s18, s19, s12, s13, s20
    v_mov_b32 v1, 0
    buffer_load_dword v2, v1, s[16:19], 0 offen glc
    s_waitcnt vmcnt(0)
    v_readfirstlane_b32 s20, v2
    s_mul_i32 s20, s20, s15
    MKVO s20, s21, s22, s23, s8, s9, s20
    s_mov_b32 s24, s10
    s_mov_b32 s25, s11
    MKV s25, s26, s27
    s_lshl_b32 s28, s2, 8
    v_add_u32 v1, vcc, s28, v0                  // col
    v_cmp_gt_u32 vcc, s14, v1
    s_and_saveexec_b64 s[30:31], vcc
    s_cbranch_execz .Lemb_end
    v_lshrrev_b32 v2, 5, v1
    v_mul_u32_u24 v2, 34, v2                    // blk * 34
    v_and_b32 v3, 31, v1
    v_add_u32 v3, vcc, v2, v3
    buffer_load_ushort v4, v2, s[20:23], 0 offen
    buffer_load_sbyte v5, v3, s[20:23], 0 offen offset:2
    s_mul_i32 s28, s3, s14
    v_add_u32 v6, vcc, s28, v1
    v_lshlrev_b32 v6, 2, v6
    s_waitcnt vmcnt(0)
    v_cvt_f32_f16 v4, v4
    v_cvt_f32_i32 v5, v5
    v_mul_f32 v4, v4, v5
    buffer_store_dword v4, v6, s[24:27], 0 offen
    s_waitcnt vmcnt(0)
.Lemb_end:
    s_endpgm

// ----------------------------------------------------------------------------
// k_gemv_q8_1w: Q8_0 GEMV, one row per 32-lane half, 4 rows per group.
// grid = ((total_M + 3) / 4, batch, 1), block = 128
// +0 w0, +8 x, +0x10 y0, +0x18 u32 M0, +0x1c u32 K (multiple of 256),
// +0x20 u32 row_stride, +0x24 u32 flags (bit0 add_res, bit1 *sigmoid(scale[b]),
// bit2 multi_proj), +0x28 scale
// multi_proj (batch 1): +0x30 w1, +0x38 y1, +0x40 u32 M01, +0x44 u32 total_M,
// +0x48 w2, +0x50 y2, +0x58 u32 M012, +0x60 w3, +0x68 y3
// @k k_gemv_q8_1w vgpr=40 sgpr=80 lds=0 block=128
.p2align 8
k_gemv_q8_1w:
    s_load_dwordx8 s[24:31], s[0:1], 0x0        // w0 x y0 M0 K
    s_load_dwordx4 s[32:35], s[0:1], 0x20       // row_stride flags scale
    s_load_dwordx16 s[40:55], s[0:1], 0x30      // w1 y1 M01 total w2 y2 M012 - w3 y3
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    v_lshrrev_b32 v2, 5, v0
    s_lshl_b32 s36, s2, 2
    v_add_u32 v3, vcc, s36, v2                  // g_row
    s_mul_i32 s36, s3, s31
    s_lshl_b32 s36, s36, 2
    MKVO s8, s9, s10, s11, s26, s27, s36        // x + b*K*4
    Q8_LANE_SETUP
    s_lshr_b32 s37, s31, 8                      // K / 256
    s_bitcmp1_b32 s33, 2
    s_cbranch_scc1 .Lq1_multi
    v_cmp_gt_u32 vcc, s30, v3
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lq1_end
    v_mov_b32 v4, 0                             // matrix
    v_mov_b32 v5, v3                            // row in the matrix
    s_mul_i32 s36, s3, s30
    v_add_u32 v9, vcc, s36, v3                  // y index = b*M0 + row
    s_branch .Lq1_rows
.Lq1_multi:
    v_cmp_gt_u32 vcc, s45, v3
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lq1_end
    v_mov_b32 v4, 0                             // matrix = #bounds <= g_row
    v_mov_b32 v10, 0                            // its first row
    v_mov_b32 v12, s30
    v_cmp_le_u32 vcc, s30, v3
    v_cndmask_b32_e64 v11, 0, 1, vcc
    v_cndmask_b32 v10, v10, v12, vcc
    v_add_u32 v4, vcc, v4, v11
    v_mov_b32 v12, s44
    v_cmp_le_u32 vcc, s44, v3
    v_cndmask_b32_e64 v11, 0, 1, vcc
    v_cndmask_b32 v10, v10, v12, vcc
    v_add_u32 v4, vcc, v4, v11
    v_mov_b32 v12, s50
    v_cmp_le_u32 vcc, s50, v3
    v_cndmask_b32_e64 v11, 0, 1, vcc
    v_cndmask_b32 v10, v10, v12, vcc
    v_add_u32 v4, vcc, v4, v11
    v_sub_u32 v5, vcc, v3, v10
    v_mov_b32 v9, v5
.Lq1_rows:
    s_mov_b64 s[56:57], exec                    // lanes still to do
.Lq1_pass:
    v_readfirstlane_b32 s38, v4
    v_cmp_eq_u32 vcc, s38, v4
    s_and_b64 exec, s[56:57], vcc               // this pass: one matrix
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    s_cmp_eq_u32 s38, 1
    s_cbranch_scc0 .Lq1_n1
    s_mov_b32 s4, s40
    s_mov_b32 s5, s41
    s_mov_b32 s12, s42
    s_mov_b32 s13, s43
.Lq1_n1:
    s_cmp_eq_u32 s38, 2
    s_cbranch_scc0 .Lq1_n2
    s_mov_b32 s4, s46
    s_mov_b32 s5, s47
    s_mov_b32 s12, s48
    s_mov_b32 s13, s49
.Lq1_n2:
    s_cmp_eq_u32 s38, 3
    s_cbranch_scc0 .Lq1_n3
    s_mov_b32 s4, s52
    s_mov_b32 s5, s53
    s_mov_b32 s12, s54
    s_mov_b32 s13, s55
.Lq1_n3:
    MKV s5, s6, s7
    MKV s13, s14, s15
    v_mul_lo_u32 v10, v5, s32                   // row * row_stride
    v_add_u32 v11, vcc, v10, v6                 // scale offset
    v_add_u32 v12, vcc, v10, v7                 // quant offset
    v_mov_b32 v13, v8                           // x offset
    v_mov_b32 v30, 0
    s_mov_b32 s39, s37
.Lq1_k:
    Q8X
    Q8W s[4:7], v12, v11, v30
    v_add_u32 v11, vcc, 0x110, v11              // 8 blocks
    v_add_u32 v12, vcc, 0x110, v12
    v_add_u32 v13, vcc, 0x400, v13              // 256 floats
    s_add_u32 s39, s39, -1
    s_cmp_lg_u32 s39, 0
    s_cbranch_scc1 .Lq1_k
    HSUM32 v30, v31
    s_mov_b64 s[58:59], exec
    v_cmp_eq_u32 vcc, 0, v1
    s_and_b64 exec, exec, vcc
    v_lshlrev_b32 v14, 2, v9
    s_bitcmp1_b32 s33, 1
    s_cbranch_scc0 .Lq1_nosig
    s_lshl_b32 s36, s3, 2
    MKVO s16, s17, s18, s19, s34, s35, s36
    v_mov_b32 v15, 0
    buffer_load_dword v15, v15, s[16:19], 0 offen glc
    s_waitcnt vmcnt(0)
    SIGMOID v15
    v_mul_f32 v30, v30, v15
.Lq1_nosig:
    s_bitcmp1_b32 s33, 0
    s_cbranch_scc0 .Lq1_store
    buffer_load_dword v15, v14, s[12:15], 0 offen glc
    s_waitcnt vmcnt(0)
    v_add_f32 v30, v30, v15
.Lq1_store:
    buffer_store_dword v30, v14, s[12:15], 0 offen
    s_waitcnt expcnt(0)
    s_andn2_b64 s[56:57], s[56:57], s[58:59]
    s_mov_b64 exec, s[56:57]
    s_cbranch_execnz .Lq1_pass
.Lq1_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_gemv_q8_swiglu_1w: y[b*M + r] = silu(Wg[r] . x[b]) * (Wu[r] . x[b])
// grid = ((M + 3) / 4, batch, 1), block = 128
// +0 w_gate, +8 x, +0x10 y, +0x18 u32 M, +0x1c u32 K (multiple of 256),
// +0x20 u32 row_stride, +0x28 w_up
// @k k_gemv_q8_swiglu_1w vgpr=40 sgpr=64 lds=0 block=128
.p2align 8
k_gemv_q8_swiglu_1w:
    s_load_dwordx8 s[24:31], s[0:1], 0x0        // wg x y M K
    s_load_dwordx4 s[32:35], s[0:1], 0x20       // row_stride - wu
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    v_lshrrev_b32 v2, 5, v0
    s_lshl_b32 s36, s2, 2
    v_add_u32 v3, vcc, s36, v2                  // row
    s_mul_i32 s36, s3, s31
    s_lshl_b32 s36, s36, 2
    MKVO s8, s9, s10, s11, s26, s27, s36
    Q8_LANE_SETUP
    v_cmp_gt_u32 vcc, s30, v3
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lsw_end
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s16, s34
    s_mov_b32 s17, s35
    MKV s17, s18, s19
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    v_mul_lo_u32 v10, v3, s32
    v_add_u32 v11, vcc, v10, v6
    v_add_u32 v12, vcc, v10, v7
    v_mov_b32 v13, v8
    v_mov_b32 v30, 0
    v_mov_b32 v32, 0
    s_lshr_b32 s39, s31, 8
.Lsw_k:
    Q8X
    Q8W s[4:7], v12, v11, v30
    Q8W s[16:19], v12, v11, v32
    v_add_u32 v11, vcc, 0x110, v11
    v_add_u32 v12, vcc, 0x110, v12
    v_add_u32 v13, vcc, 0x400, v13
    s_add_u32 s39, s39, -1
    s_cmp_lg_u32 s39, 0
    s_cbranch_scc1 .Lsw_k
    HSUM32 v30, v31
    HSUM32 v32, v31
    SILU v30, v31
    v_mul_f32 v30, v30, v32
    v_cmp_eq_u32 vcc, 0, v1
    s_and_b64 exec, exec, vcc
    s_mul_i32 s36, s3, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14
    buffer_store_dword v30, v14, s[12:15], 0 offen
    s_waitcnt vmcnt(0)
.Lsw_end:
    s_endpgm

// ----------------------------------------------------------------------------
// k_rmsnorm_swiglu_heads: per 128-wide head, y = x * rsqrt(mean(x^2) + eps)
// * w * silu(z)
// grid = (hvalue, T, 1), block = 128
// +0 sout, +8 w (128 f32), +0x10 sz, +0x18 snorm, +0x20 u32 valuewidth, +0x24 f32 eps
// @k k_rmsnorm_swiglu_heads vgpr=72 sgpr=64 lds=16 block=128
.p2align 8
k_rmsnorm_swiglu_heads:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_load_dwordx2 s[32:33], s[0:1], 0x20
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
    s_mov_b32 s16, s30
    s_mov_b32 s17, s31
    MKV s17, s18, s19
    s_mul_i32 s34, s3, s32
    s_lshl_b32 s35, s2, 7
    s_add_u32 s34, s34, s35
    v_add_u32 v1, vcc, s34, v0
    v_lshlrev_b32 v1, 2, v1                     // element byte offset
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
    SILU v6, v8
    v_mul_f32 v4, v4, v7
    v_mul_f32 v4, v4, v5
    v_mul_f32 v4, v4, v6
    buffer_store_dword v4, v1, s[16:19], 0 offen
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_conv4_l2_fused: causal 4-tap depthwise conv + SiLU, L2-normalised per
// 128-wide head for the Q and K heads; chunk 0 also updates the conv history.
// grid = (convwidth / 128, ceil(T / 16), 1), block = 128
// +0 x [T, convwidth], +8 taps [convwidth, 4], +0x10 hist [convwidth, 3],
// +0x18 sq, +0x20 sk, +0x28 sv, +0x30 u32 convwidth, +0x34 u32 keywidth,
// +0x38 u32 valuewidth, +0x3c u32 hkey, +0x40 u32 T, +0x44 f32 eps
// @k k_conv4_l2_fused vgpr=72 sgpr=80 lds=16 block=128
.p2align 8
k_conv4_l2_fused:
    s_load_dwordx16 s[24:39], s[0:1], 0x0
    s_load_dwordx2 s[40:41], s[0:1], 0x40
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_lshl_b32 s42, s3, 4                       // b_start
    s_cmp_ge_u32 s42, s40
    s_cbranch_scc1 .Lc4_end
    s_add_u32 s43, s42, 16
    s_min_u32 s43, s43, s40
    s_sub_u32 s44, s43, s42                     // tokens in this chunk
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7                              // x
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11                            // taps
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15                           // hist
    s_lshl_b32 s45, s2, 7
    v_add_u32 v1, vcc, s45, v0                  // ch
    // output: Q head -> sq[ch], K head -> sk[ch - kw], V -> sv[ch - 2 kw]
    s_lshl_b32 s46, s39, 1                      // 2 * hkey
    s_mov_b32 s47, 0                            // do L2
    s_cmp_lt_u32 s2, s39
    s_cbranch_scc0 .Lc4_notq
    s_mov_b32 s16, s30
    s_mov_b32 s17, s31
    s_mov_b32 s48, s37                          // stride
    v_mov_b32 v2, v1
    s_mov_b32 s47, 1
    s_branch .Lc4_sel
.Lc4_notq:
    s_cmp_lt_u32 s2, s46
    s_cbranch_scc0 .Lc4_v
    s_mov_b32 s16, s32
    s_mov_b32 s17, s33
    s_mov_b32 s48, s37
    v_subrev_u32 v2, vcc, s37, v1
    s_mov_b32 s47, 1
    s_branch .Lc4_sel
.Lc4_v:
    s_mov_b32 s16, s34
    s_mov_b32 s17, s35
    s_mov_b32 s48, s38
    s_lshl_b32 s49, s37, 1
    v_subrev_u32 v2, vcc, s49, v1
.Lc4_sel:
    MKV s17, s18, s19
    s_mul_i32 s49, s42, s48
    v_add_u32 v2, vcc, s49, v2
    v_lshlrev_b32 v2, 2, v2                     // out offset at b_start
    s_lshl_b32 s48, s48, 2                      // out step
    s_lshl_b32 s50, s36, 2                      // x step
    v_lshlrev_b32 v3, 4, v1
    buffer_load_dwordx4 v[4:7], v3, s[8:11], 0 offen
    v_mul_u32_u24 v20, 12, v1                   // hist offset
    s_cmp_eq_u32 s3, 0
    s_cbranch_scc0 .Lc4_hx
    buffer_load_dword v8, v20, s[12:15], 0 offen glc
    buffer_load_dword v9, v20, s[12:15], 0 offen offset:4 glc
    buffer_load_dword v10, v20, s[12:15], 0 offen offset:8 glc
    s_branch .Lc4_hd
.Lc4_hx:
    s_sub_u32 s49, s42, 3
    s_mul_i32 s49, s49, s36
    v_add_u32 v11, vcc, s49, v1
    v_lshlrev_b32 v11, 2, v11
    buffer_load_dword v8, v11, s[4:7], 0 offen glc
    v_add_u32 v11, vcc, s50, v11
    buffer_load_dword v9, v11, s[4:7], 0 offen glc
    v_add_u32 v11, vcc, s50, v11
    buffer_load_dword v10, v11, s[4:7], 0 offen glc
.Lc4_hd:
    s_mul_i32 s49, s42, s36
    v_add_u32 v11, vcc, s49, v1
    v_lshlrev_b32 v11, 2, v11                   // x offset at b_start
    s_waitcnt vmcnt(0)
.Lc4_lp:
    buffer_load_dword v12, v11, s[4:7], 0 offen glc
    s_waitcnt vmcnt(0)
    v_mul_f32 v13, v4, v8
    v_mac_f32 v13, v5, v9
    v_mac_f32 v13, v6, v10
    v_mac_f32 v13, v7, v12
    v_mov_b32 v8, v9
    v_mov_b32 v9, v10
    v_mov_b32 v10, v12
    SILU v13, v14
    s_cmp_eq_u32 s47, 0
    s_cbranch_scc1 .Lc4_st
    v_mul_f32 v15, v13, v13
    BSUM128 v15, v14
    v_add_f32 v15, s41, v15
    v_rsq_f32 v15, v15
    v_mul_f32 v13, v13, v15
.Lc4_st:
    buffer_store_dword v13, v2, s[16:19], 0 offen
    s_waitcnt expcnt(0)
    v_add_u32 v2, vcc, s48, v2
    v_add_u32 v11, vcc, s50, v11
    s_sub_u32 s44, s44, 1
    s_cmp_lg_u32 s44, 0
    s_cbranch_scc1 .Lc4_lp
    s_cmp_eq_u32 s3, 0
    s_cbranch_scc0 .Lc4_end
    s_cmp_le_u32 s40, 16
    s_cbranch_scc1 .Lc4_save
    s_sub_u32 s49, s40, 3                       // T > 16: history = x[T-3 .. T-1]
    s_mul_i32 s49, s49, s36
    v_add_u32 v11, vcc, s49, v1
    v_lshlrev_b32 v11, 2, v11
    buffer_load_dword v8, v11, s[4:7], 0 offen glc
    v_add_u32 v11, vcc, s50, v11
    buffer_load_dword v9, v11, s[4:7], 0 offen glc
    v_add_u32 v11, vcc, s50, v11
    buffer_load_dword v10, v11, s[4:7], 0 offen glc
    s_waitcnt vmcnt(0)
.Lc4_save:
    buffer_store_dword v8, v20, s[12:15], 0 offen
    buffer_store_dword v9, v20, s[12:15], 0 offen offset:4
    buffer_store_dword v10, v20, s[12:15], 0 offen offset:8
.Lc4_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_delta128_fast: gated delta-rule recurrence, one value column per half
// grid = (valuewidth / 4, 1, 1), block = 128
// +0 sq, +8 sk ([T, Hk*128]), +0x10 sv ([T, v_stride]), +0x18 sa, +0x20 sb
// ([T, Hv]), +0x28 acoef [Hv], +0x30 dt [Hv], +0x38 state [Hv, 128, 128],
// +0x40 out [T, valuewidth], +0x48 u32 Hk (pow2), +0x4c u32 Hv,
// +0x50 u32 v_stride, +0x54 u32 T
// g = exp(A * softplus(a + dt)), beta = sigmoid(b),
// S = g*S + k * beta * (v - g * (S.k)), out = (S.q) / sqrt(128)
// @k k_delta128_fast vgpr=56 sgpr=80 lds=0 block=128
.p2align 8
k_delta128_fast:
    s_load_dwordx16 s[24:39], s[0:1], 0x0
    s_load_dwordx8 s[40:47], s[0:1], 0x40
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7                              // q
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11                            // k
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15                           // v
    s_mov_b32 s16, s30
    s_mov_b32 s17, s31
    MKV s17, s18, s19                           // a
    s_mov_b32 s20, s32
    s_mov_b32 s21, s33
    MKV s21, s22, s23                           // b
    s_mov_b32 s48, s34
    s_mov_b32 s49, s35
    MKV s49, s50, s51                           // A
    s_mov_b32 s52, s36
    s_mov_b32 s53, s37
    MKV s53, s54, s55                           // dt
    s_mov_b32 s56, s38
    s_mov_b32 s57, s39
    MKV s57, s58, s59                           // state
    s_mov_b32 s64, s40
    s_mov_b32 s65, s41
    MKV s65, s66, s67                           // out
    v_lshrrev_b32 v2, 5, v0
    v_and_b32 v1, 31, v0
    s_lshl_b32 s68, s2, 2
    v_add_u32 v3, vcc, s68, v2                  // v_idx
    v_lshrrev_b32 v4, 7, v3                     // h
    s_sub_u32 s68, s42, 1
    v_and_b32 v5, s68, v4                       // kh
    v_lshlrev_b32 v5, 7, v5
    v_lshlrev_b32 v6, 2, v1
    v_add_u32 v5, vcc, v5, v6
    v_lshlrev_b32 v5, 2, v5                     // q/k offset
    v_lshlrev_b32 v6, 2, v3                     // v / out offset
    v_lshlrev_b32 v7, 2, v4                     // a/b/A/dt offset
    v_lshlrev_b32 v8, 7, v3
    v_lshlrev_b32 v9, 2, v1
    v_add_u32 v8, vcc, v8, v9
    v_lshlrev_b32 v8, 2, v8                     // state offset
    v_mov_b32 v9, v6                            // out offset
    buffer_load_dwordx4 v[32:35], v8, s[56:59], 0 offen glc
    buffer_load_dword v10, v7, s[48:51], 0 offen
    buffer_load_dword v11, v7, s[52:55], 0 offen
    s_lshl_b32 s68, s42, 9                      // q/k step
    s_lshl_b32 s69, s44, 2                      // v step
    s_lshl_b32 s70, s43, 2                      // a/b step
    s_lshl_b32 s71, s43, 9                      // out step
    s_mov_b32 s72, s45
    s_waitcnt vmcnt(0)
.Ld_lp:
    buffer_load_dwordx4 v[24:27], v5, s[8:11], 0 offen glc
    buffer_load_dwordx4 v[28:31], v5, s[4:7], 0 offen glc
    buffer_load_dword v36, v7, s[16:19], 0 offen glc
    buffer_load_dword v37, v7, s[20:23], 0 offen glc
    buffer_load_dword v38, v6, s[12:15], 0 offen glc
    s_waitcnt vmcnt(0)
    v_add_f32 v36, v36, v11                     // x = a + dt
    SIGMOID v37                                 // beta
    v_and_b32 v41, 0x7fffffff, v36
    v_mul_f32 v41, 0xbfb8aa3b, v41
    v_exp_f32 v41, v41                          // u = exp(-|x|)
    v_add_f32 v42, 1.0, v41
    v_add_f32 v43, -1.0, v42
    v_sub_f32 v43, v41, v43                     // lo = u - ((1+u) - 1)
    v_rcp_f32 v44, v42
    v_log_f32 v45, v42
    v_mul_f32 v43, v43, v44
    v_mac_f32 v43, 0x3f317218, v45              // ln(1+u)
    v_max_f32 v46, 0, v36
    v_add_f32 v36, v46, v43                     // softplus(x)
    v_mul_f32 v36, v36, v10
    v_mul_f32 v36, 0x3fb8aa3b, v36
    v_exp_f32 v36, v36                          // g
    v_mul_f32 v39, v24, v32
    v_mac_f32 v39, v25, v33
    v_mac_f32 v39, v26, v34
    v_mac_f32 v39, v27, v35
    HSUM32 v39, v40
    v_mul_f32 v39, v39, v36
    v_sub_f32 v39, v38, v39
    v_mul_f32 v39, v39, v37                     // delta
    v_mul_f32 v32, v32, v36
    v_mul_f32 v33, v33, v36
    v_mul_f32 v34, v34, v36
    v_mul_f32 v35, v35, v36
    v_mac_f32 v32, v24, v39
    v_mac_f32 v33, v25, v39
    v_mac_f32 v34, v26, v39
    v_mac_f32 v35, v27, v39
    v_mul_f32 v40, v28, v32
    v_mac_f32 v40, v29, v33
    v_mac_f32 v40, v30, v34
    v_mac_f32 v40, v31, v35
    HSUM32 v40, v41
    v_mul_f32 v40, 0x3db504f3, v40              // / sqrt(128)
    s_mov_b64 s[60:61], exec
    v_cmp_eq_u32 vcc, 0, v1
    s_and_b64 exec, exec, vcc
    buffer_store_dword v40, v9, s[64:67], 0 offen
    s_waitcnt expcnt(0)
    s_mov_b64 exec, s[60:61]
    v_add_u32 v5, vcc, s68, v5
    v_add_u32 v6, vcc, s69, v6
    v_add_u32 v7, vcc, s70, v7
    v_add_u32 v9, vcc, s71, v9
    s_sub_u32 s72, s72, 1
    s_cmp_lg_u32 s72, 0
    s_cbranch_scc1 .Ld_lp
    buffer_store_dwordx4 v[32:35], v8, s[56:59], 0 offen
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_qk_norm_rope_kv / k_qk_norm_rope_kv_half: per-head RMSNorm of Q and K,
// split-half partial RoPE, K and V stored to the cache at start_pos + b
// (f32, or f16 for _half). Q goes to sq_out in f32.
// grid = (nhead + 2 * nkv, T, 1), block = 128
// +0 sqkv ([T, 2*qwidth], per head hdim Q then hdim gate), +8 sk_in, +0x10 sv_in,
// +0x18 sq_out, +0x20 k_cache, +0x28 v_cache, +0x30 qn [hdim], +0x38 kn [hdim],
// +0x40 rope ([T, rope_dim]: cos[half] then sin[half]), +0x48 state (+4 start_pos),
// +0x50 u32 nhead, +0x54 u32 nkv, +0x58 u32 hdim (128 or 256),
// +0x5c u32 rope_dim, +0x60 f32 eps, +0x64 f32 1/hdim
.macro ST_EL off, val
    s_cmp_eq_u32 s54, 2
    s_cbranch_scc1 1f
    v_lshlrev_b32 v60, 2, \off
    buffer_store_dword \val, v60, s[8:11], 0 offen
    s_waitcnt expcnt(0)
    s_branch 2f
1:
    v_lshlrev_b32 v60, 1, \off
    v_cvt_f16_f32 v61, \val
    buffer_store_short v61, v60, s[8:11], 0 offen
    s_waitcnt expcnt(0)
2:
.endm

// \out = RoPE(element \e) from the normalised head in LDS [16 + e*4]
.macro ROPE_EL e, xn, out
    v_mov_b32 \out, \xn
    v_cmp_gt_u32 vcc, s47, \e
    s_and_saveexec_b64 s[60:61], vcc
    v_cmp_gt_u32_e64 s[62:63], s55, \e          // e < half
    v_subrev_u32 v40, vcc, s55, \e              // e - half
    v_add_u32 v41, vcc, s55, \e                 // e + half
    v_cndmask_b32_e64 v42, v40, \e, s[62:63]    // i
    v_cndmask_b32_e64 v43, v40, v41, s[62:63]   // partner
    v_cndmask_b32_e64 v44, \e, v41, s[62:63]    // half + i
    v_lshlrev_b32 v42, 2, v42
    v_lshlrev_b32 v44, 2, v44
    v_lshlrev_b32 v43, 2, v43
    buffer_load_dword v45, v42, s[16:19], 0 offen glc
    buffer_load_dword v46, v44, s[16:19], 0 offen glc
    ds_read_b32 v47, v43 offset:16
    s_waitcnt vmcnt(0) lgkmcnt(0)
    v_xor_b32 v48, 0x80000000, v46
    v_cndmask_b32_e64 v46, v46, v48, s[62:63]   // -sin for the first half
    v_mul_f32 \out, \xn, v45
    v_mac_f32 \out, v47, v46
    s_mov_b64 exec, s[60:61]
.endm

.macro QK_NORM_ROPE_KV name, es
.p2align 8
\name:
    s_load_dwordx16 s[24:39], s[0:1], 0x0
    s_load_dwordx8 s[40:47], s[0:1], 0x40
    s_load_dwordx2 s[48:49], s[0:1], 0x60
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s20, s42
    s_mov_b32 s21, s43
    MKV s21, s22, s23
    v_mov_b32 v1, 4
    buffer_load_dword v1, v1, s[20:23], 0 offen glc
    s_waitcnt vmcnt(0)
    v_readfirstlane_b32 s50, v1                 // start_pos
    s_mul_i32 s51, s45, s46                     // kvwidth
    s_lshr_b32 s55, s47, 1                      // half
    s_mul_i32 s52, s3, s47
    s_lshl_b32 s52, s52, 2
    MKVO s16, s17, s18, s19, s40, s41, s52      // rope row b
    s_add_u32 s52, s44, s45                     // nhead + nkv
    s_cmp_ge_u32 s2, s52
    s_cbranch_scc1 .Lqk_v\@
    s_cmp_lt_u32 s2, s44
    s_cbranch_scc0 .Lqk_k\@
    // Q head
    s_mul_i32 s53, s44, s46                     // qwidth
    s_mul_i32 s53, s3, s53
    s_mul_i32 s56, s2, s46
    s_add_u32 s53, s53, s56                     // b*qwidth + h*hdim
    s_lshl_b32 s56, s53, 3
    MKVO s4, s5, s6, s7, s24, s25, s56          // in
    s_lshl_b32 s56, s53, 2
    MKVO s8, s9, s10, s11, s30, s31, s56        // out (f32)
    s_mov_b32 s12, s36
    s_mov_b32 s13, s37
    MKV s13, s14, s15                           // qn
    s_mov_b32 s54, 4
    s_branch .Lqk_norm\@
.Lqk_k\@:
    s_sub_u32 s53, s2, s44                      // kh
    s_mul_i32 s56, s3, s51
    s_mul_i32 s57, s53, s46
    s_add_u32 s56, s56, s57
    s_lshl_b32 s56, s56, 2
    MKVO s4, s5, s6, s7, s26, s27, s56
    s_add_u32 s56, s50, s3
    s_mul_i32 s56, s56, s51
    s_add_u32 s56, s56, s57
    s_mul_i32 s56, s56, \es
    MKVO s8, s9, s10, s11, s32, s33, s56
    s_mov_b32 s12, s38
    s_mov_b32 s13, s39
    MKV s13, s14, s15                           // kn
    s_mov_b32 s54, \es
.Lqk_norm\@:
    v_lshlrev_b32 v1, 2, v0
    v_add_u32 v2, vcc, 0x80, v0                 // e1 = tid + 128
    s_cmp_eq_u32 s46, 256
    s_cselect_b32 s57, 1, 0                     // has e1
    buffer_load_dword v4, v1, s[4:7], 0 offen glc
    buffer_load_dword v6, v1, s[12:15], 0 offen
    v_mov_b32 v5, 0
    v_mov_b32 v7, 0
    s_cmp_eq_u32 s57, 0
    s_cbranch_scc1 .Lqk_l1\@
    buffer_load_dword v5, v1, s[4:7], 0 offen offset:512 glc
    buffer_load_dword v7, v1, s[12:15], 0 offen offset:512
.Lqk_l1\@:
    s_waitcnt vmcnt(0)
    v_mul_f32 v8, v4, v4
    v_mac_f32 v8, v5, v5
    BSUM128 v8, v9
    v_mul_f32 v8, s49, v8
    v_add_f32 v8, s48, v8
    v_rsq_f32 v8, v8
    v_mul_f32 v4, v4, v8
    v_mul_f32 v4, v4, v6                        // xn0
    v_mul_f32 v5, v5, v8
    v_mul_f32 v5, v5, v7                        // xn1
    ds_write_b32 v1, v4 offset:16
    ds_write_b32 v1, v5 offset:528
    s_waitcnt lgkmcnt(0)
    s_barrier
    ROPE_EL v0, v4, v10
    ST_EL v0, v10
    s_cmp_eq_u32 s57, 0
    s_cbranch_scc1 .Lqk_end\@
    ROPE_EL v2, v5, v11
    ST_EL v2, v11
    s_branch .Lqk_end\@
.Lqk_v\@:
    s_sub_u32 s53, s2, s52                      // vh
    s_mul_i32 s56, s3, s51
    s_mul_i32 s57, s53, s46
    s_add_u32 s56, s56, s57
    s_lshl_b32 s56, s56, 2
    MKVO s4, s5, s6, s7, s28, s29, s56
    s_add_u32 s56, s50, s3
    s_mul_i32 s56, s56, s51
    s_add_u32 s56, s56, s57
    s_mul_i32 s56, s56, \es
    MKVO s8, s9, s10, s11, s34, s35, s56
    s_mov_b32 s54, \es
    v_lshlrev_b32 v1, 2, v0
    v_add_u32 v2, vcc, 0x80, v0
    buffer_load_dword v4, v1, s[4:7], 0 offen glc
    s_waitcnt vmcnt(0)
    ST_EL v0, v4
    s_cmp_eq_u32 s46, 256
    s_cbranch_scc0 .Lqk_end\@
    buffer_load_dword v5, v1, s[4:7], 0 offen offset:512 glc
    s_waitcnt vmcnt(0)
    ST_EL v2, v5
.Lqk_end\@:
    s_waitcnt vmcnt(0)
    s_endpgm
.endm

// @k k_qk_norm_rope_kv vgpr=72 sgpr=80 lds=1040 block=128
QK_NORM_ROPE_KV k_qk_norm_rope_kv, 4
// @k k_qk_norm_rope_kv_half vgpr=72 sgpr=80 lds=1040 block=128
QK_NORM_ROPE_KV k_qk_norm_rope_kv_half, 2

// ----------------------------------------------------------------------------
// k_attn_gate_{128,256}[_half]: decode attention over the K/V cache, 4 warps
// (32-lane halves) striding the tokens 0..start_pos+b with an online softmax,
// merged in LDS, times sigmoid(gate).
// grid = (nhead, T, 1), block = 128
// +0 sq [T, nhead*hdim], +8 k_cache, +0x10 v_cache ([seq, nkv*hdim], f32 or
// f16), +0x18 sqkv (gate = second hdim of each head), +0x20 out, +0x28 state
// (+4 start_pos), +0x30 u32 nhead, +0x34 u32 nkv, +0x38 u32 gqa_shift,
// +0x3c f32 scale
// 4 f16 -> 4 f32 in place: \r0/\r1 hold the packed halfs on entry
.macro H4 r0, r1, r2, r3
    v_lshrrev_b32 v59, 16, \r1
    v_cvt_f32_f16 \r3, v59
    v_cvt_f32_f16 \r2, \r1
    v_lshrrev_b32 v59, 16, \r0
    v_cvt_f32_f16 \r1, v59
    v_cvt_f32_f16 \r0, \r0
.endm

.macro ATTN_GATE name, hd, es, st=0
.p2align 8
\name:
.if \st
    s_mov_b32 s47, s4                           // stripe (group id z)
    s_load_dwordx2 s[48:49], s[0:1], 0x40       // stripe scratch
.endif
    s_load_dwordx16 s[24:39], s[0:1], 0x0
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s20, s34
    s_mov_b32 s21, s35
    MKV s21, s22, s23
    v_mov_b32 v1, 4
    buffer_load_dword v1, v1, s[20:23], 0 offen glc
    s_waitcnt vmcnt(0)
    v_readfirstlane_b32 s40, v1
    s_add_u32 s41, s40, s3                      // max_t
    s_lshr_b32 s42, s2, s38                     // kv head
    s_mul_i32 s43, s3, s36
    s_add_u32 s43, s43, s2                      // b*nhead + h
    s_mul_i32 s44, s43, \hd*4
    MKVO s4, s5, s6, s7, s24, s25, s44          // q
    MKVO s20, s21, s22, s23, s32, s33, s44      // out
.if \st
    s_lshl_b32 s52, s2, 3
    s_add_u32 s52, s52, s47                     // h * 8 + stripe
    s_mul_i32 s53, s52, \hd*4
    MKVO s20, s21, s22, s23, s48, s49, s53      // O of this stripe
    s_lshl_b32 s52, s52, 3
    s_mul_i32 s53, s36, 8*\hd*4
    s_add_u32 s52, s52, s53                     // its (m, l) offset
    s_mov_b32 s60, s48
    s_mov_b32 s61, s49
    MKV s61, s62, s63
.endif
    s_mul_i32 s44, s43, \hd*8
    s_add_u32 s44, s44, \hd*4
    MKVO s16, s17, s18, s19, s30, s31, s44      // gate
    s_mul_i32 s44, s42, \hd*\es
    MKVO s8, s9, s10, s11, s26, s27, s44        // k_cache head
    MKVO s12, s13, s14, s15, s28, s29, s44      // v_cache head
    s_mul_i32 s45, s37, \hd*\es                 // token stride
.if \st
    s_lshl_b32 s46, s45, 5                      // 32 tokens (8 stripes x 4 warps)
.else
    s_lshl_b32 s46, s45, 2                      // 4 tokens
.endif
    v_lshrrev_b32 v2, 5, v0
    v_and_b32 v1, 31, v0
    v_lshlrev_b32 v3, 4, v1                     // lane * 16
    buffer_load_dwordx4 v[32:35], v3, s[4:7], 0 offen glc
.if \hd == 256
    buffer_load_dwordx4 v[36:39], v3, s[4:7], 0 offen offset:512 glc
.endif
    v_mov_b32 v40, 0
    v_mov_b32 v41, 0
    v_mov_b32 v42, 0
    v_mov_b32 v43, 0
    v_mov_b32 v44, 0
    v_mov_b32 v45, 0
    v_mov_b32 v46, 0
    v_mov_b32 v47, 0
    v_mov_b32 v48, 0xf149f2ca                   // m = -1e30
    v_mov_b32 v49, 0                            // l
.if \st
    s_lshl_b32 s54, s47, 2
    v_add_u32 v50, vcc, s54, v2                 // t = stripe * 4 + warp
.else
    v_mov_b32 v50, v2                           // t = warp
.endif
    v_mul_lo_u32 v51, v50, s45
    v_mul_u32_u24 v4, \es*4, v1
    v_add_u32 v51, vcc, v51, v4                 // KV byte offset
    s_waitcnt vmcnt(0)
    s_mov_b64 s[56:57], exec
.La_lp\@:
    v_cmp_ge_u32 vcc, s41, v50
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .La_done\@
.if \es == 4
    buffer_load_dwordx4 v[16:19], v51, s[8:11], 0 offen glc
    buffer_load_dwordx4 v[24:27], v51, s[12:15], 0 offen glc
.if \hd == 256
    buffer_load_dwordx4 v[20:23], v51, s[8:11], 0 offen offset:512 glc
    buffer_load_dwordx4 v[28:31], v51, s[12:15], 0 offen offset:512 glc
.endif
    s_waitcnt vmcnt(0)
.else
    buffer_load_dwordx2 v[16:17], v51, s[8:11], 0 offen glc
    buffer_load_dwordx2 v[24:25], v51, s[12:15], 0 offen glc
.if \hd == 256
    buffer_load_dwordx2 v[20:21], v51, s[8:11], 0 offen offset:256 glc
    buffer_load_dwordx2 v[28:29], v51, s[12:15], 0 offen offset:256 glc
.endif
    s_waitcnt vmcnt(0)
    H4 v16, v17, v18, v19
    H4 v24, v25, v26, v27
.if \hd == 256
    H4 v20, v21, v22, v23
    H4 v28, v29, v30, v31
.endif
.endif
    v_mul_f32 v52, v16, v32
    v_mac_f32 v52, v17, v33
    v_mac_f32 v52, v18, v34
    v_mac_f32 v52, v19, v35
.if \hd == 256
    v_mac_f32 v52, v20, v36
    v_mac_f32 v52, v21, v37
    v_mac_f32 v52, v22, v38
    v_mac_f32 v52, v23, v39
.endif
    HSUM32 v52, v53
    v_mul_f32 v52, s39, v52                     // score
    v_max_f32 v53, v48, v52                     // new m
    v_sub_f32 v54, v48, v53
    v_mul_f32 v54, 0x3fb8aa3b, v54
    v_exp_f32 v54, v54                          // alpha
    v_sub_f32 v55, v52, v53
    v_mul_f32 v55, 0x3fb8aa3b, v55
    v_exp_f32 v55, v55                          // p
    v_mov_b32 v48, v53
    v_mul_f32 v49, v49, v54
    v_add_f32 v49, v49, v55
    v_mul_f32 v40, v40, v54
    v_mul_f32 v41, v41, v54
    v_mul_f32 v42, v42, v54
    v_mul_f32 v43, v43, v54
    v_mac_f32 v40, v24, v55
    v_mac_f32 v41, v25, v55
    v_mac_f32 v42, v26, v55
    v_mac_f32 v43, v27, v55
.if \hd == 256
    v_mul_f32 v44, v44, v54
    v_mul_f32 v45, v45, v54
    v_mul_f32 v46, v46, v54
    v_mul_f32 v47, v47, v54
    v_mac_f32 v44, v28, v55
    v_mac_f32 v45, v29, v55
    v_mac_f32 v46, v30, v55
    v_mac_f32 v47, v31, v55
.endif
.if \st
    v_add_u32 v50, vcc, 32, v50
.else
    v_add_u32 v50, vcc, 4, v50
.endif
    v_add_u32 v51, vcc, s46, v51
    s_branch .La_lp\@
.La_done\@:
    s_mov_b64 exec, s[56:57]
    // publish m, l at [w*4], [16 + w*4]; O_w[e] at 0x100 + w*1024 + e*4
    v_lshlrev_b32 v4, 2, v2
    ds_write_b32 v4, v48
    ds_write_b32 v4, v49 offset:16
    v_lshlrev_b32 v5, 10, v2
    v_add_u32 v5, vcc, v5, v3
    ds_write_b128 v5, v[40:43] offset:256
.if \hd == 256
    ds_write_b128 v5, v[44:47] offset:768
.endif
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_mov_b32 v4, 0
    ds_read_b128 v[16:19], v4
    ds_read_b128 v[20:23], v4 offset:16
    s_waitcnt lgkmcnt(0)
    v_max_f32 v24, v16, v17
    v_max_f32 v25, v18, v19
    v_max_f32 v24, v24, v25                     // m_max
    v_sub_f32 v28, v16, v24
    v_sub_f32 v29, v17, v24
    v_sub_f32 v30, v18, v24
    v_sub_f32 v31, v19, v24
    v_mul_f32 v28, 0x3fb8aa3b, v28
    v_mul_f32 v29, 0x3fb8aa3b, v29
    v_mul_f32 v30, 0x3fb8aa3b, v30
    v_mul_f32 v31, 0x3fb8aa3b, v31
    v_exp_f32 v28, v28
    v_exp_f32 v29, v29
    v_exp_f32 v30, v30
    v_exp_f32 v31, v31
    v_cmp_lt_f32 vcc, 0, v20
    v_cndmask_b32 v28, 0, v28, vcc
    v_cmp_lt_f32 vcc, 0, v21
    v_cndmask_b32 v29, 0, v29, vcc
    v_cmp_lt_f32 vcc, 0, v22
    v_cndmask_b32 v30, 0, v30, vcc
    v_cmp_lt_f32 vcc, 0, v23
    v_cndmask_b32 v31, 0, v31, vcc
    v_mul_f32 v25, v20, v28
    v_mac_f32 v25, v21, v29
    v_mac_f32 v25, v22, v30
    v_mac_f32 v25, v23, v31
    v_lshlrev_b32 v6, 2, v0                     // element tid
.if \st
    // the stripe's partial: m = v24, l = v25, O[e] unnormalised
    .irp o, 0, 512
    .if \o == 0 || \hd == 256
    ds_read_b32 v10, v6 offset:256+\o
    ds_read_b32 v11, v6 offset:1280+\o
    ds_read_b32 v12, v6 offset:2304+\o
    ds_read_b32 v13, v6 offset:3328+\o
    s_waitcnt lgkmcnt(0)
    v_mul_f32 v14, v10, v28
    v_mac_f32 v14, v11, v29
    v_mac_f32 v14, v12, v30
    v_mac_f32 v14, v13, v31
    buffer_store_dword v14, v6, s[20:23], 0 offen offset:\o
    s_waitcnt expcnt(0)
    .endif
    .endr
    v_cmp_eq_u32 vcc, 0, v0
    s_and_b64 exec, exec, vcc
    v_mov_b32 v6, 0
    buffer_store_dwordx2 v[24:25], v6, s[60:63], s52 offen
    s_waitcnt vmcnt(0) expcnt(0)
    s_endpgm
.else
    v_rcp_f32 v25, v25
    v_mul_f32 v28, v28, v25
    v_mul_f32 v29, v29, v25
    v_mul_f32 v30, v30, v25
    v_mul_f32 v31, v31, v25
    buffer_load_dword v8, v6, s[16:19], 0 offen glc
    ds_read_b32 v10, v6 offset:256
    ds_read_b32 v11, v6 offset:1280
    ds_read_b32 v12, v6 offset:2304
    ds_read_b32 v13, v6 offset:3328
    s_waitcnt vmcnt(0) lgkmcnt(0)
    SIGMOID v8
    v_mul_f32 v14, v10, v28
    v_mac_f32 v14, v11, v29
    v_mac_f32 v14, v12, v30
    v_mac_f32 v14, v13, v31
    v_mul_f32 v14, v14, v8
    buffer_store_dword v14, v6, s[20:23], 0 offen
    s_waitcnt expcnt(0)
.if \hd == 256
    buffer_load_dword v8, v6, s[16:19], 0 offen offset:512 glc
    ds_read_b32 v10, v6 offset:768
    ds_read_b32 v11, v6 offset:1792
    ds_read_b32 v12, v6 offset:2816
    ds_read_b32 v13, v6 offset:3840
    s_waitcnt vmcnt(0) lgkmcnt(0)
    SIGMOID v8
    v_mul_f32 v14, v10, v28
    v_mac_f32 v14, v11, v29
    v_mac_f32 v14, v12, v30
    v_mac_f32 v14, v13, v31
    v_mul_f32 v14, v14, v8
    buffer_store_dword v14, v6, s[20:23], 0 offen offset:512
.endif
    s_waitcnt vmcnt(0)
    s_endpgm
.endif
.endm

// @k k_attn_gate_128 vgpr=64 sgpr=64 lds=4352 block=128
ATTN_GATE k_attn_gate_128, 128, 4
// @k k_attn_gate_256 vgpr=64 sgpr=64 lds=4352 block=128
ATTN_GATE k_attn_gate_256, 256, 4
// @k k_attn_gate_128_half vgpr=64 sgpr=64 lds=4352 block=128
ATTN_GATE k_attn_gate_128_half, 128, 2
// @k k_attn_gate_256_half vgpr=64 sgpr=64 lds=4352 block=128
ATTN_GATE k_attn_gate_256_half, 256, 2

// ----------------------------------------------------------------------------
// Long-context decode attention (position >= 1024, T = 1, hdim 256, f16 KV):
// k_attn_gate_256_stripes spreads the tokens of a head over 8 workgroups
// (grid z = stripe; stripe z takes t = z*4 + warp + 32k) and writes each
// stripe's partial softmax (m, l, unnormalised O) to the scratch at +0x40:
// O at ((h*8 + z) * 256 + e) * 4, (m, l) at nhead*8*1024 + (h*8 + z) * 8.
// k_attn_merge_stripes combines the 8 partials and applies the gate.
// grid = (nhead, 1, 8) / (nhead, 1, 1)
// @k k_attn_gate_256_stripes vgpr=64 sgpr=72 lds=4352 block=128
ATTN_GATE k_attn_gate_256_stripes, 256, 2, 1

// @k k_attn_merge_stripes vgpr=64 sgpr=64 lds=0 block=256
.p2align 8
k_attn_merge_stripes:
    s_load_dwordx16 s[24:39], s[0:1], 0x0
    s_load_dwordx2 s[48:49], s[0:1], 0x40
    s_waitcnt lgkmcnt(0)
    s_mov_b32 s8, s48
    s_mov_b32 s9, s49
    MKV s9, s10, s11                            // scratch
    s_lshl_b32 s44, s2, 11                      // h * 256 * 8
    MKVO s16, s17, s18, s19, s30, s31, s44
    s_lshl_b32 s44, s2, 10                      // h * 256 * 4
    MKVO s20, s21, s22, s23, s32, s33, s44      // out
    s_mul_i32 s52, s36, 8*1024
    s_lshl_b32 s53, s2, 6
    s_add_u32 s52, s52, s53                     // (m, l) of head h
    s_lshl_b32 s53, s2, 13                      // O of head h, stripe 0
    s_add_u32 s54, s53, 4096                    // stripe 4
    v_mov_b32 v1, 0
    buffer_load_dwordx4 v[16:19], v1, s[8:11], s52 offen glc
    buffer_load_dwordx4 v[20:23], v1, s[8:11], s52 offen offset:16 glc
    buffer_load_dwordx4 v[24:27], v1, s[8:11], s52 offen offset:32 glc
    buffer_load_dwordx4 v[28:31], v1, s[8:11], s52 offen offset:48 glc
    v_lshlrev_b32 v6, 2, v0
    buffer_load_dword v40, v6, s[8:11], s53 offen glc
    buffer_load_dword v41, v6, s[8:11], s53 offen offset:1024 glc
    buffer_load_dword v42, v6, s[8:11], s53 offen offset:2048 glc
    buffer_load_dword v43, v6, s[8:11], s53 offen offset:3072 glc
    buffer_load_dword v44, v6, s[8:11], s54 offen glc
    buffer_load_dword v45, v6, s[8:11], s54 offen offset:1024 glc
    buffer_load_dword v46, v6, s[8:11], s54 offen offset:2048 glc
    buffer_load_dword v47, v6, s[8:11], s54 offen offset:3072 glc
    buffer_load_dword v8, v6, s[16:19], 0 offen offset:1024 glc   // gate
    s_waitcnt vmcnt(0)
    // m_s = v[16 + 2s], l_s = v[17 + 2s]
    v_max_f32 v2, v16, v18
    .irp i, 20, 22, 24, 26, 28, 30
    v_max_f32 v2, v2, v[\i]
    .endr
    v_mov_b32 v3, 0                             // sum w * l
    v_mov_b32 v4, 0                             // sum w * O
    .irp s, 0, 1, 2, 3, 4, 5, 6, 7
    v_sub_f32 v5, v[16+2*\s], v2
    v_mul_f32 v5, 0x3fb8aa3b, v5
    v_exp_f32 v5, v5
    v_cmp_lt_f32 vcc, 0, v[17+2*\s]
    v_cndmask_b32 v5, 0, v5, vcc
    v_mac_f32 v3, v5, v[17+2*\s]
    v_mac_f32 v4, v5, v[40+\s]
    .endr
    v_rcp_f32 v3, v3
    v_mul_f32 v4, v4, v3
    SIGMOID v8
    v_mul_f32 v4, v4, v8
    buffer_store_dword v4, v6, s[20:23], 0 offen
    s_waitcnt vmcnt(0) expcnt(0)
    s_endpgm

// ============================================================================
// Batched Q8_0 GEMVs for prefill: each Q8_0 block is read and dequantised
// once, then multiplied with up to 8 tokens' x (one accumulator per token).
// Same kernargs as the 1w kernels plus +0xf8 u32 T (tokens); grid y = (T + 7)
// / 8, one 8-token group per workgroup row (each group reads the weights
// anyway, so spreading them over workgroups costs no extra reads).
// host_device_gfx803.asm launch_ex switches to these when grid_y > 1.
//
// Per 256-column step the x tile of the token group (8 tokens x 256 floats
// = 8 KiB) goes straight from memory into LDS (buffer_load_dword ... lds,
// wave w: tokens 4w .. 4w + 3, 256 bytes per instruction), and every lane
// then reads its 8 columns per token from LDS: one memory wait per step
// instead of one per token, and no VGPRs for the tile. The weights are
// software-pipelined: once a step's weights are dequantised, the next
// step's weight loads are issued before this step's math; the next tile
// is loaded after the math, once every wave is done with this one.
// Groups of 16 tokens (weights read once per 15-token chunk) measured
// slower on the RX 580: the extra VGPRs cost occupancy, and LDS reads, not
// weight reads, bound these kernels. k_gemv_q8_1w_bt therefore computes two
// rows per half (each x read feeds both); swiglu stays at one row, since two
// need 124 VGPRs and measured slower at 2 waves per SIMD. Rows past M are
// clamped for loads (all threads take part in the tile and barriers) and
// masked at the store. LDS: token t, column c at (t * 256 + c) * 4.
// ============================================================================

// Q8_0 raw loads for this lane: quants (3 dwords around \qo) -> v[\r:\r+2],
// f16 scale -> v[\r+3]
.macro Q8LD w, qo, do, r
    v_and_b32 v26, -4, \qo
    buffer_load_dwordx3 v[\r:\r+2], v26, \w, 0 offen
    buffer_load_ushort v[\r+3], \do, \w, 0 offen
.endm

// After the loads: the 8 weights times the scale -> v[\b .. \b+7]
.macro Q8DQ qo, r, b
    v_and_b32 v27, 3, \qo
    v_alignbyte_b32 v26, v[\r+1], v[\r], v27
    v_alignbyte_b32 v27, v[\r+2], v[\r+1], v27
    v_cvt_f32_f16 v[\r+3], v[\r+3]
    v_bfe_i32 v[\b], v26, 0, 8
    v_bfe_i32 v[\b+1], v26, 8, 8
    v_bfe_i32 v[\b+2], v26, 16, 8
    v_ashrrev_i32 v[\b+3], 24, v26
    v_bfe_i32 v[\b+4], v27, 0, 8
    v_bfe_i32 v[\b+5], v27, 8, 8
    v_bfe_i32 v[\b+6], v27, 16, 8
    v_ashrrev_i32 v[\b+7], 24, v27
    .irp i, 0, 1, 2, 3, 4, 5, 6, 7
    v_cvt_f32_i32 v[\b+\i], v[\b+\i]
    v_mul_f32 v[\b+\i], v[\r+3], v[\b+\i]
    .endr
.endm

// v[\a] += dot(v[\b .. \b+7], v[\x .. \x+7])
.macro DOT8 a, b, x
    .irp i, 0, 1, 2, 3, 4, 5, 6, 7
    v_mac_f32 v[\a], v[\b+\i], v[\x+\i]
    .endr
.endm

// Setup shared by both kernels (after Q8_LANE_SETUP, s30 = M, s31 = K):
// v10 = clamped row * row_stride, v9 = lane in wave * 4 (tile load address),
// s42 = K * 4, s60 = first tile token of this wave, s61-s64 = its 4 tokens'
// x byte offsets in a token group, s65 = their first LDS row (bytes),
// s44 = first token of this workgroup's group (group id y * 8)
.macro BT_SETUP
    s_add_u32 s37, s30, -1
    v_min_u32 v9, s37, v3
    v_mul_lo_u32 v10, v9, s32
    s_lshl_b32 s42, s31, 2
    v_and_b32 v9, 63, v0
    v_lshlrev_b32 v9, 2, v9
    v_readfirstlane_b32 s60, v0
    s_lshr_b32 s60, s60, 6
    s_lshl_b32 s60, s60, 2
    s_mul_i32 s61, s60, s42
    s_add_u32 s62, s61, s42
    s_add_u32 s63, s62, s42
    s_add_u32 s64, s63, s42
    s_lshl_b32 s65, s60, 10
    s_lshl_b32 s44, s3, 3
.endm

// Group start: s40 = tokens (<= 8), x buffer at token s44, offsets reset,
// s39 = K / 256
.macro BT_GROUP
    s_sub_u32 s40, s43, s44
    s_min_u32 s40, s40, 8
    s_mul_i32 s36, s44, s42
    MKVO s8, s9, s10, s11, s26, s27, s36
    v_add_u32 v11, vcc, v10, v6
    v_add_u32 v12, vcc, v10, v7
    v_mov_b32 v13, v9
    s_lshr_b32 s39, s31, 8
.endm

// This step's x tile straight into LDS: this wave's tokens below s40, one
// 256-byte row piece per instruction (LDS address = M0 + offset + lane * 4).
// The caller has made sure every wave is done reading the previous tile.
.macro BT_TILE_DMA
    .irp i, 0, 1, 2, 3
    s_add_u32 s69, s60, \i
    s_cmp_le_u32 s40, s69
    s_cbranch_scc1 .Ltd_end\@
    s_add_u32 m0, s65, \i*1024
    buffer_load_dword v13, s[8:11], s[61+\i] offen lds
    buffer_load_dword v13, s[8:11], s[61+\i] offen offset:256 lds
    buffer_load_dword v13, s[8:11], s[61+\i] offen offset:512 lds
    buffer_load_dword v13, s[8:11], s[61+\i] offen offset:768 lds
    .endr
.Ltd_end\@:
    s_mov_b32 m0, -1
.endm

// Step start: this step's tile and weights loaded, every wave's tile part
// in LDS
.macro BT_TILE_WAIT
    s_waitcnt vmcnt(0)
    s_barrier
.endm

// x[8] of token \t from the LDS tile -> v[18:25]; to \skip when \t >= s40
.macro BTX t, skip
    s_cmp_le_u32 s40, \t
    s_cbranch_scc1 \skip
    ds_read_b128 v[18:21], v8 offset:\t*1024
    ds_read_b128 v[22:25], v8 offset:\t*1024+16
    s_waitcnt lgkmcnt(0)
.endm

.macro BT_ADVANCE
    v_add_u32 v11, vcc, 0x110, v11
    v_add_u32 v12, vcc, 0x110, v12
    v_add_u32 v13, vcc, 0x400, v13
    s_add_u32 s39, s39, -1
    s_cmp_lg_u32 s39, 0
.endm

// Store lanes: lane 0 of each half whose row \row < M (exec saved in s[58:59])
.macro BT_STORE_EXEC row=v3
    s_mov_b64 s[58:59], exec
    v_cmp_eq_u32 vcc, 0, v1
    s_and_b64 exec, exec, vcc
    v_cmp_gt_u32 vcc, s30, \row
    s_and_b64 exec, exec, vcc
.endm

// Token \t's result of k_gemv_q8_1w_bt for the row in \row: reduce
// v[\acc+\t], apply flags, store. \g tags the labels.
.macro BT1_ST t, skip, acc, row, g
    s_cmp_le_u32 s40, \t
    s_cbranch_scc1 \skip
    HSUM32 v[\acc+\t], v31
    s_add_u32 s45, s44, \t
    s_mul_i32 s46, s45, s30
    v_add_u32 v14, vcc, s46, \row
    v_lshlrev_b32 v14, 2, v14
    BT_STORE_EXEC \row
    s_cbranch_execz .Lbt1_skip_\g\t
    s_bitcmp1_b32 s33, 1
    s_cbranch_scc0 .Lbt1_nosig_\g\t
    s_lshl_b32 s46, s45, 2
    v_mov_b32 v15, 0
    buffer_load_dword v15, v15, s[16:19], s46 offen glc
    s_waitcnt vmcnt(0)
    SIGMOID v15
    v_mul_f32 v[\acc+\t], v[\acc+\t], v15
.Lbt1_nosig_\g\t:
    s_bitcmp1_b32 s33, 0
    s_cbranch_scc0 .Lbt1_store_\g\t
    buffer_load_dword v15, v14, s[12:15], 0 offen glc
    s_waitcnt vmcnt(0)
    v_add_f32 v[\acc+\t], v[\acc+\t], v15
.Lbt1_store_\g\t:
    buffer_store_dword v[\acc+\t], v14, s[12:15], 0 offen
    s_waitcnt expcnt(0)
.Lbt1_skip_\g\t:
    s_mov_b64 exec, s[58:59]
.endm

// ----------------------------------------------------------------------------
// k_gemv_q8_1w_bt: k_gemv_q8_1w for T tokens (flags bit0 add_res,
// bit1 *sigmoid(scale[b]); no multi_proj). Each 32-lane half computes two
// consecutive rows, so every x value read from LDS feeds two rows and a
// workgroup's x tile serves 8 rows. grid = ((M + 7) / 8, (T + 7) / 8, 1)
// VGPRs: row 0: offsets v11/v12, raw v14-17, w v40-47, acc v48-55;
// row 1: clamped row * stride v28, offsets v29/v30, raw v2-5, w v32-39,
// acc v56-63; x v18-25. The row (v3) is only needed for the stores, so it
// is recomputed there and its register holds row 1's raw weights.
// @k k_gemv_q8_1w_bt vgpr=64 sgpr=80 lds=8192 block=128
.p2align 8
k_gemv_q8_1w_bt:
    s_load_dwordx8 s[24:31], s[0:1], 0x0        // w x y M K
    s_load_dwordx4 s[32:35], s[0:1], 0x20       // row_stride flags scale
    s_load_dword s43, s[0:1], 0xf8              // T
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    v_lshrrev_b32 v2, 5, v0
    v_lshlrev_b32 v2, 1, v2
    s_lshl_b32 s36, s2, 3
    v_add_u32 v3, vcc, s36, v2                  // row 0 (row 1 = row 0 + 1)
    Q8_LANE_SETUP
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    s_mov_b32 s16, s34
    s_mov_b32 s17, s35
    MKV s17, s18, s19
    BT_SETUP
    v_add_u32 v28, vcc, 1, v3
    v_min_u32 v28, s37, v28                     // s37 = M - 1
    v_mul_lo_u32 v28, v28, s32
.Lb1_group:
    BT_GROUP
    v_add_u32 v29, vcc, v28, v6
    v_add_u32 v30, vcc, v28, v7
    .irp i, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
    v_mov_b32 v[\i], 0
    .endr
    s_barrier                                   // previous group's tile read
    BT_TILE_DMA
    Q8LD s[4:7], v12, v11, 14
    Q8LD s[4:7], v30, v29, 2
.Lb1_k:
    BT_TILE_WAIT
    Q8DQ v12, 14, 40
    Q8DQ v30, 2, 32
    v_add_u32 v29, vcc, 0x110, v29
    v_add_u32 v30, vcc, 0x110, v30
    BT_ADVANCE
    s_cbranch_scc0 .Lb1_math                    // last step: nothing to load
    // software pipeline: step k + 1's weights go out before step k's math
    Q8LD s[4:7], v12, v11, 14
    Q8LD s[4:7], v30, v29, 2
.Lb1_math:
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
    BTX \t, .Lb1_kn
    DOT8 48+\t, 40, 18
    DOT8 56+\t, 32, 18
    .endr
.Lb1_kn:
    s_cmp_lg_u32 s39, 0
    s_cbranch_scc0 .Lb1_done
    s_barrier                                   // every wave done with the tile
    BT_TILE_DMA
    s_branch .Lb1_k
.Lb1_done:
    v_lshrrev_b32 v3, 5, v0                     // row 0 again
    v_lshlrev_b32 v3, 1, v3
    s_lshl_b32 s36, s2, 3
    v_add_u32 v3, vcc, s36, v3
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
    BT1_ST \t, .Lb1_r1, 48, v3, a
    .endr
.Lb1_r1:
    v_add_u32 v16, vcc, 1, v3                   // row 1 (raw regs are free)
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
    BT1_ST \t, .Lb1_gn, 56, v16, b
    .endr
.Lb1_gn:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_gemv_q8_swiglu_1w_bt: k_gemv_q8_swiglu_1w for T tokens.
// grid = ((M + 3) / 4, (T + 7) / 8, 1)
// VGPRs: x v18-25, wu v32-39, wg v40-47, acc g v48-55, acc u v56-63
// @k k_gemv_q8_swiglu_1w_bt vgpr=64 sgpr=80 lds=8192 block=128
.p2align 8
k_gemv_q8_swiglu_1w_bt:
    s_load_dwordx8 s[24:31], s[0:1], 0x0        // wg x y M K
    s_load_dwordx4 s[32:35], s[0:1], 0x20       // row_stride - wu
    s_load_dword s43, s[0:1], 0xf8              // T
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    v_lshrrev_b32 v2, 5, v0
    s_lshl_b32 s36, s2, 2
    v_add_u32 v3, vcc, s36, v2                  // row
    Q8_LANE_SETUP
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s16, s34
    s_mov_b32 s17, s35
    MKV s17, s18, s19
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    BT_SETUP
.Lb2_group:
    BT_GROUP
    .irp i, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
    v_mov_b32 v[\i], 0
    .endr
    s_barrier                                   // previous group's tile read
    BT_TILE_DMA
    Q8LD s[4:7], v12, v11, 14
    Q8LD s[16:19], v12, v11, 28
.Lb2_k:
    BT_TILE_WAIT
    Q8DQ v12, 14, 40
    Q8DQ v12, 28, 32
    BT_ADVANCE
    s_cbranch_scc0 .Lb2_math                    // last step: nothing to load
    // software pipeline: step k + 1's weights go out before step k's math
    Q8LD s[4:7], v12, v11, 14
    Q8LD s[16:19], v12, v11, 28
.Lb2_math:
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
    BTX \t, .Lb2_kn
    DOT8 48+\t, 40, 18
    DOT8 56+\t, 32, 18
    .endr
.Lb2_kn:
    s_cmp_lg_u32 s39, 0
    s_cbranch_scc0 .Lb2_done
    s_barrier                                   // every wave done with the tile
    BT_TILE_DMA
    s_branch .Lb2_k
.Lb2_done:
    .irp t, 0, 1, 2, 3, 4, 5, 6, 7
    s_cmp_le_u32 s40, \t
    s_cbranch_scc1 .Lb2_gn
    HSUM32 v[48+\t], v31
    HSUM32 v[56+\t], v31
    SILU v[48+\t], v31
    v_mul_f32 v[48+\t], v[48+\t], v[56+\t]
    s_add_u32 s45, s44, \t
    s_mul_i32 s46, s45, s30
    v_add_u32 v14, vcc, s46, v3
    v_lshlrev_b32 v14, 2, v14
    BT_STORE_EXEC
    buffer_store_dword v[48+\t], v14, s[12:15], 0 offen
    s_waitcnt expcnt(0)
    s_mov_b64 exec, s[58:59]
    .endr
.Lb2_gn:
    s_waitcnt vmcnt(0)
    s_endpgm

// ============================================================================
// k_gemm_q8_g8: Q8_0 GEMM for prefill, Y[t][r] = sum_k W[r][k] * X[t][k].
// The k_gemv_q8_1w kargs plus +0xf8 T; flags bit0 add_res, bit1
// *sigmoid(scale[t]), bit2 y = silu(y) * result (the up pass of swiglu,
// after a gate pass into y). Needs M % 64 == 0 and K % 256 == 0.
// host_device_gfx803.asm launch_ex switches to it for T >= 16.
// One workgroup: 64 rows x 64 tokens, 256 threads in two halves that
// split K: half h takes the Q8_0 blocks h, h + 2, ... with its own LDS
// tiles (h * 8192), and at the end half 1 hands its sums to half 0
// through LDS. Two halves give twice the waves per workgroup (latency
// hiding) without more workgroups. Thread u = t & 127 of a half owns rows
// (u & 7) * 8 .. + 7 and tokens (u >> 3) * 4 .. + 3: 32 accumulators.
// Per 16-column step a half dequantises the weight tile (thread u: row
// u & 63, 8 columns from (u >> 6) * 8) and copies the x tile (token u & 63,
// same columns) to its LDS, k-major: A[k][row] at k * 256 + row * 4,
// B[k][token] at 4096 + k * 256 + token * 4. Each k reads 8 weights and 4
// x values (3 ds_read_b128) for 32 FMAs, so the LDS feeds 2.7 FMAs per
// float read (the batched GEMVs: 2). The next step's global loads go out
// before the step's math. Tokens past T are clamped for the loads and
// masked at the store.
// grid = (M / 64, (T + 63) / 64, 1)
// VGPRs: quants offset v1, scale offset v2, x offset v3, LDS write A v4 /
// B v5, LDS read A v6 / B v7, raw weights v8-11, x staging v12-19, setup
// and store temps v20-24, half v25, macro temps v26-27, operands v28-39 /
// v40-51, accumulators v52-83 (row r, token t: v52 + r * 4 + t)
// ============================================================================

// Global loads of one 16-column step: this thread's 8 quants and scale,
// and its token's 8 x values
.macro GM_LD
    Q8LD s[4:7], v1, v2, 8
    buffer_load_dwordx4 v[12:15], v3, s[8:11], 0 offen
    buffer_load_dwordx4 v[16:19], v3, s[8:11], 0 offen offset:16
.endm

// Step start: loads done, every wave done with the previous tiles; then
// dequantise and write both tiles (8 k-rows each), and wait for all waves
.macro GM_TILES
    s_waitcnt vmcnt(0)
    s_barrier
    Q8DQ v1, 8, 28
    ds_write2st64_b32 v4, v28, v29 offset1:1
    ds_write2st64_b32 v4, v30, v31 offset0:2 offset1:3
    ds_write2st64_b32 v4, v32, v33 offset0:4 offset1:5
    ds_write2st64_b32 v4, v34, v35 offset0:6 offset1:7
    ds_write2st64_b32 v5, v12, v13 offset1:1
    ds_write2st64_b32 v5, v14, v15 offset0:2 offset1:3
    ds_write2st64_b32 v5, v16, v17 offset0:4 offset1:5
    ds_write2st64_b32 v5, v18, v19 offset0:6 offset1:7
    s_waitcnt lgkmcnt(0)
    s_barrier
.endm

// 16 k of the LDS tiles: per k 8 weights and 4 x values for 32 FMAs;
// the next k's operands are read during this k's FMAs
.macro GM_MATH
    ds_read_b128 v[28:31], v6
    ds_read_b128 v[32:35], v6 offset:16
    ds_read_b128 v[36:39], v7
    ds_read_b128 v[40:43], v6 offset:256
    ds_read_b128 v[44:47], v6 offset:272
    ds_read_b128 v[48:51], v7 offset:256
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v28, v36
    v_mac_f32 v53, v28, v37
    v_mac_f32 v54, v28, v38
    v_mac_f32 v55, v28, v39
    v_mac_f32 v56, v29, v36
    v_mac_f32 v57, v29, v37
    v_mac_f32 v58, v29, v38
    v_mac_f32 v59, v29, v39
    v_mac_f32 v60, v30, v36
    v_mac_f32 v61, v30, v37
    v_mac_f32 v62, v30, v38
    v_mac_f32 v63, v30, v39
    v_mac_f32 v64, v31, v36
    v_mac_f32 v65, v31, v37
    v_mac_f32 v66, v31, v38
    v_mac_f32 v67, v31, v39
    v_mac_f32 v68, v32, v36
    v_mac_f32 v69, v32, v37
    v_mac_f32 v70, v32, v38
    v_mac_f32 v71, v32, v39
    v_mac_f32 v72, v33, v36
    v_mac_f32 v73, v33, v37
    v_mac_f32 v74, v33, v38
    v_mac_f32 v75, v33, v39
    v_mac_f32 v76, v34, v36
    v_mac_f32 v77, v34, v37
    v_mac_f32 v78, v34, v38
    v_mac_f32 v79, v34, v39
    v_mac_f32 v80, v35, v36
    v_mac_f32 v81, v35, v37
    v_mac_f32 v82, v35, v38
    v_mac_f32 v83, v35, v39
    ds_read_b128 v[28:31], v6 offset:512
    ds_read_b128 v[32:35], v6 offset:528
    ds_read_b128 v[36:39], v7 offset:512
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v40, v48
    v_mac_f32 v53, v40, v49
    v_mac_f32 v54, v40, v50
    v_mac_f32 v55, v40, v51
    v_mac_f32 v56, v41, v48
    v_mac_f32 v57, v41, v49
    v_mac_f32 v58, v41, v50
    v_mac_f32 v59, v41, v51
    v_mac_f32 v60, v42, v48
    v_mac_f32 v61, v42, v49
    v_mac_f32 v62, v42, v50
    v_mac_f32 v63, v42, v51
    v_mac_f32 v64, v43, v48
    v_mac_f32 v65, v43, v49
    v_mac_f32 v66, v43, v50
    v_mac_f32 v67, v43, v51
    v_mac_f32 v68, v44, v48
    v_mac_f32 v69, v44, v49
    v_mac_f32 v70, v44, v50
    v_mac_f32 v71, v44, v51
    v_mac_f32 v72, v45, v48
    v_mac_f32 v73, v45, v49
    v_mac_f32 v74, v45, v50
    v_mac_f32 v75, v45, v51
    v_mac_f32 v76, v46, v48
    v_mac_f32 v77, v46, v49
    v_mac_f32 v78, v46, v50
    v_mac_f32 v79, v46, v51
    v_mac_f32 v80, v47, v48
    v_mac_f32 v81, v47, v49
    v_mac_f32 v82, v47, v50
    v_mac_f32 v83, v47, v51
    ds_read_b128 v[40:43], v6 offset:768
    ds_read_b128 v[44:47], v6 offset:784
    ds_read_b128 v[48:51], v7 offset:768
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v28, v36
    v_mac_f32 v53, v28, v37
    v_mac_f32 v54, v28, v38
    v_mac_f32 v55, v28, v39
    v_mac_f32 v56, v29, v36
    v_mac_f32 v57, v29, v37
    v_mac_f32 v58, v29, v38
    v_mac_f32 v59, v29, v39
    v_mac_f32 v60, v30, v36
    v_mac_f32 v61, v30, v37
    v_mac_f32 v62, v30, v38
    v_mac_f32 v63, v30, v39
    v_mac_f32 v64, v31, v36
    v_mac_f32 v65, v31, v37
    v_mac_f32 v66, v31, v38
    v_mac_f32 v67, v31, v39
    v_mac_f32 v68, v32, v36
    v_mac_f32 v69, v32, v37
    v_mac_f32 v70, v32, v38
    v_mac_f32 v71, v32, v39
    v_mac_f32 v72, v33, v36
    v_mac_f32 v73, v33, v37
    v_mac_f32 v74, v33, v38
    v_mac_f32 v75, v33, v39
    v_mac_f32 v76, v34, v36
    v_mac_f32 v77, v34, v37
    v_mac_f32 v78, v34, v38
    v_mac_f32 v79, v34, v39
    v_mac_f32 v80, v35, v36
    v_mac_f32 v81, v35, v37
    v_mac_f32 v82, v35, v38
    v_mac_f32 v83, v35, v39
    ds_read_b128 v[28:31], v6 offset:1024
    ds_read_b128 v[32:35], v6 offset:1040
    ds_read_b128 v[36:39], v7 offset:1024
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v40, v48
    v_mac_f32 v53, v40, v49
    v_mac_f32 v54, v40, v50
    v_mac_f32 v55, v40, v51
    v_mac_f32 v56, v41, v48
    v_mac_f32 v57, v41, v49
    v_mac_f32 v58, v41, v50
    v_mac_f32 v59, v41, v51
    v_mac_f32 v60, v42, v48
    v_mac_f32 v61, v42, v49
    v_mac_f32 v62, v42, v50
    v_mac_f32 v63, v42, v51
    v_mac_f32 v64, v43, v48
    v_mac_f32 v65, v43, v49
    v_mac_f32 v66, v43, v50
    v_mac_f32 v67, v43, v51
    v_mac_f32 v68, v44, v48
    v_mac_f32 v69, v44, v49
    v_mac_f32 v70, v44, v50
    v_mac_f32 v71, v44, v51
    v_mac_f32 v72, v45, v48
    v_mac_f32 v73, v45, v49
    v_mac_f32 v74, v45, v50
    v_mac_f32 v75, v45, v51
    v_mac_f32 v76, v46, v48
    v_mac_f32 v77, v46, v49
    v_mac_f32 v78, v46, v50
    v_mac_f32 v79, v46, v51
    v_mac_f32 v80, v47, v48
    v_mac_f32 v81, v47, v49
    v_mac_f32 v82, v47, v50
    v_mac_f32 v83, v47, v51
    ds_read_b128 v[40:43], v6 offset:1280
    ds_read_b128 v[44:47], v6 offset:1296
    ds_read_b128 v[48:51], v7 offset:1280
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v28, v36
    v_mac_f32 v53, v28, v37
    v_mac_f32 v54, v28, v38
    v_mac_f32 v55, v28, v39
    v_mac_f32 v56, v29, v36
    v_mac_f32 v57, v29, v37
    v_mac_f32 v58, v29, v38
    v_mac_f32 v59, v29, v39
    v_mac_f32 v60, v30, v36
    v_mac_f32 v61, v30, v37
    v_mac_f32 v62, v30, v38
    v_mac_f32 v63, v30, v39
    v_mac_f32 v64, v31, v36
    v_mac_f32 v65, v31, v37
    v_mac_f32 v66, v31, v38
    v_mac_f32 v67, v31, v39
    v_mac_f32 v68, v32, v36
    v_mac_f32 v69, v32, v37
    v_mac_f32 v70, v32, v38
    v_mac_f32 v71, v32, v39
    v_mac_f32 v72, v33, v36
    v_mac_f32 v73, v33, v37
    v_mac_f32 v74, v33, v38
    v_mac_f32 v75, v33, v39
    v_mac_f32 v76, v34, v36
    v_mac_f32 v77, v34, v37
    v_mac_f32 v78, v34, v38
    v_mac_f32 v79, v34, v39
    v_mac_f32 v80, v35, v36
    v_mac_f32 v81, v35, v37
    v_mac_f32 v82, v35, v38
    v_mac_f32 v83, v35, v39
    ds_read_b128 v[28:31], v6 offset:1536
    ds_read_b128 v[32:35], v6 offset:1552
    ds_read_b128 v[36:39], v7 offset:1536
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v40, v48
    v_mac_f32 v53, v40, v49
    v_mac_f32 v54, v40, v50
    v_mac_f32 v55, v40, v51
    v_mac_f32 v56, v41, v48
    v_mac_f32 v57, v41, v49
    v_mac_f32 v58, v41, v50
    v_mac_f32 v59, v41, v51
    v_mac_f32 v60, v42, v48
    v_mac_f32 v61, v42, v49
    v_mac_f32 v62, v42, v50
    v_mac_f32 v63, v42, v51
    v_mac_f32 v64, v43, v48
    v_mac_f32 v65, v43, v49
    v_mac_f32 v66, v43, v50
    v_mac_f32 v67, v43, v51
    v_mac_f32 v68, v44, v48
    v_mac_f32 v69, v44, v49
    v_mac_f32 v70, v44, v50
    v_mac_f32 v71, v44, v51
    v_mac_f32 v72, v45, v48
    v_mac_f32 v73, v45, v49
    v_mac_f32 v74, v45, v50
    v_mac_f32 v75, v45, v51
    v_mac_f32 v76, v46, v48
    v_mac_f32 v77, v46, v49
    v_mac_f32 v78, v46, v50
    v_mac_f32 v79, v46, v51
    v_mac_f32 v80, v47, v48
    v_mac_f32 v81, v47, v49
    v_mac_f32 v82, v47, v50
    v_mac_f32 v83, v47, v51
    ds_read_b128 v[40:43], v6 offset:1792
    ds_read_b128 v[44:47], v6 offset:1808
    ds_read_b128 v[48:51], v7 offset:1792
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v28, v36
    v_mac_f32 v53, v28, v37
    v_mac_f32 v54, v28, v38
    v_mac_f32 v55, v28, v39
    v_mac_f32 v56, v29, v36
    v_mac_f32 v57, v29, v37
    v_mac_f32 v58, v29, v38
    v_mac_f32 v59, v29, v39
    v_mac_f32 v60, v30, v36
    v_mac_f32 v61, v30, v37
    v_mac_f32 v62, v30, v38
    v_mac_f32 v63, v30, v39
    v_mac_f32 v64, v31, v36
    v_mac_f32 v65, v31, v37
    v_mac_f32 v66, v31, v38
    v_mac_f32 v67, v31, v39
    v_mac_f32 v68, v32, v36
    v_mac_f32 v69, v32, v37
    v_mac_f32 v70, v32, v38
    v_mac_f32 v71, v32, v39
    v_mac_f32 v72, v33, v36
    v_mac_f32 v73, v33, v37
    v_mac_f32 v74, v33, v38
    v_mac_f32 v75, v33, v39
    v_mac_f32 v76, v34, v36
    v_mac_f32 v77, v34, v37
    v_mac_f32 v78, v34, v38
    v_mac_f32 v79, v34, v39
    v_mac_f32 v80, v35, v36
    v_mac_f32 v81, v35, v37
    v_mac_f32 v82, v35, v38
    v_mac_f32 v83, v35, v39
    ds_read_b128 v[28:31], v6 offset:2048
    ds_read_b128 v[32:35], v6 offset:2064
    ds_read_b128 v[36:39], v7 offset:2048
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v40, v48
    v_mac_f32 v53, v40, v49
    v_mac_f32 v54, v40, v50
    v_mac_f32 v55, v40, v51
    v_mac_f32 v56, v41, v48
    v_mac_f32 v57, v41, v49
    v_mac_f32 v58, v41, v50
    v_mac_f32 v59, v41, v51
    v_mac_f32 v60, v42, v48
    v_mac_f32 v61, v42, v49
    v_mac_f32 v62, v42, v50
    v_mac_f32 v63, v42, v51
    v_mac_f32 v64, v43, v48
    v_mac_f32 v65, v43, v49
    v_mac_f32 v66, v43, v50
    v_mac_f32 v67, v43, v51
    v_mac_f32 v68, v44, v48
    v_mac_f32 v69, v44, v49
    v_mac_f32 v70, v44, v50
    v_mac_f32 v71, v44, v51
    v_mac_f32 v72, v45, v48
    v_mac_f32 v73, v45, v49
    v_mac_f32 v74, v45, v50
    v_mac_f32 v75, v45, v51
    v_mac_f32 v76, v46, v48
    v_mac_f32 v77, v46, v49
    v_mac_f32 v78, v46, v50
    v_mac_f32 v79, v46, v51
    v_mac_f32 v80, v47, v48
    v_mac_f32 v81, v47, v49
    v_mac_f32 v82, v47, v50
    v_mac_f32 v83, v47, v51
    ds_read_b128 v[40:43], v6 offset:2304
    ds_read_b128 v[44:47], v6 offset:2320
    ds_read_b128 v[48:51], v7 offset:2304
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v28, v36
    v_mac_f32 v53, v28, v37
    v_mac_f32 v54, v28, v38
    v_mac_f32 v55, v28, v39
    v_mac_f32 v56, v29, v36
    v_mac_f32 v57, v29, v37
    v_mac_f32 v58, v29, v38
    v_mac_f32 v59, v29, v39
    v_mac_f32 v60, v30, v36
    v_mac_f32 v61, v30, v37
    v_mac_f32 v62, v30, v38
    v_mac_f32 v63, v30, v39
    v_mac_f32 v64, v31, v36
    v_mac_f32 v65, v31, v37
    v_mac_f32 v66, v31, v38
    v_mac_f32 v67, v31, v39
    v_mac_f32 v68, v32, v36
    v_mac_f32 v69, v32, v37
    v_mac_f32 v70, v32, v38
    v_mac_f32 v71, v32, v39
    v_mac_f32 v72, v33, v36
    v_mac_f32 v73, v33, v37
    v_mac_f32 v74, v33, v38
    v_mac_f32 v75, v33, v39
    v_mac_f32 v76, v34, v36
    v_mac_f32 v77, v34, v37
    v_mac_f32 v78, v34, v38
    v_mac_f32 v79, v34, v39
    v_mac_f32 v80, v35, v36
    v_mac_f32 v81, v35, v37
    v_mac_f32 v82, v35, v38
    v_mac_f32 v83, v35, v39
    ds_read_b128 v[28:31], v6 offset:2560
    ds_read_b128 v[32:35], v6 offset:2576
    ds_read_b128 v[36:39], v7 offset:2560
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v40, v48
    v_mac_f32 v53, v40, v49
    v_mac_f32 v54, v40, v50
    v_mac_f32 v55, v40, v51
    v_mac_f32 v56, v41, v48
    v_mac_f32 v57, v41, v49
    v_mac_f32 v58, v41, v50
    v_mac_f32 v59, v41, v51
    v_mac_f32 v60, v42, v48
    v_mac_f32 v61, v42, v49
    v_mac_f32 v62, v42, v50
    v_mac_f32 v63, v42, v51
    v_mac_f32 v64, v43, v48
    v_mac_f32 v65, v43, v49
    v_mac_f32 v66, v43, v50
    v_mac_f32 v67, v43, v51
    v_mac_f32 v68, v44, v48
    v_mac_f32 v69, v44, v49
    v_mac_f32 v70, v44, v50
    v_mac_f32 v71, v44, v51
    v_mac_f32 v72, v45, v48
    v_mac_f32 v73, v45, v49
    v_mac_f32 v74, v45, v50
    v_mac_f32 v75, v45, v51
    v_mac_f32 v76, v46, v48
    v_mac_f32 v77, v46, v49
    v_mac_f32 v78, v46, v50
    v_mac_f32 v79, v46, v51
    v_mac_f32 v80, v47, v48
    v_mac_f32 v81, v47, v49
    v_mac_f32 v82, v47, v50
    v_mac_f32 v83, v47, v51
    ds_read_b128 v[40:43], v6 offset:2816
    ds_read_b128 v[44:47], v6 offset:2832
    ds_read_b128 v[48:51], v7 offset:2816
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v28, v36
    v_mac_f32 v53, v28, v37
    v_mac_f32 v54, v28, v38
    v_mac_f32 v55, v28, v39
    v_mac_f32 v56, v29, v36
    v_mac_f32 v57, v29, v37
    v_mac_f32 v58, v29, v38
    v_mac_f32 v59, v29, v39
    v_mac_f32 v60, v30, v36
    v_mac_f32 v61, v30, v37
    v_mac_f32 v62, v30, v38
    v_mac_f32 v63, v30, v39
    v_mac_f32 v64, v31, v36
    v_mac_f32 v65, v31, v37
    v_mac_f32 v66, v31, v38
    v_mac_f32 v67, v31, v39
    v_mac_f32 v68, v32, v36
    v_mac_f32 v69, v32, v37
    v_mac_f32 v70, v32, v38
    v_mac_f32 v71, v32, v39
    v_mac_f32 v72, v33, v36
    v_mac_f32 v73, v33, v37
    v_mac_f32 v74, v33, v38
    v_mac_f32 v75, v33, v39
    v_mac_f32 v76, v34, v36
    v_mac_f32 v77, v34, v37
    v_mac_f32 v78, v34, v38
    v_mac_f32 v79, v34, v39
    v_mac_f32 v80, v35, v36
    v_mac_f32 v81, v35, v37
    v_mac_f32 v82, v35, v38
    v_mac_f32 v83, v35, v39
    ds_read_b128 v[28:31], v6 offset:3072
    ds_read_b128 v[32:35], v6 offset:3088
    ds_read_b128 v[36:39], v7 offset:3072
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v40, v48
    v_mac_f32 v53, v40, v49
    v_mac_f32 v54, v40, v50
    v_mac_f32 v55, v40, v51
    v_mac_f32 v56, v41, v48
    v_mac_f32 v57, v41, v49
    v_mac_f32 v58, v41, v50
    v_mac_f32 v59, v41, v51
    v_mac_f32 v60, v42, v48
    v_mac_f32 v61, v42, v49
    v_mac_f32 v62, v42, v50
    v_mac_f32 v63, v42, v51
    v_mac_f32 v64, v43, v48
    v_mac_f32 v65, v43, v49
    v_mac_f32 v66, v43, v50
    v_mac_f32 v67, v43, v51
    v_mac_f32 v68, v44, v48
    v_mac_f32 v69, v44, v49
    v_mac_f32 v70, v44, v50
    v_mac_f32 v71, v44, v51
    v_mac_f32 v72, v45, v48
    v_mac_f32 v73, v45, v49
    v_mac_f32 v74, v45, v50
    v_mac_f32 v75, v45, v51
    v_mac_f32 v76, v46, v48
    v_mac_f32 v77, v46, v49
    v_mac_f32 v78, v46, v50
    v_mac_f32 v79, v46, v51
    v_mac_f32 v80, v47, v48
    v_mac_f32 v81, v47, v49
    v_mac_f32 v82, v47, v50
    v_mac_f32 v83, v47, v51
    ds_read_b128 v[40:43], v6 offset:3328
    ds_read_b128 v[44:47], v6 offset:3344
    ds_read_b128 v[48:51], v7 offset:3328
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v28, v36
    v_mac_f32 v53, v28, v37
    v_mac_f32 v54, v28, v38
    v_mac_f32 v55, v28, v39
    v_mac_f32 v56, v29, v36
    v_mac_f32 v57, v29, v37
    v_mac_f32 v58, v29, v38
    v_mac_f32 v59, v29, v39
    v_mac_f32 v60, v30, v36
    v_mac_f32 v61, v30, v37
    v_mac_f32 v62, v30, v38
    v_mac_f32 v63, v30, v39
    v_mac_f32 v64, v31, v36
    v_mac_f32 v65, v31, v37
    v_mac_f32 v66, v31, v38
    v_mac_f32 v67, v31, v39
    v_mac_f32 v68, v32, v36
    v_mac_f32 v69, v32, v37
    v_mac_f32 v70, v32, v38
    v_mac_f32 v71, v32, v39
    v_mac_f32 v72, v33, v36
    v_mac_f32 v73, v33, v37
    v_mac_f32 v74, v33, v38
    v_mac_f32 v75, v33, v39
    v_mac_f32 v76, v34, v36
    v_mac_f32 v77, v34, v37
    v_mac_f32 v78, v34, v38
    v_mac_f32 v79, v34, v39
    v_mac_f32 v80, v35, v36
    v_mac_f32 v81, v35, v37
    v_mac_f32 v82, v35, v38
    v_mac_f32 v83, v35, v39
    ds_read_b128 v[28:31], v6 offset:3584
    ds_read_b128 v[32:35], v6 offset:3600
    ds_read_b128 v[36:39], v7 offset:3584
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v40, v48
    v_mac_f32 v53, v40, v49
    v_mac_f32 v54, v40, v50
    v_mac_f32 v55, v40, v51
    v_mac_f32 v56, v41, v48
    v_mac_f32 v57, v41, v49
    v_mac_f32 v58, v41, v50
    v_mac_f32 v59, v41, v51
    v_mac_f32 v60, v42, v48
    v_mac_f32 v61, v42, v49
    v_mac_f32 v62, v42, v50
    v_mac_f32 v63, v42, v51
    v_mac_f32 v64, v43, v48
    v_mac_f32 v65, v43, v49
    v_mac_f32 v66, v43, v50
    v_mac_f32 v67, v43, v51
    v_mac_f32 v68, v44, v48
    v_mac_f32 v69, v44, v49
    v_mac_f32 v70, v44, v50
    v_mac_f32 v71, v44, v51
    v_mac_f32 v72, v45, v48
    v_mac_f32 v73, v45, v49
    v_mac_f32 v74, v45, v50
    v_mac_f32 v75, v45, v51
    v_mac_f32 v76, v46, v48
    v_mac_f32 v77, v46, v49
    v_mac_f32 v78, v46, v50
    v_mac_f32 v79, v46, v51
    v_mac_f32 v80, v47, v48
    v_mac_f32 v81, v47, v49
    v_mac_f32 v82, v47, v50
    v_mac_f32 v83, v47, v51
    ds_read_b128 v[40:43], v6 offset:3840
    ds_read_b128 v[44:47], v6 offset:3856
    ds_read_b128 v[48:51], v7 offset:3840
    s_waitcnt lgkmcnt(3)
    v_mac_f32 v52, v28, v36
    v_mac_f32 v53, v28, v37
    v_mac_f32 v54, v28, v38
    v_mac_f32 v55, v28, v39
    v_mac_f32 v56, v29, v36
    v_mac_f32 v57, v29, v37
    v_mac_f32 v58, v29, v38
    v_mac_f32 v59, v29, v39
    v_mac_f32 v60, v30, v36
    v_mac_f32 v61, v30, v37
    v_mac_f32 v62, v30, v38
    v_mac_f32 v63, v30, v39
    v_mac_f32 v64, v31, v36
    v_mac_f32 v65, v31, v37
    v_mac_f32 v66, v31, v38
    v_mac_f32 v67, v31, v39
    v_mac_f32 v68, v32, v36
    v_mac_f32 v69, v32, v37
    v_mac_f32 v70, v32, v38
    v_mac_f32 v71, v32, v39
    v_mac_f32 v72, v33, v36
    v_mac_f32 v73, v33, v37
    v_mac_f32 v74, v33, v38
    v_mac_f32 v75, v33, v39
    v_mac_f32 v76, v34, v36
    v_mac_f32 v77, v34, v37
    v_mac_f32 v78, v34, v38
    v_mac_f32 v79, v34, v39
    v_mac_f32 v80, v35, v36
    v_mac_f32 v81, v35, v37
    v_mac_f32 v82, v35, v38
    v_mac_f32 v83, v35, v39
    s_waitcnt lgkmcnt(0)
    v_mac_f32 v52, v40, v48
    v_mac_f32 v53, v40, v49
    v_mac_f32 v54, v40, v50
    v_mac_f32 v55, v40, v51
    v_mac_f32 v56, v41, v48
    v_mac_f32 v57, v41, v49
    v_mac_f32 v58, v41, v50
    v_mac_f32 v59, v41, v51
    v_mac_f32 v60, v42, v48
    v_mac_f32 v61, v42, v49
    v_mac_f32 v62, v42, v50
    v_mac_f32 v63, v42, v51
    v_mac_f32 v64, v43, v48
    v_mac_f32 v65, v43, v49
    v_mac_f32 v66, v43, v50
    v_mac_f32 v67, v43, v51
    v_mac_f32 v68, v44, v48
    v_mac_f32 v69, v44, v49
    v_mac_f32 v70, v44, v50
    v_mac_f32 v71, v44, v51
    v_mac_f32 v72, v45, v48
    v_mac_f32 v73, v45, v49
    v_mac_f32 v74, v45, v50
    v_mac_f32 v75, v45, v51
    v_mac_f32 v76, v46, v48
    v_mac_f32 v77, v46, v49
    v_mac_f32 v78, v46, v50
    v_mac_f32 v79, v46, v51
    v_mac_f32 v80, v47, v48
    v_mac_f32 v81, v47, v49
    v_mac_f32 v82, v47, v50
    v_mac_f32 v83, v47, v51
.endm

// @k k_gemm_q8_g8 vgpr=84 sgpr=80 lds=16384 block=256
.p2align 8
k_gemm_q8_g8:
    s_load_dwordx8 s[24:31], s[0:1], 0x0        // w x y M K
    s_load_dwordx4 s[32:35], s[0:1], 0x20       // row_stride flags scale
    s_load_dword s43, s[0:1], 0xf8              // T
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
    s_mov_b32 s16, s34
    s_mov_b32 s17, s35
    MKV s17, s18, s19
    v_lshrrev_b32 v25, 7, v0                    // K half h
    v_and_b32 v0, 127, v0                       // thread u of the half
    // tile loads: row / token u & 63, column half u >> 6
    v_and_b32 v20, 63, v0
    v_lshrrev_b32 v21, 6, v0
    s_lshl_b32 s36, s2, 6                       // first row
    v_add_u32 v22, vcc, s36, v20
    v_mul_lo_u32 v2, v22, s32                   // scale of block 0
    v_lshlrev_b32 v23, 3, v21
    v_add_u32 v1, vcc, v2, v23
    v_add_u32 v1, vcc, 2, v1                    // its 8 quants
    s_lshl_b32 s37, s3, 6                       // first token
    s_add_u32 s38, s43, -1
    v_add_u32 v22, vcc, s37, v20
    v_min_u32 v22, s38, v22                     // token, clamped to T - 1
    s_lshl_b32 s42, s31, 2
    v_mul_lo_u32 v3, v22, s42
    v_lshlrev_b32 v23, 5, v21
    v_add_u32 v3, vcc, v3, v23                  // its 8 x values
    v_lshlrev_b32 v4, 11, v21                   // A write: k-row half * 8
    v_lshlrev_b32 v23, 2, v20
    v_add_u32 v4, vcc, v4, v23
    v_add_u32 v5, vcc, 4096, v4                 // B write
    // math: rows (t & 7) * 8, tokens (t >> 3) * 4
    v_and_b32 v6, 7, v0
    v_lshlrev_b32 v6, 5, v6
    v_lshrrev_b32 v7, 3, v0
    v_lshlrev_b32 v7, 4, v7
    v_add_u32 v7, vcc, 4096, v7
    // half h: block h first, its own LDS tiles
    v_mul_u32_u24 v23, 34, v25
    v_add_u32 v1, vcc, v1, v23
    v_add_u32 v2, vcc, v2, v23
    v_lshlrev_b32 v23, 7, v25
    v_add_u32 v3, vcc, v3, v23
    v_lshlrev_b32 v23, 13, v25
    v_add_u32 v4, vcc, v4, v23
    v_add_u32 v5, vcc, v5, v23
    v_add_u32 v6, vcc, v6, v23
    v_add_u32 v7, vcc, v7, v23
    .irp i, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83
    v_mov_b32 v[\i], 0
    .endr
    s_lshr_b32 s39, s31, 6                      // Q8_0 block pairs left
    GM_LD
.Lgm_k:
    GM_TILES                                    // columns 0-15 of the block
    v_add_u32 v1, vcc, 16, v1
    v_add_u32 v3, vcc, 64, v3
    GM_LD
    GM_MATH
    GM_TILES                                    // columns 16-31
    v_add_u32 v1, vcc, 52, v1                   // this half's next block
    v_add_u32 v2, vcc, 68, v2
    v_add_u32 v3, vcc, 192, v3
    s_add_u32 s39, s39, -1
    s_cmp_eq_u32 s39, 0
    s_cbranch_scc1 .Lgm_last
    GM_LD                                       // next block's first step
    GM_MATH
    s_branch .Lgm_k
.Lgm_last:
    GM_MATH
    // half 1 hands its sums to half 0: sum i of thread u at i * 512 + u * 4
    v_lshlrev_b32 v8, 2, v0
    s_barrier                                   // every wave done with the tiles
    s_mov_b64 s[56:57], exec
    v_cmp_ne_u32 vcc, 0, v25
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lgm_red_w
    ds_write2st64_b32 v8, v52, v53 offset0:0 offset1:2
    ds_write2st64_b32 v8, v54, v55 offset0:4 offset1:6
    ds_write2st64_b32 v8, v56, v57 offset0:8 offset1:10
    ds_write2st64_b32 v8, v58, v59 offset0:12 offset1:14
    ds_write2st64_b32 v8, v60, v61 offset0:16 offset1:18
    ds_write2st64_b32 v8, v62, v63 offset0:20 offset1:22
    ds_write2st64_b32 v8, v64, v65 offset0:24 offset1:26
    ds_write2st64_b32 v8, v66, v67 offset0:28 offset1:30
    ds_write2st64_b32 v8, v68, v69 offset0:32 offset1:34
    ds_write2st64_b32 v8, v70, v71 offset0:36 offset1:38
    ds_write2st64_b32 v8, v72, v73 offset0:40 offset1:42
    ds_write2st64_b32 v8, v74, v75 offset0:44 offset1:46
    ds_write2st64_b32 v8, v76, v77 offset0:48 offset1:50
    ds_write2st64_b32 v8, v78, v79 offset0:52 offset1:54
    ds_write2st64_b32 v8, v80, v81 offset0:56 offset1:58
    ds_write2st64_b32 v8, v82, v83 offset0:60 offset1:62
.Lgm_red_w:
    s_mov_b64 exec, s[56:57]
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_cmp_eq_u32 vcc, 0, v25
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lgm_end                    // half 1: done
    ds_read2st64_b32 v[20:21], v8 offset0:0 offset1:2
    ds_read2st64_b32 v[22:23], v8 offset0:4 offset1:6
    ds_read2st64_b32 v[24:25], v8 offset0:8 offset1:10
    ds_read2st64_b32 v[26:27], v8 offset0:12 offset1:14
    ds_read2st64_b32 v[28:29], v8 offset0:16 offset1:18
    ds_read2st64_b32 v[30:31], v8 offset0:20 offset1:22
    ds_read2st64_b32 v[32:33], v8 offset0:24 offset1:26
    ds_read2st64_b32 v[34:35], v8 offset0:28 offset1:30
    ds_read2st64_b32 v[36:37], v8 offset0:32 offset1:34
    ds_read2st64_b32 v[38:39], v8 offset0:36 offset1:38
    ds_read2st64_b32 v[40:41], v8 offset0:40 offset1:42
    ds_read2st64_b32 v[42:43], v8 offset0:44 offset1:46
    ds_read2st64_b32 v[44:45], v8 offset0:48 offset1:50
    ds_read2st64_b32 v[46:47], v8 offset0:52 offset1:54
    ds_read2st64_b32 v[48:49], v8 offset0:56 offset1:58
    ds_read2st64_b32 v[50:51], v8 offset0:60 offset1:62
    s_waitcnt lgkmcnt(0)
    v_add_f32 v52, v52, v20
    v_add_f32 v53, v53, v21
    v_add_f32 v54, v54, v22
    v_add_f32 v55, v55, v23
    v_add_f32 v56, v56, v24
    v_add_f32 v57, v57, v25
    v_add_f32 v58, v58, v26
    v_add_f32 v59, v59, v27
    v_add_f32 v60, v60, v28
    v_add_f32 v61, v61, v29
    v_add_f32 v62, v62, v30
    v_add_f32 v63, v63, v31
    v_add_f32 v64, v64, v32
    v_add_f32 v65, v65, v33
    v_add_f32 v66, v66, v34
    v_add_f32 v67, v67, v35
    v_add_f32 v68, v68, v36
    v_add_f32 v69, v69, v37
    v_add_f32 v70, v70, v38
    v_add_f32 v71, v71, v39
    v_add_f32 v72, v72, v40
    v_add_f32 v73, v73, v41
    v_add_f32 v74, v74, v42
    v_add_f32 v75, v75, v43
    v_add_f32 v76, v76, v44
    v_add_f32 v77, v77, v45
    v_add_f32 v78, v78, v46
    v_add_f32 v79, v79, v47
    v_add_f32 v80, v80, v48
    v_add_f32 v81, v81, v49
    v_add_f32 v82, v82, v50
    v_add_f32 v83, v83, v51
    // store (half 0): token t of this thread, its 8 rows (two dwordx4)
    v_lshrrev_b32 v20, 3, v0
    v_lshlrev_b32 v20, 2, v20
    v_add_u32 v20, vcc, s37, v20                // first token of this thread
    v_and_b32 v21, 7, v0
    v_lshlrev_b32 v21, 3, v21
    v_add_u32 v21, vcc, s36, v21                // first row
    s_mov_b64 s[58:59], exec
    v_add_u32 v22, vcc, 0, v20
    v_cmp_gt_u32 vcc, s43, v22
    s_and_b64 exec, s[58:59], vcc
    s_cbranch_execz .Lgm_end                    // later tokens are past T too
    v_mul_lo_u32 v23, v22, s30
    v_add_u32 v23, vcc, v23, v21
    v_lshlrev_b32 v23, 2, v23
    v_mov_b32 v28, v52
    v_mov_b32 v29, v56
    v_mov_b32 v30, v60
    v_mov_b32 v31, v64
    v_mov_b32 v32, v68
    v_mov_b32 v33, v72
    v_mov_b32 v34, v76
    v_mov_b32 v35, v80
    s_bitcmp1_b32 s33, 1
    s_cbranch_scc0 .Lgm_nosig0
    v_lshlrev_b32 v24, 2, v22
    buffer_load_dword v24, v24, s[16:19], 0 offen glc
    s_waitcnt vmcnt(0)
    SIGMOID v24
    v_mul_f32 v28, v28, v24
    v_mul_f32 v29, v29, v24
    v_mul_f32 v30, v30, v24
    v_mul_f32 v31, v31, v24
    v_mul_f32 v32, v32, v24
    v_mul_f32 v33, v33, v24
    v_mul_f32 v34, v34, v24
    v_mul_f32 v35, v35, v24
.Lgm_nosig0:
    s_and_b32 s46, s33, 5
    s_cmp_eq_u32 s46, 0
    s_cbranch_scc1 .Lgm_store0
    buffer_load_dwordx4 v[36:39], v23, s[12:15], 0 offen glc
    buffer_load_dwordx4 v[40:43], v23, s[12:15], 0 offen offset:16 glc
    s_waitcnt vmcnt(0)
    s_bitcmp1_b32 s33, 2
    s_cbranch_scc1 .Lgm_silu0
    v_add_f32 v28, v28, v36
    v_add_f32 v29, v29, v37
    v_add_f32 v30, v30, v38
    v_add_f32 v31, v31, v39
    v_add_f32 v32, v32, v40
    v_add_f32 v33, v33, v41
    v_add_f32 v34, v34, v42
    v_add_f32 v35, v35, v43
    s_branch .Lgm_store0
.Lgm_silu0:
    SILU v36, v44
    v_mul_f32 v28, v28, v36
    SILU v37, v44
    v_mul_f32 v29, v29, v37
    SILU v38, v44
    v_mul_f32 v30, v30, v38
    SILU v39, v44
    v_mul_f32 v31, v31, v39
    SILU v40, v44
    v_mul_f32 v32, v32, v40
    SILU v41, v44
    v_mul_f32 v33, v33, v41
    SILU v42, v44
    v_mul_f32 v34, v34, v42
    SILU v43, v44
    v_mul_f32 v35, v35, v43
.Lgm_store0:
    buffer_store_dwordx4 v[28:31], v23, s[12:15], 0 offen
    buffer_store_dwordx4 v[32:35], v23, s[12:15], 0 offen offset:16
    s_waitcnt expcnt(0)
    v_add_u32 v22, vcc, 1, v20
    v_cmp_gt_u32 vcc, s43, v22
    s_and_b64 exec, s[58:59], vcc
    s_cbranch_execz .Lgm_end                    // later tokens are past T too
    v_mul_lo_u32 v23, v22, s30
    v_add_u32 v23, vcc, v23, v21
    v_lshlrev_b32 v23, 2, v23
    v_mov_b32 v28, v53
    v_mov_b32 v29, v57
    v_mov_b32 v30, v61
    v_mov_b32 v31, v65
    v_mov_b32 v32, v69
    v_mov_b32 v33, v73
    v_mov_b32 v34, v77
    v_mov_b32 v35, v81
    s_bitcmp1_b32 s33, 1
    s_cbranch_scc0 .Lgm_nosig1
    v_lshlrev_b32 v24, 2, v22
    buffer_load_dword v24, v24, s[16:19], 0 offen glc
    s_waitcnt vmcnt(0)
    SIGMOID v24
    v_mul_f32 v28, v28, v24
    v_mul_f32 v29, v29, v24
    v_mul_f32 v30, v30, v24
    v_mul_f32 v31, v31, v24
    v_mul_f32 v32, v32, v24
    v_mul_f32 v33, v33, v24
    v_mul_f32 v34, v34, v24
    v_mul_f32 v35, v35, v24
.Lgm_nosig1:
    s_and_b32 s46, s33, 5
    s_cmp_eq_u32 s46, 0
    s_cbranch_scc1 .Lgm_store1
    buffer_load_dwordx4 v[36:39], v23, s[12:15], 0 offen glc
    buffer_load_dwordx4 v[40:43], v23, s[12:15], 0 offen offset:16 glc
    s_waitcnt vmcnt(0)
    s_bitcmp1_b32 s33, 2
    s_cbranch_scc1 .Lgm_silu1
    v_add_f32 v28, v28, v36
    v_add_f32 v29, v29, v37
    v_add_f32 v30, v30, v38
    v_add_f32 v31, v31, v39
    v_add_f32 v32, v32, v40
    v_add_f32 v33, v33, v41
    v_add_f32 v34, v34, v42
    v_add_f32 v35, v35, v43
    s_branch .Lgm_store1
.Lgm_silu1:
    SILU v36, v44
    v_mul_f32 v28, v28, v36
    SILU v37, v44
    v_mul_f32 v29, v29, v37
    SILU v38, v44
    v_mul_f32 v30, v30, v38
    SILU v39, v44
    v_mul_f32 v31, v31, v39
    SILU v40, v44
    v_mul_f32 v32, v32, v40
    SILU v41, v44
    v_mul_f32 v33, v33, v41
    SILU v42, v44
    v_mul_f32 v34, v34, v42
    SILU v43, v44
    v_mul_f32 v35, v35, v43
.Lgm_store1:
    buffer_store_dwordx4 v[28:31], v23, s[12:15], 0 offen
    buffer_store_dwordx4 v[32:35], v23, s[12:15], 0 offen offset:16
    s_waitcnt expcnt(0)
    v_add_u32 v22, vcc, 2, v20
    v_cmp_gt_u32 vcc, s43, v22
    s_and_b64 exec, s[58:59], vcc
    s_cbranch_execz .Lgm_end                    // later tokens are past T too
    v_mul_lo_u32 v23, v22, s30
    v_add_u32 v23, vcc, v23, v21
    v_lshlrev_b32 v23, 2, v23
    v_mov_b32 v28, v54
    v_mov_b32 v29, v58
    v_mov_b32 v30, v62
    v_mov_b32 v31, v66
    v_mov_b32 v32, v70
    v_mov_b32 v33, v74
    v_mov_b32 v34, v78
    v_mov_b32 v35, v82
    s_bitcmp1_b32 s33, 1
    s_cbranch_scc0 .Lgm_nosig2
    v_lshlrev_b32 v24, 2, v22
    buffer_load_dword v24, v24, s[16:19], 0 offen glc
    s_waitcnt vmcnt(0)
    SIGMOID v24
    v_mul_f32 v28, v28, v24
    v_mul_f32 v29, v29, v24
    v_mul_f32 v30, v30, v24
    v_mul_f32 v31, v31, v24
    v_mul_f32 v32, v32, v24
    v_mul_f32 v33, v33, v24
    v_mul_f32 v34, v34, v24
    v_mul_f32 v35, v35, v24
.Lgm_nosig2:
    s_and_b32 s46, s33, 5
    s_cmp_eq_u32 s46, 0
    s_cbranch_scc1 .Lgm_store2
    buffer_load_dwordx4 v[36:39], v23, s[12:15], 0 offen glc
    buffer_load_dwordx4 v[40:43], v23, s[12:15], 0 offen offset:16 glc
    s_waitcnt vmcnt(0)
    s_bitcmp1_b32 s33, 2
    s_cbranch_scc1 .Lgm_silu2
    v_add_f32 v28, v28, v36
    v_add_f32 v29, v29, v37
    v_add_f32 v30, v30, v38
    v_add_f32 v31, v31, v39
    v_add_f32 v32, v32, v40
    v_add_f32 v33, v33, v41
    v_add_f32 v34, v34, v42
    v_add_f32 v35, v35, v43
    s_branch .Lgm_store2
.Lgm_silu2:
    SILU v36, v44
    v_mul_f32 v28, v28, v36
    SILU v37, v44
    v_mul_f32 v29, v29, v37
    SILU v38, v44
    v_mul_f32 v30, v30, v38
    SILU v39, v44
    v_mul_f32 v31, v31, v39
    SILU v40, v44
    v_mul_f32 v32, v32, v40
    SILU v41, v44
    v_mul_f32 v33, v33, v41
    SILU v42, v44
    v_mul_f32 v34, v34, v42
    SILU v43, v44
    v_mul_f32 v35, v35, v43
.Lgm_store2:
    buffer_store_dwordx4 v[28:31], v23, s[12:15], 0 offen
    buffer_store_dwordx4 v[32:35], v23, s[12:15], 0 offen offset:16
    s_waitcnt expcnt(0)
    v_add_u32 v22, vcc, 3, v20
    v_cmp_gt_u32 vcc, s43, v22
    s_and_b64 exec, s[58:59], vcc
    s_cbranch_execz .Lgm_end                    // later tokens are past T too
    v_mul_lo_u32 v23, v22, s30
    v_add_u32 v23, vcc, v23, v21
    v_lshlrev_b32 v23, 2, v23
    v_mov_b32 v28, v55
    v_mov_b32 v29, v59
    v_mov_b32 v30, v63
    v_mov_b32 v31, v67
    v_mov_b32 v32, v71
    v_mov_b32 v33, v75
    v_mov_b32 v34, v79
    v_mov_b32 v35, v83
    s_bitcmp1_b32 s33, 1
    s_cbranch_scc0 .Lgm_nosig3
    v_lshlrev_b32 v24, 2, v22
    buffer_load_dword v24, v24, s[16:19], 0 offen glc
    s_waitcnt vmcnt(0)
    SIGMOID v24
    v_mul_f32 v28, v28, v24
    v_mul_f32 v29, v29, v24
    v_mul_f32 v30, v30, v24
    v_mul_f32 v31, v31, v24
    v_mul_f32 v32, v32, v24
    v_mul_f32 v33, v33, v24
    v_mul_f32 v34, v34, v24
    v_mul_f32 v35, v35, v24
.Lgm_nosig3:
    s_and_b32 s46, s33, 5
    s_cmp_eq_u32 s46, 0
    s_cbranch_scc1 .Lgm_store3
    buffer_load_dwordx4 v[36:39], v23, s[12:15], 0 offen glc
    buffer_load_dwordx4 v[40:43], v23, s[12:15], 0 offen offset:16 glc
    s_waitcnt vmcnt(0)
    s_bitcmp1_b32 s33, 2
    s_cbranch_scc1 .Lgm_silu3
    v_add_f32 v28, v28, v36
    v_add_f32 v29, v29, v37
    v_add_f32 v30, v30, v38
    v_add_f32 v31, v31, v39
    v_add_f32 v32, v32, v40
    v_add_f32 v33, v33, v41
    v_add_f32 v34, v34, v42
    v_add_f32 v35, v35, v43
    s_branch .Lgm_store3
.Lgm_silu3:
    SILU v36, v44
    v_mul_f32 v28, v28, v36
    SILU v37, v44
    v_mul_f32 v29, v29, v37
    SILU v38, v44
    v_mul_f32 v30, v30, v38
    SILU v39, v44
    v_mul_f32 v31, v31, v39
    SILU v40, v44
    v_mul_f32 v32, v32, v40
    SILU v41, v44
    v_mul_f32 v33, v33, v41
    SILU v42, v44
    v_mul_f32 v34, v34, v42
    SILU v43, v44
    v_mul_f32 v35, v35, v43
.Lgm_store3:
    buffer_store_dwordx4 v[28:31], v23, s[12:15], 0 offen
    buffer_store_dwordx4 v[32:35], v23, s[12:15], 0 offen offset:16
    s_waitcnt expcnt(0)
.Lgm_end:
    s_mov_b64 exec, s[58:59]
    s_waitcnt vmcnt(0)
    s_endpgm

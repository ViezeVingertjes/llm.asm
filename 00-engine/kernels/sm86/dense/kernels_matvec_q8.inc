; Q8_0 decode kernels of dense and multi-arch

; ============================================================================
; KERNEL 3: k_matvec_q8_0 (LDG.E.64 256-col/iter, Dual-Accum, 1 Warp/Row)
;   4 warps per block (128 threads), 1 warp computes 1 output row.
;   Each lane loads 8 consecutive int8s (LDG.E.64, all in 1 Q8_0 block!),
;   1 fp16 scale (lane >> 2), and 8 f32 activations (2x LDG.E.128) per iter!
;   c0[0x160] u64 y_va
;   c0[0x168] u64 w_va
;   c0[0x170] u64 x_va
;   c0[0x178] u32 M
;   c0[0x17c] u32 K (multiple of 256)
;   c0[0x180] u32 row_stride (K + K/16)
;   c0[0x184] u32 add_res (0=store, 1=add to y[row])
; ============================================================================
align 256
k_matvec_q8_0:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)      ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)      ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)      ; row_stride
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)      ; w_va lo
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)      ; w_va hi
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)      ; x_va lo
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)      ; x_va hi
    S_MOV_I             R28, 1, CTRL_ALU(1)         ; const 1
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)  ; acc = 0.0f

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 6)  ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(4) ; lane (0..31)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)  ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; row_base (R6,R7) = w_va + row * row_stride
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    ; s_ptr (R10,R11) = row_base + K + (lane >> 2) * 2 (8 Q8_0 blocks per 256 cols!)
    S_SHF_R_U32_I       R5, R0, 2, CTRL_ALU(6)      ; blk_in_8 = lane >> 2 (0..7)
    S_IMAD_I            R5, R5, 2, R3, CTRL_ALU(6)  ; K + blk * 2
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(6)
    ; q_ptr (R6,R7) = row_base + lane * 8
    S_IMAD_WIDE_U32_I   R6, R0, 8, R6, CTRL_ALU(4)
    ; x_ptr (R8,R9) = x_va + lane * 32
    S_IMAD_WIDE_U32_I   R8, R0, 32, R8, CTRL_ALU(4)
    ; n_iters = K >> 8 (K / 256) -> R3
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(6)

.mv_lp:
    ; Issue all 4 loads with SEPARATE write barriers (1, 2, 3, 4) and rd_bar=0!
    S_LDG_E_64          R12, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1) ; R12..13 = 8x int8 (bar 1)
    S_LDG_E_U16         R14, R10, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1) ; R14 = fp16 scale (bar 2)
    S_LDG_E_128         R16, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1) ; R16..19 = x[0..3] (bar 3)
    S_LDG_E_128         R20, R8,  16, CTRL_WR_RD_WAIT(4, 0, 0, 4) ; R20..23 = x[4..7] (bar 4)

    ; Wait bar 0 (LSU latched ptrs), advance pointers & loop counter while loads fly!
    S_IMAD_WIDE_U32_I   R6,  R28, 256,  R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R28, 16,   R10, CTRL_ALU(1)
    S_IADD3_I           R3,  R3, -1,    RZ,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0,   CTRL_ALU(2)

    ; Wait bar 1 (mask=2, R12..13 ready): unpack low 4 int8s (w0..3)
    S_PRMT_I            R24, R12, 0x8880, RZ, CTRL_WAIT(2, 1)
    S_PRMT_I            R25, R12, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R12, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R12, 0xbbb3, RZ, CTRL_ALU(2)
    S_F16_TO_F32_H0     R14, R14,             CTRL_WAIT(4, 2) ; wait bar 2 (scale)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    ; Wait bar 3 (mask=8, x0..3 ready): dual-accum dotA/dotB on first 4 elems!
    S_FMUL_R            R30, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R31, R25, R17, CTRL_ALU(1)
    ; Unpack high 4 int8s (w4..7 from R13) right between FMUL and FFMA to hide latency!
    S_PRMT_I            R24, R13, 0x8880, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R13, 0x9991, RZ, CTRL_ALU(1)
    S_FFMA_R            R30, R26, R18, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R19, R31, CTRL_ALU(1)
    S_PRMT_I            R26, R13, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R13, 0xbbb3, RZ, CTRL_ALU(2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    ; Wait bar 4 (mask=16, x4..7 ready): accumulate second 4 elems into dotA/dotB!
    S_FFMA_R            R30, R24, R20, R30, CTRL_WAIT(16, 1)
    S_FFMA_R            R31, R25, R21, R31, CTRL_ALU(4)
    S_FFMA_R            R30, R26, R22, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R23, R31, CTRL_ALU(4)
    S_FADD_R            R30, R30, R31, CTRL_ALU(4)
    S_FFMA_R            R29, R30, R14, R29, CTRL_ALU(4)
    S_BRA               .mv_lp, PRED_P1, CTRL_ALU(5)

    ; Warp reduction of R29 (acc)
    S_SHFL_BFLY         R20, R29, 16, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 8, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 4, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 2, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 1, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .mv_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.mv_store:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; SHARED MACRO: EMIT_FUSED_RMSNORM_1024
; Runs inside a 128-thread (4-warp) block for K=1024 before matvec!
; Reads raw x[0..1023] from c0[0x170] and norm_w[0..1023] from c0[0x190],
; computes RMSNorm with eps=c0[0x198], inv_dim=c0[0x19c], and stores the
; normalized 1024 floats into shared memory [0x0000..0x0fff] via STS.128!
; On exit: R0 = lane (0..31), R1 = ctaid.x, R5 = warp (0..3), smem[0..4095] ready!
; ============================================================================
%macro EMIT_FUSED_RMSNORM_1024 1
    ; R0 = tid.x (0..127, bar 0), R1 = ctaid.x (bar 1)
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)     ; raw x_va lo
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)     ; raw x_va hi
    S_MOV_C0            R8,  0x190, CTRL_ALU(1)     ; norm_w_va lo
    S_MOV_C0            R9,  0x194, CTRL_ALU(1)     ; norm_w_va hi
    S_MOV_C0            R10, 0x198, CTRL_ALU(1)     ; eps
    S_MOV_C0            R11, 0x19c, CTRL_ALU(4)     ; inv_dim (1/1024)

    ; Wait bar 0+1 (mask=3): R14 = tid * 32 (byte offset in x, norm_w, and smem!)
    S_SHL_I             R14, R0, 5, CTRL_WAIT(3, 2)
    S_SHF_R_U32_I       R5,  R0, 5, CTRL_ALU(2)     ; warp (0..3)
    S_LOP3_I            R15, R0, 31, LOP3_AND, CTRL_ALU(4) ; lane (0..31)

    ; Compute &x[tid*8] (R6,R7) and &norm_w[tid*8] (R8,R9), issue 4x LDG.E.128!
    S_IMAD_WIDE_U32_I   R6, R14, 1, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R8, R14, 1, R8, CTRL_ALU(6)
    S_LDG_E_128         R16, R6, 0,  CTRL_WR(1, 1)  ; x0..3 (bar 1)
    S_LDG_E_128         R20, R6, 16, CTRL_WR(2, 1)  ; x4..7 (bar 2)
    S_LDG_E_128         R24, R8, 0,  CTRL_WR(3, 1)  ; nw0..3 (bar 3)
    S_LDG_E_128         R28, R8, 16, CTRL_WR(4, 4)  ; nw4..7 (bar 4)

    ; Wait bar 1+2 (mask=6, x0..7 ready): ss = sum(x[0..7]^2) in R12
    S_FMUL_R            R12, R16, R16, CTRL_WAIT(6, 1)
    S_FMUL_R            R13, R17, R17, CTRL_ALU(4)
    S_FFMA_R            R12, R18, R18, R12, CTRL_ALU(1)
    S_FFMA_R            R13, R19, R19, R13, CTRL_ALU(4)
    S_FFMA_R            R12, R20, R20, R12, CTRL_ALU(1)
    S_FFMA_R            R13, R21, R21, R13, CTRL_ALU(4)
    S_FFMA_R            R12, R22, R22, R12, CTRL_ALU(1)
    S_FFMA_R            R13, R23, R23, R13, CTRL_ALU(4)
    S_FADD_R            R12, R12, R13, CTRL_ALU(6)

    ; Warp reduce R12 across 32 lanes (bar 1 free!)
    S_SHFL_BFLY         R13, R12, 16, CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R13, R12, 8,  CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R13, R12, 4,  CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R13, R12, 2,  CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R13, R12, 1,  CTRL_WR(1, 4)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(2, 6)

    ; Lane 0 writes warp partial to smem[0x1000 + warp*4]
    S_ISETP_U32_I       CMP_EQ, P0, R15, 0, CTRL_YLD(13)
    S_SHL_I             R13, R5, 2, CTRL_ALU(6)
    S_STS               R13, 0x1000, R12, CTRL_RD(RB120(5), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)

    ; Warp 0 (uniform branch) sums 4 warp partials -> inv_rms -> smem[0x1010]
    S_ISETP_U32_I       CMP_NE, P0, R5, 0, CTRL_YLD(13)
    S_BRA               %1, PRED_P0, CTRL_ALU(5)
    S_LDS               R12, RZ, 0x1000, CTRL_WR(0, 1)
    S_LDS               R13, RZ, 0x1004, CTRL_WR(1, 1)
    S_LDS               R6,  RZ, 0x1008, CTRL_WR(2, 1)
    S_LDS               R7,  RZ, 0x100c, CTRL_WR(5, 4)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(39, 1) ; wait bars 0,1,2,5 (1|2|4|32 = 39)
    S_FADD_R            R6,  R6,  R7,  CTRL_ALU(4)
    S_FADD_R            R12, R12, R6,  CTRL_ALU(6)
    S_FFMA_R            R12, R12, R11, R10, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R12, R12, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_YLD(13)
    S_STS               RZ, 0x1010, R12, CTRL_RD_WAIT(RB120(5), 1, 4), PRED_P1
%1:
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)

    ; All 128 threads load inv_rms (bar 0), wait nw0..7 (bar 3+4 = mask 24 -> total 25), write xb to smem!
    S_LDS               R12, RZ, 0x1010, CTRL_WR(0, 4)
    S_FMUL_R            R16, R16, R12, CTRL_WAIT(25, 1)
    S_FMUL_R            R17, R17, R12, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R12, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R12, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R12, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R12, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R12, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R12, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R28, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R29, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R30, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R31, CTRL_ALU(6)
    S_STS_128           R14, 0,  R16, CTRL_RD(RB120(5), 1)
    S_STS_128           R14, 16, R20, CTRL_RD(RB120(5), 4)
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)
    S_MOV_R             R0, R15, CTRL_ALU(4)        ; R0 = lane (0..31)
%endmacro

; ============================================================================
; KERNEL 3b: k_rmsnorm_matvec_q8_0 (Fused RMSNorm + QKV MatVec, ZERO xb VRAM!)
;   Eliminates 28 in_norm kernel launches! Reads normalized xb from smem via LDS.128!
;   grid = M/4 (1024), block = 128, regs = 40, shmem = 0x1200 (4608B)
; ============================================================================
align 256
k_rmsnorm_matvec_q8_0:
    EMIT_FUSED_RMSNORM_1024 .rmv_after_rms

    ; Now R0 = lane (0..31), R1 = ctaid.x, R5 = warp (0..3), smem[0..4095] = xb[0..1023]!
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)      ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)      ; K (1024)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)      ; row_stride
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)      ; w_va lo
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)      ; w_va hi
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)  ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6) ; row_base
    S_SHF_R_U32_I       R5, R0, 2, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 2, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(6) ; s_ptr
    S_IMAD_WIDE_U32_I   R6, R0, 8, R6, CTRL_ALU(2)  ; q_ptr
    S_SHL_I             R8, R0, 5, CTRL_ALU(2)      ; smem x_off = lane * 32
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(6)      ; n_iters = K / 256 (4)

.rmv_lp:
    S_LDG_E_64          R12, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1) ; wg (bar 1)
    S_LDG_E_U16         R14, R10, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1) ; sg (bar 2)
    S_LDS_128           R16, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1) ; xb[0..3] from smem! (bar 3)
    S_LDS_128           R20, R8,  16, CTRL_WR_RD_WAIT(4, 0, 0, 4) ; xb[4..7] from smem! (bar 4)

    S_IMAD_WIDE_U32_I   R6,  R28, 256,  R6,  CTRL_WAIT(1, 1)
    S_IADD3_I           R8,  R8,  1024, RZ,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R28, 16,   R10, CTRL_ALU(1)
    S_IADD3_I           R3,  R3,  -1,   RZ,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0,   CTRL_ALU(2)

    S_PRMT_I            R24, R12, 0x8880, RZ, CTRL_WAIT(2, 1)
    S_PRMT_I            R25, R12, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R12, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R12, 0xbbb3, RZ, CTRL_ALU(2)
    S_F16_TO_F32_H0     R14, R14,             CTRL_WAIT(4, 2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FMUL_R            R30, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R31, R25, R17, CTRL_ALU(1)
    S_PRMT_I            R24, R13, 0x8880, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R13, 0x9991, RZ, CTRL_ALU(1)
    S_FFMA_R            R30, R26, R18, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R19, R31, CTRL_ALU(1)
    S_PRMT_I            R26, R13, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R13, 0xbbb3, RZ, CTRL_ALU(2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FFMA_R            R30, R24, R20, R30, CTRL_WAIT(16, 1)
    S_FFMA_R            R31, R25, R21, R31, CTRL_ALU(4)
    S_FFMA_R            R30, R26, R22, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R23, R31, CTRL_ALU(4)
    S_FADD_R            R30, R30, R31, CTRL_ALU(4)
    S_FFMA_R            R29, R30, R14, R29, CTRL_ALU(4)
    S_BRA               .rmv_lp, PRED_P1, CTRL_ALU(5)

    S_SHFL_BFLY         R20, R29, 16, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 8,  CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 4,  CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 2,  CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 1,  CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 4: k_matvec_q8_0_4w (4 Warps/Row = 1 Block/Row, LDG.E.64, 100% Occupancy!)
;   Designed for small-M, large-K projections (O-proj 1024x2048, Down 1024x3072):
;   grid = M (1024 blocks -> 4096 warps -> 50 warps/SM = 100% GA102 saturation!)
;   block = 128 (4 warps cooperate on 1 output row, K stride = 1024 cols/iter)
;   Same cbuf0 layout as k_matvec_q8_0! Requires K multiple of 1024.
; ============================================================================
align 256
k_matvec_q8_0_4w:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4) ; row = ctaid.x
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)        ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)        ; row_stride
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)        ; w_va lo
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)        ; w_va hi
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)        ; x_va lo
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)        ; x_va hi
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)    ; acc = 0.0f

    S_SHF_R_U32_I       R32, R0, 5, CTRL_WAIT(3, 2)   ; R32 = warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; R0 = lane (0..31)

    ; row_base (R6,R7) = w_va + row * row_stride
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    ; s_off = K + warp*16 + (lane >> 2)*2
    S_SHF_R_U32_I       R5, R0, 2, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 2, R3, CTRL_ALU(6)
    S_IMAD_I            R5, R32, 16, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(4)   ; s_ptr
    ; q_off = warp*256 + lane*8
    S_SHL_I             R5, R0, 3, CTRL_ALU(6)
    S_IMAD_I            R5, R32, 256, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R5, 1, R6, CTRL_ALU(4)    ; q_ptr
    ; x_off = warp*1024 + lane*32 = q_off * 4!
    S_IMAD_WIDE_U32_I   R8, R5, 4, R8, CTRL_ALU(4)    ; x_ptr
    ; n_iters = K >> 10 (K / 1024) -> R3
    S_SHF_R_U32_I       R3, R3, 10, CTRL_ALU(6)

.mv4_lp:
    S_LDG_E_64          R12, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_U16         R14, R10, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  16, CTRL_WR_RD_WAIT(4, 0, 0, 4)

    S_IMAD_WIDE_U32_I   R6,  R28, 1024, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R8,  R28, 4096, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R28, 64,   R10, CTRL_ALU(1)
    S_IADD3_I           R3,  R3, -1,    RZ,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0,   CTRL_ALU(2)

    S_PRMT_I            R24, R12, 0x8880, RZ, CTRL_WAIT(2, 1)
    S_PRMT_I            R25, R12, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R12, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R12, 0xbbb3, RZ, CTRL_ALU(2)
    S_F16_TO_F32_H0     R14, R14,             CTRL_WAIT(4, 2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FMUL_R            R30, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R31, R25, R17, CTRL_ALU(1)
    S_PRMT_I            R24, R13, 0x8880, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R13, 0x9991, RZ, CTRL_ALU(1)
    S_FFMA_R            R30, R26, R18, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R19, R31, CTRL_ALU(1)
    S_PRMT_I            R26, R13, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R13, 0xbbb3, RZ, CTRL_ALU(2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FFMA_R            R30, R24, R20, R30, CTRL_WAIT(16, 1)
    S_FFMA_R            R31, R25, R21, R31, CTRL_ALU(4)
    S_FFMA_R            R30, R26, R22, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R23, R31, CTRL_ALU(4)
    S_FADD_R            R30, R30, R31, CTRL_ALU(4)
    S_FFMA_R            R29, R30, R14, R29, CTRL_ALU(4)
    S_BRA               .mv4_lp, PRED_P1, CTRL_ALU(5)

    ; Warp reduction of R29 (acc)
    S_SHFL_BFLY         R20, R29, 16, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 8, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 4, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 2, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R20, R29, 1, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)

    ; Lane 0 of each warp writes smem[warp * 4], 1 BAR.SYNC, warp 0 lane 0 sums 4 partials!
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R32, 2, CTRL_ALU(6)
    S_STS               R5, 0, R29, CTRL_RD(RB120(4), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)

    S_ISETP_U32_I       CMP_NE, P0, R32, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS               R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R21, RZ, 4,  CTRL_WR(1, 1)
    S_LDS               R22, RZ, 8,  CTRL_WR(2, 1)
    S_LDS               R23, RZ, 12, CTRL_WR(3, 4)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(4)
    S_FADD_R            R29, R20, R21, CTRL_WAIT(15, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R29, R29, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .mv4_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.mv4_store:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 5: k_rmsnorm_matvec_swiglu_q8_0 (TRIPLE-FUSED: Post-RMSNorm + Gate+Up + SwiGLU!)
;   Eliminates 28 post_norm + 28 k_swiglu = 56 kernel launches! Reads xb from smem!
;   grid = hidden_dim / 4 (768), block = 128, regs = 48, shmem = 0x1200 (4608B)
;   c0[0x160] u64 gate_out_va
;   c0[0x168] u64 w_gate_va
;   c0[0x170] u64 raw_x_va
;   c0[0x178] u32 M (hidden_dim)
;   c0[0x17c] u32 K (1024)
;   c0[0x180] u32 row_stride
;   c0[0x188] u64 w_up_va
;   c0[0x190] u64 post_norm_va
;   c0[0x198] f32 eps
;   c0[0x19c] f32 inv_dim
; ============================================================================
align 256
%macro SWIGLU_MATVEC 1
%if %1
    EMIT_FUSED_RMSNORM_1024 .rmvs_after_rms
%else
    S_S2R R0, SR_TID_X, CTRL_WR(0,4)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1,4)
    S_SHF_R_U32_I R5, R0, 5, CTRL_WAIT(3,6)
    S_LOP3_I R0, R0, 31, LOP3_AND, CTRL_ALU(6)
%endif

    ; R0 = lane (0..31), R1 = ctaid.x, R5 = warp (0..3), smem[0..4095] = xb[0..1023]!
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)     ; M
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)     ; K (1024)
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)     ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)     ; w_gate_va lo
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)     ; w_gate_va hi
    S_MOV_C0            R32, 0x188, CTRL_ALU(1)     ; w_up_va lo
    S_MOV_C0            R33, 0x18c, CTRL_ALU(1)     ; w_up_va hi
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)  ; acc_g
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(4)  ; acc_u

    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)  ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_R   R6,  R1, R4, R6,  CTRL_ALU(2)
    S_IMAD_WIDE_U32_R   R32, R1, R4, R32, CTRL_ALU(6)
    S_SHF_R_U32_I       R5, R0, 2, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 2, R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6,  CTRL_ALU(2) ; sg_ptr
    S_IMAD_WIDE_U32_I   R34, R5, 1, R32, CTRL_ALU(4) ; su_ptr
    S_IMAD_WIDE_U32_I   R6,  R0, 8, R6,  CTRL_ALU(2) ; qg_ptr
    S_IMAD_WIDE_U32_I   R32, R0, 8, R32, CTRL_ALU(2) ; qu_ptr
%if %1
    S_SHL_I             R8,  R0, 5, CTRL_ALU(2)      ; smem x_off = lane * 32
%else
    S_MOV_C0 R8, 0x170, CTRL_ALU(1)
    S_MOV_C0 R9, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R8, R0, 32, R8, CTRL_ALU(6)
%endif
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(6)       ; n_iters = K / 256 (4)

.mvs_lp:
    S_LDG_E_64          R12, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1) ; wg (bar 1)
    S_LDG_E_U16         R14, R10, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1) ; sg (bar 2)
%if %1
    S_LDS_128           R16, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1) ; xb[0..3] from smem! (bar 3)
    S_LDS_128           R20, R8,  16, CTRL_WR_RD_WAIT(4, 0, 0, 1) ; xb[4..7] from smem! (bar 4)
%else
    S_LDG_E_128           R16, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1) ; xb[0..3] from smem! (bar 3)
    S_LDG_E_128           R20, R8,  16, CTRL_WR_RD_WAIT(4, 0, 0, 1) ; xb[4..7] from smem! (bar 4)
%endif
    S_LDG_E_64          R36, R32, 0,  CTRL_WR_RD_WAIT(5, 0, 0, 4) ; wu (bar 5)

    S_IMAD_WIDE_U32_I   R6,  R28, 256,  R6,  CTRL_WAIT(1, 1)
%if %1
    S_IADD3_I           R8,  R8,  1024, RZ,  CTRL_ALU(1)
%else
    S_IMAD_WIDE_U32_I R8,R28,1024,R8,CTRL_ALU(1)
%endif
    S_IMAD_WIDE_U32_I   R10, R28, 16,   R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R28, 256,  R32, CTRL_ALU(1)
    S_LDG_E_U16         R38, R34, 0,    CTRL_WR(0, 4)             ; su (bar 0!)
    S_IADD3_I           R3,  R3, -1,    RZ,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0,   CTRL_ALU(2)

    ; --- Gate dot8 (bars 1, 2, 3, 4) ---
    S_PRMT_I            R24, R12, 0x8880, RZ, CTRL_WAIT(2, 1)
    S_PRMT_I            R25, R12, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R12, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R12, 0xbbb3, RZ, CTRL_ALU(2)
    S_F16_TO_F32_H0     R14, R14,             CTRL_WAIT(4, 2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FMUL_R            R30, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R31, R25, R17, CTRL_ALU(1)
    S_PRMT_I            R24, R13, 0x8880, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R13, 0x9991, RZ, CTRL_ALU(1)
    S_FFMA_R            R30, R26, R18, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R19, R31, CTRL_ALU(1)
    S_PRMT_I            R26, R13, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R13, 0xbbb3, RZ, CTRL_ALU(2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FFMA_R            R30, R24, R20, R30, CTRL_WAIT(16, 1)
    S_FFMA_R            R31, R25, R21, R31, CTRL_ALU(4)
    S_FFMA_R            R30, R26, R22, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R23, R31, CTRL_ALU(4)
    S_FADD_R            R30, R30, R31, CTRL_ALU(4)
    S_FFMA_R            R29, R30, R14, R29, CTRL_ALU(1)

    ; --- Up dot8 (reuses x0..x7 in R16..R23! waits bar 5=wu & bar 0=su) ---
    S_PRMT_I            R24, R36, 0x8880, RZ, CTRL_WAIT(32, 1)
    S_PRMT_I            R25, R36, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R36, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R36, 0xbbb3, RZ, CTRL_ALU(2)
    S_F16_TO_F32_H0     R38, R38,             CTRL_WAIT(1, 1) ; wait bar 0 (su ready!)
    S_IMAD_WIDE_U32_I   R34, R28, 16, R34,    CTRL_ALU(1)     ; safe to advance su_ptr now!
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FMUL_R            R30, R24, R16, CTRL_ALU(1)
    S_FMUL_R            R31, R25, R17, CTRL_ALU(1)
    S_PRMT_I            R24, R37, 0x8880, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R37, 0x9991, RZ, CTRL_ALU(1)
    S_FFMA_R            R30, R26, R18, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R19, R31, CTRL_ALU(1)
    S_PRMT_I            R26, R37, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R37, 0xbbb3, RZ, CTRL_ALU(2)
    S_I2F_S32           R24, R24, CTRL_ALU(1)
    S_I2F_S32           R25, R25, CTRL_ALU(1)
    S_I2F_S32           R26, R26, CTRL_ALU(1)
    S_I2F_S32           R27, R27, CTRL_ALU(4)

    S_FFMA_R            R30, R24, R20, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R25, R21, R31, CTRL_ALU(4)
    S_FFMA_R            R30, R26, R22, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R27, R23, R31, CTRL_ALU(4)
    S_FADD_R            R30, R30, R31, CTRL_ALU(4)
    S_FFMA_R            R39, R30, R38, R39, CTRL_ALU(4)
    S_BRA               .mvs_lp, PRED_P1, CTRL_ALU(5)

    ; Interleaved warp reduction of acc_g (R29) and acc_u (R39)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 2)
        S_SHFL_BFLY     R21, R39, _d, CTRL_WR(2, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(6, 1)
        S_FADD_R        R39, R39, R21, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Lane 0: compute silu(acc_g) * acc_u and write gate_out[row]!
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_I             R24, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R25, F32_POS_80, CTRL_ALU(1)
    S_FMUL_I            R26, R29, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R26, R26, R24, CTRL_ALU(6)
    S_FMIN_R            R26, R26, R25, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(0, 4)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 4)
    S_FMUL_R            R29, R29, R26, CTRL_WAIT(1, 6)
    S_FMUL_R            R29, R29, R39, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%endmacro
k_rmsnorm_matvec_swiglu_q8_0:
    SWIGLU_MATVEC 1
global k_matvec_swiglu_q8_0
k_matvec_swiglu_q8_0:
    SWIGLU_MATVEC 0

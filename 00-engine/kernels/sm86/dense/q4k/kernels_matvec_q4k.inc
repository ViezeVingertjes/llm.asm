; Q4_K and Q6_K decode kernels of sm70 and multi-arch (dense has its own version)

; ============================================================================
; SHARED MACRO: EMIT_Q4K_SUPERBLOCK_DOT (ZERO-I2FP, ZERO-PRMT MAGIC-FLOAT!)
; Computes 1 Q4_K super-block (256 weights) per warp into FP32 accumulator!
; 2-Stage Ping-Pong Software-Pipelined Loop (288 B/warp = 945 KB in flight @ regs=48!)
;
; Persistent inputs across loop:
;   R2      = F32_MAGIC_B1H (0x45000000)
;   R4      = F32_MAGIC_B0  (0x4b000000)
;   R5      = F32_MAGIC_B1  (0x47000000)
;   R39     = F32_MAGIC_B0H (0x49000000)
;   R6:R7   = blk_ptr (&blk[0], 16-byte aligned)
;   R8:R9   = x_ptr   (&x[c*64 + off4], 16-byte aligned; hi half at +128)
;   R10:R11 = qs_ptr  (&blk[16 + lane*4], 4-byte aligned, 128B coalesced)
;   R28     = const 1
;   R29     = FP32 accumulator
;   P4      = (lane >= 16)
;   P5      = ((lane & 8) != 0)
;   %1      = loop counter reg
;   %2      = step multiplier: 1 (count down to 0) or 4 (count up < R37)
;   %3      = unique label prefix
; Ping-pong register map (max reg R45 <= 45 -> safe inside regs=48, 40 warps/SM!):
;   Half A W: R12..R15 (hdr, 4-reg aligned!), R30 (qs)  [bar 1, mask 2]
;   Half B W: R40..R43 (hdr, 4-reg aligned!), R44 (qs)  [bar 2, mask 4]
;   X (L1/L2): R16..R19 (x_lo, bar 3, mask 8), R20..R23 (x_hi, bar 4, mask 16)
;   Scratch:  R24..R27, R31..R36, R45 (disjoint from both W buffers!)
; ============================================================================
%macro EMIT_Q4K_COMPUTE_BLK 3
    ; Wait %3 (W: hdr + qs): extract 4 low nibbles via Magic-Float (ZERO PRMT/I2FP!)
    S_SHF_R_U32_I       R31, %2, 16, CTRL_WAIT(%3, 1)       ; bytes 2..3 of q32
    S_LOP3_3I           R24, %2, 0x000f, R4, LOP3_AB_OR_C, CTRL_ALU(1) ; 2^23 + q0
    S_LOP3_3I           R25, %2, 0x0f00, R5, LOP3_AB_OR_C, CTRL_ALU(2) ; 2^15 + q1
    S_LOP3_3I           R26, R31, 0x000f, R4, LOP3_AB_OR_C, CTRL_ALU(1) ; 2^23 + q2
    S_LOP3_3I           R27, R31, 0x0f00, R5, LOP3_AB_OR_C, CTRL_ALU(1) ; 2^15 + q3
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; float(q0)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(2) ; float(q1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; float(q2)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(2) ; float(q3)

    ; Wait bar 3 (mask=8, x_lo in R16..19): dot_lo (R32) & sum_x_lo (R34)
    ; Interleave high-nibble LOP3_3I + FADD_I right between FP32 ops!
    S_FMUL_R            R32, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R33, R25, R17, CTRL_ALU(1)
    S_FADD_R            R34, R16, R17, CTRL_ALU(1)
    S_FADD_R            R35, R18, R19, CTRL_ALU(1)
    S_LOP3_3I           R24, %2,  0x00f0, R39, LOP3_AB_OR_C, CTRL_ALU(1) ; 2^19 + qh0
    S_LOP3_3I           R25, %2,  0xf000, R2,  LOP3_AB_OR_C, CTRL_ALU(1) ; 2^11 + qh1
    S_FFMA_R            R32, R26, R18, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R19, R33, CTRL_ALU(1)
    S_LOP3_3I           R26, R31, 0x00f0, R39, LOP3_AB_OR_C, CTRL_ALU(1) ; 2^19 + qh2
    S_LOP3_3I           R27, R31, 0xf000, R2,  LOP3_AB_OR_C, CTRL_ALU(1) ; 2^11 + qh3
    S_FADD_R            R34, R34, R35, CTRL_ALU(1)          ; sum_x_lo
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1H, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)          ; dot_lo
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1H, CTRL_ALU(1)

    ; Wait bar 4 (mask=16, x_hi in R20..23): dot_hi (R35) & sum_x_hi (R36)
    ; Interleave predicated header unpack (R31 is now dead -> reuse R31 & R45!)
    S_FMUL_R            R35, R24, R20, CTRL_WAIT(16, 1)
    S_FMUL_R            R33, R25, R21, CTRL_ALU(1)
    S_FADD_R            R36, R20, R21, CTRL_ALU(1)
    S_FADD_R            R31, R22, R23, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, (%1 + 1), 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, (%1 + 2), 2, CTRL_ALU(1), PRED_P4
    S_FFMA_R            R35, R26, R22, R35, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R23, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, (%1 + 3), 4, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R36, R36, R31, CTRL_ALU(1)          ; sum_x_hi
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R35, R35, R33, CTRL_ALU(1)          ; dot_hi
    S_F16_TO_F32_H0     R26, (%1 + 0), CTRL_ALU(1)          ; d
    S_LOP3_3I           (%1 + 1), (%1 + 3), 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, (%1 + 0), CTRL_ALU(1)          ; dmin
    S_LOP3_3I           (%1 + 2), R45,      0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(3), PRED_P4

    S_SHF_R_U32_I       (%1 + 1), (%1 + 1), 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%1 + 2), (%1 + 2), 16, CTRL_ALU(4), PRED_P5

    ; Magic-Float 6-bit sc0, m0, sc1, m1
    S_LOP3_3I           R24, (%1 + 1), 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, (%1 + 2), 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R31, (%1 + 1), 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R45, (%1 + 2), 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(2)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; sc0
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; m0
    S_FADD_I            R31, R31, F32_NEG_MAGIC_B1, CTRL_ALU(1) ; sc1
    S_FADD_I            R45, R45, F32_NEG_MAGIC_B1, CTRL_ALU(2) ; m1

    ; acc += d * (sc0*dot_lo + sc1*dot_hi) - dmin * (m0*sum_x_lo + m1*sum_x_hi)
    S_FMUL_R            R32, R24, R32, CTRL_ALU(1)
    S_FMUL_R            R34, R25, R34, CTRL_ALU(4)
    S_FFMA_R            R32, R31, R35, R32, CTRL_ALU(1)
    S_FFMA_R            R34, R45, R36, R34, CTRL_ALU(4)
    S_FFMA_R            R29, R26, R32, R29, CTRL_ALU(4)
    S_FFMA_NEGA_R       R29, R27, R34, R29, CTRL_ALU(3)
%endmacro

%macro EMIT_Q4K_ADVANCE 2
    S_IMAD_WIDE_U32_I   R6,  R28, (Q4K_BLOCK_BYTES * %2), R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, (Q4K_BLOCK_BYTES * %2), R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, (1024 * %2),            R8,  CTRL_ALU(1)
%if %2 == 1
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, %1, 0, CTRL_YLD(13)
%else
    S_IADD3_I           %1, %1, 4, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, %1, R37, CTRL_YLD(13)
%endif
%endmacro

%macro EMIT_Q4K_PIPELINED_LOOP 3
    ; Prologue: load Block 0 (W -> R12..15, R30 [bar 1]; X -> R16..23 [bar 3,4])
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    EMIT_Q4K_ADVANCE    %1, %2

.%3_lp_a:
    ; Prefetch Half B W (hdr -> R40..43 [4-reg aligned, <=45!], qs -> R44 [bar 2])
    S_LDG_E_128         R40, R6,  0,   CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_E             R44, R10, 0,   CTRL_WR_RD_WAIT(2, 0, 0, 2), PRED_P1
    EMIT_Q4K_COMPUTE_BLK 12, 30, 2
    S_BRA               .%3_done, PRED_NP1, CTRL_ALU(5)

    ; Issue Half B X loads (L1/L2 hit) + advance pointers/counter for Half B!
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    EMIT_Q4K_ADVANCE    %1, %2

    ; Prefetch next Half A W (hdr -> R12..15, qs -> R30 [bar 1]) while computing Half B!
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 2), PRED_P1
    EMIT_Q4K_COMPUTE_BLK 40, 44, 4
    S_BRA               .%3_done, PRED_NP1, CTRL_ALU(5)

    ; Issue next Half A X loads + advance pointers/counter, loop back!
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    EMIT_Q4K_ADVANCE    %1, %2
    S_BRA               .%3_lp_a, PRED_PT, CTRL_ALU(5)
.%3_done:
%endmacro

; ============================================================================
; KERNEL 3: k_matvec_q4_k (1-Warp/Row, 4 Rows/Block, Zero-I2FP Q4_K GEMV)
;   grid = ((M + 3) / 4, 1, 1), block = 128, regs = 48, shmem = 0x400
; ============================================================================
align 256
k_matvec_q4_k:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)              ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)              ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)              ; row_stride
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; w_va lo
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)              ; w_va hi
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; x_va lo
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)              ; x_va hi
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(2)

    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R5,  R5, 256, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R5, 1, R8, CTRL_ALU(2)

    ; Loop count & Magic-Float constants in R4, R5, R39, R40
    S_SHF_R_U32_I       R3,  R3, 8, CTRL_ALU(1)
    S_MOV_I             R4,  F32_MAGIC_B0,  CTRL_ALU(1)
    S_MOV_I             R5,  F32_MAGIC_B1,  CTRL_ALU(1)
    S_MOV_I             R39, F32_MAGIC_B0H, CTRL_ALU(1)
    S_MOV_I             R2,  F32_MAGIC_B1H, CTRL_ALU(6)

    EMIT_Q4K_PIPELINED_LOOP R3, 1, q4mv

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .q4mv_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q4mv_store:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 4: k_matvec_q4_k_4w (4-Warp/Row Cooperative Zero-I2FP Q4_K GEMV)
;   grid = (M, 1, 1), block = 128, regs = 48, shmem = 0x400
; ============================================================================
align 256
k_matvec_q4_k_4w:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R38, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0,  R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R37, R3, 8, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P0, R38, R37, CTRL_YLD(13)
    S_BRA               .q4mv4_reduce, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R38, Q4K_BLOCK_BYTES, R6, CTRL_ALU(6)
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(2)

    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R5,  R5, 256, R12, CTRL_ALU(6)
    S_IMAD_I            R5,  R38, 1024, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R5, 1, R8, CTRL_ALU(2)

    S_MOV_R             R3,  R38, CTRL_ALU(1)
    S_MOV_I             R4,  F32_MAGIC_B0,  CTRL_ALU(1)
    S_MOV_I             R5,  F32_MAGIC_B1,  CTRL_ALU(1)
    S_MOV_I             R39, F32_MAGIC_B0H, CTRL_ALU(1)
    S_MOV_I             R2,  F32_MAGIC_B1H, CTRL_ALU(6)

    EMIT_Q4K_PIPELINED_LOOP R3, 4, q4mv4

.q4mv4_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R38, 2, CTRL_ALU(6)
    S_STS               R5, 0, R29, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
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
    S_BRA               .q4mv4_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q4mv4_store:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 5: k_matvec_swiglu_q4_k (Fused Gate+Up+SwiGLU, Zero-I2FP, Reads X Once!)
;   grid = ((M + 3) / 4, 1, 1), block = 128, regs = 64, shmem = 0x400
; ============================================================================
align 256
k_matvec_swiglu_q4_k:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_gate_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R44, 0x188, CTRL_ALU(1)             ; w_up_va
    S_MOV_C0            R45, 0x18c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)          ; acc_g
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(4)          ; acc_u

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    S_IMAD_WIDE_U32_R   R6,  R1, R4, R6,  CTRL_ALU(2)
    S_IMAD_WIDE_U32_R   R44, R1, R4, R44, CTRL_ALU(6)
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6,  CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R46, R5, 1, R44, CTRL_ALU(2)

    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R5,  R5, 256, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R5, 1, R8, CTRL_ALU(2)

    ; Magic-Float constants in R4, R5, R50, R51
    S_SHF_R_U32_I       R3,  R3, 8, CTRL_ALU(1)
    S_MOV_I             R4,  F32_MAGIC_B0,  CTRL_ALU(1)
    S_MOV_I             R5,  F32_MAGIC_B1,  CTRL_ALU(1)
    S_MOV_I             R50, F32_MAGIC_B0H, CTRL_ALU(1)
    S_MOV_I             R51, F32_MAGIC_B1H, CTRL_ALU(6)

.q4sw_lp:
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1) ; gate hdr
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(2, 0, 0, 1) ; gate q32
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1) ; x_lo
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 1) ; x_hi
    S_LDG_E_128         R40, R44, 0,   CTRL_WR_RD_WAIT(5, 0, 0, 4) ; up hdr

    S_IMAD_WIDE_U32_I   R6,  R28, Q4K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q4K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R28, Q4K_BLOCK_BYTES, R44, CTRL_ALU(1)
    S_LDG_E             R48, R46, 0,   CTRL_WR(0, 4)        ; up q32 (bar 0)
    S_IADD3_I           R3,  R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(2)

    ; --- Gate super-block dot (Zero-I2FP, also computes sum_x_lo/hi in R34/R36!) ---
    S_SHF_R_U32_I       R31, R30, 16, CTRL_WAIT(4, 1)
    S_LOP3_3I           R24, R30, 0x000f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R30, 0x0f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_LOP3_3I           R26, R31, 0x000f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R31, 0x0f00, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(3)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(3)

    S_FMUL_R            R32, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R33, R25, R17, CTRL_ALU(1)
    S_FADD_R            R34, R16, R17, CTRL_ALU(1)
    S_FADD_R            R35, R18, R19, CTRL_ALU(1)
    S_LOP3_3I           R24, R30, 0x00f0, R50, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R30, 0xf000, R51, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R32, R26, R18, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R19, R33, CTRL_ALU(1)
    S_LOP3_3I           R26, R31, 0x00f0, R50, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R31, 0xf000, R51, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(1)          ; sum_x_lo
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1H, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)          ; gate dot_lo
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1H, CTRL_ALU(3)

    S_FMUL_R            R35, R24, R20, CTRL_WAIT(18, 1)
    S_FMUL_R            R33, R25, R21, CTRL_ALU(1)
    S_FADD_R            R36, R20, R21, CTRL_ALU(1)
    S_FADD_R            R52, R22, R23, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, R13, 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, R14, 2, CTRL_ALU(1), PRED_P4
    S_FFMA_R            R35, R26, R22, R35, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R23, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R15, 4, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R36, R36, R52, CTRL_ALU(1)          ; sum_x_hi
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R35, R35, R33, CTRL_ALU(1)          ; gate dot_hi
    S_F16_TO_F32_H0     R26, R12, CTRL_ALU(1)               ; gate d
    S_LOP3_3I           R13, R15, 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, R12, CTRL_ALU(1)               ; gate dmin
    S_LOP3_3I           R14, R53, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(3), PRED_P4
    S_SHF_R_U32_I       R13, R13, 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       R14, R14, 16, CTRL_ALU(4), PRED_P5
    S_LOP3_3I           R24, R13, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R14, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R52, R13, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R53, R14, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(2)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R52, R52, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R53, R53, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R32, CTRL_ALU(1)
    S_FMUL_R            R37, R25, R34, CTRL_ALU(4)
    S_FFMA_R            R32, R52, R35, R32, CTRL_ALU(1)
    S_FFMA_R            R37, R53, R36, R37, CTRL_ALU(4)
    S_FFMA_R            R29, R26, R32, R29, CTRL_ALU(4)
    S_FFMA_NEGA_R       R29, R27, R37, R29, CTRL_ALU(1)

    ; --- Up super-block dot (reuses x in R16..23, sum_x in R34/R36!) ---
    S_SHF_R_U32_I       R31, R48, 16, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R46, R28, Q4K_BLOCK_BYTES, R46, CTRL_ALU(1)
    S_LOP3_3I           R24, R48, 0x000f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R48, 0x0f00, R5, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R26, R31, 0x000f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R31, 0x0f00, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R16, CTRL_ALU(1)
    S_FMUL_R            R33, R25, R17, CTRL_ALU(1)
    S_LOP3_3I           R24, R48, 0x00f0, R50, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R48, 0xf000, R51, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R32, R26, R18, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R19, R33, CTRL_ALU(1)
    S_LOP3_3I           R26, R31, 0x00f0, R50, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R31, 0xf000, R51, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1H, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1H, CTRL_ALU(2)

    ; Wait bar 5 (mask=32, up hdr in R40..43) BEFORE reading R41..43!
    S_FMUL_R            R35, R24, R20, CTRL_WAIT(32, 1)
    S_FMUL_R            R33, R25, R21, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, R41, 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, R42, 2, CTRL_ALU(1), PRED_P4
    S_FFMA_R            R35, R26, R22, R35, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R23, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R43, 4, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R35, R35, R33, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H0     R26, R40, CTRL_ALU(1)
    S_LOP3_3I           R41, R43, 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, R40, CTRL_ALU(1)
    S_LOP3_3I           R42, R53, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(3), PRED_P4
    S_SHF_R_U32_I       R41, R41, 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       R42, R42, 16, CTRL_ALU(4), PRED_P5
    S_LOP3_3I           R24, R41, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R42, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R52, R41, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R53, R42, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(2)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R52, R52, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R53, R53, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R32, CTRL_ALU(1)
    S_FMUL_R            R34, R25, R34, CTRL_ALU(4)
    S_FFMA_R            R32, R52, R35, R32, CTRL_ALU(1)
    S_FFMA_R            R34, R53, R36, R34, CTRL_ALU(4)
    S_FFMA_R            R39, R26, R32, R39, CTRL_ALU(4)
    S_FFMA_NEGA_R       R39, R27, R34, R39, CTRL_ALU(4)
    S_BRA               .q4sw_lp, PRED_P1, CTRL_ALU(5)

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
    S_Q4K_PAD_256

; ============================================================================
; SHARED MACRO: EMIT_Q6K_SUPERBLOCK_DOT (ZERO-I2FP, ZERO-IADD3 -32 MAGIC-FLOAT!)
; Persistent inputs across loop:
;   R4      = F32_MAGIC_B0 (0x4b000000)
;   R5      = F32_MAGIC_B1 (0x47000000)
;   R6:R7   = blk_ptr, R8:R9 = x_ptr, R10:R11 = ql_ptr, R12:R13 = qh_ptr, R14:R15 = sc_ptr
;   R28     = const 1, R29 = acc
;   %1      = loop counter reg, %2 = step mult (1 or 4), %3 = loop label
; Max register: R38 -> fits cleanly in regs=48 (9 regs margin!)
; ============================================================================
%macro EMIT_Q6K_SUPERBLOCK_DOT 3
    S_LDG_E_U16         R16, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1) ; ql_lo
    S_LDG_E_U16         R17, R10, 32,  CTRL_WR_RD_WAIT(1, 0, 0, 1) ; ql_hi
    S_LDG_E_U16         R18, R12, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1) ; qh_2

    S_LDG_E_S8          R30, R14, 0,   CTRL_WR_RD_WAIT(2, 0, 0, 1) ; sc0
    S_LDG_E_S8          R31, R14, 2,   CTRL_WR_RD_WAIT(2, 0, 0, 1) ; sc2
    S_LDG_E_S8          R32, R14, 4,   CTRL_WR_RD_WAIT(2, 0, 0, 1) ; sc4
    S_LDG_E_S8          R33, R14, 6,   CTRL_WR_RD_WAIT(2, 0, 0, 1) ; sc6
    S_LDG_E_U16         R34, R6,  208, CTRL_WR_RD_WAIT(2, 0, 0, 1) ; d_f16

    S_LDG_E_64          R20, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1) ; x1[0..1]
    S_LDG_E_64          R22, R8,  128, CTRL_WR_RD_WAIT(3, 0, 0, 1) ; x2[0..1]
    S_LDG_E_64          R24, R8,  256, CTRL_WR_RD_WAIT(4, 0, 0, 1) ; x3[0..1]
    S_LDG_E_64          R26, R8,  384, CTRL_WR_RD_WAIT(4, 0, 0, 4) ; x4[0..1]

    S_IMAD_WIDE_U32_I   R6,  R28, (Q6K_BLOCK_BYTES * %2), R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, (Q6K_BLOCK_BYTES * %2), R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R28, (Q6K_BLOCK_BYTES * %2), R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R28, (Q6K_BLOCK_BYTES * %2), R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, (1024 * %2),            R8,  CTRL_ALU(1)
%if %2 == 1
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, %1, 0, CTRL_ALU(2)
%else
    S_IADD3_I           %1, %1, 4, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, %1, R37, CTRL_ALU(2)
%endif

    ; Wait bar 2 (mask=4): convert signed int8 sc0..sc6 via Magic-Float (ZERO I2FP!)
    S_IADD3_I           R30, R30, I32_MAGIC_S8_BIAS, RZ, CTRL_WAIT(4, 1)
    S_IADD3_I           R31, R31, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R32, R32, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R33, R33, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R34, CTRL_ALU(2)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1) ; float(sc0)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1) ; float(sc2)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1) ; float(sc4)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1) ; float(sc6)

    ; --- Group 1 (+0..31): Magic-Float fuses u6->f32 AND -32 in ONE FADD_I! ---
    S_LOP3_I            R19, R18, 0x0303, LOP3_AND, CTRL_WAIT(2, 6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_LOP3_3I           R19, R16, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1) ; q1_0 - 32
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(3) ; q1_1 - 32

    S_FMUL_R            R19, R35, R20, CTRL_WAIT(8, 1)
    S_LOP3_I            R35, R18, 0x0c0c, LOP3_AND, CTRL_ALU(4)     ; start Group 2!
    S_FFMA_R            R19, R36, R21, R19, CTRL_ALU(1)
    S_SHL_I             R35, R35, 2, CTRL_ALU(4)
    S_FMUL_R            R30, R30, R19, CTRL_ALU(1)                  ; bsum = sc0 * dot1

    ; --- Group 2 (+32..63) ---
    S_LOP3_3I           R19, R17, 0x0f0f, R35, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(3)
    S_FMUL_R            R19, R35, R22, CTRL_ALU(1)
    S_SHF_R_U32_I       R16, R16, 4, CTRL_ALU(1)                    ; start Group 3!
    S_LOP3_I            R35, R18, 0x3030, LOP3_AND, CTRL_ALU(3)
    S_FFMA_R            R19, R36, R23, R19, CTRL_ALU(4)
    S_FFMA_R            R30, R31, R19, R30, CTRL_ALU(1)             ; bsum += sc2 * dot2

    ; --- Group 3 (+64..95) ---
    S_LOP3_3I           R19, R16, 0x0f0f, R35, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(3)
    S_FMUL_R            R19, R35, R24, CTRL_WAIT(16, 1)
    S_SHF_R_U32_I       R17, R17, 4, CTRL_ALU(1)                    ; start Group 4!
    S_SHF_R_U32_I       R18, R18, 2, CTRL_ALU(3)
    S_FFMA_R            R19, R36, R25, R19, CTRL_ALU(1)
    S_LOP3_I            R35, R18, 0x3030, LOP3_AND, CTRL_ALU(4)
    S_FFMA_R            R30, R32, R19, R30, CTRL_ALU(1)             ; bsum += sc4 * dot3

    ; --- Group 4 (+96..127) ---
    S_LOP3_3I           R19, R17, 0x0f0f, R35, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(3)
    S_FMUL_R            R19, R35, R26, CTRL_ALU(4)
    S_FFMA_R            R19, R36, R27, R19, CTRL_ALU(4)
    S_FFMA_R            R30, R33, R19, R30, CTRL_ALU(4)             ; bsum += sc6 * dot4

    S_FFMA_R            R29, R34, R30, R29, CTRL_ALU(4)
    S_BRA               %3, PRED_P1, CTRL_ALU(5)
%endmacro

; ============================================================================
; KERNEL 6: k_matvec_q6_k (1-Warp/Row, 4 Rows/Block, Zero-I2FP Q6_K GEMV)
;   grid = ((M + 3) / 4, 1, 1), block = 128, regs = 48, shmem = 0x400
; ============================================================================
align 256
k_matvec_q6_k:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)

    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_LOP3_I            R17, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R18, R17, 3, CTRL_ALU(1)
    S_SHL_I             R19, R17, 1, CTRL_ALU(6)

    S_IMAD_I            R20, R16, 64, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R20, 1, R6, CTRL_ALU(2)

    S_IMAD_I            R20, R16, 32, R19, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R20, 1, R6, CTRL_ALU(2)

    S_IMAD_I            R20, R16, 8, R18, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 1, R6, CTRL_ALU(2)

    S_SHL_I             R20, R17, 3, CTRL_ALU(6)
    S_IMAD_I            R20, R16, 512, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R20, 1, R8, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

.q6mv_lp:
    EMIT_Q6K_SUPERBLOCK_DOT R3, 1, .q6mv_lp

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .q6mv_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q6mv_store:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 7: k_matvec_q6_k_4w (4-Warp/Row Cooperative Zero-I2FP Q6_K GEMV)
;   grid = (M, 1, 1), block = 128, regs = 48, shmem = 0x400
; ============================================================================
align 256
k_matvec_q6_k_4w:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R38, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0,  R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R37, R3, 8, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P0, R38, R37, CTRL_YLD(13)
    S_BRA               .q6mv4_reduce, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R38, Q6K_BLOCK_BYTES, R6, CTRL_ALU(6)

    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_LOP3_I            R17, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R18, R17, 3, CTRL_ALU(1)
    S_SHL_I             R19, R17, 1, CTRL_ALU(6)

    S_IMAD_I            R20, R16, 64, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R20, 1, R6, CTRL_ALU(2)

    S_IMAD_I            R20, R16, 32, R19, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R20, 1, R6, CTRL_ALU(2)

    S_IMAD_I            R20, R16, 8, R18, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 1, R6, CTRL_ALU(2)

    S_SHL_I             R20, R17, 3, CTRL_ALU(6)
    S_IMAD_I            R20, R16, 512, R20, CTRL_ALU(6)
    S_IMAD_I            R20, R38, 1024, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R20, 1, R8, CTRL_ALU(2)

    S_MOV_R             R3, R38, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

.q6mv4_lp:
    EMIT_Q6K_SUPERBLOCK_DOT R3, 4, .q6mv4_lp

.q6mv4_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R38, 2, CTRL_ALU(6)
    S_STS               R5, 0, R29, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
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
    S_BRA               .q6mv4_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q6mv4_store:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 8: k_matvec_q4_k_indexed (Zero-CPU-Roundtrip MoE Q4_K Decode GEMV)
;   grid = (M, 1, 1), block = 128, regs = 48, shmem = 0x400
; ============================================================================
align 256
k_matvec_q4_k_indexed:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x198, CTRL_ALU(1)
    S_MOV_C0            R13, 0x19c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R10, R12, 4, R10, CTRL_ALU(6)
    S_LDG_E             R14, R10, 0, CTRL_WR(2, 1)

    S_SHF_R_U32_I       R38, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0,  R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R37, R3, 8, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P0, R38, R37, CTRL_YLD(13)
    S_BRA               .q4idx_reduce, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    S_IMAD_WIDE_U32_R   R6, R14, R13, R6, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_R   R6, R1,  R4,  R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R38, Q4K_BLOCK_BYTES, R6, CTRL_ALU(6)

    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(2)

    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R5,  R5, 256, R12, CTRL_ALU(6)
    S_IMAD_I            R5,  R38, 1024, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R5, 1, R8, CTRL_ALU(2)

    S_MOV_R             R3,  R38, CTRL_ALU(1)
    S_MOV_I             R4,  F32_MAGIC_B0,  CTRL_ALU(1)
    S_MOV_I             R5,  F32_MAGIC_B1,  CTRL_ALU(1)
    S_MOV_I             R39, F32_MAGIC_B0H, CTRL_ALU(1)
    S_MOV_I             R2,  F32_MAGIC_B1H, CTRL_ALU(6)

    EMIT_Q4K_PIPELINED_LOOP R3, 4, q4idx

.q4idx_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R38, 2, CTRL_ALU(6)
    S_STS               R5, 0, R29, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS               R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R21, RZ, 4,  CTRL_WR(1, 1)
    S_LDS               R22, RZ, 8,  CTRL_WR(2, 1)
    S_LDS               R23, RZ, 12, CTRL_WR(3, 4)
    S_MOV_C0            R6,  0x160, CTRL_ALU(1)
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(1)
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)
    S_MOV_C0            R17, 0x194, CTRL_ALU(1)
    S_MOV_C0            R18, 0x198, CTRL_ALU(4)

    S_FADD_R            R29, R20, R21, CTRL_WAIT(15, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R29, R29, R22, CTRL_ALU(6)

    S_LOP3_I            R15, R14, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R15, 0, CTRL_YLD(13)
    S_BRA               .q4idx_chk_res, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R16, R18, 4, R16, CTRL_ALU(6)
    S_LDG_E             R20, R16, 0, CTRL_WR(1, 4)
    S_FMUL_R            R29, R29, R20, CTRL_WAIT(2, 6)

.q4idx_chk_res:
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_LOP3_I            R15, R14, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R15, 0, CTRL_YLD(13)
    S_BRA               .q4idx_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q4idx_store:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 9: k_matvec_q6_k_indexed (Zero-CPU-Roundtrip MoE Q6_K Decode GEMV)
;   grid = (M, 1, 1), block = 128, regs = 48, shmem = 0x400
; ============================================================================
align 256
k_matvec_q6_k_indexed:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x198, CTRL_ALU(1)
    S_MOV_C0            R13, 0x19c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R10, R12, 4, R10, CTRL_ALU(6)
    S_LDG_E             R14, R10, 0, CTRL_WR(2, 1)

    S_SHF_R_U32_I       R38, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0,  R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R37, R3, 8, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P0, R38, R37, CTRL_YLD(13)
    S_BRA               .q6idx_reduce, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_R   R6, R14, R13, R6, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_R   R6, R1,  R4,  R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R38, Q6K_BLOCK_BYTES, R6, CTRL_ALU(6)

    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_LOP3_I            R17, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R18, R17, 3, CTRL_ALU(1)
    S_SHL_I             R19, R17, 1, CTRL_ALU(6)

    S_IMAD_I            R20, R16, 64, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R20, 1, R6, CTRL_ALU(2)

    S_IMAD_I            R20, R16, 32, R19, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R20, 1, R6, CTRL_ALU(2)

    S_IMAD_I            R20, R16, 8, R18, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 1, R6, CTRL_ALU(2)

    S_SHL_I             R20, R17, 3, CTRL_ALU(6)
    S_IMAD_I            R20, R16, 512, R20, CTRL_ALU(6)
    S_IMAD_I            R20, R38, 1024, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R20, 1, R8, CTRL_ALU(2)

    S_MOV_R             R3, R38, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

.q6idx_lp:
    EMIT_Q6K_SUPERBLOCK_DOT R3, 4, .q6idx_lp

.q6idx_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R5, R38, 2, CTRL_ALU(6)
    S_STS               R5, 0, R29, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS               R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS               R21, RZ, 4,  CTRL_WR(1, 1)
    S_LDS               R22, RZ, 8,  CTRL_WR(2, 1)
    S_LDS               R23, RZ, 12, CTRL_WR(3, 4)
    S_MOV_C0            R6,  0x160, CTRL_ALU(1)
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(1)
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)
    S_MOV_C0            R17, 0x194, CTRL_ALU(1)
    S_MOV_C0            R18, 0x198, CTRL_ALU(4)

    S_FADD_R            R29, R20, R21, CTRL_WAIT(15, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R29, R29, R22, CTRL_ALU(6)

    S_LOP3_I            R15, R14, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R15, 0, CTRL_YLD(13)
    S_BRA               .q6idx_chk_res, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R16, R18, 4, R16, CTRL_ALU(6)
    S_LDG_E             R20, R16, 0, CTRL_WR(1, 4)
    S_FMUL_R            R29, R29, R20, CTRL_WAIT(2, 6)

.q6idx_chk_res:
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_LOP3_I            R15, R14, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R15, 0, CTRL_YLD(13)
    S_BRA               .q6idx_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q6idx_store:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256

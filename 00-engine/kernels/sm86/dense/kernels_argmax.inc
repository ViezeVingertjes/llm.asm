; Argmax and SwiGLU kernels of dense and multi-arch

; ============================================================================
; KERNEL 7: k_argmax_p1 (64-Block LDG.E.128 Parallel Argmax Stage 1)
;   grid=64, block=256 (each thread scans 4 contiguous logits per iter via LDG.E.128)
;   Writes 64 (val, idx) block winners to scratch_va[0..255] / scratch_va[256..511]
;   c0[0x160] u64 logits_va
;   c0[0x168] u64 scratch_va  (512B in VRAM: [0..255]=f32 vals, [256..511]=u32 idxs)
;   c0[0x170] u32 vocab_size  (multiple of 4)
; ============================================================================
align 256
k_argmax_p1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)      ; logits_va lo
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)      ; logits_va hi
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)      ; scratch_va lo
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)      ; scratch_va hi
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)      ; vocab_size
    S_MOV_I             R7, F32_NEG_BIG, CTRL_ALU(1); best_val
    S_MOV_I             R8, 0, CTRL_ALU(4)          ; best_idx

    ; Wait bar 0+1 (mask=3): idx = (ctaid.x * 256 + tid.x) * 4 -> R9
    S_IMAD_I            R9,  R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R9,  R9, 2, CTRL_ALU(6)     ; start elem index (multiple of 4)
    S_LOP3_I            R10, R0, 31, LOP3_AND, CTRL_ALU(2) ; lane
    S_SHF_R_U32_I       R11, R0, 5, CTRL_ALU(6)     ; warp (0..7)

.am1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R9, R6, CTRL_YLD(13)
    S_BRA               .am1_reduce, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R12, R9, 4, R2, CTRL_ALU(6)
    S_LDG_E_128         R16, R12, 0, CTRL_WR(2, 4)  ; R16..R19 = logits[i..i+3] (bar 2)

    ; Compare 4 loaded floats with (best_val=R7, best_idx=R8)
    S_FSETP_R           CMP_GT, P1, R16, R7, CTRL_WAIT_YLD(4, 13)
    S_FSEL_R            R7, R16, R7, P1, CTRL_ALU(2)
    S_SEL_R             R8, R9,  R8, P1, CTRL_ALU(2)
    S_IADD3_I           R20, R9, 1, RZ, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P1, R17, R7, CTRL_YLD(13)
    S_FSEL_R            R7, R17, R7, P1, CTRL_ALU(2)
    S_SEL_R             R8, R20, R8, P1, CTRL_ALU(2)
    S_IADD3_I           R20, R9, 2, RZ, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P1, R18, R7, CTRL_YLD(13)
    S_FSEL_R            R7, R18, R7, P1, CTRL_ALU(2)
    S_SEL_R             R8, R20, R8, P1, CTRL_ALU(2)
    S_IADD3_I           R20, R9, 3, RZ, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P1, R19, R7, CTRL_YLD(13)
    S_FSEL_R            R7, R19, R7, P1, CTRL_ALU(2)
    S_SEL_R             R8, R20, R8, P1, CTRL_ALU(2)
    ; Stride = 64 * 256 * 4 = 65536
    S_IADD3_I           R9, R9, 65536, RZ, CTRL_ALU(6)
    S_BRA               .am1_lp, PRED_PT, CTRL_ALU(5)

.am1_reduce:
    ; Warp-reduce (R7=val, R8=idx) across 32 lanes
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R7, _d, CTRL_WR(0, 4)
        S_SHFL_BFLY     R15, R8, _d, CTRL_WR(1, 4)
        S_FSETP_R       CMP_GT, P1, R14, R7, CTRL_WAIT_YLD(3, 13)
        S_FSEL_R        R7, R14, R7, P1, CTRL_ALU(4)
        S_SEL_R         R8, R15, R8, P1, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R10, 0, CTRL_YLD(13)
    S_SHL_I             R12, R11, 2, CTRL_ALU(6)
    S_STS               R12, 0,  R7, CTRL_RD(RB120(4), 2), PRED_P0
    S_STS               R12, 32, R8, CTRL_RD(RB120(4), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)

    ; Warp 0 reduces 8 warps via 1 LDS + 3 SHFL.BFLY (zero loop!)
    S_ISETP_U32_I       CMP_NE, P0, R11, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_LOP3_I            R12, R10, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)
    S_LDS               R7, R12, 0,  CTRL_WR(0, 4)
    S_LDS               R8, R12, 32, CTRL_WR(1, 4)
    S_SHFL_BFLY         R14, R7, 4, CTRL_WR_WAIT(2, 3, 4)
    S_SHFL_BFLY         R15, R8, 4, CTRL_WR(3, 4)
    S_FSETP_R           CMP_GT, P1, R14, R7, CTRL_WAIT_YLD(12, 13)
    S_FSEL_R            R7, R14, R7, P1, CTRL_ALU(4)
    S_SEL_R             R8, R15, R8, P1, CTRL_ALU(6)
    S_SHFL_BFLY         R14, R7, 2, CTRL_WR(2, 4)
    S_SHFL_BFLY         R15, R8, 2, CTRL_WR(3, 4)
    S_FSETP_R           CMP_GT, P1, R14, R7, CTRL_WAIT_YLD(12, 13)
    S_FSEL_R            R7, R14, R7, P1, CTRL_ALU(4)
    S_SEL_R             R8, R15, R8, P1, CTRL_ALU(6)
    S_SHFL_BFLY         R14, R7, 1, CTRL_WR(2, 4)
    S_SHFL_BFLY         R15, R8, 1, CTRL_WR(3, 4)
    S_FSETP_R           CMP_GT, P1, R14, R7, CTRL_WAIT_YLD(12, 13)
    S_FSEL_R            R7, R14, R7, P1, CTRL_ALU(4)
    S_SEL_R             R8, R15, R8, P1, CTRL_ALU(6)

    ; Lane 0 writes block winner to scratch_va[ctaid.x] and scratch_va[64 + ctaid.x]
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R4, R1, 4, R4, CTRL_ALU(6)
    S_STG_E             R4, 0,   R7, CTRL_ALU(2)
    S_STG_E             R4, 256, R8, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 8: k_argmax_p2 (1-Warp Stage 2 Final Reduction, ZERO BAR.SYNC!)
;   grid=1, block=32: lane l loads pairs l and l+32 from scratch_va, reduces
;   across 32 lanes via 5x SHFL.BFLY, lane 0 writes best_idx to [state_va + 8]
;   c0[0x160] u64 scratch_va
;   c0[0x168] u64 state_va
; ============================================================================
align 256
k_argmax_p2:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)      ; scratch_va lo
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)      ; scratch_va hi
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)      ; state_va lo
    S_MOV_C0            R5, 0x16c, CTRL_ALU(4)      ; state_va hi

    ; ptr = scratch_va + lane * 4 (wait bar 0)
    S_IMAD_WIDE_U32_I   R2, R0, 4, R2, CTRL_WAIT(1, 6)
    S_LDG_E             R7,  R2, 0,   CTRL_WR(0, 1) ; val[l]
    S_LDG_E             R8,  R2, 256, CTRL_WR(1, 1) ; idx[l]
    S_LDG_E             R14, R2, 128, CTRL_WR(2, 1) ; val[l+32]
    S_LDG_E             R15, R2, 384, CTRL_WR(3, 4) ; idx[l+32]

    ; Pick better of l and l+32
    S_FSETP_R           CMP_GT, P1, R14, R7, CTRL_WAIT_YLD(15, 13)
    S_FSEL_R            R7, R14, R7, P1, CTRL_ALU(4)
    S_SEL_R             R8, R15, R8, P1, CTRL_ALU(6)

    ; 5x warp butterfly reduction -> all 32 lanes get winner!
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R7, _d, CTRL_WR(0, 4)
        S_SHFL_BFLY     R15, R8, _d, CTRL_WR(1, 4)
        S_FSETP_R       CMP_GT, P1, R14, R7, CTRL_WAIT_YLD(3, 13)
        S_FSEL_R        R7, R14, R7, P1, CTRL_ALU(4)
        S_SEL_R         R8, R15, R8, P1, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_STG_E             R4, 8, R8, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 9: k_swiglu_vec (Standalone FP32 SiLU(gate) * up -> gate, decode fallback)
;   grid = ((H+255)/256, 1, 1), block = 256, regs = 24, shmem = 0x400
;   c0[0x160] u64 gate_va (in/out)
;   c0[0x168] u64 up_va
;   c0[0x170] u32 H
; ============================================================================
align 256
k_swiglu_vec:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(4)
    S_IMAD_I            R7, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R7, R6, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R2, R7, 4, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R7, 4, R4, CTRL_ALU(6)
    S_LDG_E             R8, R2, 0, CTRL_WR(0, 1)            ; gate
    S_LDG_E             R9, R4, 0, CTRL_WR(1, 2)            ; up
    S_FMUL_I            R10, R8, F32_NEG_LOG2E, CTRL_WAIT(1, 4)
    S_MOV_I             R11, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R12, F32_POS_80, CTRL_ALU(4)
    S_FMAX_R            R10, R10, R11, CTRL_ALU(6)
    S_FMIN_R            R10, R10, R12, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R10, R10, CTRL_WR(2, 4)
    S_FADD_I            R10, R10, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R10, R10, CTRL_WR(2, 4)
    S_FMUL_R            R8, R8, R10, CTRL_WAIT(6, 6)        ; silu(gate) (wait bar 1+2)
    S_FMUL_R            R8, R8, R9, CTRL_ALU(6)
    S_STG_E             R2, 0, R8, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

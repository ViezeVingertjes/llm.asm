; Qwen4 K=512, N=2048. Grid (512,2), eight warps per CTA.
; Each pair of warps owns four rows of one token, then token + 8.
; The scalar Down ABI is unchanged through add_res; +0x3c holds batch.
KERNEL k_q4_down_window
    S_S2R              R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R              R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R              R44, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0           R45, 0x19c, ALU
    S_SHL_I            R44, R44, 2, CTRL_WAIT(7, 6)
    S_ISETP_U32_I      CMP_GE, P0, R0, 64, CTRL_YLD(13)
    S_BRA              .ready, PRED_P0, CTRL_ALU(5)

    ; Stage eight routes per token for groups 0..3 and 8..11 relative
    ; to this window. Both row pairs use the same expert byte offsets.
    S_LOP3_I           R3, R0, 32, LOP3_AND, ALU
    S_IADD3_R          R3, R3, R0, RZ, ALU
    S_IMAD_I           R3, R44, 8, R3, ALU
    S_SHF_R_U32_I      R5, R3, 3, ALU
    S_ISETP_U32_R      CMP_LT, P0, R5, R45, CTRL_ALU(1)
    PTR                R6, 3
    PTR                R8, 4
    ADDR               R6, R6, R3, 4
    ADDR               R8, R8, R3, 4
    S_LDG_E            R12, R6, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E            R13, R8, 0, CTRL_WR(1, 1), PRED_P0
    S_SHL_I            R5, R0, 3, ALU
    S_IMAD_I           R12, R12, 589824, RZ, CTRL_WAIT(1, 6)
    S_STS_64           R5, 0, R12, CTRL_RD_WAIT(0, 2, 4), PRED_P0
.ready:
    S_BAR_SYNC         CTRL_WAIT(1, 6)
    S_SHF_R_U32_I      R5, R0, 6, CTRL_ALU(1)
    S_LOP3_I           R3, R0, 32, LOP3_AND, ALU
    S_SHF_R_U32_I      R3, R3, 4, ALU
    S_IMAD_I           R1, R1, 4, R3, ALU
    S_IADD3_R          R44, R44, R5, RZ, CTRL_ALU(1)
    S_SHL_I            R5, R5, 6, CTRL_ALU(1)
    S_LOP3_I           R0, R0, 31, LOP3_AND, ALU
    S_ISETP_U32_I      CMP_EQ, P1, R0, 0, CTRL_ALU(1)
    S_ISETP_U32_I      CMP_GE, P4, R0, 16, CTRL_ALU(1)
    S_LOP3_I           R3, R0, 8, LOP3_AND, ALU
    S_ISETP_U32_I      CMP_NE, P5, R3, 0, CTRL_ALU(1)
    S_MOV_I            R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I            R4, F32_MAGIC_B1, CTRL_ALU(1)
    S_MOV_I            R42, F32_MAGIC_B0H, CTRL_ALU(1)
    S_MOV_I            R43, F32_MAGIC_B1H, CTRL_ALU(1)
    S_MOV_I            R28, 1, CTRL_ALU(1)
    PTR                R54, 0
    ADDR               R54, R54, R1, 288
    S_SHL_I            R39, R0, 2, ALU
    S_IADD3_I          R39, R39, 16, RZ, ALU
    S_SHF_R_U32_I      R3, R0, 3, CTRL_ALU(1)
    S_LOP3_I           R47, R0, 7, LOP3_AND, ALU
    S_SHL_I            R47, R47, 4, ALU
    S_IMAD_I           R47, R3, 256, R47, ALU
.token:
    S_LDS_64           R40, R5, 0, CTRL_WR(0, 1)
    PTR                R8, 1
    S_IMAD_I           R53, R44, 16384, R47, ALU
    ADDR               R8, R8, R53, 1
    S_MOV_I            R37, 0, CTRL_ALU(1)
    S_MOV_I            R38, 0, CTRL_ALU(1)
.rank:
    S_IMAD_WIDE_U32_I  R6, R40, 1, R54, CTRL_WAIT(1, 6)
    ADDR               R10, R6, R39, 1
    S_LDG_E_128        R12, R6, 0, CTRL_WR(1, 1)
    S_LDG_E            R30, R10, 0, CTRL_WR(1, 1)
    S_LDG_E_128        R48, R6, 288, CTRL_WR(2, 1)
    S_LDG_E            R52, R10, 288, CTRL_WR(2, 1)
    ; Each row retains its own dot from block 0 through block 1.
    S_LDG_E_128        R16, R8, 0, CTRL_WR(3, 1)
    S_LDG_E_128        R20, R8, 128, CTRL_WR(4, 2)
    S_IADD3_I          R5, R5, 8, RZ, ALU
    S_LOP3_I           R46, R5, 63, LOP3_AND, ALU
    S_ISETP_U32_I      CMP_NE, P0, R46, 0, CTRL_YLD(13)
    S_MOV_R            R45, R41, ALU
    S_LDS_64           R40, R5, 0, CTRL_WR(0, 2), PRED_P0

    EMIT_Q4K_COMPUTE_STAGE 12, 30, 2, 1, R29
    S_LDG_E_128        R12, R6, 144, CTRL_WR(1, 1)
    S_LDG_E            R30, R10, 144, CTRL_WR(1, 2)
    EMIT_Q4K_COMPUTE_STAGE 48, 52, 4, 1, R3
    S_LDG_E_128        R48, R6, 432, CTRL_WR(2, 1)
    S_LDG_E            R52, R10, 432, CTRL_WR(2, 2)
    S_LDG_E_128        R16, R8, 1024, CTRL_WR(3, 1)
    S_LDG_E_128        R20, R8, 1152, CTRL_WR(4, 2)

    ; Addresses are immutable until every load has been consumed.
    EMIT_Q4K_COMPUTE_STAGE 12, 30, 2, 0, R29
    S_FFMA_R           R37, R29, R45, R37, ALU
    EMIT_Q4K_COMPUTE_STAGE 48, 52, 4, 0, R3
    S_FFMA_R           R38, R3, R45, R38, ALU
    ADDR               R8, R8, R28, 2048
    S_BRA              .rank, PRED_P0, CTRL_ALU(5)

    PTR                R6, 2
    S_IMAD_I           R53, R44, 2048, R1, ALU
    ADDR               R6, R6, R53, 4
    S_MOV_C0           R45, 0x19c, CTRL_ALU(1)
    S_IADD3_I          R44, R44, 8, RZ, ALU
    S_ISETP_U32_R      CMP_LT, P0, R44, R45, CTRL_ALU(1)
    ; The rank loop advanced one record group (64 B); skip three more.
    S_IADD3_I          R5, R5, 192, RZ, ALU
    %assign _step 16
    %rep 5
        S_SHFL_BFLY    R20, R37, _step, CTRL_WR(1, 1)
        S_SHFL_BFLY    R21, R38, _step, CTRL_WR(2, 1)
        S_FADD_R       R37, R37, R20, CTRL_WAIT(2, 1)
        S_FADD_R       R38, R38, R21, CTRL_WAIT(4, 6)
        %assign _step _step >> 1
    %endrep
    %undef _step
    S_MOV_R            R8, R37, CTRL_ALU(1)
    S_MOV_R            R9, R38, ALU
    S_STG_E_64         R6, 0, R8, CTRL_RD(0, 2), PRED_P1
    S_BRA              .token, PRED_P0, CTRL_WAIT(1, 5)
    FINISH

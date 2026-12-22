; ============================================================================
; kernels_q4k_sm86.asm - Hand-Assembled NVIDIA Ampere SM86 (GA102) SASS
;                        Kernels for Native GGML Q4_K and Q6_K Quantization
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. Zero libc.
; Assembled 100% by pure NASM using ../sass_sm86.inc + sass_q4k_ext.inc.
;
; High-throughput SM86 micro-optimization:
;   - Zero I2FP.F32.S32 (slow quarter-rate XU pipe) in every inner loop!
;     All 4-bit nibbles, 6-bit Q4_K scales/mins, 6-bit Q6_K quants (-32 fused),
;     and signed int8 Q6_K scales are converted to bit-exact IEEE-754 FP32
;     using full-rate LOP3 + FADD_I magic-float exponent tricks.
;
; Exports (all 256-byte aligned between sass_q4k_kernels_start..end):
;   Decode Kernels:
;     1. k_embed_q4_k            (grid=dim/256, block=256, regs=32, shmem=0x400)
;     2. k_embed_q6_k            (grid=dim/256, block=256, regs=32, shmem=0x400)
;     3. k_matvec_q4_k           (grid=(M+3)/4, block=128, regs=48, shmem=0x400)
;     4. k_matvec_q4_k_4w        (grid=M,       block=128, regs=48, shmem=0x400)
;     5. k_matvec_swiglu_q4_k    (grid=(M+3)/4, block=128, regs=64, shmem=0x400)
;     6. k_matvec_q6_k           (grid=(M+3)/4, block=128, regs=48, shmem=0x400)
;     7. k_matvec_q6_k_4w        (grid=M,       block=128, regs=48, shmem=0x400)
;   Indexed MoE Decode Kernels:
;     8. k_matvec_q4_k_indexed   (grid=M,       block=128, regs=48, shmem=0x400)
;     9. k_matvec_q6_k_indexed   (grid=M,       block=128, regs=48, shmem=0x400)
;   Batched Tensor Core Prefill GEMM Kernels (kernels_q4k_prefill_sm86.asm):
;    10. k_gemm_q4_k_hmma_sm86   (grid=(M/64,ceil(B/64)), block=128, regs=128, shmem=0x4000)
;    11. k_gemm_q6_k_hmma_sm86   (grid=(M/64,ceil(B/64)), block=128, regs=128, shmem=0x4000)
; ============================================================================

%ifndef KERNELS_Q4K_EMBEDDED
bits 64
default rel

%include "../sass_sm70.inc"

; FP32 hex constants
%define F32_ZERO                0x00000000
%define F32_ONE                 0x3f800000
%define F32_NEG_LOG2E           0xbfb8aa3b  ; -1.44269504f
%define F32_NEG_80              0xc2a00000  ; -80.0f
%define F32_POS_80              0x42a00000  ; +80.0f
%endif

; IEEE-754 Magic-Float bit-exact integer -> FP32 conversion constants (zero I2FP!):
;   bits  5:0  | 0x4b000000 -> 2^23 + val   -> + 0xcb000000 = float(val)
;   bits  7:4  | 0x49000000 -> 2^19 + val   -> + 0xc9000000 = float(val)
;   bits 13:8  | 0x47000000 -> 2^15 + val   -> + 0xc7000000 = float(val)
;   bits 15:12 | 0x45000000 -> 2^11 + val   -> + 0xc5000000 = float(val)
;   Q6_K -32 fused: + 0xcb000020 (-(2^23+32)), + 0xc7002000 (-(2^15+32))
;   Signed int8:    (s8 + 0x4b000080) + 0xcb000080 = float(s8)
%define F32_MAGIC_B0            0x4b000000
%define F32_NEG_MAGIC_B0        0xcb000000
%define F32_MAGIC_B0H           0x49000000
%define F32_NEG_MAGIC_B0H       0xc9000000
%define F32_MAGIC_B1            0x47000000
%define F32_NEG_MAGIC_B1        0xc7000000
%define F32_MAGIC_B1H           0x45000000
%define F32_NEG_MAGIC_B1H       0xc5000000
%define F32_NEG_MAGIC_B0_M32    0xcb000020
%define F32_NEG_MAGIC_B1_M32    0xc7002000
%define I32_MAGIC_S8_BIAS       0x4b000080
%define F32_NEG_MAGIC_S8_BIAS   0xcb000080

; Native GGML block byte sizes (QK_K = 256)
%define Q4K_BLOCK_BYTES 144
%define Q6K_BLOCK_BYTES 210

section .rodata

global sass_q4k_kernels_start
global sass_q4k_kernels_end
global k_embed_q4_k
global k_embed_q6_k
global k_matvec_q4_k
global k_matvec_q4_k_4w
global k_matvec_swiglu_q4_k
global k_matvec_q6_k
global k_matvec_q6_k_4w
global k_matvec_q4_k_indexed
global k_matvec_q6_k_indexed
global k_gemm_q4_k_hmma_sm86
global k_gemm_q6_k_hmma_sm86

; Pad current position up to next 256-byte boundary with valid SM86 NOPs
%macro S_Q4K_PAD_256 0
    %rep 16
        %if (($ - sass_q4k_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

align 256
sass_q4k_kernels_start:

; ============================================================================
; KERNEL 1: k_embed_q4_k
; Dequantizes row token_id = state[0] of GGML_TYPE_Q4_K embed -> FP32 out_x
;   grid = (dim / 256, 1, 1), block = 256, regs = 32, shmem = 0x400
;   c0[0x160] u64 emb_va
;   c0[0x168] u64 out_x_va
;   c0[0x170] u64 state_va      ([+0] = u32 token_id)
;   c0[0x178] u32 dim           (multiple of 256)
;   c0[0x17c] u32 row_stride    ((dim / 256) * 144)
; ============================================================================
align 256
k_embed_q4_k:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)         ; tid = 0..255
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)       ; blk = 0..dim/256-1
    S_MOV_C0            R2, 0x160, CTRL_ALU(6)              ; emb_va lo
    S_MOV_C0            R3, 0x164, CTRL_ALU(6)              ; emb_va hi
    S_MOV_C0            R4, 0x168, CTRL_ALU(6)              ; out_x_va lo
    S_MOV_C0            R5, 0x16c, CTRL_ALU(6)              ; out_x_va hi
    S_MOV_C0            R6, 0x170, CTRL_ALU(6)              ; state_va lo
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)              ; state_va hi
    S_MOV_C0            R8, 0x178, CTRL_ALU(6)              ; dim
    S_MOV_C0            R9, 0x17c, CTRL_ALU(6)              ; row_stride

    S_LDG_E             R10, R6, 0, CTRL_WR(2, 4)           ; token_id (bar 2)

    S_IMAD_I            R11, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R11, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(6)
    ; Thread 0 mirrors pos=[state_va+4] from sysmem -> VRAM [c0[0x180]+4] once per token
    S_ISETP_U32_I       CMP_NE, P1, R11, 0, CTRL_YLD(13)
    S_BRA               .emb_no_vpos, PRED_P1, CTRL_ALU(5)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)
    S_LOP3_R            R14, R12, R13, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R14, 0, CTRL_YLD(13)
    S_BRA               .emb_no_vpos, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R14, R6, 4, CTRL_WR(3, 4)
    S_STG_E             R12, 4, R14, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)
.emb_no_vpos:

    S_IMAD_WIDE_U32_R   R2, R10, R9, R2, CTRL_WAIT(4, 6)
%ifdef KERNELS_Q4K_EMBEDDED
    S_SHF_R_U32_I       R26, R8, 1, CTRL_ALU(6)
    S_IMAD_I            R26, R1, 32, R26, CTRL_ALU(6)
    S_SHF_R_U32_I       R27, R0, 6, CTRL_ALU(6)
    S_IMAD_I            R26, R27, 8, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R26, 1, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R2, R1, 128, R2, CTRL_ALU(6)
    S_LDG_E_64          R12, R26, 0, CTRL_WR(0, 1)
%else
    S_IMAD_WIDE_U32_I   R2, R1, Q4K_BLOCK_BYTES, R2, CTRL_ALU(6)

    S_LDG_E_128         R12, R2, 0, CTRL_WR(0, 1)
%endif

    S_SHF_R_U32_I       R16, R0, 6, CTRL_ALU(6)
    S_LOP3_I            R17, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R16, R16, 32, R17, CTRL_ALU(6)
%ifndef KERNELS_Q4K_EMBEDDED
    S_IADD3_I           R16, R16, 16, RZ, CTRL_ALU(6)
%endif
    S_IMAD_WIDE_U32_I   R18, R16, 1, R2, CTRL_ALU(6)
    S_LDG_E_U8          R20, R18, 0, CTRL_WR(1, 1)

    S_IMAD_WIDE_U32_I   R4, R11, 4, R4, CTRL_ALU(6)
    S_SHF_R_U32_I       R16, R0, 5, CTRL_ALU(6)
    S_LOP3_I            R17, R16, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R17, 0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P2, R16, 4, CTRL_ALU(6)
    S_LOP3_I            R23, R16, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R23, 0, CTRL_YLD(13)

    S_NOP               CTRL_WAIT(2, 1)
    S_SHF_R_U32_I       R20, R20, 4, CTRL_ALU(6), PRED_P1
    S_LOP3_I            R20, R20, 0x0f, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            R20, R20, 0xcb400000, CTRL_ALU(6)

    S_F16_TO_F32_H0     R21, R12, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R22, R12, CTRL_ALU(6)

%ifdef KERNELS_Q4K_EMBEDDED
    S_MOV_R R6, R13, CTRL_ALU(1)
    S_SHF_R_U32_I R7, R13, 16, CTRL_ALU(6)
%else
    S_LOP3_I            R6,  R13, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R7,  R14, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R8,  R13, 2, CTRL_ALU(6)
    S_SHF_R_U32_I       R9,  R14, 2, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R15, 4, CTRL_ALU(6)
    S_LOP3_I            R8,  R8,  0x30303030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R9,  R9,  0x30303030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R8,  R15, 0x0f0f0f0f, R8, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R9,  R10, 0x0f0f0f0f, R9, LOP3_AB_OR_C, CTRL_ALU(6)

    S_SEL_R             R6, R8, R6, P2, CTRL_ALU(6)
    S_SEL_R             R7, R9, R7, P2, CTRL_ALU(6)
    S_SHF_R_U32_I       R6, R6, 16, CTRL_ALU(6), PRED_P3
    S_SHF_R_U32_I       R7, R7, 16, CTRL_ALU(6), PRED_P3
%endif
    S_SHF_R_U32_I       R6, R6, 8,  CTRL_ALU(6), PRED_P1
    S_SHF_R_U32_I       R7, R7, 8,  CTRL_ALU(6), PRED_P1
    S_LOP3_I            R6, R6, 0xff, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R7, R7, 0xff, LOP3_AND, CTRL_ALU(6)

    S_IADD3_I           R6, R6, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            R6, R6, 0xcb400000, CTRL_ALU(6)
    S_IADD3_I           R7, R7, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            R7, R7, 0xcb400000, CTRL_ALU(6)
    S_FMUL_R            R21, R21, R6, CTRL_ALU(6)
    S_FMUL_R            R22, R22, R7, CTRL_ALU(6)
    S_FFMA_NEGC_R       R20, R21, R20, R22, CTRL_ALU(6)

    S_STG_E             R4, 0, R20, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(6)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 2: k_embed_q6_k
; Dequantizes row token_id = state[0] of GGML_TYPE_Q6_K embed -> FP32 out_x
;   grid = (dim / 256, 1, 1), block = 256, regs = 32, shmem = 0x400
;   c0[0x160] u64 emb_va
;   c0[0x168] u64 out_x_va
;   c0[0x170] u64 state_va      ([+0] = u32 token_id)
;   c0[0x178] u32 dim           (multiple of 256)
;   c0[0x17c] u32 row_stride    ((dim / 256) * 210)
; ============================================================================
align 256
k_embed_q6_k:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(6)
    S_MOV_C0            R3, 0x164, CTRL_ALU(6)
    S_MOV_C0            R4, 0x168, CTRL_ALU(6)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(6)
    S_MOV_C0            R6, 0x170, CTRL_ALU(6)
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_MOV_C0            R8, 0x178, CTRL_ALU(6)
    S_MOV_C0            R9, 0x17c, CTRL_ALU(6)

    S_LDG_E             R10, R6, 0, CTRL_WR(2, 4)

    S_IMAD_I            R11, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R11, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(6)
    ; Thread 0 mirrors pos=[state_va+4] from sysmem -> VRAM [c0[0x180]+4] once per token
    S_ISETP_U32_I       CMP_NE, P1, R11, 0, CTRL_YLD(13)
    S_BRA               .emb_no_vpos, PRED_P1, CTRL_ALU(5)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)
    S_LOP3_R            R14, R12, R13, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R14, 0, CTRL_YLD(13)
    S_BRA               .emb_no_vpos, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R14, R6, 4, CTRL_WR(3, 4)
    S_STG_E             R12, 4, R14, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)
.emb_no_vpos:

    S_IMAD_WIDE_U32_R   R2, R10, R9, R2, CTRL_WAIT(4, 6)
%ifdef KERNELS_Q4K_EMBEDDED
    S_SHF_R_U32_I       R30, R8, 8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R30, 192, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R30, 208, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R1, 16, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R1, 2, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R1, 192, R2, CTRL_ALU(6)
%else
    S_IMAD_WIDE_U32_I   R2, R1, Q6K_BLOCK_BYTES, R2, CTRL_ALU(6)
%endif

    S_SHF_R_U32_I       R12, R0, 7, CTRL_ALU(6)
    S_SHF_R_U32_I       R13, R0, 5, CTRL_ALU(6)
    S_LOP3_I            R14, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R15, R0, 4, CTRL_ALU(6)
    S_LOP3_I            R13, R13, 3, LOP3_AND, CTRL_ALU(6)

    S_LOP3_I            R16, R13, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R17, R13, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R16, 0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R17, 0, CTRL_ALU(6)

    S_IMAD_I            R18, R12, 64, R14, CTRL_ALU(6)
    S_IMAD_I            R18, R16, 32, R18, CTRL_ALU(6)
    S_IMAD_I            R19, R12, 32, R14, CTRL_ALU(6)
    S_IADD3_I           R19, R19, 128, RZ, CTRL_ALU(6)
%ifdef KERNELS_Q4K_EMBEDDED

%else
    S_IADD3_I           R15, R15, 192, RZ, CTRL_ALU(6)
%endif

    S_IMAD_WIDE_U32_I   R6,  R18, 1, R2, CTRL_ALU(6)        ; &ql (R6:R7)
    S_IMAD_WIDE_U32_I   R8,  R19, 1, R2, CTRL_ALU(6)        ; &qh (R8:R9)
%ifdef KERNELS_Q4K_EMBEDDED
    S_IMAD_WIDE_U32_I   R16, R15, 1, R26, CTRL_ALU(6)        ; &sc (R16:R17, preserves R11=idx!)
%else
    S_IMAD_WIDE_U32_I   R16, R15, 1, R2, CTRL_ALU(6)        ; &sc (R16:R17, preserves R11=idx!)
%endif

    S_LDG_E_U8          R20, R6,  0,   CTRL_WR(0, 1)
    S_LDG_E_U8          R21, R8,  0,   CTRL_WR(1, 1)
    S_LDG_E_S8          R22, R16, 0,   CTRL_WR(2, 1)
%ifdef KERNELS_Q4K_EMBEDDED
    S_LDG_E_U16         R23, R28, 0, CTRL_WR(3, 1)
%else
    S_LDG_E_U16         R23, R2,  208, CTRL_WR(3, 1)
%endif

    S_IMAD_WIDE_U32_I   R4, R11, 4, R4, CTRL_ALU(6)

    S_NOP               CTRL_WAIT(3, 1)
    S_SHF_R_U32_I       R20, R20, 4, CTRL_ALU(6), PRED_P2
    S_LOP3_I            R20, R20, 0x0f, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R21, R21, 4, CTRL_ALU(6), PRED_P2
    S_SHF_R_U32_I       R21, R21, 2, CTRL_ALU(6), PRED_P1
    S_LOP3_I            R21, R21, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R21, R21, 4, CTRL_ALU(6)
    S_LOP3_R            R20, R20, R21, LOP3_OR, CTRL_ALU(6)
    S_IADD3_I           R20, R20, -32, RZ, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            R20, R20, 0xcb400000, CTRL_ALU(6)

    S_IADD3_I           R22, R22, 0x4b400000, RZ, CTRL_WAIT(12, 6)
    S_FADD_I            R22, R22, 0xcb400000, CTRL_ALU(6)
    S_F16_TO_F32_H0     R23, R23, CTRL_ALU(9)
    S_FMUL_R            R22, R22, R23, CTRL_ALU(6)
    S_FMUL_R            R20, R20, R22, CTRL_ALU(6)
    S_STG_E             R4, 0, R20, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(6)
    S_END_KERNEL
    S_Q4K_PAD_256

%include "q4k/kernels_matvec_q4k.inc"

%ifndef KERNELS_Q4K_EMBEDDED
%include "kernels_q4k_prefill_sm70.asm"
%else
%include "q4k/kernels_q4k_prefill_sm70.asm"
%endif

align 256
sass_q4k_kernels_end:

; sass_sm61.inc - NASM macros for Pascal SM61 (GP102) SASS machine code.
; Groups of 32 bytes: one control word, then three 64-bit instructions. The
; macros place the control words. test_sass_sm61.py checks every macro against
; nvdisasm -b SM61; README.md describes operands, control fields and latencies.
%ifndef SASS_SM61_INC
%define SASS_SM61_INC

; --- Operands. Bits 40-42 are the kind, so that a bare number, or !P0, is no operand ---
%define S_T_IMM   (1 << 40)
%define S_T_CONST (2 << 40)
%define S_T_REG   (3 << 40)
%define S_T_PRED  (4 << 40)
%define S_KIND(x) (((x) >> 40) & 7)
%define S_BAD(c)  (((c) != 0) << 62)                    ; set by a value out of range; every operand check rejects it

%assign S_I 0
%rep 255
%xdefine R%[S_I] (S_T_REG | S_I)
%assign S_I S_I+1
%endrep
%define RZ (S_T_REG | 255)

; P0..P6, PT; as a guard or source also PRED_P0.. and, negated, PRED_NP0..
%assign S_I 0
%rep 7
%xdefine P%[S_I]       (S_T_PRED | S_I)
%xdefine PRED_P%[S_I]  (S_T_PRED | S_I)
%xdefine PRED_NP%[S_I] (S_T_PRED | 8 | S_I)
%assign S_I S_I+1
%endrep
%define PT       (S_T_PRED | 7)
%define PRED_PT  PT
%define PRED_NPT (S_T_PRED | 15)

%define S_NOT32(v) ((v) < -0x80000000 || (v) > 0xffffffff)
%define IMM(v)    (S_T_IMM | ((v) & 0xffffffff) | S_BAD(S_NOT32(v)))    ; FP instructions take the FP32 bits
%define CB(b, o)  (S_T_CONST | (((b) & 31) << 32) | ((o) & 0x7ffc) | S_BAD(((b) & ~31) || ((o) & ~0x7ffc)))    ; c[b][o]
%define C0(o)     CB(0, o)
%define S_M_NEG   (1 << 44)
%define S_M_ABS   (1 << 45)
%define S_M_REUSE (1 << 46)
%define S_M_H1    (1 << 47)
%define S_M_CC    (1 << 48)
%define NEG(x)    ((x) | S_M_NEG)                       ; also ~x in S_LOP and S_LOP32I
%define ABS(x)    ((x) | S_M_ABS)
%define REUSE(x)  ((x) | S_M_REUSE)
%define H1(x)     ((x) | S_M_H1)                        ; upper 16 bits
%define CC(x)     ((x) | S_M_CC)                        ; destination that also sets the carry

%define S_BIT(x, m, pos) ((((x) & (m)) != 0) << (pos))
%define S_D(r)        ((r) & 255)
%define S_A(r)        (((r) & 255) << 8)
%define S_B(r)        (((r) & 255) << 20)
%define S_C(r)        (((r) & 255) << 39)
%define S_P39(p)      (((p) & 15) << 39)

; --- Special registers for S2R ---
%define SR_LANEID   0x00
%define SR_TID_X    0x21
%define SR_TID_Y    0x22
%define SR_TID_Z    0x23
%define SR_CTAID_X  0x25
%define SR_CTAID_Y  0x26
%define SR_CTAID_Z  0x27

; --- Compare codes; | CMP_U32, CMP_X, CMP_OR, CMP_XOR for ISETP, | CMP_UNORD, CMP_OR, CMP_XOR for FSETP ---
%define CMP_LT    1
%define CMP_EQ    2
%define CMP_LE    3
%define CMP_GT    4
%define CMP_NE    5
%define CMP_GE    6
%define CMP_UNORD 8             ; true if an input is NaN
%define CMP_U32   16
%define CMP_X     32
%define CMP_OR    64
%define CMP_XOR   128

%define LOP_AND   0
%define LOP_OR    1
%define LOP_XOR   2
%define LOP_PASS_B 3            ; b alone; with NEG(b) this is NOT
; LOP3 tables: the operation applied to these three
%define LOP3_A         0xf0
%define LOP3_B         0xcc
%define LOP3_C         0xaa
%define LOP3_AND       (LOP3_A & LOP3_B)
%define LOP3_OR        (LOP3_A | LOP3_B)
%define LOP3_XOR       (LOP3_A ^ LOP3_B)
%define LOP3_AB_OR_C   ((LOP3_A & LOP3_B) | LOP3_C)
%define LOP3_A_OR_BC   (LOP3_A | (LOP3_B & LOP3_C))

%define MUFU_COS  0
%define MUFU_SIN  1
%define MUFU_EX2  2
%define MUFU_LG2  3
%define MUFU_RCP  4
%define MUFU_RSQ  5
%define MUFU_SQRT 8
%define RRO_SINCOS 0
%define RRO_EX2    1

; --- XMAD modes, or'ed together ---
%define XMAD_PSL  1             ; product << 16
%define XMAD_MRG  2             ; upper half of the result = lower half of Rb
%define XMAD_CLO  4             ; Rc's lower half
%define XMAD_CHI  8             ; Rc's upper half
%define XMAD_CSFU 12            ; Rc with the correction for a signed 32-bit product
%define XMAD_CBCC 16            ; Rc + (Rb << 16)
%define XMAD_X    32            ; add the carry
%define XMAD_AS16 64            ; Ra half is signed
%define XMAD_BS16 128           ; Rb half is signed

%define IDP_4A_U8  0            ; four 8-bit products; | IDP_BS8
%define IDP_4A_S8  2
%define IDP_2A_LO_U16 1         ; two 16 x 8-bit products
%define IDP_2A_LO_S16 3
%define IDP_2A_HI_U16 5
%define IDP_2A_HI_S16 7
%define IDP_BS8    8

%define SHF_U64 2
%define SHF_S64 3
%define SHF_W   4               ; shift count modulo the width
%define SHF_HI  8               ; upper word of the result

; --- Conversions: destination size bits 8-9, source size 10-11, signs 12-13; bits 56-58 name the instruction ---
%define S_T_F2F (1 << 56)
%define S_T_F2I (2 << 56)
%define S_T_I2F (4 << 56)
%define F2F_F16_F32 (S_T_F2F | 0x0900)
%define F2F_F32_F16 (S_T_F2F | 0x0600)
%define F2F_F32_F32 (S_T_F2F | 0x0a00)
%define F2I_S32_F32 (S_T_F2I | 0x1a00)
%define F2I_U32_F32 (S_T_F2I | 0x0a00)
%define F2I_S16_F32 (S_T_F2I | 0x1900)
%define I2F_F32_S32 (S_T_I2F | 0x2a00)
%define I2F_F32_U32 (S_T_I2F | 0x0a00)
%define I2F_F32_S16 (S_T_I2F | 0x2600)
%define I2F_F32_U16 (S_T_I2F | 0x0600)
%define I2F_F32_S8  (S_T_I2F | 0x2200)
%define I2F_F32_U8  (S_T_I2F | 0x0200)
%define I2F_BYTE(n) ((((n) & 3) << 41) | S_BAD((n) & ~3))       ; source byte 0..3; for 16 bits use H1(Rb)
%define RND_FLOOR   (1 << 39)
%define RND_CEIL    (2 << 39)
%define RND_TRUNC   (3 << 39)              ; named .RZ in an F2F that changes the size
%define F2F_ROUND   (1 << 42)              ; F2F_F32_F32: round to an integer; | RND_*

; --- Memory widths ---
%define MEM_U8  0
%define MEM_S8  1
%define MEM_U16 2
%define MEM_S16 3
%define MEM_32  4
%define MEM_64  5
%define MEM_128 6
%define LDS_U   8               ; the .U that ptxas sets on shared loads

%define SHFL_IDX  0
%define SHFL_UP   1
%define SHFL_DOWN 2
%define SHFL_BFLY 3

%define MEMBAR_CTA 0
%define MEMBAR_GL  1
%define MEMBAR_SYS 2
%define MEMBAR_IVALLD 4         ; also drop the L1 cache, as ptxas does for membar.gl

; --- Control field of one instruction, 21 bits; bits 17-20 come from REUSE() ---
; st = stall cycles (0 with nyld = 1: issue together with the next instruction), nyld = 1: no yield, wr/rd = barrier 0..5 or 7, wt = wait mask
%define S_NOBAR(b) (((b) & ~7) || (b) == 6)
%define SASS_CTRL(st, nyld, wr, rd, wt) ((st) | ((nyld) << 4) | ((wr) << 5) | ((rd) << 8) | ((wt) << 11) | S_BAD(((st) & ~15) || ((nyld) & ~1) || S_NOBAR(wr) || S_NOBAR(rd) || ((wt) & ~63)))
%define CTRL_ALU(st)                  SASS_CTRL(st, 1, 7, 7, 0)
%define CTRL_YLD(st)                  SASS_CTRL(st, 0, 7, 7, 0)
%define CTRL_WAIT(wt, st)             SASS_CTRL(st, 1, 7, 7, wt)
%define CTRL_WAIT_YLD(wt, st)         SASS_CTRL(st, 0, 7, 7, wt)
%define CTRL_WR(bar, st)              SASS_CTRL(st, 1, bar, 7, 0)
%define CTRL_WR_WAIT(bar, wt, st)     SASS_CTRL(st, 1, bar, 7, wt)
%define CTRL_RD(bar, st)              SASS_CTRL(st, 1, 7, bar, 0)
%define CTRL_RD_WAIT(bar, wt, st)     SASS_CTRL(st, 1, 7, bar, wt)
%define CTRL_WR_RD_WAIT(w, r, wt, st) SASS_CTRL(st, 1, w, r, wt)

; ============================================================================
; Groups
; ============================================================================
%assign S_SLOT  0
%assign S_GROUP 0
%assign S_RU    0
%assign S_DUAL  0

; S_EMIT word, ctrl [, guard] - an instruction of fixed latency; it cannot set a barrier
%macro S_EMIT 2-3 PRED_PT
%if ((%2) & 0x1c) == 0x1c
    %error "sm61: a stall of 12 or more counts in full only with CTRL_YLD or CTRL_WAIT_YLD"
%endif
    S_EMITF %1, %2, %3
%endmacro

; S_EMITF word, ctrl [, guard] - control flow
%macro S_EMITF 2-3 PRED_PT
%if ((%2) & 0x7e0) != 0x7e0
    %error "sm61: this instruction cannot set a barrier"
%endif
    S_EMITV %1, %2, %3
%endmacro

; S_EMITR word, ctrl [, guard] - writes no register: read barrier only
%macro S_EMITR 2-3 PRED_PT
%if ((%2) & 0xe0) != 0xe0
    %error "sm61: this instruction writes no register, so it cannot set a write barrier"
%endif
    S_EMITV %1, %2, %3
%endmacro

; S_HERE offset - "TIMES value -1 is negative" here means that code is not at this
; offset in a 32-byte group: data in the middle of code, or a start off the boundary
%define S_HERE(n) times -((($ - $$) & 31) != (n)) db 0

; S_EMITV word, ctrl [, guard] - an instruction of variable latency
%macro S_EMITV 2-3 PRED_PT
    S_PRED %3, 15
    S_RANGE %2, 0, 0x1ffff, "control field"
%if (((%2) >> 5) & 7) == 6 || (((%2) >> 8) & 7) == 6
    %error "sm61: there is no barrier 6"
%endif
%if S_DUAL && ((%2) & 31) == 16
    %error "sm61: stall 0 twice in a row; only two instructions can issue together"
%endif
%assign S_DUAL ((%2) & 31) == 16
%if S_SLOT == 0
    S_HERE(0)
    dq ..@s61_ctrl_%[S_GROUP]
    %assign S_CTRL 0
%endif
    S_HERE(8 * S_SLOT + 8)
    dq ((%1) | (((%3) & 15) << 16))
%assign S_CTRL S_CTRL | (((%2) | (S_RU << 17)) << (21 * S_SLOT))
%assign S_RU 0
%assign S_SLOT S_SLOT + 1
%if S_SLOT == 3
..@s61_ctrl_%[S_GROUP] equ S_CTRL
    %assign S_GROUP S_GROUP + 1
    %assign S_SLOT 0
%endif
%endmacro

; S_KERNEL name - start a kernel; S_END_KERNEL ends it
%macro S_KERNEL 1
%if S_SLOT
    %error "sm61: the code before this kernel does not end with S_END_KERNEL"
%endif
%assign S_DUAL 0
    align 256, db 0
%1:
%endmacro

; S_ALIGN n - close the group, then NOP groups up to an n-byte boundary
%macro S_ALIGN 1
%if S_SLOT
    %rep 3 - S_SLOT
    S_NOP CTRL_YLD(0)
    %endrep
%endif
    times (((%1) - (($ - $$) % (%1))) % (%1)) / 32 dq 0x001f8000fc0007e0, 0x50b0000000070f00, 0x50b0000000070f00, 0x50b0000000070f00
%endmacro

; ============================================================================
; Operand checks and encoding
; ============================================================================
%macro S_RANGE 4
%if (%1) < (%2) || (%1) > (%3)
    %error "sm61:" %4 "out of range"
%endif
%endmacro

; S_REG operand, allowed modifiers [, reuse bit]
%macro S_REG 2-3 0
%if ((%1) & ~(255 | (%2) | ((%3) != 0) * S_M_REUSE)) != S_T_REG
    %error "sm61: not a register, or a modifier this operand cannot have"
%endif
%if (%1) & S_M_REUSE
    %assign S_RU S_RU | (%3)
%endif
%endmacro

; S_PRED operand, 15 | 7: 7 for a destination, which cannot be negated
%macro S_PRED 2
%if ((%1) & ~(%2)) != S_T_PRED
    %error "sm61: not a predicate; negate one with PRED_NPn"
%endif
%endmacro

; S_IMM32 value - a plain number or IMM(); sets S_V
%macro S_IMM32 1
%if ((%1) >> 32) != (S_T_IMM >> 32) && S_NOT32(%1)
    %error "sm61: not a 32-bit immediate without modifiers"
%endif
%assign S_V (%1) & 0xffffffff
%endmacro

; S_VEC Rn, n - first register of an n-register value
%macro S_VEC 2
    S_REG %1, 0
%if S_D(%1) != 255 && ((S_D(%1) % (%2)) || S_D(%1) + (%2) > 255)
    %error "sm61: misaligned register pair or quad"
%endif
%endmacro

; S_SRCB operand, op with register, op with constant, op with immediate, allowed modifiers, int|fp [, reuse bit]
; An op of 0 does not exist. Sets S_OP: the top 16 bits of the opcode and the operand in bits 20-38.
%macro S_SRCB 6-7 2
%if (S_KIND(%1) == 1 && (%4) == 0) || (S_KIND(%1) == 2 && (%3) == 0)
    %error "sm61: this instruction cannot take an immediate or a constant here"
%endif
%if S_KIND(%1) == 1
    %assign S_V (%1) & 0xffffffff
    %if ((%1) >> 32) != (S_T_IMM >> 32)
        %error "sm61: immediate over 32 bits, or a modifier on it"
    %endif
    %ifidn %6, fp
        %if S_V & 0xfff
            %error "sm61: FP32 immediate needs its low 12 bits zero; use the 32I form"
        %endif
        %assign S_V S_V >> 12
    %elif ((S_V + 0x80000) & 0xffffffff) > 0xfffff
        %error "sm61: immediate out of the signed 20-bit range; use the 32I form"
    %endif
    %assign S_OP ((%4) << 48) | ((S_V & 0x7ffff) << 20) | (((S_V >> 19) & 1) << 56)
%elif S_KIND(%1) == 2
    S_CONST %1, %5
    %assign S_OP ((%3) << 48) | S_CBUF(%1)
%else
    S_REG %1, %5, %7
    %assign S_OP ((%2) << 48) | S_B(%1)
%endif
%endmacro

%define S_CBUF(x) (((((x) & 0xffff) >> 2) << 20) | ((((x) >> 32) & 31) << 34))
%macro S_CONST 2
%if ((%1) & ~((31 << 32) | 0x7ffc | (%2))) != S_T_CONST
    %error "sm61: c[bank][offset] needs bank 0..31, a 4-byte aligned offset below 0x8000, and a modifier it can have"
%endif
%endmacro

; S_SRCBC Rb, Rc, op reg-reg, op const-reg, op reg-const, op imm-reg, mods b, mods c, int|fp
; Sets S_OP with both operands.
%macro S_SRCBC 9
%if S_KIND(%2) == 2
    S_REG %1, %7, 2
    S_CONST %2, %8
    %assign S_OP ((%5) << 48) | S_CBUF(%2) | S_C(%1)
%else
    S_REG %2, %8, 4
    S_SRCB %1, %3, %4, %6, %7, %9
    %assign S_OP S_OP | S_C(%2)
%endif
%endmacro

; ============================================================================
; Control flow. A label at the start of a group is a valid target.
; ============================================================================
%define S_REL(t) ((((t) - ($ + 8)) & 0xffffff) << 20)

%macro S_NOP 0-1 CTRL_ALU(1)
    S_EMIT 0x50b0000000000f00, %1
%endmacro

%macro S_EXIT 0-2 PRED_PT, CTRL_ALU(15)
    S_EMITF 0xe30000000000000f, %2, %1
%endmacro

%macro S_BRA 1-3 PRED_PT, CTRL_ALU(15)
    S_EMITF (0xe24000000000000f | S_REL(%1)), %3, %2
%endmacro

; S_SSY target - where S_SYNC joins diverged lanes. S_PBK target - where S_BRK goes. No guard: the field is 0.
%macro S_SSY 1-2 CTRL_ALU(15)
    S_EMITF (0xe290000000000000 | S_REL(%1)), %2, PRED_P0
%endmacro
%macro S_PBK 1-2 CTRL_ALU(15)
    S_EMITF (0xe2a0000000000000 | S_REL(%1)), %2, PRED_P0
%endmacro
%macro S_SYNC 0-2 PRED_PT, CTRL_ALU(15)
    S_EMITF 0xf0f800000000000f, %2, %1
%endmacro
%macro S_BRK 0-2 PRED_PT, CTRL_ALU(15)
    S_EMITF 0xe34000000000000f, %2, %1
%endmacro

%macro S_BAR_SYNC 0-1 CTRL_ALU(15)
    S_EMITR 0xf0a81b8000000000, %1
%endmacro

%macro S_MEMBAR 2
    S_RANGE %1, 0, 6, "MEMBAR scope"
%if ((%1) & 3) == 3
    %error "sm61: bad MEMBAR scope"
%endif
    S_EMITR (0xef98000000000000 | (((%1) & 3) << 8) | ((%1) >> 2)), %2
%endmacro

; S_DEPBAR_LE sb, n, ctrl - wait until at most n operations on barrier sb are left
%macro S_DEPBAR_LE 3
    S_RANGE %1, 0, 5, "barrier"
    S_RANGE %2, 0, 63, "DEPBAR count"
    S_EMITF (0xf0f0000020000000 | ((%1) << 26) | ((%2) << 20)), %3
%endmacro

; BRA to itself and NOPs to a 64-byte boundary, as ptxas ends a kernel.
%macro S_END_KERNEL 0
%%self:
    S_BRA %%self
    S_ALIGN 64
%endmacro

; ============================================================================
; Moves
; ============================================================================
%macro S_MOV 3-4 PRED_PT                ; Rd, b
    S_REG %1, 0
    S_SRCB %2, 0x5c98, 0x4c98, 0x3898, 0, int
    S_EMIT (S_OP | (15 << 39) | S_D(%1)), %3, %4
%endmacro

%macro S_MOV32I 3-4 PRED_PT             ; Rd, imm32
    S_REG %1, 0
    S_IMM32 %2
    S_EMIT (0x010000000000f000 | (S_V << 20) | S_D(%1)), %3, %4
%endmacro

%macro S_S2R 3-4 PRED_PT                ; Rd, SR_*
    S_REG %1, 0
    S_RANGE %2, 0, 255, "special register"
    S_EMITV (0xf0c8000000000000 | S_B(%2) | S_D(%1)), %3, %4
%endmacro

%macro S_SEL 5-6 PRED_PT                ; Rd, Ra, b, p: Rd = p ? Ra : b
    S_REG %1, 0
    S_REG %2, 0, 1
    S_PRED %4, 15
    S_SRCB %3, 0x5ca0, 0x4ca0, 0x38a0, 0, int
    S_EMIT (S_OP | S_P39(%4) | S_A(%2) | S_D(%1)), %5, %6
%endmacro

; ============================================================================
; Integer
; ============================================================================
%macro S_IADD_ 6                        ; x, Rd, Ra, b, ctrl, guard
    S_REG %2, S_M_CC
    S_REG %3, S_M_NEG, 1
%if (%3) & (%4) & S_M_NEG
    %error "sm61: IADD can negate one operand"
%endif
    S_SRCB %4, 0x5c10, 0x4c10, 0x3810, S_M_NEG, int
    S_EMIT (S_OP | S_BIT(%3, S_M_NEG, 49) | S_BIT(%4, S_M_NEG, 48) | S_BIT(%2, S_M_CC, 47) | ((%1) << 43) | S_A(%3) | S_D(%2)), %5, %6
%endmacro
%macro S_IADD 4-5 PRED_PT               ; Rd, Ra, b
    S_IADD_ 0, %1, %2, %3, %4, %5
%endmacro
%macro S_IADD_X 4-5 PRED_PT             ; adds the carry
    S_IADD_ 1, %1, %2, %3, %4, %5
%endmacro

%macro S_IADD32I_ 6
    S_REG %2, S_M_CC
    S_REG %3, S_M_NEG, 1
    S_IMM32 %4
    S_EMIT (0x1c00000000000000 | S_BIT(%3, S_M_NEG, 56) | ((%1) << 53) | S_BIT(%2, S_M_CC, 52) | (S_V << 20) | S_A(%3) | S_D(%2)), %5, %6
%endmacro
%macro S_IADD32I 4-5 PRED_PT            ; Rd, Ra, imm32
    S_IADD32I_ 0, %1, %2, %3, %4, %5
%endmacro
%macro S_IADD32I_X 4-5 PRED_PT
    S_IADD32I_ 1, %1, %2, %3, %4, %5
%endmacro

%macro S_IADD3_ 7                       ; mode bits, Rd, Ra, b, Rc, ctrl, guard
    S_REG %2, S_M_CC
    S_REG %3, S_M_NEG, 1
    S_REG %5, S_M_NEG, 4
%if S_KIND(%4) != 3 && ((%1) & (3 << 37))
    %error "sm61: IADD3.RS and .LS need a register"
%endif
    S_SRCB %4, 0x5cc0, 0x4cc0, 0x38c0, S_M_NEG, int
    S_EMIT (S_OP | (%1) | S_BIT(%3, S_M_NEG, 51) | S_BIT(%4, S_M_NEG, 50) | S_BIT(%5, S_M_NEG, 49) | S_BIT(%2, S_M_CC, 47) | S_C(%5) | S_A(%3) | S_D(%2)), %6, %7
%endmacro
%macro S_IADD3 5-6 PRED_PT              ; Rd, Ra, b, Rc
    S_IADD3_ 0, %1, %2, %3, %4, %5, %6
%endmacro
%macro S_IADD3_X 5-6 PRED_PT
    S_IADD3_ (1 << 48), %1, %2, %3, %4, %5, %6
%endmacro
%macro S_IADD3_RS 5-6 PRED_PT           ; ((Ra + Rb) >> 16) + Rc
    S_IADD3_ (1 << 37), %1, %2, %3, %4, %5, %6
%endmacro
%macro S_IADD3_LS 5-6 PRED_PT           ; ((Ra + Rb) << 16) + Rc
    S_IADD3_ (2 << 37), %1, %2, %3, %4, %5, %6
%endmacro

%macro S_ISCADD 5-6 PRED_PT             ; Rd, Ra, b, n: (Ra << n) + b
    S_REG %1, S_M_CC
    S_REG %2, S_M_NEG, 1
    S_RANGE %4, 0, 31, "shift"
%if (%2) & (%3) & S_M_NEG
    %error "sm61: ISCADD can negate one operand"
%endif
    S_SRCB %3, 0x5c18, 0x4c18, 0x3818, S_M_NEG, int
    S_EMIT (S_OP | S_BIT(%2, S_M_NEG, 49) | S_BIT(%3, S_M_NEG, 48) | S_BIT(%1, S_M_CC, 47) | ((%4) << 39) | S_A(%2) | S_D(%1)), %5, %6
%endmacro

; S_XMAD mode, Rd, Ra, b, Rc: 16 x 16 bits + 32 bits. An immediate b has 16 bits.
%macro S_XMAD 6-7 PRED_PT
    S_RANGE %1, 0, 255, "XMAD mode"
%if ((%1) & XMAD_CBCC) && ((%1) & XMAD_CSFU)
    %error "sm61: XMAD.CBCC excludes .CLO, .CHI and .CSFU"
%endif
    S_REG %2, S_M_CC
    S_REG %3, S_M_H1, 1
%if S_KIND(%4) == 2 || S_KIND(%5) == 2
    %if (%1) & XMAD_CBCC
        %error "sm61: XMAD.CBCC needs registers or an immediate"
    %endif
    %if S_KIND(%5) == 2 && ((%1) & 3)
        %error "sm61: XMAD.PSL and .MRG cannot take Rc from a constant bank"
    %endif
    S_SRCBC %4, %5, 0, 0x4e00, 0x5100, 0, S_M_H1, 0, int
    %assign S_OP S_OP | S_BIT(%4, S_M_H1, 52) | (((%1) & 3) << 55) | S_BIT(%1, XMAD_X, 54)
%else
    S_REG %5, 0, 4
    %if S_KIND(%4) == 1
        %assign S_V (%4) & 0xffffffff
        %if ((%4) >> 32) != (S_T_IMM >> 32) || (S_V > 0xffff && !(((%1) & XMAD_BS16) && S_V >= 0xffff8000))
            %error "sm61: XMAD immediate out of range (0..0xffff; -0x8000..-1 with XMAD_BS16)"
        %endif
        %assign S_OP (0x3600 << 48) | ((S_V & 0xffff) << 20)
    %else
        S_REG %4, S_M_H1, 2
        %assign S_OP (0x5b00 << 48) | S_B(%4) | S_BIT(%4, S_M_H1, 35)
    %endif
    %assign S_OP S_OP | S_C(%5) | (((%1) & 3) << 36) | S_BIT(%1, XMAD_X, 38)
%endif
    S_EMIT (S_OP | (((%1) >> 6) << 48) | ((((%1) >> 2) & 7) << 50) | S_BIT(%3, S_M_H1, 53) | S_BIT(%2, S_M_CC, 47) | S_A(%3) | S_D(%2)), %6, %7
%endmacro

; S_IDP mode, Rd, Ra, b, Rc: dot product + Rc
%macro S_IDP 6-7 PRED_PT
    S_RANGE %1, 0, 15, "IDP mode"
    S_REG %2, 0
    S_REG %3, 0, 1
    S_REG %5, 0, 4
%if ((%1) & 5) == 4
    %error "sm61: bad IDP mode"
%endif
    S_SRCB %4, 0x53f8, 0x53d8, 0, 0, int
    S_EMIT (S_OP | (((%1) & 7) << 48) | ((((%1) >> 3) & 1) << 47) | S_C(%5) | S_A(%3) | S_D(%2)), %6, %7
%endmacro

%macro S_SHIFT_ 9                       ; reg, const, imm opcode, flags, Rd, Ra, b, ctrl, guard
    S_REG %5, 0
    S_REG %6, 0, 1
    S_SRCB %7, %1, %2, %3, 0, int
    S_EMIT (S_OP | (%4) | S_A(%6) | S_D(%5)), %8, %9
%endmacro
%macro S_SHL 4-5 PRED_PT                ; Rd, Ra, b
    S_SHIFT_ 0x5c48, 0x4c48, 0x3848, 0, %1, %2, %3, %4, %5
%endmacro
%macro S_SHR_U32 4-5 PRED_PT
    S_SHIFT_ 0x5c28, 0x4c28, 0x3828, 0, %1, %2, %3, %4, %5
%endmacro
%macro S_SHR_S32 4-5 PRED_PT
    S_SHIFT_ 0x5c29, 0x4c29, 0x3829, 0, %1, %2, %3, %4, %5
%endmacro
; b = position | width << 8
%macro S_BFE_U32 4-5 PRED_PT
    S_SHIFT_ 0x5c00, 0x4c00, 0x3800, 0, %1, %2, %3, %4, %5
%endmacro
%macro S_BFE_S32 4-5 PRED_PT
    S_SHIFT_ 0x5c01, 0x4c01, 0x3801, 0, %1, %2, %3, %4, %5
%endmacro
%macro S_PRMT 5-6 PRED_PT               ; Rd, Ra, selector b, Rc: bytes 0-3 are Ra, 4-7 Rc
    S_REG %1, 0
    S_REG %2, 0, 1
    S_SRCBC %3, %4, 0x5bc0, 0x4bc0, 0x53c0, 0x36c0, 0, 0, int
    S_EMIT (S_OP | S_A(%2) | S_D(%1)), %5, %6
%endmacro
%macro S_BFI 5-6 PRED_PT                ; Rd, Ra, b, Rc: field of Ra put into Rc
    S_REG %1, 0
    S_REG %2, 0, 1
    S_SRCBC %3, %4, 0x5bf0, 0x4bf0, 0x53f0, 0x36f0, 0, 0, int
    S_EMIT (S_OP | S_A(%2) | S_D(%1)), %5, %6
%endmacro

; S_SHF_L / S_SHF_R mode, Rd, lo, n, hi: shift the pair hi:lo
%macro S_SHF_ 9
    S_REG %4, 0
    S_REG %5, 0, 1
    S_REG %7, 0, 4
    S_RANGE %3, 0, 15, "SHF mode"
%if ((%3) & 3) == 1
    %error "sm61: bad SHF type"
%endif
%if S_KIND(%6) == 1 && ((%6) & 0xffffffff) > 63
    %error "sm61: shift out of range"
%endif
    S_SRCB %6, %1, 0, %2, 0, int
    S_EMIT (S_OP | S_C(%7) | S_BIT(%3, SHF_W, 50) | S_BIT(%3, SHF_HI, 48) | (((%3) & 3) << 37) | S_A(%5) | S_D(%4)), %8, %9
%endmacro
%macro S_SHF_L 6-7 PRED_PT
    S_SHF_ 0x5bf8, 0x36f8, %1, %2, %3, %4, %5, %6, %7
%endmacro
%macro S_SHF_R 6-7 PRED_PT
    S_SHF_ 0x5cf8, 0x38f8, %1, %2, %3, %4, %5, %6, %7
%endmacro

; S_LOP op, Rd, Ra, b
%macro S_LOP 5-6 PRED_PT
    S_RANGE %1, 0, 3, "LOP operation"
    S_REG %2, 0
    S_REG %3, S_M_NEG, 1
    S_SRCB %4, 0x5c47, 0x4c47, 0x3847, S_M_NEG, int
    S_EMIT (S_OP | ((%1) << 41) | S_BIT(%4, S_M_NEG, 40) | S_BIT(%3, S_M_NEG, 39) | S_A(%3) | S_D(%2)), %5, %6
%endmacro
%macro S_LOP32I 5-6 PRED_PT             ; op, Rd, Ra, imm32
    S_RANGE %1, 0, 2, "LOP operation"
    S_REG %2, 0
    S_REG %3, S_M_NEG, 1
    S_IMM32 %4
    S_EMIT (0x0400000000000000 | S_BIT(%3, S_M_NEG, 55) | ((%1) << 53) | (S_V << 20) | S_A(%3) | S_D(%2)), %5, %6
%endmacro
; S_LOP3 Rd, Ra, b, Rc, table
%macro S_LOP3 6-7 PRED_PT
    S_REG %1, 0
    S_REG %2, 0, 1
    S_REG %4, 0, 4
    S_RANGE %5, 0, 255, "truth table"
    S_SRCB %3, 0x5be7, 0x0200, 0x3c00, 0, int
    S_EMIT (S_OP | ((%5) << (S_KIND(%3) == 3 ? 28 : 48)) | S_C(%4) | S_A(%2) | S_D(%1)), %6, %7
%endmacro

; S_ISETP cmp, Pd, Pq, Ra, b, Pc: Pd = (Ra cmp b) op Pc; Pq is the opposite compare op Pc
%macro S_ISETP 7-8 PRED_PT
%if ((%1) & CMP_UNORD) || ((%1) & 7) == 0 || ((%1) & 7) == 7
    %error "sm61: bad integer compare"
%endif
    S_SETP_CHECK %1, %2, %3, %6
    S_REG %4, 0, 1
    S_SRCB %5, 0x5b60, 0x4b60, 0x3660, 0, int
    S_EMIT (S_OP | (((%1) & 7) << 49) | ((((%1) & CMP_U32) == 0) << 48) | (((%1) >> 6) << 45) | S_BIT(%1, CMP_X, 43) | S_P39(%6) | S_A(%4) | (((%2) & 7) << 3) | ((%3) & 7)), %7, %8
%endmacro
%macro S_FSETP 7-8 PRED_PT
%if ((%1) & (CMP_U32 | CMP_X)) || ((%1) & 15) == 0 || ((%1) & 15) == 15
    %error "sm61: bad float compare"
%endif
    S_SETP_CHECK %1, %2, %3, %6
    S_REG %4, S_M_NEG | S_M_ABS, 1
    S_SRCB %5, 0x5bb0, 0x4bb0, 0x36b0, S_M_NEG | S_M_ABS, fp
    S_EMIT (S_OP | (((%1) & 15) << 48) | (((%1) >> 6) << 45) | S_BIT(%5, S_M_ABS, 44) | S_BIT(%4, S_M_NEG, 43) | S_P39(%6) | S_A(%4) | S_BIT(%4, S_M_ABS, 7) | S_BIT(%5, S_M_NEG, 6) | (((%2) & 7) << 3) | ((%3) & 7)), %7, %8
%endmacro
%macro S_SETP_CHECK 4
    S_RANGE %1, 0, 191, "compare mode"
    S_PRED %2, 7
    S_PRED %3, 7
    S_PRED %4, 15
%endmacro

%macro S_IMNMX_ 7                       ; signed, PT (min) or !PT (max), Rd, Ra, b, ctrl, guard
    S_REG %3, 0
    S_REG %4, 0, 1
    S_SRCB %5, 0x5c20, 0x4c20, 0x3820, 0, int
    S_EMIT (S_OP | ((%1) << 48) | S_P39(%2) | S_A(%4) | S_D(%3)), %6, %7
%endmacro
%macro S_IMIN_S32 4-5 PRED_PT           ; Rd, Ra, b
    S_IMNMX_ 1, PRED_PT, %1, %2, %3, %4, %5
%endmacro
%macro S_IMAX_S32 4-5 PRED_PT
    S_IMNMX_ 1, PRED_NPT, %1, %2, %3, %4, %5
%endmacro
%macro S_IMIN_U32 4-5 PRED_PT
    S_IMNMX_ 0, PRED_PT, %1, %2, %3, %4, %5
%endmacro
%macro S_IMAX_U32 4-5 PRED_PT
    S_IMNMX_ 0, PRED_NPT, %1, %2, %3, %4, %5
%endmacro

; ============================================================================
; FP32, round to nearest, no flush to zero
; ============================================================================
%macro S_FADD 4-5 PRED_PT               ; Rd, Ra, b
    S_REG %1, 0
    S_REG %2, S_M_NEG | S_M_ABS, 1
    S_SRCB %3, 0x5c58, 0x4c58, 0x3858, S_M_NEG | S_M_ABS, fp, 4    ; FADD reads b through port C
    S_EMIT (S_OP | S_BIT(%3, S_M_ABS, 49) | S_BIT(%2, S_M_NEG, 48) | S_BIT(%2, S_M_ABS, 46) | S_BIT(%3, S_M_NEG, 45) | S_A(%2) | S_D(%1)), %4, %5
%endmacro
%macro S_FADD32I 4-5 PRED_PT            ; Rd, Ra, FP32 bits
    S_REG %1, 0
    S_REG %2, S_M_NEG | S_M_ABS, 1
    S_IMM32 %3
    S_EMIT (0x0800000000000000 | S_BIT(%2, S_M_NEG, 56) | S_BIT(%2, S_M_ABS, 54) | (S_V << 20) | S_A(%2) | S_D(%1)), %4, %5
%endmacro
; FMUL and FFMA have one sign for the product: write it as NEG(b)
%macro S_FMUL 4-5 PRED_PT               ; Rd, Ra, b
    S_REG %1, 0
    S_REG %2, 0, 1
    S_SRCB %3, 0x5c68, 0x4c68, 0x3868, S_M_NEG, fp
    S_EMIT (S_OP | S_BIT(%3, S_M_NEG, 48) | S_A(%2) | S_D(%1)), %4, %5
%endmacro
%macro S_FMUL32I 4-5 PRED_PT            ; Rd, Ra, FP32 bits
    S_REG %1, 0
    S_REG %2, 0, 1
    S_IMM32 %3
    S_EMIT (0x1e00000000000000 | (S_V << 20) | S_A(%2) | S_D(%1)), %4, %5
%endmacro
%macro S_FFMA 5-6 PRED_PT               ; Rd, Ra, b, c: Ra * b + c
    S_REG %1, 0
    S_REG %2, 0, 1
    S_SRCBC %3, %4, 0x5980, 0x4980, 0x5180, 0x3280, S_M_NEG, S_M_NEG, fp
    S_EMIT (S_OP | S_BIT(%4, S_M_NEG, 49) | S_BIT(%3, S_M_NEG, 48) | S_A(%2) | S_D(%1)), %5, %6
%endmacro
%macro S_FMNMX_ 6                       ; PT (min) or !PT (max), Rd, Ra, b, ctrl, guard
    S_REG %2, 0
    S_REG %3, S_M_NEG | S_M_ABS, 1
    S_SRCB %4, 0x5c60, 0x4c60, 0x3860, S_M_NEG | S_M_ABS, fp
    S_EMIT (S_OP | S_BIT(%4, S_M_ABS, 49) | S_BIT(%3, S_M_NEG, 48) | S_BIT(%3, S_M_ABS, 46) | S_BIT(%4, S_M_NEG, 45) | S_P39(%1) | S_A(%3) | S_D(%2)), %5, %6
%endmacro
%macro S_FMIN 4-5 PRED_PT               ; Rd, Ra, b
    S_FMNMX_ PRED_PT, %1, %2, %3, %4, %5
%endmacro
%macro S_FMAX 4-5 PRED_PT
    S_FMNMX_ PRED_NPT, %1, %2, %3, %4, %5
%endmacro

%macro S_MUFU 4-5 PRED_PT               ; op, Rd, Ra
    S_RANGE %1, 0, 8, "MUFU operation"
%if (%1) == 6 || (%1) == 7
    %error "sm61: bad MUFU operation"
%endif
    S_REG %2, 0
    S_REG %3, S_M_NEG | S_M_ABS
    S_EMITV (0x5080000000000000 | S_BIT(%3, S_M_NEG, 48) | S_BIT(%3, S_M_ABS, 46) | ((%1) << 20) | S_A(%3) | S_D(%2)), %4, %5
%endmacro
; S_RRO op, Rd, b: range reduction that MUFU.SIN, COS and EX2 need on their input
%macro S_RRO 4-5 PRED_PT
    S_RANGE %1, 0, 1, "RRO operation"
    S_REG %2, 0
    S_SRCB %3, 0x5c90, 0x4c90, 0x3890, S_M_NEG | S_M_ABS, fp
    S_EMIT (S_OP | ((%1) << 39) | S_BIT(%3, S_M_ABS, 49) | S_BIT(%3, S_M_NEG, 45) | S_D(%2)), %4, %5
%endmacro

; ============================================================================
; Conversions: type (| RND_*), Rd, b
; ============================================================================
%macro S_CVT_ 9                         ; reg, const opcode, H1 bit, mods, type, Rd, b, ctrl, guard
    S_REG %6, 0
    S_SRCB %7, %1, %2, 0, %4, int, 0
    S_EMITV (S_OP | ((%5) & 0x7ffffffffff) | S_BIT(%7, S_M_ABS, 49) | S_BIT(%7, S_M_NEG, 45) | S_BIT(%7, S_M_H1, %3) | S_D(%6)), %8, %9
%endmacro
%macro S_F2F 4-5 PRED_PT
%assign S_V (%1) & ~(RND_TRUNC | F2F_ROUND)
%if S_V == F2F_F32_F32
    %if ((%1) & RND_TRUNC) && !((%1) & F2F_ROUND)
        %error "sm61: RND_* in F2F_F32_F32 needs F2F_ROUND"
    %endif
%elif (S_V != F2F_F16_F32 && S_V != F2F_F32_F16) || ((%1) & F2F_ROUND)
    %error "sm61: bad F2F type"
%endif
    S_CVT_ 0x5ca8, 0x4ca8, 41, S_M_NEG | S_M_ABS | (S_V == F2F_F32_F16) * S_M_H1, %1, %2, %3, %4, %5
%endmacro
%macro S_F2I 4-5 PRED_PT
%assign S_V (%1) & ~RND_TRUNC
%if S_V != F2I_S32_F32 && S_V != F2I_U32_F32 && S_V != F2I_S16_F32
    %error "sm61: bad F2I type"
%endif
    S_CVT_ 0x5cb0, 0x4cb0, 0, S_M_NEG | S_M_ABS, %1, %2, %3, %4, %5
%endmacro
%macro S_I2F 4-5 PRED_PT
%assign S_V ((%1) >> 10) & 3            ; source size
%if ((%1) & ~(I2F_F32_S32 | I2F_F32_S16 | I2F_BYTE(3))) || ((%1) & I2F_F32_U8) != I2F_F32_U8 || S_V == 3
    %error "sm61: bad I2F type"
%elif S_V && ((%1) & I2F_BYTE(3))
    %error "sm61: I2F_BYTE needs an 8-bit type"
%endif
    S_CVT_ 0x5cb8, 0x4cb8, 42, S_M_NEG | S_M_ABS | (S_V == 1) * S_M_H1, %1, %2, %3, %4, %5
%endmacro

; ============================================================================
; Memory. Global addresses are 64-bit register pairs; RZ is address 0.
; ============================================================================
%macro S_MEM_ 9                         ; S_EMITV|S_EMITR, opcode, width, R data, Ra, address registers, offset, ctrl, guard
    S_RANGE %3, 0, MEM_128, "memory width"
    S_VEC %4, (%3) == MEM_128 ? 4 : (%3) == MEM_64 ? 2 : 1
    S_VEC %5, %6
    S_RANGE %7, -0x800000, 0x7fffff, "memory offset"
    %1 ((%2) | ((%3) << 48) | (((%7) & 0xffffff) << 20) | S_A(%5) | S_D(%4)), %8, %9
%endmacro
%macro S_LDG 5-6 PRED_PT                ; width, Rd, Ra, offset
    S_MEM_ S_EMITV, 0xeed0200000000000, %1, %2, %3, 2, %4, %5, %6
%endmacro
%macro S_STG 5-6 PRED_PT                ; width, Ra, offset, Rb
    S_MEM_ S_EMITR, 0xeed8200000000000, %1, %4, %2, 2, %3, %5, %6
%endmacro
%macro S_LDS 5-6 PRED_PT                ; shared
    S_MEM_ S_EMITV, 0xef48000000000000 | S_BIT(%1, LDS_U, 44), (%1) & ~LDS_U, %2, %3, 1, %4, %5, %6
%endmacro
%macro S_STS 5-6 PRED_PT
    S_MEM_ S_EMITR, 0xef58000000000000, %1, %4, %2, 1, %3, %5, %6
%endmacro

; S_LDC width, Rd, bank, Ra, offset: c[bank][Ra + offset]
%macro S_LDC 6-7 PRED_PT
    S_RANGE %1, 0, MEM_64, "memory width"
    S_VEC %2, 1 + ((%1) == MEM_64)
    S_RANGE %3, 0, 31, "constant bank"
    S_REG %4, 0
    S_RANGE %5, -0x8000, 0x7fff, "constant offset"
    S_EMITV (0xef90000000000000 | ((%1) << 48) | ((%3) << 36) | (((%5) & 0xffff) << 20) | S_A(%4) | S_D(%2)), %6, %7
%endmacro

; S_SHFL mode, Rd, Ra, lane, mask: lane and mask are registers or IMM()
%macro S_SHFL 6-7 PRED_PT
    S_RANGE %1, 0, 3, "SHFL mode"
    S_REG %2, 0
    S_REG %3, 0
%if S_KIND(%4) == 1
    S_RANGE %4, IMM(0), IMM(31), "lane"
    %assign S_V (((%4) & 31) << 20) | (1 << 28)
%else
    S_REG %4, 0
    %assign S_V S_B(%4)
%endif
%if S_KIND(%5) == 1
    S_RANGE %5, IMM(0), IMM(0x1fff), "lane mask"
    %assign S_V S_V | (((%5) & 0x1fff) << 34) | (1 << 29)
%else
    S_REG %5, 0
    %assign S_V S_V | S_C(%5)
%endif
    S_EMITV (0xef10000000000000 | (7 << 48) | ((%1) << 30) | S_V | S_A(%3) | S_D(%2)), %6, %7
%endmacro

%endif

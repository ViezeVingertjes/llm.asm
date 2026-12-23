; dot_kernel.inc: *dst = sum of a[i] * b[i] for i < n, FP32, one thread.
;   c[0x0][0x140] u64 dst    c[0x0][0x148] u64 a
;   c[0x0][0x150] u64 b      c[0x0][0x158] u32 n
; 11 registers, no shared or local memory. Byte-equal to ptxas for dot_kernel in
; ../reference_sm61.ptx. Assemble with -I of sm61/.
%include "sass_sm61.inc"

S_KERNEL dot_kernel
    S_MOV       R1, C0(0x20), CTRL_ALU(6)
    S_ISETP     CMP_NE | CMP_U32, P0, PT, RZ, C0(0x158), PRED_PT, CTRL_ALU(1)
    S_MOV       R2, C0(0x140), CTRL_ALU(1)              ; R3:R2 = dst
    S_MOV       R3, C0(0x144), CTRL_ALU(11)
    S_MOV       R8, RZ, CTRL_ALU(0)                     ; sum
    S_BRA       .done, PRED_NP0, CTRL_ALU(13)
    S_MOV       R4, C0(0x148), CTRL_ALU(1)              ; R10:R4 = a
    S_MOV       R10, C0(0x14c), CTRL_ALU(1)
    S_MOV       R9, C0(0x150), CTRL_ALU(1)              ; R7:R9 = b
    S_MOV       R7, C0(0x154), CTRL_ALU(1)
    S_MOV       R0, C0(0x158), CTRL_ALU(6)              ; elements left
.loop:
    S_MOV       R5, REUSE(R10), CTRL_ALU(2)
    S_MOV       R6, R9, CTRL_ALU(0)
    S_LDG       MEM_32, R5, R4, 0, CTRL_RD(0, 2)        ; no barrier of its own: loads end in order
    S_IADD32I   R0, R0, -1, CTRL_ALU(0)
    S_LDG       MEM_32, R6, R6, 0, CTRL_WR_RD_WAIT(5, 1, 0, 6)
    S_ISETP     CMP_NE, P0, PT, R0, RZ, PRED_PT, CTRL_ALU(1)
    S_IADD32I   CC(R4), R4, 4, CTRL_WAIT(1 << 0, 6)
    S_IADD_X    R10, RZ, R10, CTRL_YLD(1)
    S_IADD32I   CC(R9), R9, 4, CTRL_ALU(6)
    S_IADD_X    R7, RZ, R7, CTRL_WAIT(1 << 1, 7)
    S_FFMA      R8, R5, R6, R8, CTRL_WAIT(1 << 5, 0)
    S_BRA       .loop, PRED_P0, CTRL_ALU(13)
.done:
    S_STG       MEM_32, R2, 0, R8, CTRL_ALU(1)
    S_NOP       CTRL_YLD(15)
    S_NOP       CTRL_YLD(8)
    S_EXIT
    S_END_KERNEL
dot_kernel_end:

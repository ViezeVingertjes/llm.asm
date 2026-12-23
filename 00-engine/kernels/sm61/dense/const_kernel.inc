; const_kernel.inc: stores CONST_KERNEL_VALUE (u32) to the address in c[0x0][0x140]
; (u64) and exits. 4 registers, no shared or local memory, no grid needed.
; Position independent; the size is a multiple of 64 bytes. Byte-equal to ptxas
; for const_kernel in ../reference_sm61.ptx. Assemble with -I of sm61/.
%include "sass_sm61.inc"

%define CONST_KERNEL_VALUE 0x12345678

S_KERNEL const_kernel
    S_MOV       R1, C0(0x20), CTRL_ALU(6)               ; ptxas's stack pointer; not used
    S_MOV32I    R0, CONST_KERNEL_VALUE, CTRL_ALU(1)
    S_MOV       R2, C0(0x140), CTRL_ALU(1)              ; address, low word
    S_MOV       R3, C0(0x144), CTRL_ALU(2)              ; STG reads its address 4 cycles late
    S_STG       MEM_32, R2, 0, R0, CTRL_ALU(1)
    S_NOP       CTRL_YLD(15)                            ; ptxas keeps EXIT away from the last store
    S_NOP       CTRL_YLD(15)
    S_NOP       CTRL_YLD(8)
    S_EXIT
    S_END_KERNEL
const_kernel_end:

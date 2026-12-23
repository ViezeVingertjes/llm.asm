; ============================================================================
; nv_prog.asm - Start of a program of kernels/sm61/dense that runs in our kernel
;
; Linked before the program (nv_prog.ld). See nv_prog.inc.
; ============================================================================
bits 64
default rel
extern _start, PROG_PAGES, PROG_BASE
global bm_linux_syscall

section .head progbits alloc exec write align=4096
head:   dq 0                            ; nv_syscall, set by nv_prog_run
        dq _start
        dq PROG_PAGES
        dq PROG_BASE
bm_linux_syscall:                       ; m3/bm_syscall.mac
    jmp [head]

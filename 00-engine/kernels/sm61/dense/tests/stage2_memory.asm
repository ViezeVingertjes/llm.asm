; Stage 2: system and video memory, mapped into the card and into this program at the same address
%define STAGE "2 memory"
%include "stage.inc"

section .rodata
; size, flags
buffers:
    dq 0x1000,    GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU
    dq 0x100000,  GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_CACHED
    dq 0x10000,   GPU_ALLOC_CPU
    dq 0x1000000, GPU_ALLOC_CPU                 ; 2 MiB pages
    dq 0x10000000, 0                            ; 2 MiB pages, not visible to this program
    dq 0

section .text
stage:
    MUST    gpu_open
    lea     r15, [rel buffers]
.buffer:
    mov     r12, [r15]
    test    r12, r12
    jz      pass
    SAY     "  "
    mov     rdi, r12
    shr     rdi, 10
    call    sys_print_u64
    mov     rax, [r15 + 8]
    test    eax, GPU_ALLOC_SYSMEM
    jz      .video
    SAY     " KiB of system memory", 10
    jmp     .alloc
.video:
    SAY     " KiB of video memory", 10
.alloc:
    mov     rdi, r12
    mov     rsi, [r15 + 8]
    call    must_alloc
    test    dword [r15 + 8], GPU_ALLOC_CPU
    jz      .next

    ; Every 64th byte gets its own address; read it back after all are written.
    lea     rcx, [rax + r12]
    mov     rdx, rax
.write:
    mov     [rdx], rdx
    add     rdx, 64
    cmp     rdx, rcx
    jb      .write
    mfence
.read:
    cmp     [rax], rax
    jne     .differs
    add     rax, 64
    cmp     rax, rcx
    jb      .read
.next:
    add     r15, 16
    jmp     .buffer
.differs:
    FAIL_TEXT "all calls worked, but this memory does not keep what was written"

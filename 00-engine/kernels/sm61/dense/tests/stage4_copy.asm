; Stage 4: the copy engine, system memory to video memory and back, 4 KiB and 64 MiB
%define STAGE "4 copy"
%include "stage.inc"

%define SIZE (64 << 20)

section .text
stage:
    MUST    gpu_open
    MUST    gpu_open_compute
    MUST    gpu_open_copy
    mov     edi, SIZE
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_CACHED
    call    must_alloc
    mov     r12, rax                    ; source
    mov     edi, SIZE
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_CACHED
    call    must_alloc
    mov     r13, rax                    ; result
    mov     edi, SIZE
    xor     esi, esi
    call    must_alloc
    mov     r14, rax                    ; in video memory

    xor     ecx, ecx
.fill:
    lea     rax, [r12 + rcx]
    mov     [r12 + rcx], rax
    mov     qword [r13 + rcx], 0
    add     rcx, 8
    cmp     rcx, SIZE
    jb      .fill

    mov     r15d, 4096
.size:
    SAY     "  "
    mov     edi, r15d
    shr     edi, 10
    call    sys_print_u64
    SAY     " KiB there and back", 10
    mov     rdi, r14
    mov     rsi, r12
    mov     edx, r15d
    MUST    gpu_dma_copy
    mov     rdi, r13
    mov     rsi, r14
    mov     edx, r15d
    MUST    gpu_dma_copy
    mov     rdi, r13
    mov     rsi, r12
    mov     ecx, r15d
    shr     ecx, 3
    repe    cmpsq
    jne     .differs
    cmp     r15d, SIZE
    mov     r15d, SIZE
    jb      .size
    jmp     pass
.differs:
    FAIL_TEXT "the copies ended, but the data differs"

; Stage 3: a channel. The card itself releases a semaphore, without any engine or shader.
%define STAGE "3 channel"
%include "stage.inc"

%define RELEASES 5

section .text
stage:
    MUST    gpu_open
    MUST    gpu_open_compute
    mov     edi, 0x10000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    must_alloc
    mov     r12, rax
    mov     dword [r12 + 0x8000], 0
    mov     r13d, 1
.release:
    mov     r8, r12
    lea     r9, [r12 + 0x8000]
    mov     r10d, r13d
    xor     ecx, ecx
    PB_RELEASE_SEM NVC06F_SEM_RELEASE_4B    ; there is no engine object to wait for
    mov     rdi, r12
    mov     esi, ecx
    call    gpu_submit_compute
    lea     rdi, [r12 + 0x8000]
    mov     esi, r13d
    MUST    gpu_wait_u64
    inc     r13d
    cmp     r13d, RELEASES
    jbe     .release
    cmp     dword [r12 + 0x8000], RELEASES
    je      pass
    FAIL_TEXT "the semaphore holds a value that was never sent"

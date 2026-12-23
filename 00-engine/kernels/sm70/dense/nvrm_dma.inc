; Copies on the copy channel, shared by sm70 and sm61.
; The includer has pb.inc and defines PB_RELEASE_SEM and DMA_COPY_LAUNCH.
; ============================================================================
; gpu_dma_copy(rdi = dst_va, rsi = src_va, rdx = size_bytes)
; Uses the copy engine on the COPY channel + waits for semaphore
; ============================================================================
gpu_dma_copy:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .dma_poisoned
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi                    ; dst
    mov     r13, rsi                    ; src
    mov     r14, rdx                    ; size
    mov     rbx, [rel g_active_gpu]
    mov     r8, [rbx + GPU_INIT_PB_VA]  ; pushbuffer at +0, semaphore at +0x8000
    lea     r9, [r8 + 0x8000]           ; sem_va (also CPU ptr!)
    inc     qword [rbx + GPU_SEM_SEQ]
    mov     r10, [rbx + GPU_SEM_SEQ]

    xor     ecx, ecx                    ; dword count
    PB      NVM_HDR(4, NVC3B5_OFFSET_IN_UPPER, 4)
    mov     rax, r13
    shr     rax, 32
    PB      eax, r13d                   ; source
    mov     rax, r12
    shr     rax, 32
    PB      eax, r12d                   ; destination
    PB      NVM_HDR(4, NVC3B5_LINE_LENGTH_IN, 1), r14d
    PB      NVM_HDR(4, NVC3B5_LAUNCH_DMA, 1), DMA_COPY_LAUNCH

    ; Release semaphore on GPFIFO subchannel 0 with WFI
    PB_RELEASE_SEM

    mov     rdi, r8
    mov     rsi, rcx
    call    gpu_submit_copy

    mov     rdi, r9
    mov     rsi, r10
    call    gpu_wait_u64

    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.dma_poisoned:
    mov     rax, GPU_ERR_TIMEOUT
    ret

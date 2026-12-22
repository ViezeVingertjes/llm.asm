; ----------------------------------------------------------------------------
; Arenas (bump allocators)
; ----------------------------------------------------------------------------
; valloc(rdi = bytes) -> rax = VRAM VA, 256 B aligned
valloc:
    mov     rax, [rel g_vram_top]
    add     rdi, 255
    and     rdi, -256
    lea     rdx, [rax + rdi]
    mov     rcx, [rel g_vram_base]
    add     rcx, VRAM_BYTES
    cmp     rdx, rcx
    ja      alloc_fail
    mov     [rel g_vram_top], rdx
    ret

; halloc(rdi = bytes) -> rax = host pointer, 64 B aligned
halloc:
    mov     rax, [rel g_host_top]
    add     rdi, 63
    and     rdi, -64
    lea     rdx, [rax + rdi]
    mov     rcx, [rel g_host_base]
    add     rcx, HOST_BYTES
    cmp     rdx, rcx
    ja      alloc_fail
    mov     [rel g_host_top], rdx
    ret

alloc_fail:
    lea     rdi, [rel msg_alloc_fail]
    call    print_str
    mov     edi, 2
    call    sys_exit_group

; ----------------------------------------------------------------------------
; DMA through the staging buffer
; ----------------------------------------------------------------------------
; upload(rdi = dst VA, rsi = src host, rdx = bytes)
upload:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     rbx, [rel g_stage_va]
.lp:
    test    r14, r14
    jz      .done
    mov     rax, r14
    cmp     rax, STAGE_BYTES
    jbe     .ok
    mov     eax, STAGE_BYTES
.ok:
    push    rax
    mov     rdi, rbx
    mov     rsi, r13
    mov     rcx, rax
    rep     movsb
    sfence
    mov     rdx, [rsp]
    mov     rdi, r12
    mov     rsi, rbx
    call    gpu_dma_copy
    pop     rax
    add     r12, rax
    add     r13, rax
    sub     r14, rax
    jmp     .lp
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; download(rdi = dst host, rsi = src VA, rdx = bytes)
download:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     rbx, [rel g_stage_va]
.lp:
    test    r14, r14
    jz      .done
    mov     rax, r14
    cmp     rax, STAGE_BYTES
    jbe     .ok
    mov     eax, STAGE_BYTES
.ok:
    push    rax
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, rax
    call    gpu_dma_copy
    lfence
    mov     rcx, [rsp]
    mov     rdi, r12
    mov     rsi, rbx
    rep     movsb
    pop     rax
    add     r12, rax
    add     r13, rax
    sub     r14, rax
    jmp     .lp
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; vzero(rdi = dst VA, rsi = bytes, < STAGE_BYTES)
vzero:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    mov     rdi, [rel g_stage_va]
    mov     rcx, rsi
    xor     eax, eax
    rep     stosb
    sfence
    mov     rdi, r12
    mov     rsi, [rel g_stage_va]
    mov     rdx, r13
    call    gpu_dma_copy
    pop     r13
    pop     r12
    pop     rbx
    ret

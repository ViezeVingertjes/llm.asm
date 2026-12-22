; ----------------------------------------------------------------------------
; xorshift64* PRNG
; ----------------------------------------------------------------------------
rng_u64:
    mov     rax, [rel g_rng_state]
    mov     rdx, rax
    shr     rdx, 12
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 25
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 27
    xor     rax, rdx
    mov     [rel g_rng_state], rax
    mov     rdx, 0x2545F4914F6CDD1D
    imul    rax, rdx
    ret

; rax |= d | dmin << 16, both in [0x1400, 0x1c00)
rng_d_dmin:
    push    rax
    call    rng_u64
    mov     edx, eax
    and     edx, 0x07ff07ff
    add     edx, 0x14001400
    pop     rax
    or      rax, rdx
    ret

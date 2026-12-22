; Printing and random numbers for test_fusion.asm and test_splitk.asm

print_str:
    mov     rsi, rdi
    mov     edi, 1
    jmp     write_cstr

print_u64:
    mov     rsi, rdi
    mov     edi, 1
    jmp     write_u64

; print_f64(xmm0 = non-negative double), 9 decimals
print_f64:
    push    rbx
    push    r12
    sub     rsp, 24
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vaddsd  xmm0, xmm0, [rel d_half]
    vcvttsd2si rax, xmm0
    test    rax, rax
    jns     .pos
    xor     eax, eax
.pos:
    xor     edx, edx
    mov     rcx, 1000000000
    div     rcx
    mov     r12, rdx
    mov     rdi, rax
    call    print_u64
    mov     byte [rsp], '.'
    mov     rax, r12
    mov     rcx, 9
    lea     rbx, [rsp + 9]
.dlp:
    xor     edx, edx
    mov     r8d, 10
    div     r8
    add     dl, '0'
    mov     [rbx], dl
    dec     rbx
    dec     rcx
    jnz     .dlp
    mov     edi, 1
    lea     rsi, [rsp]
    mov     edx, 10
    mov     eax, SYS_write
    syscall
    add     rsp, 24
    pop     r12
    pop     rbx
    ret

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
.d_dmin:
    push    rax
    call    rng_u64
    mov     edx, eax
    and     edx, 0x07ff07ff
    add     edx, 0x14001400
    pop     rax
    or      rax, rdx
    ret

; Printing for test_fusion.asm and test_splitk.asm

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

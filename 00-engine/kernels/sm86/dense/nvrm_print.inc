; ============================================================================
; Minimal zero-libc stdout print utilities
; ============================================================================
; sys_write_str(rdi = nul-terminated string)
sys_write_str:
    push    rdi
    xor     ecx, ecx
.len_lp:
    cmp     byte [rdi + rcx], 0
    je      .do_wr
    inc     rcx
    jmp     .len_lp
.do_wr:
    pop     rsi
    mov     rdx, rcx
    mov     edi, 1
    mov     eax, SYS_write
    syscall
    ret

; sys_print_u64(rdi = value)
sys_print_u64:
    sub     rsp, 32
    lea     rsi, [rsp + 31]
    mov     rax, rdi
    mov     ecx, 10
    xor     r8d, r8d
    test    rax, rax
    jnz     .lp
    mov     byte [rsi], '0'
    mov     r8d, 1
    jmp     .wr
.lp:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    mov     [rsi], dl
    dec     rsi
    inc     r8d
    test    rax, rax
    jnz     .lp
    inc     rsi
.wr:
    mov     edi, 1
    mov     rdx, r8
    mov     eax, SYS_write
    syscall
    add     rsp, 32
    ret

; sys_print_hex64(rdi = value)
sys_print_hex64:
    sub     rsp, 32
    mov     byte [rsp], '0'
    mov     byte [rsp + 1], 'x'
    mov     rcx, 16
    mov     rax, rdi
.lp:
    mov     rdx, rax
    and     edx, 15
    cmp     edx, 10
    jb      .dig
    add     dl, 'a' - 10
    jmp     .st
.dig:
    add     dl, '0'
.st:
    mov     [rsp + rcx + 1], dl
    shr     rax, 4
    dec     rcx
    jnz     .lp
    mov     edi, 1
    mov     rsi, rsp
    mov     edx, 18
    mov     eax, SYS_write
    syscall
    add     rsp, 32
    ret

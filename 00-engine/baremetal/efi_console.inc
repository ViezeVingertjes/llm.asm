; ----------------------------------------------------------------------------
; Console glue for net/ (the loader's console.inc contract) through firmware
; ConOut: puts, nl, emit, print_dec, print_hex and ui_set_fg. All registers are preserved.
; ----------------------------------------------------------------------------
%macro save_volatile 0
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push rbx
%endmacro
%macro restore_volatile 0
    pop rbx
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
%endmacro

; puts(rdi = NUL-terminated ASCII)
puts:
    save_volatile
    lea rbx,[wide]
.char:
    movzx eax,byte [rdi]
    inc rdi
    test eax,eax
    jz .last
    mov [rbx],ax
    add rbx,2
    lea rax,[wide+(WIDE_CHARS-1)*2]
    cmp rbx,rax
    jb .char
    call .flush
    jmp .char
.last:
    call .flush
    restore_volatile
    ret
.flush:
    mov word [rbx],0
    push rdi
    mov rdi,[con_out]
    lea rsi,[wide]
    mov rax,[rdi+CON_OUT_OUTPUT_STRING]
    call efi_call
    pop rdi
    lea rbx,[wide]
    ret

nl:
    push rdi
    lea rdi,[k_crlf]
    call puts
    pop rdi
    ret

; emit(al = character)
emit:
    push rdi
    mov [emit_buf],al
    mov byte [emit_buf+1],0
    lea rdi,[emit_buf]
    call puts
    pop rdi
    ret

ui_set_fg:
    ret

; print_dec(rax = unsigned)
print_dec:
    save_volatile
    lea rdi,[digits+23]
    mov byte [rdi],0
    mov ecx,10
.digit:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rdi
    mov [rdi],dl
    test rax,rax
    jnz .digit
    call puts
    restore_volatile
    ret

; print_hex(rax, ecx = nibbles)
print_hex:
    save_volatile
    lea rdi,[digits+23]
    mov byte [rdi],0
    lea r8,[k_hex]
.digit:
    dec rdi
    mov edx,eax
    and edx,15
    mov dl,[r8+rdx]
    mov [rdi],dl
    shr rax,4
    dec ecx
    jnz .digit
    call puts
    restore_volatile
    ret

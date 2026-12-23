; ============================================================================
; nv_format.inc - printf for NVIDIA's core
; ============================================================================

; In a function with variable arguments, %1 of them fixed: rcx = its va_list. Ends
; with varargs_end. rdi, rsi and rdx stay.
%macro varargs 1
    push r9
    push r8
    push rcx
    push rdx
    push rsi
    push rdi
    lea rax,[rsp+56]                    ; those that did not fit in registers
    mov rcx,rsp
    push rcx                            ; reg_save_area
    push rax                            ; overflow_arg_area
    mov rax,(48<<32)|(%1*8)             ; fp_offset: no vector registers; gp_offset
    push rax
    mov rcx,rsp
%endmacro
%macro varargs_end 0
    add rsp,24+48
%endmacro

%define F_WIDTH     rsp+24              ; dd each, in the frame of nv_format
%define F_PRECISION rsp+28
%define F_PREFIX    rsp+32              ; up to 4 characters
%define F_ZEROS     rsp+36
F_LEFT          equ 1                   ; flags, in r15
F_ZERO          equ 2
F_PLUS          equ 4
F_SPACE         equ 8
F_ALT           equ 16
F_LONG          equ 32
F_UPPER         equ 64

; rdi = buffer, esi = its size, rdx = format, rcx = va_list -> eax = length of the
; whole text. The buffer gets what fits, and a NUL.
nv_format:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40                          ; 24 bytes for digits
    mov rbx,rdx
    mov rbp,rcx
    mov r12,rdi
    mov esi,esi
    lea r13,[rdi+rsi-1]                 ; where the last NUL can be
    xor r14d,r14d
    test esi,esi
    jnz .text
    mov r12d,1                          ; nowhere
    xor r13d,r13d
.text:
    movzx eax,byte [rbx]
    test al,al
    jz .end
    inc rbx
    cmp al,'%'
    je .spec
.char:
    call .put
    jmp .text
.end:
    cmp r12,r13
    ja .full                            ; size 0
    mov byte [r12],0
.full:
    mov eax,r14d
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.spec:
    xor r15d,r15d
    mov dword [F_PREFIX],0
.flag:
    movzx eax,byte [rbx]
    inc rbx
    mov ecx,F_LEFT
    cmp al,'-'
    je .set
    mov ecx,F_ZERO
    cmp al,'0'
    je .set
    mov ecx,F_PLUS
    cmp al,'+'
    je .set
    mov ecx,F_SPACE
    cmp al,' '
    je .set
    mov ecx,F_ALT
    cmp al,'#'
    jne .flags
.set:
    or r15d,ecx
    jmp .flag
.flags:
    call .number
    mov [F_WIDTH],edx
    test edx,edx
    jns .dot
    neg dword [F_WIDTH]
    or r15d,F_LEFT
.dot:
    mov dword [F_PRECISION],-1
    cmp al,'.'
    jne .size
    movzx eax,byte [rbx]
    inc rbx
    call .number
    mov [F_PRECISION],edx
.size:
    cmp al,'h'                          ; a short comes as an int
    je .sized
    cmp al,'l'
    je .long
    cmp al,'z'
    je .long
    cmp al,'j'
    je .long
    cmp al,'t'
    jne .type
.long:
    or r15d,F_LONG
.sized:
    movzx eax,byte [rbx]
    inc rbx
    jmp .size

.type:
    mov ecx,10
    cmp al,'d'
    je .signed
    cmp al,'i'
    je .signed
    cmp al,'u'
    je .unsigned
    mov ecx,8
    cmp al,'o'
    je .unsigned
    mov ecx,16
    cmp al,'x'
    je .hex
    cmp al,'X'
    je .upper
    cmp al,'p'
    je .pointer
    cmp al,'c'
    je .one
    cmp al,'s'
    je .string
    test al,al
    jnz .char                           ; %%, or one we do not know
    dec rbx
    jmp .text

.one:
    call .arg
    mov [rsp],al
    mov rsi,rsp
    mov ecx,1
    jmp .put_text
.string:
    call .arg
    mov rsi,rax
    test rax,rax
    jnz .length
    lea rsi,[k_nv_null]
.length:
    xor ecx,ecx
.more:
    cmp ecx,[F_PRECISION]                ; -1: no limit
    je .put_text
    cmp byte [rsi+rcx],0
    je .put_text
    inc ecx
    jmp .more
.put_text:
    mov dword [F_ZEROS],0
    jmp .field

.pointer:
    or r15d,F_LONG|F_ALT
    jmp .hex
.upper:
    or r15d,F_UPPER
.hex:
    call .arg_sized
    test r15d,F_ALT
    jz .digits
    test rax,rax
    jz .digits
    mov dword [F_PREFIX],'0x'
    test r15d,F_UPPER
    jz .digits
    mov dword [F_PREFIX],'0X'
    jmp .digits
.unsigned:
    call .arg_sized
    jmp .digits
.signed:
    call .arg_sized
    test r15d,F_LONG
    jnz .sign
    cdqe
.sign:
    test rax,rax
    jns .positive
    neg rax
    mov dword [F_PREFIX],'-'
    jmp .digits
.positive:
    test r15d,F_SPACE
    jz .plus
    mov dword [F_PREFIX],' '
.plus:
    test r15d,F_PLUS
    jz .digits
    mov dword [F_PREFIX],'+'
.digits:                                ; rax in base ecx, from the end
    lea rsi,[rsp+24]
.digit:
    xor edx,edx
    div rcx
    add dl,'0'
    cmp dl,'9'
    jbe .store
    add dl,'a'-'9'-1
    test r15d,F_UPPER
    jz .store
    sub dl,'a'-'A'
.store:
    dec rsi
    mov [rsi],dl
    test rax,rax
    jnz .digit
    lea rcx,[rsp+24]
    sub rcx,rsi
    mov eax,[F_PRECISION]
    test eax,eax
    jns .fill                           ; the flag 0 does not count then
    xor eax,eax
    mov edx,r15d
    and edx,F_ZERO|F_LEFT
    cmp edx,F_ZERO
    jne .fill
    mov eax,[F_WIDTH]
    call .less_prefix
.fill:
    sub eax,ecx
    jns .filled
    xor eax,eax
.filled:
    mov [F_ZEROS],eax

; ecx characters at rsi, after [F_PREFIX] and [F_ZEROS], in [F_WIDTH]
.field:
    mov eax,[F_WIDTH]
    sub eax,ecx
    sub eax,[F_ZEROS]
    call .less_prefix
    mov [F_WIDTH],eax                    ; spaces
    test r15d,F_LEFT
    jnz .begin
    mov al,' '
    mov edx,[F_WIDTH]
    call .repeat
.begin:
    mov eax,[F_PREFIX]
.next_prefix:
    test al,al
    jz .prefixed
    call .put
    shr eax,8
    jmp .next_prefix
.prefixed:
    mov al,'0'
    mov edx,[F_ZEROS]
    call .repeat
.copy:
    sub ecx,1
    jb .copied
    mov al,[rsi]
    inc rsi
    call .put
    jmp .copy
.copied:
    test r15d,F_LEFT
    jz .text
    mov al,' '
    mov edx,[F_WIDTH]
    call .repeat
    jmp .text

; eax less the length of the prefix
.less_prefix:
    mov edx,[F_PREFIX+8]                ; + 8: called
.shorter:
    test dl,dl
    jz .ret
    dec eax
    shr edx,8
    jmp .shorter

; Put al, edx times if that is positive
.repeat:
    sub edx,1
    js .ret
    call .put
    jmp .repeat

.put:
    inc r14d
    cmp r12,r13
    jae .ret
    mov [r12],al
    inc r12
.ret:
    ret

; al = a character of the format: '*' or the first digit, if there is a number
; -> edx = it, or 0, al = the character after it
.number:
    xor edx,edx
    cmp al,'*'
    jne .decimal
    call .arg
    mov edx,eax
    movzx eax,byte [rbx]
    inc rbx
    ret
.decimal:
    lea ecx,[rax-'0']
    cmp ecx,9
    ja .ret
    imul edx,edx,10
    add edx,ecx
    movzx eax,byte [rbx]
    inc rbx
    jmp .decimal

; -> rax = the next argument. Preserves rcx.
.arg:
    mov edx,[rbp]
    cmp edx,48
    jae .stacked
    add dword [rbp],8
    add rdx,[rbp+16]
    mov rax,[rdx]
    ret
.stacked:
    mov rdx,[rbp+8]
    add qword [rbp+8],8
    mov rax,[rdx]
    ret
.arg_sized:
    call .arg
    test r15d,F_LONG
    jnz .ret
    mov eax,eax
    ret

; nv_printf(level, format, ...). Level 0 is information, 3 an error. For each of them
; bits 4 and 5 of nv_level hold the lowest level to print.
nv_printf:
    mov eax,[nv_level]
    shr eax,4
    and eax,3
    cmp edi,eax
    jb .quiet
    varargs 2
    mov rdx,rsi
    call nv_vprint
    varargs_end
    ret
.quiet:
    xor eax,eax
    ret

; Our own messages while the core runs: %1 = format, with its arguments from edx on
%macro nv_say 1
    lea rsi,[%1]
    mov edi,3
    call nv_printf
%endmacro

; Print rdx = format, rcx = va_list -> eax = length
nv_vprint:
    lea rdi,[nv_text]
    mov esi,NV_TEXT
    call nv_format
    push rax
    lea rdi,[nv_text]
    call out_string
    pop rax
    ret

; os_snprintf(buffer, size, format, ...)
os_snprintf:
    varargs 3
    call nv_format
    varargs_end
    ret

; nv_log_error(nv, number, format, va_list): the core found an error of the GPU
nv_log_error:
    push rcx
    push rdx
    mov edx,esi
    nv_say k_nv_xid
    pop rdx
    pop rcx
    call nv_vprint
    lea rdi,[k_nv_newline]
    jmp out_string

; Print the text rdi. The screen gets it when the core gives it back.
out_string:
    push rbx
    mov rbx,rdi
.next:
    mov al,[rbx]
    inc rbx
    test al,al
    jz .done
    cmp al,10
    jne .emit
    mov al,13
    call .put
    mov al,10
.emit:
    call .put
    jmp .next
.done:
    pop rbx
    xor eax,eax
    ret
.put:
    cmp byte [nv_screen_off],0
    je emit
    mov ecx,[nv_kept_count]
    inc dword [nv_kept_count]
    and ecx,NV_KEPT-1
    lea rdx,[nv_kept]
    mov [rdx+rcx],al
    jmp emit

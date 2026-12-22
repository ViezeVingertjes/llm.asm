; ============================================================================
; polaris_atom.inc - AtomBIOS command-table interpreter (POST of extra cards)
;
; A port of Linux's amdgpu atom.c, kept line for line with its Python twin
; tools/atombios.py. Board firmware only POSTs the boot VGA card (the AMD GOP
; refuses the others), so for every other RX 580 the loader runs the VBIOS's
; ASIC_Init table itself, as Linux does ("GPU posting now..."): memory
; training, clocks, the lot, straight from the card's own ROM.
;
; State: rbx = ROM copy (zero-padded to ATOM_ROM_BUF), r12 = frame of the
; running table, r13d = byte pointer into the ROM. Handlers get the operand
; kind in ecx and may use r14/r15 (atom_exec saves them for its caller).
;
; Dry mode (atom_dry = 1): register reads return the same fake values as
; atombios.py, writes only feed the hash, delays are skipped and a loop
; aborts after ATOM_DRY_LOOP jumps to the same target; the op/read/write
; counts and the hash must match atombios.py's.
; ============================================================================

%define ATOM_ROM_BUF        0x40000         ; ROM copy, zero-padded
%define ATOM_DRY_LOOP       1000
%define ATOM_REAL_LOOP      2000000         ; same-target jumps before abort
%define ATOM_MAX_DEPTH      32

; frame (r12)
%define AF_START    0
%define AF_PSSIZE   4
%define AF_WSSIZE   8
%define AF_PSSHIFT  12
%define AF_LASTJ    16
%define AF_JCNT     20
%define AF_ABORT    24
%define AF_PS       32
%define AF_WS       40
%define AF_SIZE     48

; ----------------------------------------------------------------------------
; register access (esi = dword index); keep every register but eax
; ----------------------------------------------------------------------------
atom_reg_read:
    inc dword [atom_nread]
    cmp byte [atom_dry],0
    jne .dry
    push rdx
    mov rdx,[atom_mmio]
    cmp esi,0x10000
    jae .far
    mov eax,[rdx+rsi*4]
    pop rdx
    ret
.far:
    inc dword [atom_nfar]
    call atom_far_index
    mov eax,[rdx+4]                     ; MM_DATA
    pop rdx
    ret
.dry:
    push rcx
    mov eax,esi
    mov ecx,0x9e3779b1                  ; 2654435761
    imul eax,ecx
    mov ecx,[atom_nread]
    imul ecx,ecx,40503
    xor eax,ecx
    pop rcx
    ret

; MM_INDEX / MM_INDEX_HI <- esi * 4 (rdx = register window)
atom_far_index:
    push rax
    mov eax,esi
    shl rax,2
    push rax
    and eax,0x7fffffff
    mov [rdx],eax                       ; MM_INDEX
    pop rax
    shr rax,31
    mov [rdx+6*4],eax                   ; MM_INDEX_HI
    pop rax
    ret

; esi = dword index, edi = value
atom_reg_write:
    push rax
    push rdx
    inc dword [atom_nwrite]
    mov eax,[atom_hash]
    xor eax,esi
    imul eax,eax,16777619
    xor eax,edi
    imul eax,eax,16777619
    mov [atom_hash],eax
    cmp byte [atom_dry],0
    jne .out
    mov rdx,[atom_mmio]
    cmp esi,0x10000
    jae .far
    mov [rdx+rsi*4],edi
    jmp .out
.far:
    inc dword [atom_nfar]
    call atom_far_index
    mov [rdx+4],edi                     ; MM_DATA
.out:
    pop rdx
    pop rax
    ret

; ----------------------------------------------------------------------------
; atom_iio_exec(eax = method base, esi = index, edi = data) -> eax
; ----------------------------------------------------------------------------
atom_iio_exec:
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    mov r8d,eax                         ; base
    mov r9d,0xcdcdcdcd                  ; temp
    mov r10d,esi                        ; index
    mov r11d,edi                        ; data
.l:
    lea eax,[r8+3]
    cmp eax,[atom_bios_size]
    jae .zero
    movzx eax,byte [rbx+r8]
    test eax,eax
    jz .nop
    cmp eax,2
    je .read
    cmp eax,3
    je .write
    cmp eax,4
    je .clear
    cmp eax,5
    je .set
    cmp eax,6
    je .mindex
    cmp eax,7
    je .mattr
    cmp eax,8
    je .mdata
    cmp eax,9
    je .end
.zero:
    xor r9d,r9d
.end:
    mov eax,r9d
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret
.nop:
    inc r8d
    jmp .l
.read:
    movzx esi,word [rbx+r8+1]
    call atom_reg_read
    mov r9d,eax
    add r8d,3
    jmp .l
.write:
    movzx esi,word [rbx+r8+1]
    mov edi,r9d
    call atom_reg_write
    add r8d,3
    jmp .l
.clear:
    call .mask12                        ; edx = lowmask(a1) << a2
    not edx
    and r9d,edx
    add r8d,3
    jmp .l
.set:
    call .mask12
    or r9d,edx
    add r8d,3
    jmp .l
.mindex:
    mov eax,r10d
    jmp .move
.mattr:
    mov eax,[atom_io_attr]
    jmp .move
.mdata:
    mov eax,r11d
.move:
    ; temp &= ~(lowmask(a1) << a3); temp |= ((src >> a2) & lowmask(a1)) << a3
    movzx ecx,byte [rbx+r8+1]
    call .lowmask                       ; edx = lowmask(a1)
    movzx ecx,byte [rbx+r8+2]
    shr eax,cl
    and eax,edx
    movzx ecx,byte [rbx+r8+3]
    shl eax,cl
    shl edx,cl
    not edx
    and r9d,edx
    or r9d,eax
    add r8d,4
    jmp .l
.mask12:
    movzx ecx,byte [rbx+r8+1]
    call .lowmask
    movzx ecx,byte [rbx+r8+2]
    shl edx,cl
    ret
; edx = 0xffffffff >> (32 - ecx), shift count masked like x86
.lowmask:
    mov edx,32
    sub edx,ecx
    mov ecx,edx
    mov edx,0xffffffff
    shr edx,cl
    ret

; ----------------------------------------------------------------------------
; operands
; ----------------------------------------------------------------------------
; atom_get_src_int(cl = attr) -> eax = value (aligned), edx = saved (raw)
; keeps rsi/rdi/r14/r15
atom_get_src_int:
    push rsi
    push rdi
    movzx ecx,cl
    mov r8d,ecx
    and r8d,7                           ; kind
    mov r9d,ecx
    shr r9d,3
    and r9d,7                           ; align
    mov eax,0xcdcdcdcd
    cmp r8d,1
    jb .reg
    je .ps
    cmp r8d,3
    jb .ws
    je .fb
    cmp r8d,5
    jb .id
    je .imm
    inc r13d                            ; PLL, MC: read as 0
    xor eax,eax
    jmp .mask
.reg:
    movzx esi,word [rbx+r13]
    add r13d,2
    add esi,[atom_reg_block]
    mov eax,[atom_io_mode]
    test eax,eax
    jz .reg_mm
    cmp eax,2
    jbe .ret0
    test eax,0x80
    jz .ret0
    and eax,0x7f
    lea r10,[atom_iio]
    movzx eax,word [r10+rax*2]
    test eax,eax
    jz .ret0
    xor edi,edi
    call atom_iio_exec
    jmp .mask
.reg_mm:
    call atom_reg_read
    jmp .mask
.ps:
    movzx esi,byte [rbx+r13]
    inc r13d
    cmp esi,[r12+AF_PSSIZE]
    jge .mask
    mov r10,[r12+AF_PS]
    mov eax,[r10+rsi*4]
    jmp .mask
.ws:
    movzx esi,byte [rbx+r13]
    inc r13d
    call atom_ws_read
    jmp .mask
.id:
    movzx esi,word [rbx+r13]
    add r13d,2
    add esi,[atom_data_block]
    and esi,ATOM_ROM_BUF-1
    mov eax,[rbx+rsi]
    jmp .mask
.fb:
    movzx esi,byte [rbx+r13]
    inc r13d
    lea edi,[rsi*4]
    add edi,[atom_fb_base]
    xor eax,eax
    cmp edi,[atom_scratch_size]
    ja .mask
    mov edi,[atom_fb_base]
    shr edi,2
    add edi,esi
    mov r10,[atom_scratch]
    mov eax,[r10+rdi*4]
    jmp .mask
.imm:
    xor edx,edx
    test r9d,r9d
    jz .imm32
    cmp r9d,3
    jbe .imm16
    movzx eax,byte [rbx+r13]
    inc r13d
    jmp .ret
.imm16:
    movzx eax,word [rbx+r13]
    add r13d,2
    jmp .ret
.imm32:
    mov eax,[rbx+r13]
    add r13d,4
    jmp .ret
.ret0:
    xor eax,eax
    xor edx,edx
    jmp .ret
.mask:
    mov edx,eax
    lea r10,[atom_arg_mask]
    and eax,[r10+r9*4]
    lea r10,[atom_arg_shift]
    mov ecx,[r10+r9*4]
    shr eax,cl
.ret:
    pop rdi
    pop rsi
    ret

; esi = WS index -> eax (eax holds the default 0xcdcdcdcd)
atom_ws_read:
    cmp esi,0x40
    jb .plain
    cmp esi,0x48
    ja .plain
    lea r10,[.tab]
    movsxd rcx,dword [r10+rsi*4-0x40*4]
    add rcx,r10
    jmp rcx
.tab:
    dd .q - .tab, .r - .tab, .dp - .tab, .sh - .tab, .orm - .tab
    dd .andm - .tab, .fbw - .tab, .attr - .tab, .regp - .tab
.q: mov eax,[atom_divmul]
    ret
.r: mov eax,[atom_divmul+4]
    ret
.dp: mov eax,[atom_data_block]
    ret
.sh: mov eax,[atom_shift]
    ret
.orm:
    mov ecx,[atom_shift]
    mov eax,1
    shl eax,cl
    ret
.andm:
    mov ecx,[atom_shift]
    mov eax,1
    shl eax,cl
    not eax
    ret
.fbw: mov eax,[atom_fb_base]
    ret
.attr: mov eax,[atom_io_attr]
    ret
.regp: mov eax,[atom_reg_block]
    ret
.plain:
    cmp esi,[r12+AF_WSSIZE]
    jae .done
    mov r10,[r12+AF_WS]
    mov eax,[r10+rsi*4]
.done:
    ret

; cl = attr: skip a source operand
atom_skip_src_int:
    movzx ecx,cl
    mov eax,ecx
    and eax,7
    shr ecx,3
    and ecx,7
    cmp eax,0
    je .two
    cmp eax,4
    je .two
    cmp eax,5
    je .imm
    inc r13d
    ret
.two:
    add r13d,2
    ret
.imm:
    test ecx,ecx
    jz .four
    cmp ecx,3
    jbe .two
    inc r13d
    ret
.four:
    add r13d,4
    ret

; cl = kind | dst_to_src[(attr >> 3) & 7][(attr >> 6) & 3] << 3  (r14d = kind, r15d = attr)
atom_dattr:
    call atom_dalign
    shl ecx,3
    or ecx,r14d
    ret

; ecx = dst_to_src[(attr >> 3) & 7][(attr >> 6) & 3]  (r15d = attr)
atom_dalign:
    push rdx
    mov ecx,r15d
    shr ecx,3
    and ecx,7
    shl ecx,2
    mov edx,r15d
    shr edx,6
    and edx,3
    add ecx,edx
    lea rdx,[atom_dst_to_src]
    movzx ecx,byte [rdx+rcx]
    pop rdx
    ret

; get_dst -> eax value, [atom_saved] raw
atom_get_dst:
    call atom_dattr
    call atom_get_src_int
    mov [atom_saved],edx
    ret

; get_src(attr = r15d) -> eax
atom_get_src:
    mov ecx,r15d
    jmp atom_get_src_int

; immediate of alignment ecx -> eax
atom_get_src_direct:
    test ecx,ecx
    jz .d
    cmp ecx,3
    jbe .w
    movzx eax,byte [rbx+r13]
    inc r13d
    ret
.w:
    movzx eax,word [rbx+r13]
    add r13d,2
    ret
.d:
    mov eax,[rbx+r13]
    add r13d,4
    ret

; atom_put_dst(eax = dst pointer, edi = value, esi = saved; r14d kind, r15d attr)
atom_put_dst:
    push r13
    mov r13d,eax
    call atom_dalign                    ; ecx = align
    mov edx,ecx
    lea r10,[atom_arg_shift]
    mov ecx,[r10+rdx*4]
    shl edi,cl
    lea r10,[atom_arg_mask]
    mov r8d,[r10+rdx*4]
    and edi,r8d
    not r8d
    and esi,r8d
    or edi,esi
    mov eax,r14d
    test eax,eax
    jz .reg
    cmp eax,1
    je .ps
    cmp eax,2
    je .ws
    cmp eax,3
    je .fb
    inc r13d                            ; PLL, MC: dropped
    jmp .out
.reg:
    movzx esi,word [rbx+r13]
    add r13d,2
    add esi,[atom_reg_block]
    mov eax,[atom_io_mode]
    test eax,eax
    jnz .reg_io
    test esi,esi
    jnz .reg_w
    shl edi,2                           ; MM_INDEX takes a byte address
.reg_w:
    call atom_reg_write
    jmp .out
.reg_io:
    cmp eax,2
    jbe .out
    test eax,0x80
    jz .out
    and eax,0xff                        ; atom.c's quirk: & 0xFF on writes
    lea r10,[atom_iio]
    movzx eax,word [r10+rax*2]
    test eax,eax
    jz .out
    call atom_iio_exec
    jmp .out
.ps:
    movzx esi,byte [rbx+r13]
    inc r13d
    cmp esi,[r12+AF_PSSIZE]
    jge .out
    mov r10,[r12+AF_PS]
    mov [r10+rsi*4],edi
    jmp .out
.ws:
    movzx esi,byte [rbx+r13]
    inc r13d
    lea r10,[atom_divmul]
    cmp esi,0x40
    je .w_store
    lea r10,[atom_divmul+4]
    cmp esi,0x41
    je .w_store
    lea r10,[atom_data_block]
    cmp esi,0x42
    je .w_store
    lea r10,[atom_shift]
    cmp esi,0x43
    je .w_store
    cmp esi,0x44
    je .out
    cmp esi,0x45
    je .out
    lea r10,[atom_fb_base]
    cmp esi,0x46
    je .w_store
    lea r10,[atom_io_attr]
    cmp esi,0x47
    je .w_store
    lea r10,[atom_reg_block]
    cmp esi,0x48
    je .w_store
    cmp esi,[r12+AF_WSSIZE]
    jae .out
    mov r10,[r12+AF_WS]
    lea r10,[r10+rsi*4]
.w_store:
    mov [r10],edi
    jmp .out
.fb:
    movzx esi,byte [rbx+r13]
    inc r13d
    lea eax,[rsi*4]
    add eax,[atom_fb_base]
    cmp eax,[atom_scratch_size]
    ja .out
    mov eax,[atom_fb_base]
    shr eax,2
    add eax,esi
    mov r10,[atom_scratch]
    mov [r10+rax*4],edi
.out:
    pop r13
    ret

; ----------------------------------------------------------------------------
; opcodes (ecx = operand kind / condition / unit)
; ----------------------------------------------------------------------------
%macro ATOM_ATTR 0                      ; r14d = kind, r15d = attr byte
    mov r14d,ecx
    movzx r15d,byte [rbx+r13]
    inc r13d
%endmacro

%macro ATOM_ALU 2
atom_op_%1:
    ATOM_ATTR
    push r13                            ; dst pointer
    call atom_get_dst
    mov [atom_dstv],eax
    call atom_get_src
    mov edi,[atom_dstv]
    %2 edi,eax
    mov esi,[atom_saved]
    pop rax
    jmp atom_put_dst
%endmacro
ATOM_ALU and, and
ATOM_ALU or, or
ATOM_ALU xor, xor
ATOM_ALU add, add
ATOM_ALU sub, sub

atom_op_move:
    ATOM_ATTR
    push r13
    test r15d,0x38
    jz .skip
    call atom_get_dst
    jmp .src
.skip:
    call atom_dattr
    call atom_skip_src_int
    mov dword [atom_saved],0xcdcdcdcd
.src:
    call atom_get_src
    mov edi,eax
    mov esi,[atom_saved]
    pop rax
    jmp atom_put_dst

; dst, src -> [atom_dstv], eax
%macro ATOM_TWO 0
    ATOM_ATTR
    call atom_get_dst
    mov [atom_dstv],eax
    call atom_get_src
%endmacro

atom_op_mul:
    ATOM_TWO
    imul eax,[atom_dstv]
    mov [atom_divmul],eax
    ret

atom_op_div:
    ATOM_TWO
    mov ecx,eax
    xor eax,eax
    xor edx,edx
    test ecx,ecx
    jz .st
    mov eax,[atom_dstv]
    div ecx
.st:
    mov [atom_divmul],eax
    mov [atom_divmul+4],edx
    ret

atom_op_mul32:
    ATOM_TWO
    mul dword [atom_dstv]
    mov [atom_divmul],eax
    mov [atom_divmul+4],edx
    ret

atom_op_div32:
    ATOM_TWO
    mov ecx,eax
    xor eax,eax
    xor edx,edx
    test ecx,ecx
    jz .st
    mov eax,[atom_divmul+4]
    shl rax,32
    mov edx,[atom_dstv]
    or rax,rdx
    xor edx,edx
    div rcx
    mov rdx,rax
    shr rdx,32
.st:
    mov [atom_divmul],eax
    mov [atom_divmul+4],edx
    ret

; old shifts: dst alignment from the source field, count is an immediate byte
%macro ATOM_SHIFT_OLD 2
atom_op_%1:
    ATOM_ATTR
    and r15d,0x38
    mov eax,r15d
    shr eax,3
    lea r10,[atom_def_dst]
    movzx eax,byte [r10+rax]
    shl eax,6
    or r15d,eax
    push r13
    call atom_get_dst
    mov edi,eax
    movzx ecx,byte [rbx+r13]
    inc r13d
    %2 edi,cl
    mov esi,[atom_saved]
    pop rax
    jmp atom_put_dst
%endmacro
ATOM_SHIFT_OLD shift_left, shl
ATOM_SHIFT_OLD shift_right, shr

; new shifts: work on the whole register, count is a source operand
%macro ATOM_SHIFT_NEW 2
atom_op_%1:
    ATOM_ATTR
    push r13
    call atom_get_dst
    call atom_get_src
    mov ecx,eax                         ; count (low byte)
    mov edi,[atom_saved]
    %2 edi,cl
    call atom_dalign
    lea r10,[atom_arg_mask]
    and edi,[r10+rcx*4]
    lea r10,[atom_arg_shift]
    mov ecx,[r10+rcx*4]
    shr edi,cl
    mov esi,[atom_saved]
    pop rax
    jmp atom_put_dst
%endmacro
ATOM_SHIFT_NEW shl, shl
ATOM_SHIFT_NEW shr, shr

atom_op_compare:
    ATOM_TWO
    cmp [atom_dstv],eax
    sete byte [atom_cs_equal]
    seta byte [atom_cs_above]
    ret

atom_op_test:
    ATOM_TWO
    test [atom_dstv],eax
    setz byte [atom_cs_equal]
    ret

atom_op_clear:
    ATOM_ATTR
    and r15d,0x38
    mov eax,r15d
    shr eax,3
    lea r10,[atom_def_dst]
    movzx eax,byte [r10+rax]
    shl eax,6
    or r15d,eax
    push r13
    call atom_get_dst
    xor edi,edi
    mov esi,[atom_saved]
    pop rax
    jmp atom_put_dst

atom_op_mask:
    ATOM_ATTR
    push r13
    call atom_get_dst
    mov [atom_dstv],eax
    mov ecx,r15d
    shr ecx,3
    and ecx,7
    call atom_get_src_direct
    and [atom_dstv],eax
    call atom_get_src
    mov edi,[atom_dstv]
    or edi,eax
    mov esi,[atom_saved]
    pop rax
    jmp atom_put_dst

; ecx = condition: 0 always, 1 equal, 2 below, 3 above, 4 below-or-equal,
; 5 above-or-equal, 6 not-equal (opcodes 67..73)
atom_op_jump:
    movzx eax,word [rbx+r13]
    add r13d,2
    movzx edx,byte [atom_cs_equal]
    movzx r8d,byte [atom_cs_above]
    cmp ecx,0
    je .go
    cmp ecx,1
    je .eq
    cmp ecx,2
    je .below
    cmp ecx,3
    je .above
    cmp ecx,4
    je .boe
    cmp ecx,5
    je .aoe
    test edx,edx                        ; not equal
    jz .go
    ret
.eq:
    test edx,edx
    jnz .go
    ret
.below:
    or edx,r8d
    jz .go
    ret
.above:
    test r8d,r8d
    jnz .go
    ret
.boe:
    test r8d,r8d
    jz .go
    ret
.aoe:
    or edx,r8d
    jnz .go
    ret
.go:
    add eax,[r12+AF_START]
    movzx eax,ax
    cmp eax,[r12+AF_LASTJ]
    jne .new
    inc dword [r12+AF_JCNT]
    mov edx,[atom_loop_limit]
    cmp [r12+AF_JCNT],edx
    jbe .jmp
    mov byte [r12+AF_ABORT],1
    jmp .jmp
.new:
    mov [r12+AF_LASTJ],eax
    mov dword [r12+AF_JCNT],0
.jmp:
    mov r13d,eax
    ret

atom_op_switch:
    movzx r15d,byte [rbx+r13]
    inc r13d
    call atom_get_src
    mov r14d,eax                        ; src
.case:
    cmp word [rbx+r13],0x5a5a
    je .end
    cmp byte [rbx+r13],0x63
    jne .bad
    inc r13d
    mov ecx,r15d
    and ecx,0x38
    or ecx,5                            ; immediate of the same size
    call atom_get_src_int
    movzx edx,word [rbx+r13]
    cmp eax,r14d
    je .hit
    add r13d,2
    jmp .case
.hit:
    add edx,[r12+AF_START]
    movzx r13d,dx
    ret
.end:
    add r13d,2
.bad:
    ret

atom_op_setport:
    test ecx,ecx
    jnz .pci
    movzx eax,word [rbx+r13]
    add r13d,2
    test eax,eax
    jz .st
    or eax,0x80
.st:
    mov [atom_io_mode],eax
    ret
.pci:
    mov [atom_io_mode],ecx              ; 1 PCI, 2 SYSIO
    inc r13d
    ret

atom_op_setregblock:
    movzx eax,word [rbx+r13]
    add r13d,2
    mov [atom_reg_block],eax
    ret

atom_op_setfbbase:
    movzx r15d,byte [rbx+r13]
    inc r13d
    call atom_get_src
    mov [atom_fb_base],eax
    ret

; ecx = microseconds per count
atom_op_delay:
    movzx eax,byte [rbx+r13]
    inc r13d
    cmp byte [atom_dry],0
    jne .out
    imul eax,ecx
    mov edi,eax
    mov rax,[bs]
    mov rax,[rax+248]                   ; Stall
    call efi_call
.out:
    ret

atom_op_calltable:
    movzx ecx,byte [rbx+r13]
    inc r13d
    mov eax,[atom_cmd_table]
    lea eax,[rax+rcx*2+4]
    cmp word [rbx+rax],0
    je .out
    mov eax,[r12+AF_PSSHIFT]
    mov rdx,[r12+AF_PS]
    lea rdx,[rdx+rax*4]
    mov r8d,[r12+AF_PSSIZE]
    sub r8d,eax
    call atom_exec
    test eax,eax
    jz .out
    mov byte [r12+AF_ABORT],1
.out:
    ret

atom_op_setdatablock:
    movzx eax,byte [rbx+r13]
    inc r13d
    test eax,eax
    jz .st
    cmp eax,255
    je .self
    mov ecx,[atom_data_table]
    lea ecx,[rcx+rax*2+4]
    movzx eax,word [rbx+rcx]
    jmp .st
.self:
    mov eax,[r12+AF_START]
.st:
    mov [atom_data_block],eax
    ret

atom_op_processds:
    movzx eax,word [rbx+r13]
    lea r13d,[r13+rax+2]
    ret

atom_op_byte:                           ; postcard, debug
    inc r13d
atom_op_nop:                            ; nop, eot, repeat, beep, save/restorereg
    ret

; ----------------------------------------------------------------------------
; atom_exec(ecx = table, rdx = parameter space, r8d = its size in dwords)
;   -> eax = 0 ok, -1 no table, -2 too deep, -3 aborted
; ----------------------------------------------------------------------------
atom_exec:
    push rbp
    mov rbp,rsp
    push r12
    push r13
    push r14
    push r15
    mov eax,[atom_cmd_table]
    lea eax,[rax+rcx*2+4]
    movzx eax,word [rbx+rax]
    test eax,eax
    jz .einval
    cmp dword [atom_depth],ATOM_MAX_DEPTH
    jae .eloop
    inc dword [atom_depth]
    inc dword [atom_ncalls]
    sub rsp,AF_SIZE
    mov r12,rsp
    mov [r12+AF_START],eax
    mov [r12+AF_PS],rdx
    mov [r12+AF_PSSIZE],r8d
    movzx ecx,byte [rbx+rax+5]
    and ecx,0x7f
    shr ecx,2
    mov [r12+AF_PSSHIFT],ecx
    movzx ecx,byte [rbx+rax+4]
    mov [r12+AF_WSSIZE],ecx
    xor edx,edx
    mov [r12+AF_LASTJ],edx
    mov [r12+AF_JCNT],edx
    mov [r12+AF_ABORT],edx
    lea edx,[rcx*4+15]
    and edx,-16
    sub rsp,rdx
    mov [r12+AF_WS],rsp
    mov rdi,rsp
    mov r13d,eax
    xor eax,eax
    rep stosd                           ; zero the workspace
    add r13d,6                          ; code
.loop:
    movzx eax,byte [rbx+r13]
    inc r13d
    cmp byte [r12+AF_ABORT],0
    jne .abort
    test eax,eax
    jz .ok
    cmp eax,127
    jae .ok
    inc dword [atom_nops]
    push rax
    lea r8,[atom_oparg]
    movzx ecx,word [r8+rax*2]
    lea r8,[atom_optab]
    movsxd r9,dword [r8+rax*4]
    add r9,r8
    call r9
    pop rax
    cmp eax,91                          ; EOT
    jne .loop
.ok:
    xor eax,eax
    jmp .out
.abort:
    mov eax,[r12+AF_START]
    mov [atom_abort_base],eax
    lea eax,[r13-1]
    mov [atom_abort_ptr],eax
    mov eax,-3
.out:
    dec dword [atom_depth]
    jmp .ret
.einval:
    mov eax,-1
    jmp .ret
.eloop:
    mov eax,-2
.ret:
    lea rsp,[rbp-32]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    ret

; ----------------------------------------------------------------------------
; atom_load(rsi = ROM image, rcx = its size, rdx = register window)
;   -> eax = 1 ok. Copies the ROM, finds the tables, indexes IIO methods.
; ----------------------------------------------------------------------------
atom_load:
    push rbx
    mov [atom_mmio],rdx
    cmp rcx,ATOM_ROM_BUF
    jbe .sz
    mov ecx,ATOM_ROM_BUF
.sz:
    mov [atom_bios_size],ecx
    cmp qword [atom_rom],0
    jne .have
    push rsi
    push rcx
    xor edi,edi                         ; AllocateAnyPages
    mov esi,4                           ; EfiBootServicesData
    mov edx,ATOM_ROM_BUF/4096 + 8       ; ROM + 32 KiB scratch
    lea rcx,[atom_rom]
    mov rax,[bs]
    mov rax,[rax+40]
    call efi_call
    pop rcx
    pop rsi
    test rax,rax
    js .bad
.have:
    mov rdi,[atom_rom]
    push rcx
    push rdi
    mov ecx,(ATOM_ROM_BUF + 0x8000) / 8
    xor eax,eax
    rep stosq
    pop rdi
    pop rcx
    rep movsb
    mov rbx,[atom_rom]
    lea rax,[rbx+ATOM_ROM_BUF]
    mov [atom_scratch],rax
    cmp word [rbx],0xaa55
    jne .bad
    movzx eax,word [rbx+0x48]
    cmp dword [rbx+rax+4],'ATOM'
    jne .bad
    movzx ecx,word [rbx+rax+0x1e]
    mov [atom_cmd_table],ecx
    movzx ecx,word [rbx+rax+0x20]
    mov [atom_data_table],ecx
    ; scratch: VRAM_UsageByFirmware (data table 11) or 20 KiB
    movzx eax,word [rbx+rcx+4+2*11]
    xor edx,edx
    test eax,eax
    jz .scr
    movzx edx,word [rbx+rax+8]
    shl edx,10
.scr:
    test edx,edx
    jnz .scr_ok
    mov edx,20*1024
.scr_ok:
    cmp edx,0x8000-16
    jbe .scr_fit
    mov edx,0x8000-16
.scr_fit:
    mov [atom_scratch_size],edx
    ; IIO methods
    lea rdi,[atom_iio]
    push rcx
    mov ecx,256*2/8
    xor eax,eax
    rep stosq
    pop rcx
    movzx eax,word [rbx+rcx+0x32]
    add eax,4
.iio:
    lea edx,[rax+1]
    cmp edx,[atom_bios_size]
    jae .ok
    cmp byte [rbx+rax],1                ; IIO_START
    jne .ok
    movzx r8d,byte [rbx+rax+1]          ; method index
    lea r9d,[rax+2]                     ; start
    add eax,2
.iio_op:
    cmp eax,[atom_bios_size]
    jae .ok
    movzx edx,byte [rbx+rax]
    cmp edx,9                           ; IIO_END
    je .iio_end
    cmp edx,9
    ja .ok
    lea r10,[atom_iio_len]
    movzx edx,byte [r10+rdx]
    add eax,edx
    jmp .iio_op
.iio_end:
    lea r10,[atom_iio]
    mov [r10+r8*2],r9w
    add eax,3
    jmp .iio
.ok:
    mov eax,1
    pop rbx
    ret
.bad:
    xor eax,eax
    pop rbx
    ret

; atom_asic_init(al = dry) -> eax = atom_exec result (1 if no FirmwareInfo)
atom_asic_init:
    push rbx
    mov [atom_dry],al
    mov ecx,ATOM_REAL_LOOP
    test al,al
    jz .lim
    mov ecx,ATOM_DRY_LOOP
.lim:
    mov [atom_loop_limit],ecx
    mov rbx,[atom_rom]
    ; fresh counters, scratch and context, like amdgpu_atom_execute_table
    xor eax,eax
    mov [atom_nops],eax
    mov [atom_nread],eax
    mov [atom_nwrite],eax
    mov [atom_nfar],eax
    mov [atom_ncalls],eax
    mov [atom_depth],eax
    mov [atom_data_block],eax
    mov [atom_reg_block],eax
    mov [atom_fb_base],eax
    mov [atom_io_mode],eax
    mov [atom_io_attr],eax
    mov [atom_shift],eax
    mov [atom_divmul],eax
    mov [atom_divmul+4],eax
    mov [atom_cs_equal],al
    mov [atom_cs_above],al
    mov dword [atom_hash],0x811c9dc5
    mov rdi,[atom_scratch]
    mov ecx,0x8000/8
    rep stosq
    lea rdi,[atom_ps]
    mov ecx,16*4/8
    rep stosq
    mov eax,[atom_data_table]
    movzx eax,word [rbx+rax+0xc]        ; FirmwareInfo
    mov ecx,[rbx+rax+8]                 ; default sclk
    mov edx,[rbx+rax+0xc]               ; default mclk
    mov [atom_ps],ecx
    mov [atom_ps+4],edx
    mov eax,1
    test ecx,ecx
    jz .out
    test edx,edx
    jz .out
    xor ecx,ecx                         ; ASIC_Init
    lea rdx,[atom_ps]
    mov r8d,16
    call atom_exec
.out:
    pop rbx
    ret

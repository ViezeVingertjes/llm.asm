; acpi_pm_timer: [timer_port] = the FADT PM timer I/O port (0 if none), for
; net_calibrate_tsc.
acpi_pm_timer:
    mov word [timer_port],0
    mov rax,[sys_table]
    mov rcx,[rax+ST_NUM_TABLES]
    mov rdx,[rax+ST_CONFIG_TABLE]
.cfg:
    test rcx,rcx
    jz .none
    mov rax,[rdx]
    cmp rax,[acpi20_guid]
    jne .cfg_next
    mov rax,[rdx+8]
    cmp rax,[acpi20_guid+8]
    je .rsdp
.cfg_next:
    add rdx,24
    dec rcx
    jmp .cfg
.rsdp:
    mov rsi,[rdx+16]
    mov rsi,[rsi+24]                    ; XSDT
    mov ecx,[rsi+4]
    sub ecx,36
    shr ecx,3
    lea rdx,[rsi+36]
.sdt:
    test ecx,ecx
    jz .none
    mov rax,[rdx]
    cmp dword [rax],'FACP'
    je .fadt
    add rdx,8
    dec ecx
    jmp .sdt
.fadt:
    mov ecx,[rax+76]                    ; PM_TMR_BLK
    test ecx,ecx
    jnz .port
    cmp dword [rax+4],220
    jb .none
    cmp byte [rax+208],1                ; X_PM_TMR_BLK in system I/O space
    jne .none
    mov ecx,[rax+212]
.port:
    mov [timer_port],cx
    say k_pmt
    movzx eax,word [timer_port]
    mov ecx,4
    call print_hex
    call nl
    ret
.none:
    say k_no_pmt
    ret

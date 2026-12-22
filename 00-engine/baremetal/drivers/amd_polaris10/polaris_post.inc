; ============================================================================
; polaris_post.inc - POST every RX 580 the firmware left cold (boot services)
;
; Board firmware runs the AMD GOP only on the boot VGA card; on any other
; Polaris card the GOP's DriverBinding.Start returns EFI_UNSUPPORTED (with or
; without a monitor), so its memory stays untrained (CONFIG_MEMSIZE = 0).
; Before ExitBootServices the loader walks every PciIo handle of a supported
; Polaris SKU (pci_ids.inc: 1002:67DF/6FDF/67C4/67C7) and, for each card with
; CONFIG_MEMSIZE = 0, runs the VBIOS's own ASIC_Init table through the
; AtomBIOS interpreter (polaris_atom.inc), as Linux does:
;   1. a dry run (no register access; its hash / op / write counts can be
;      checked against tools/atombios.py),
;   2. the real run on the card's registers, only when the dry run ended
;      cleanly (no abort, no unknown opcode or table).
; Each card logs one line; every step also lands in the non-volatile
; variable LlmPost, readable from Linux if the machine hangs.
; ============================================================================

%define EFI_BS_HANDLE_PROTOCOL      152
%define EFI_BS_LOCATE_HANDLE_BUFFER 312
%define PCIIO_PCI_READ              48
%define PCIIO_GET_LOCATION          112
%define PCIIO_ATTRIBUTES            120
%define PCIIO_ROM_SIZE              144
%define PCIIO_ROM_IMAGE             152
%define PCIIO_ATTR_ENABLE           2
%define PCIIO_ATTR_MEM_BM           0x600   ; MEMORY | BUS_MASTER

; pol_trace: append rax (tag in bits 56-63) to the trace and store it in the
; non-volatile variable LlmPost, so a hang can be read back from Linux
; (/sys/firmware/efi/efivars/LlmPost-6c6c6d61-...). Keeps rax.
pol_trace:
    push rax
    push rcx
    mov ecx,[pol_trace_n]
    cmp ecx,30
    jae .full
    push rdx
    lea rdx,[pol_trace_buf]             ; RIP-relative: an index register
    mov [rdx+rcx*8],rax                 ; would make the address absolute
    pop rdx
    inc dword [pol_trace_n]
.full:
    mov rax,[system_table]
    mov rax,[rax+88]                    ; RuntimeServices
    mov rax,[rax+88]                    ; SetVariable
    lea rdi,[k_pol_trace_name]
    lea rsi,[pol_trace_guid]
    mov edx,7                           ; NV | BS | RT
    mov ecx,[pol_trace_n]
    shl ecx,3
    lea r8,[pol_trace_buf]
    call efi_call
    pop rcx
    pop rax
    ret

%macro pol_tr 1                         ; trace rax with tag %1
    push rax
    rol rax,8
    mov al,%1
    ror rax,8
    call pol_trace
    pop rax
%endmacro

%macro pol_post_say 1
    lea rdi,[%1]
    call puts
%endmacro

pol_post_all:
    push rbx
    push r12
    push r13
    push r14
    push r15
    ; LlmGpus (same GUID, one dword): how many cards the engine spreads the
    ; model over; unset = the engine decides
    mov qword [pol_gpus_size],4
    mov rax,[system_table]
    mov rax,[rax+88]                    ; RuntimeServices
    mov rax,[rax+72]                    ; GetVariable
    lea rdi,[k_pol_gpus_name]
    lea rsi,[pol_trace_guid]
    xor edx,edx
    lea rcx,[pol_gpus_size]
    lea r8,[pol_gpus_want]
    call efi_call
    test rax,rax
    jz .want_ok
    mov dword [pol_gpus_want],0
.want_ok:
    mov edi,2                           ; ByProtocol
    lea rsi,[pol_pciio_guid]
    xor edx,edx
    lea rcx,[pol_h_count]
    lea r8,[pol_h_buf]
    mov rax,[bs]
    mov rax,[rax+EFI_BS_LOCATE_HANDLE_BUFFER]
    call efi_call
    test rax,rax
    js .out
    xor r12d,r12d
.h:
    cmp r12,[pol_h_count]
    jae .out
    mov rax,[pol_h_buf]
    mov r13,[rax+r12*8]                 ; handle
    mov rdi,r13
    lea rsi,[pol_pciio_guid]
    lea rdx,[pol_pciio]
    mov rax,[bs]
    mov rax,[rax+EFI_BS_HANDLE_PROTOCOL]
    call efi_call
    test rax,rax
    js .next
    mov r14,[pol_pciio]
    mov edx,0                           ; config offset 0: device/vendor
    call .cfg32
    lea rdx,[pol_post_ids]
.sku:
    cmp dword [rdx],0
    je .next
    cmp eax,[rdx]
    je .sku_ok
    add rdx,4
    jmp .sku
.sku_ok:
    mov rdi,r14
    lea rsi,[pol_post_loc]
    lea rdx,[pol_post_loc+8]
    lea rcx,[pol_post_loc+16]
    lea r8,[pol_post_loc+24]
    mov rax,[r14+PCIIO_GET_LOCATION]
    call efi_call
    pol_post_say k_pol_post_bus
    mov rax,[pol_post_loc+8]
    call hex
    call .rom_hash                      ; DPM captures name the VBIOS they came from
    mov rdi,r14                         ; decode memory + bus master
    mov esi,PCIIO_ATTR_ENABLE
    mov edx,PCIIO_ATTR_MEM_BM
    xor ecx,ecx
    mov rax,[r14+PCIIO_ATTRIBUTES]
    call efi_call
    mov edx,0x24                        ; BAR5: register window
    call .cfg32
    and eax,0xfffffff0
    mov r15,rax
    pol_post_say k_pol_post_before
    call .memsize
    call hex
    call .memsize
    test eax,eax
    jnz .line_end                       ; memory trained: POSTed already
    test r15,r15
    jz .line_end
    mov rax,[pol_post_loc+8]
    pol_tr 0x01                         ; card to POST: bus
    mov rsi,[r14+PCIIO_ROM_IMAGE]
    mov rcx,[r14+PCIIO_ROM_SIZE]
    mov rdx,r15
    test rsi,rsi
    jz .no_rom
    call atom_load
    test eax,eax
    jz .no_rom
    ; dry run: must match tools/atombios.py
    mov al,1
    call atom_asic_init
    pol_tr 0x02
    mov [pol_post_dry_res],eax
    pol_post_say k_pol_post_dry
    call hex
    call .counts
    cmp dword [pol_post_dry_res],0
    je .dry_ok
    pol_post_say k_pol_post_dryfail    ; nothing was written: leave the card cold
    jmp .line_end
.dry_ok:
    ; the real thing
    mov eax,[atom_hash]
    pol_tr 0x03                         ; dry hash, real run starts
    xor eax,eax
    call atom_asic_init
    pol_tr 0x04
    pol_post_say k_pol_post_real
    call hex
    call .counts
    mov eax,[atom_nwrite]
    pol_tr 0x05
    mov eax,[atom_abort_ptr]
    shl rax,32
    or eax,[atom_abort_base]
    pol_tr 0x06
    pol_post_say k_pol_post_after
    call .memsize
    call hex
    pol_tr 0x07                         ; memsize after
    jmp .line_end
.no_rom:
    pol_post_say k_pol_post_norom
.line_end:
    call nl
.next:
    inc r12
    jmp .h
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; " ops= reads= writes= far= calls= hash=" of the last run
.counts:
    pol_post_say k_pol_post_ops
    mov eax,[atom_nops]
    call hex
    pol_post_say k_pol_post_rd
    mov eax,[atom_nread]
    call hex
    pol_post_say k_pol_post_wr
    mov eax,[atom_nwrite]
    call hex
    pol_post_say k_pol_post_far
    mov eax,[atom_nfar]
    call hex
    pol_post_say k_pol_post_calls
    mov eax,[atom_ncalls]
    call hex
    pol_post_say k_pol_post_hash
    mov eax,[atom_hash]
    call hex
    ret

; FNV-1a over the VBIOS identity strings (as amdgpu's atom_get_vbios_pn
; finds them: [0x2f] strings from u16 [0x6e]: AMD part number, chip, bus,
; memory), terminators included. The part number names the board model and
; VBIOS release; the legacy POST patches other bytes of the boot card's
; image, never these. Kept per PCI address in pol_rom_ids and printed.
.rom_hash:
    mov rsi,[r14+PCIIO_ROM_IMAGE]
    test rsi,rsi
    jz .rh_out
    mov r8,[r14+PCIIO_ROM_SIZE]
    cmp r8,0x100
    jb .rh_out
    cmp word [rsi],0xaa55
    jne .rh_out
    movzx r9d,byte [rsi+0x2f]           ; strings
    movzx ecx,word [rsi+0x6e]           ; first string
    mov eax,0x811c9dc5
.rh_b:
    test r9d,r9d
    jz .rh_done
    cmp rcx,r8
    jae .rh_done
    movzx edx,byte [rsi+rcx]
    xor eax,edx
    imul eax,eax,16777619
    inc rcx
    test edx,edx
    jnz .rh_b
    dec r9d
    jmp .rh_b
.rh_done:
    mov ecx,[pol_rom_n]
    cmp ecx,POL_MAX_DEV
    jae .rh_print
    lea rdx,[pol_rom_ids]
    mov r8d,[pol_post_loc+8]            ; bus
    shl r8d,8
    mov r9d,[pol_post_loc+16]           ; device
    shl r9d,3
    or r9d,[pol_post_loc+24]            ; function
    or r8d,r9d
    mov [rdx+rcx*8],r8d
    mov [rdx+rcx*8+4],eax
    inc dword [pol_rom_n]
.rh_print:
    push rax
    pol_post_say k_pol_post_rom
    pop rax
    call hex
.rh_out:
    ret

; config dword at edx (r14 = PciIo) -> eax
.cfg32:
    mov dword [pol_post_tmp],0
    mov rdi,r14
    mov esi,2                           ; Uint32
    mov ecx,1
    lea r8,[pol_post_tmp]
    mov rax,[r14+PCIIO_PCI_READ]
    call efi_call
    mov eax,[pol_post_tmp]
    ret

; CONFIG_MEMSIZE (MiB) through BAR5 (r15) -> rax; 0xdead if no BAR
.memsize:
    mov eax,0xdead
    test r15,r15
    jz .ms_ret
    mov eax,[r15+mmCONFIG_MEMSIZE*4]
.ms_ret:
    ret

%include "drivers/amd_polaris10/polaris_atom.inc"

; ============================================================================
; drivers/amd_polaris10/polaris_disk.inc - the model streamed from a SATA disk
;
; A model bigger than host RAM stays a plain file on the Linux filesystem.
; tools/model_disk_map.py records where it lies on the physical disk and
; writes \EFI\llmasm\QWEN35.MAP: the GPT disk GUID, the file's extents as
; disk LBAs (each with a hash of its first sector) and a copy of the GGUF
; header (metadata, tokenizer, tensor index).
;
; Before ExitBootServices pol_disk_load_map reads that file: the engine
; parses the header copy as if it were the whole GGUF (q35_gguf_size is the
; real file size). After ExitBootServices the firmware's disk driver is gone,
; so pol_disk_open drives the AHCI controller itself: it finds the SATA port
; whose disk has the map's GPT GUID, checks every extent's first sector and
; then the engine reads tensor data through pol_disk_read (ENV_DISK_READ)
; into a 16 MiB buffer (ENV_DISK_BUF) and uploads it to each card.
;
; One command at a time on slot 0, READ DMA EXT, polled: the disk is read
; once, at load.
; ============================================================================

PLE_NCQ_MAX     equ 16                  ; PLE rows per NCQ batch
PLE_NCQ_BYTES   equ 4096 + PLE_NCQ_MAX * 1024 + 4096
DISK_MAX_SECT   equ 32768               ; 16 MiB per command: 4 PRDT entries of 4 MiB
GGUF_MIN_HDR    equ 24                  ; magic, version, tensor and KV counts
DISK_BUF_BYTES  equ (16 << 20) + 8192   ; ENV_DISK_BUF: 16 MiB plus sector alignment
; pol_disk_dma page: command list, received FIS, command table, one sector
DISK_CLB        equ 0
DISK_FB         equ 1024
DISK_CT         equ 2048
DISK_SECT       equ 3584

AHCI_GHC        equ 0x04
AHCI_PI         equ 0x0c
AHCI_CAP        equ 0x00
PX_CLB          equ 0x00
PX_FB           equ 0x08
PX_IS           equ 0x10
PX_IE           equ 0x14
PX_CMD          equ 0x18
PX_TFD          equ 0x20
PX_SIG          equ 0x24
PX_SSTS         equ 0x28
PX_SERR         equ 0x30
PX_CI           equ 0x38

; ----------------------------------------------------------------------------
; pol_disk_load_map - before ExitBootServices. CF set: no map on the ESP
; (the caller loads QWEN35.GGUF instead). With a map, q35_gguf_pa/size
; describe the header copy and the file size; q35_gguf_pa stays 0 when the
; map is bad.
; ----------------------------------------------------------------------------
pol_disk_load_map:
    lea rdx,[k_pol_disk_path]
    call pol_disk_map_file
    jnc .open
    ret
.open:
    test rax,rax
    jz .none
    mov [pol_disk_map],rax
    mov [pol_disk_map_size],rdx
    mov rsi,rax
    mov rax,[rsi+48]
    add rax,rsi
    mov [q35_gguf_pa],rax
    mov rax,[rsi+8]
    mov [q35_gguf_size],rax
    ; the read buffer and the AHCI command page
    mov edx,(DISK_BUF_BYTES + 4095) / 4096
    xor edi,edi
    mov esi,2
    lea rcx,[pol_disk_buf]
    boot_call 40
    checked
    mov rdi,[pol_disk_buf]
    mov esi,DISK_BUF_BYTES
    call pol_q35_clear_of_arena
    jc .overlap
    mov edx,1
    xor edi,edi
    mov esi,2
    lea rcx,[pol_disk_dma]
    boot_call 40
    checked
    mov rdi,[pol_disk_dma]
    mov esi,4096
    call pol_q35_clear_of_arena
    jc .overlap
    ; NCQ PLE batches: 16 command tables and 16 row buffers of their own
    mov edx,PLE_NCQ_BYTES / 4096
    xor edi,edi
    mov esi,2
    lea rcx,[pol_ncq_buf]
    boot_call 40
    checked
    mov rdi,[pol_ncq_buf]
    mov esi,PLE_NCQ_BYTES
    call pol_q35_clear_of_arena
    jc .overlap
    say k_pol_disk_model
    mov rsi,[pol_disk_map]
    mov rax,[rsi+8]
    shr rax,20
    call print_dec
    say k_q35_mib
    say k_pol_disk_hdr
    mov rsi,[pol_disk_map]
    mov rax,[rsi+16]
    shr rax,10
    call print_dec
    say k_pol_disk_ext
    mov rsi,[pol_disk_map]
    mov eax,[rsi+24]
    call print_dec
    call nl
    clc
    ret
.overlap:
    say k_pol_q35_overlap
.none:
    mov qword [q35_gguf_pa],0
    mov qword [pol_disk_map],0
    clc
    ret

; ----------------------------------------------------------------------------
; pol_disk_load_ple_map - before ExitBootServices, after pol_disk_load_map:
; \EFI\llmasm\PLE.MAP maps the PLE N-gram table shard (Qwen4) on the same
; disk. The engine gathers its rows from the disk per token. Sets pol_ple_map
; or leaves it 0.
; ----------------------------------------------------------------------------
pol_disk_load_ple_map:
    mov qword [pol_ple_map],0
    cmp qword [pol_disk_map],0
    je .out
    lea rdx,[k_pol_ple_path]
    call pol_disk_map_file
    jc .out
    test rax,rax
    jz .out
    mov rsi,[pol_disk_map]
    mov rcx,[rsi+32]
    cmp rcx,[rax+32]
    jne .other
    mov rcx,[rsi+40]
    cmp rcx,[rax+40]
    jne .other
    mov [pol_ple_map],rax
    say k_pol_ple_model
    mov rsi,[pol_ple_map]
    mov rax,[rsi+8]
    shr rax,20
    call print_dec
    say k_q35_mib
    say k_pol_ple_ext
    mov rsi,[pol_ple_map]
    mov eax,[rsi+24]
    call print_dec
    call nl
.out:
    ret
.other:
    say k_pol_ple_other
    call nl
    ret

; rdx = ESP path -> CF set: no such file; otherwise rax = the map in boot
; memory (0: bad, already reported), rdx = its size
pol_disk_map_file:
    push rbx
    push r12
    mov rdi,[volume]
    lea rsi,[file_handle]
    mov ecx,1                           ; EFI_FILE_MODE_READ
    xor r8d,r8d
    mov rax,[rdi+8]                     ; Open
    call efi_call
    test rax,rax
    jns .open
    pop r12
    pop rbx
    stc
    ret
.open:
    mov qword [io_len],512
    mov rdi,[file_handle]
    lea rsi,[file_info_guid]
    lea rdx,[io_len]
    lea rcx,[file_info]
    mov rax,[rdi+64]                    ; GetInfo
    call efi_call
    checked
    mov rbx,[file_info+8]
    cmp rbx,64                          ; the map header
    jb .short
    say k_pol_disk_loading
    mov rdx,rbx
    add rdx,4095
    shr rdx,12
    xor edi,edi                         ; AllocateAnyPages
    mov esi,2                           ; EfiLoaderData
    lea rcx,[pol_map_tmp]
    boot_call 40
    checked
    mov r12,[pol_map_tmp]
    mov rdi,r12
    mov rsi,rbx
    call pol_q35_clear_of_arena
    jc .overlap
    mov rdi,r12
    mov rsi,rbx
    call pol_q35_read_file
    ; header, extents and the GGUF header copy must all be inside the file
    mov rsi,r12
    mov rax,'LLMDMAP1'
    cmp [rsi],rax
    jne .bad
    cmp dword [rsi+28],512
    jne .bad
    mov eax,[rsi+24]
    test eax,eax
    jz .bad
    shl rax,5
    add rax,64
    cmp rax,[rsi+48]
    ja .bad
    mov rax,[rsi+48]
    add rax,[rsi+16]
    jc .bad
    cmp rax,rbx
    ja .bad
    mov rax,[rsi+16]
    cmp rax,[rsi+8]
    ja .bad
    cmp rax,GGUF_MIN_HDR                ; the header copy holds a GGUF header
    jb .bad
    mov rax,[rsi+48]
    cmp dword [rsi+rax],0x46554747      ; "GGUF"
    jne .bad
    mov rax,r12
    mov rdx,rbx
    jmp .out
.short:
    mov rdi,[file_handle]
    mov rax,[rdi+16]                    ; Close
    call efi_call
.bad:
    say k_pol_disk_bad
    jmp .zero
.overlap:
    say k_pol_q35_overlap
.zero:
    xor eax,eax
    xor edx,edx
.out:
    pop r12
    pop rbx
    clc
    ret

; ----------------------------------------------------------------------------
; pol_disk_open - after ExitBootServices: find the disk the map names and
; check the map against it -> eax = 1 ready
; ----------------------------------------------------------------------------
pol_disk_open:
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea r12,[pci_list]
    mov r13d,[pci_count]
.find:
    test r13d,r13d
    jz .noctl
    movzx eax,byte [r12+1]              ; bus
    shl eax,20
    movzx ecx,byte [r12]                ; device << 3 | function
    shl ecx,12
    or eax,ecx
    mov rsi,[mcfg]
    mov rbx,[rsi+44]
    add rbx,rax
    mov eax,[rbx+8]
    shr eax,8
    cmp eax,0x010601                    ; SATA, AHCI 1.0
    je .ctl
    add r12,64
    dec r13d
    jmp .find
.ctl:
    or word [rbx+4],6                   ; memory space, bus master
    mov r14d,[rbx+0x24]                 ; ABAR (BAR5)
    and r14d,-16
    jz .noctl
    mov [pol_ahci_abar],r14
    ; the firmware may not have reported this BAR's size: map its 8 KiB UC
    push rbx
    mov rdi,r14
    and rdi,-4096
    mov rsi,rdi
    mov r8d,2
    mov r9d,UC_BITS
    call map_pages
    mov rax,cr3
    mov cr3,rax
    pop rbx
    or dword [r14+AHCI_GHC],1 << 31     ; AHCI mode
    mov rax,[pol_disk_buf]
    or rax,[pol_disk_dma]
    shr rax,32
    jz .addr_ok
    test dword [r14+AHCI_CAP],1 << 31   ; 64-bit DMA
    jz .noctl
.addr_ok:
    mov r15d,[r14+AHCI_PI]
    xor ebx,ebx
.port:
    cmp ebx,32
    jae .nodisk
    bt r15d,ebx
    jnc .next
    mov r13,rbx
    shl r13,7
    lea r13,[r14+r13+0x100]
    mov eax,[r13+PX_SSTS]
    and eax,15
    cmp eax,3                           ; device present, link up
    jne .next
    cmp dword [r13+PX_SIG],0x101        ; ATA disk
    jne .next
    mov [pol_ahci_port],r13
    call pol_ahci_port_start
    test eax,eax
    jz .next_stop
    mov rdi,[pol_disk_dma]
    add rdi,DISK_SECT
    mov esi,1                           ; GPT header
    mov edx,1
    call pol_ahci_read
    test eax,eax
    jz .next_stop
    mov rsi,[pol_disk_dma]
    add rsi,DISK_SECT
    mov rdi,[pol_disk_map]
    mov rax,'EFI PART'
    cmp [rsi],rax
    jne .next_stop
    mov rax,[rsi+56]
    cmp rax,[rdi+32]
    jne .next_stop
    mov rax,[rsi+64]
    cmp rax,[rdi+40]
    je .found
.next_stop:
    call pol_ahci_port_stop
.next:
    inc ebx
    jmp .port
.found:
    mov [pol_ahci_portno],ebx
    mov r12,[pol_disk_map]
    call pol_disk_verify
    test eax,eax
    jz .fail
    say k_pol_disk_ok
    mov eax,[pol_ahci_portno]
    call print_dec
    say k_pol_disk_ok2
    mov rsi,[pol_disk_map]
    mov eax,[rsi+24]
    call print_dec
    say k_pol_disk_ok3
    call nl
    cmp qword [pol_ple_map],0
    je .ready
    mov r12,[pol_ple_map]
    call pol_disk_verify
    test eax,eax
    jz .no_ple
    say k_pol_ple_ok
    mov rsi,[pol_ple_map]
    mov eax,[rsi+24]
    call print_dec
    say k_pol_disk_ok3
    call nl
    jmp .ready
.no_ple:
    mov qword [pol_ple_map],0           ; run without the PLE table
.ready:
    ; NCQ for the PLE rows only if the HBA and the disk both have it
    mov rax,[pol_ahci_abar]
    test dword [rax+AHCI_CAP],1 << 30   ; SNCQ
    jz .ncq_no
    mov byte [pol_ahci_op],0xec         ; IDENTIFY DEVICE
    mov rdi,[pol_disk_dma]
    add rdi,DISK_SECT
    xor esi,esi
    mov edx,1
    call pol_ahci_cmd
    test eax,eax
    jz .ncq_no
    mov rsi,[pol_disk_dma]
    test word [rsi+DISK_SECT+76*2],1 << 8
    jz .ncq_no
    movzx eax,word [rsi+DISK_SECT+75*2]
    and eax,31
    inc eax
    cmp eax,PLE_NCQ_MAX
    jb .ncq_no                          ; queue too short for 16 rows
    push rax
    say k_pol_ncq_yes
    pop rax
    call print_dec
    call nl
    jmp .ncq_done
.ncq_no:
    mov byte [pol_ncq_off],1
    say k_pol_ncq_none
    call nl
.ncq_done:
    mov eax,1
    jmp .out
.noctl:
    say k_pol_disk_noctl
    call nl
    jmp .fail
.nodisk:
    say k_pol_disk_nodisk
    call nl
.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; r12 = map: every extent's first sector must still be what the map
; recorded -> eax = 1
pol_disk_verify:
    push r13
    push r15
    mov r13d,[r12+24]
    lea r15,[r12+64]
.verify:
    mov rdi,[pol_disk_dma]
    add rdi,DISK_SECT
    mov rsi,[r15+8]
    mov edx,1
    call pol_ahci_read
    test eax,eax
    jz .fail
    mov rsi,[pol_disk_dma]
    add rsi,DISK_SECT
    mov rax,0xcbf29ce484222325
    mov r8,0x100000001b3
    mov ecx,512
.hash:
    movzx edx,byte [rsi]
    xor rax,rdx
    imul rax,r8
    inc rsi
    dec ecx
    jnz .hash
    cmp rax,[r15+24]
    jne .moved
    add r15,32
    dec r13d
    jnz .verify
    mov eax,1
    jmp .out
.moved:
    say k_pol_disk_moved
    mov rax,[r15]
    call print_dec
    say k_pol_disk_moved2
    call nl
.fail:
    xor eax,eax
.out:
    pop r15
    pop r13
    ret

; edi = register address, esi = mask, edx = wanted value, ecx = ms -> CF timeout
pol_ahci_wait:
    push rbx
    push r12
    mov r12d,ecx
    call net_now_ms
    mov rbx,rax
.poll:
    mov eax,[rdi]
    and eax,esi
    cmp eax,edx
    je .ok
    pause
    call net_now_ms
    sub rax,rbx
    cmp rax,r12
    jb .poll
    pop r12
    pop rbx
    stc
    ret
.ok:
    pop r12
    pop rbx
    clc
    ret

; r13 = port registers: stop the port (the firmware's command list lived in
; boot-services memory) and give it ours -> eax = 1 running
pol_ahci_port_start:
    call pol_ahci_port_stop
    jc .fail
    mov rdi,[pol_disk_dma]
    xor eax,eax
    mov ecx,DISK_SECT / 8
    rep stosq
    mov rax,[pol_disk_dma]
    mov [r13+PX_CLB],eax
    shr rax,32
    mov [r13+PX_CLB+4],eax
    mov rax,[pol_disk_dma]
    add rax,DISK_FB
    mov [r13+PX_FB],eax
    shr rax,32
    mov [r13+PX_FB+4],eax
    mov dword [r13+PX_IE],0
    mov dword [r13+PX_SERR],-1
    mov dword [r13+PX_IS],-1
    or dword [r13+PX_CMD],1 << 4        ; FRE
    lea rdi,[r13+PX_TFD]
    mov esi,0x88                        ; BSY, DRQ
    xor edx,edx
    mov ecx,1000
    call pol_ahci_wait
    jc .fail
    or dword [r13+PX_CMD],1 | 6         ; ST, spin-up, power-on
    mov eax,1
    ret
.fail:
    xor eax,eax
    ret

; r13 = port registers -> CF timeout
pol_ahci_port_stop:
    and dword [r13+PX_CMD],~1           ; ST
    lea rdi,[r13+PX_CMD]
    mov esi,1 << 15                     ; CR
    xor edx,edx
    mov ecx,500
    call pol_ahci_wait
    jc .out
    and dword [r13+PX_CMD],~(1 << 4)    ; FRE
    lea rdi,[r13+PX_CMD]
    mov esi,1 << 14                     ; FR
    xor edx,edx
    mov ecx,500
    call pol_ahci_wait
.out:
    ret

; pol_ahci_read(rdi = destination, rsi = LBA, edx = sectors 1..DISK_MAX_SECT)
;   -> eax = 1 done
pol_ahci_read:
    mov byte [pol_ahci_op],0x25         ; READ DMA EXT
; the same for any non-queued data-in command (IDENTIFY, READ LOG EXT)
pol_ahci_cmd:
    push rbx
    push r12
    mov r8,[pol_disk_dma]
    lea r9,[r8+DISK_CT]
    movzx eax,byte [pol_ahci_op]
    shl eax,16
    or eax,0x8027                       ; H2D register FIS, command
    mov [r9],eax
    mov eax,esi
    and eax,0xffffff
    or eax,0x40000000                   ; LBA mode
    mov [r9+4],eax
    mov rax,rsi
    shr rax,24
    and eax,0xffffff
    mov [r9+8],eax
    mov eax,edx
    and eax,0xffff                      ; 65536 would be 0
    mov [r9+12],eax
    mov dword [r9+16],0
    mov ecx,edx
    shl rcx,9
    mov r10,rdi
    xor r11d,r11d
.prd:
    mov rax,rcx
    mov ebx,0x400000
    cmp rax,rbx
    cmova rax,rbx
    lea rbx,[r11*8]
    lea rbx,[r9+0x80+rbx*2]
    mov [rbx],r10
    mov dword [rbx+8],0
    lea edx,[eax-1]
    mov [rbx+12],edx
    add r10,rax
    inc r11d
    sub rcx,rax
    jnz .prd
    mov eax,r11d
    shl eax,16
    or eax,5                            ; 5-dword FIS, read
    mov [r8],eax
    mov dword [r8+4],0
    mov [r8+8],r9
    mov qword [r8+16],0
    mov qword [r8+24],0
    mfence
    mov rbx,[pol_ahci_port]
    mov dword [rbx+PX_IS],-1
    mov dword [rbx+PX_CI],1
    call net_now_ms
    mov r12,rax
.poll:
    test dword [rbx+PX_IS],1 << 30      ; task file error
    jnz .err
    test dword [rbx+PX_CI],1
    jz .done
    pause
    call net_now_ms
    sub rax,r12
    cmp rax,5000
    jb .poll
.err:
    say k_pol_disk_err
    mov eax,[rbx+PX_TFD]
    call hex
    say k_pol_disk_err_is
    mov eax,[rbx+PX_IS]
    call hex
    call nl
    xor eax,eax
    jmp .out
.done:
    test dword [rbx+PX_TFD],1
    jnz .err
    mov eax,1
.out:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; pol_disk_read(rdi = buffer, rsi = file offset, rdx = bytes) - ENV_DISK_READ
;   -> rax = address of the byte at that file offset inside the buffer (the
;   read starts at the sector holding it), 0 on a disk error. The buffer
;   takes bytes + 1024.
; ----------------------------------------------------------------------------
pol_disk_read:
    mov rax,[pol_disk_map]
    jmp pol_map_read

; pol_ple_read(rdi, rsi, rdx) - ENV_PLE_READ: the same from the PLE shard
pol_ple_read:
    mov rax,[pol_ple_map]

pol_map_read:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rdi
    mov r12,rdi
    mov rbp,rsi
    and ebp,511
    mov r13,rsi
    and r13,-512
    lea r14,[rsi+rdx+511]
    and r14,-512
    mov r15,rax
.next:
    cmp r13,r14
    jae .ok
    mov ecx,[r15+24]
    lea rbx,[r15+64]
.find:
    test ecx,ecx
    jz .err
    mov rax,r13
    sub rax,[rbx]
    jb .find_next
    mov r8,[rbx+16]
    shl r8,9
    cmp rax,r8
    jb .hit
.find_next:
    add rbx,32
    dec ecx
    jmp .find
.hit:
    shr rax,9                           ; sectors into the extent
    mov rsi,[rbx+8]
    add rsi,rax
    mov rdx,[rbx+16]
    sub rdx,rax
    mov rax,r14
    sub rax,r13
    shr rax,9
    cmp rdx,rax
    cmova rdx,rax
    mov eax,DISK_MAX_SECT
    cmp rdx,rax
    cmova rdx,rax
    mov rdi,r12
    mov rbx,rdx
    call pol_ahci_read
    test eax,eax
    jz .err
    shl rbx,9
    add r12,rbx
    add r13,rbx
    jmp .next
.ok:
    pop rax
    add rax,rbp
    jmp .out
.err:
    pop rax
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; pol_ple_read_multi(rdi = buffer, rsi = n file offsets (qwords, PLE shard),
;   edx = n (1..16), ecx = bytes per row (<= 512)) - ENV_PLE_READ_MULTI
;   -> eax = 1 and each offset replaced by its row's address, 0 on failure
;   (no NCQ, a row across extents, a disk error: the caller reads the rows
;   one at a time). One READ FPDMA QUEUED per row, all in flight at once
;   (slot / tag i, command table at buffer + 256 i, the row's one or two
;   sectors at buffer + 4096 + 1024 i).
; ----------------------------------------------------------------------------
pol_ple_read_multi:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    cmp byte [pol_ncq_off],0
    jne .fail
    cmp edx,PLE_NCQ_MAX
    ja .fail
    mov rdi,[pol_ncq_buf]               ; not the caller's buffer
    test rdi,rdi
    jz .fail
    mov r12,rdi                         ; buffer
    mov r13,rsi                         ; offsets
    mov r14d,edx                        ; n
    mov r15d,ecx                        ; row bytes
    xor ebp,ebp                         ; slot i
    xor r11d,r11d                       ; slot mask
.slot:
    mov rax,[r13+rbp*8]                 ; file offset
    mov r8,rax
    and r8,-512                         ; first sector's byte offset
    mov r9d,eax
    and r9d,511
    add r9d,r15d
    add r9d,511
    shr r9d,9                           ; sectors: 1 or 2
    ; the extent holding the first sector (both sectors must be in it)
    mov r10,[pol_ple_map]
    mov ecx,[r10+24]
    lea rbx,[r10+64]
.find:
    test ecx,ecx
    mov eax,1
    jz .why
    mov rax,r8
    sub rax,[rbx]
    jb .find_next
    mov rdx,[rbx+16]
    shl rdx,9
    cmp rax,rdx
    jb .hit
.find_next:
    add rbx,32
    dec ecx
    jmp .find
.hit:
    shr rax,9
    mov rdx,[rbx+16]
    sub rdx,rax
    cmp rdx,r9
    jae .fits
    mov eax,2
    jmp .why                            ; the second sector is in the next extent
.fits:
    add rax,[rbx+8]                     ; LBA
    ; command table i: H2D FIS READ FPDMA QUEUED, one PRD
    mov rdi,rbp
    shl rdi,8
    add rdi,r12
    mov edx,r9d
    shl edx,24                          ; features 7:0 = sector count
    or edx,0x00608027
    mov [rdi],edx
    mov edx,eax
    and edx,0xffffff
    or edx,0x40000000                   ; device: LBA mode
    mov [rdi+4],edx
    mov rdx,rax
    shr rdx,24
    and edx,0xffffff                    ; features 15:8 = 0
    mov [rdi+8],edx
    mov edx,ebp
    shl edx,3                           ; count 7:0 = tag << 3
    mov [rdi+12],edx
    mov dword [rdi+16],0
    mov rdx,rbp
    shl rdx,10
    lea rdx,[r12+rdx+4096]              ; destination
    mov [rdi+0x80],rdx
    mov dword [rdi+0x88],0
    mov edx,r9d
    shl edx,9
    dec edx
    mov [rdi+0x8c],edx
    ; command header i
    mov rdx,[pol_disk_dma]
    mov rcx,rbp
    shl rcx,5
    add rdx,rcx
    mov dword [rdx],(1 << 16) | 5       ; one PRD, 5-dword FIS, read
    mov dword [rdx+4],0
    mov [rdx+8],rdi
    mov qword [rdx+16],0
    mov qword [rdx+24],0
    bts r11d,ebp
    inc ebp
    cmp ebp,r14d
    jb .slot
    mov r15d,r11d                       ; slot mask (net_now_ms may take r11)
%ifdef POL_NCQ_TRACE
    say k_ncq_t_start
%endif
    mfence
    mov rbx,[pol_ahci_port]
    mov dword [rbx+PX_IS],-1
    mov [rbx+0x34],r15d                 ; PxSACT
    mov [rbx+PX_CI],r15d
    call net_now_ms
    mov rbp,rax
.poll:
    test dword [rbx+PX_IS],1 << 30      ; task file error
    jnz .err
    test [rbx+0x34],r15d
    jz .done
    pause
    call net_now_ms
    sub rax,rbp
    cmp rax,2000
    jb .poll
%ifdef POL_NCQ_TRACE
    say k_ncq_t_tmo
%endif
.err:
%ifdef POL_NCQ_TRACE
    say k_ncq_t_err
%endif
    ; leave NCQ: restart the port and read the NCQ error log (page 10h),
    ; which the disk needs before it takes another command; the rows come
    ; one at a time from now on
    mov byte [pol_ncq_off],1
    say k_pol_ncq_err
    mov eax,[rbx+PX_TFD]
    call hex
    say k_pol_ncq_is
    mov eax,[rbx+PX_IS]
    call hex
    say k_pol_ncq_serr
    mov eax,[rbx+PX_SERR]
    call hex
    say k_pol_ncq_sact
    mov eax,[rbx+0x34]
    call hex
    call nl
    push r13
    mov r13,rbx
    call pol_ahci_port_start
    pop r13
    mov byte [pol_ahci_op],0x2f         ; READ LOG EXT
    mov rdi,[pol_disk_dma]
    add rdi,DISK_SECT
    mov esi,0x10                        ; log address 10h: NCQ command error
    mov edx,1
    call pol_ahci_cmd
    mov eax,2                           ; a disk error, not a refusal
    jmp .out
.done:
%ifdef POL_NCQ_TRACE
    say k_ncq_t_done
%endif
    ; row i at buffer + 4096 + 1024 i + offset % 512
    xor ecx,ecx
.res:
    mov rax,[r13+rcx*8]
    and eax,511
    mov rdx,rcx
    shl rdx,10
    lea rax,[r12+rdx+4096]
    mov rdx,[r13+rcx*8]
    and edx,511
    add rax,rdx
    mov [r13+rcx*8],rax
    inc ecx
    cmp ecx,r14d
    jb .res
    mov eax,1
    jmp .out
.why:
    cmp byte [pol_ncq_why],4
    jae .fail
    inc byte [pol_ncq_why]
    push rax
    say k_pol_ncq_fb
    pop rax
    call hex
    say k_pol_ncq_off
    mov rax,r8
    call hex
    call nl
.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

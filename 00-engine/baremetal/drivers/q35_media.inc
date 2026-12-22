; ============================================================================
; drivers/q35_media.inc - models packed onto the raw boot medium
; (qwen35/pack_usb.sh, qwen35/pack_iso.sh), read before ExitBootServices
; ============================================================================

%define Q35_SUPER_OFF       0x06800000          ; 104 MiB fixed superblock offset in ISO/USB
%define Q35_READ_CHUNK      (2 * 1024 * 1024)   ; 2 MiB BlockIO chunks (safe for real UEFI USB xHCI)

; ----------------------------------------------------------------------------
; q35_pick_model() -> rcx = the chosen model's {gguf_size, gguf_off, ple_size, ple_off}
; in q35_sb_buf. Media with several models (pack_usb.sh --add) carry a table:
;   +64 "ASMLMENU", +72 u32 count, +128 entries of 128 bytes (the four qwords, name[96]).
; With two or more it lists them and waits for a digit on the firmware keyboard or the
; serial port; Enter, or Q35_MENU_SECS without a key, starts the first. Any other key
; stops the countdown. Boot services are still up here. Preserves r12-r15.
; ----------------------------------------------------------------------------
%define Q35_MENU_SECS       10
%define Q35_MENU_MAX        9                   ; keys 1-9
q35_pick_model:
    lea rcx,[q35_sb_buf+8]
    mov rax,'ASMLMENU'
    cmp [q35_sb_buf+64],rax
    jne .ret
    mov eax,[q35_sb_buf+72]
    cmp eax,2
    jb .ret
    push rbx
    push rbp
    push r15
    mov ebp,Q35_MENU_MAX
    cmp eax,ebp
    cmova eax,ebp
    mov ebp,eax                         ; ebp = models offered
    ; Drop keys typed earlier (the Enter that picked this drive in the firmware's
    ; boot menu) before printing the menu so a choice pressed during output survives.
    mov rax,[system_table]
    mov rdi,[rax+48]
    test rdi,rdi
    jz .drain_ser
    xor esi,esi
    mov rax,[rdi]                       ; ConIn->Reset(This, FALSE)
    call efi_call
.drain_ser:
    cmp byte [serial_present],0
    je .show_menu
    mov ecx,64
.drain_ser_lp:
    mov dx,0x3fd
    in al,dx
    cmp al,0xff
    je .show_menu
    test al,1
    jz .show_menu
    mov dx,0x3f8
    in al,dx
    dec ecx
    jnz .drain_ser_lp
.show_menu:
    say k_q35_menu_head
    xor ebx,ebx
.list:
    mov al,' '
    call emit
    lea eax,[rbx+'1']
    call emit
    mov al,'.'
    call emit
    mov al,' '
    call emit
    call .name
    call nl
    inc ebx
    cmp ebx,ebp
    jb .list
    say k_q35_menu_ask
    mov r15d,Q35_MENU_SECS*20           ; 50 ms polls
.poll:
    cmp byte [serial_present],0
    je .conin
    mov dx,0x3fd
    in al,dx
    cmp al,0xff
    je .conin
    test al,1
    jz .conin
    mov dx,0x3f8
    in al,dx
    movzx eax,al
    jmp .key
.conin:
    mov rax,[system_table]
    mov rdi,[rax+48]                    ; ConIn (EFI_SIMPLE_TEXT_INPUT_PROTOCOL)
    test rdi,rdi
    jz .tick
    lea rsi,[q35_menu_key]              ; EFI_INPUT_KEY { u16 ScanCode, u16 UnicodeChar }
    mov rax,[rdi+8]                     ; ReadKeyStroke
    call efi_call
    test rax,rax
    jnz .tick                           ; EFI_NOT_READY
    movzx eax,word [q35_menu_key+2]
.key:
    xor ebx,ebx
    cmp eax,13
    je .chosen
    cmp eax,10
    je .chosen
    cmp eax,127
    ja .other_key
    sub eax,'1'
    cmp eax,ebp
    jae .other_key
    mov ebx,eax
    jmp .chosen
.other_key:
    mov r15d,-1                         ; some other key: wait for a choice, no countdown
.tick:
    mov edi,50000                       ; microseconds
    boot_call 248                       ; Stall
    cmp r15d,0
    jl .poll
    dec r15d
    jnz .poll
    xor ebx,ebx
.chosen:
    say k_q35_menu_go
    call .name
    call nl
    mov ecx,ebx
    shl ecx,7
    lea rax,[q35_sb_buf+128]
    add rcx,rax
    pop r15
    pop rbp
    pop rbx
.ret:
    ret
.name:                                  ; print the name of entry ebx
    mov eax,ebx
    shl eax,7
    lea rdi,[q35_sb_buf+128+32]
    add rdi,rax
    mov byte [rdi+95],0
    jmp puts

; ----------------------------------------------------------------------------
; q35_find_media() -> rcx = the chosen model's {gguf_size, gguf_off, ple_size,
; ple_off}, or 0: no medium has an "ASMLGGUF" superblock at 104 MiB. Sets
; r12-r14 for q35_stream_region. Clobbers rbx.
; ----------------------------------------------------------------------------
q35_find_media:
    mov edi,2                           ; ByProtocol
    lea rsi,[block_io_guid]
    xor edx,edx
    lea rcx,[q35_bio_cnt]
    lea r8,[q35_bio_handles]
    boot_call 312                       ; LocateHandleBuffer
    checked

    xor ebx,ebx
.bio_lp:
    cmp rbx,[q35_bio_cnt]
    jae .none
    mov rax,[q35_bio_handles]
    mov rdi,[rax+rbx*8]
    lea rsi,[block_io_guid]
    lea rdx,[protocol]
    boot_call 152                       ; HandleProtocol
    test rax,rax
    js .bio_next
    mov r12,[protocol]                  ; r12 = EFI_BLOCK_IO_PROTOCOL*
    mov r13,[r12+8]                     ; r13 = EFI_BLOCK_IO_MEDIA*
    cmp byte [r13+5],0                  ; MediaPresent == 0?
    je .bio_next
    cmp byte [r13+6],0                  ; LogicalPartition != 0? (want whole ISO/disk!)
    jne .bio_next
    mov eax,[r13+12]                    ; BlockSize
    test eax,eax
    jz .bio_next
    mov r14d,eax                        ; r14 = BlockSize (e.g. 2048 or 512)
    ; Check total capacity > Q35_SUPER_OFF + 4096
    mov rax,[r13+24]                    ; LastBlock
    inc rax
    mul r14
    mov rcx,Q35_SUPER_OFF + 8192
    cmp rax,rcx
    jb .bio_next

    ; Read 4096 bytes at Q35_SUPER_OFF
    mov rax,Q35_SUPER_OFF
    xor edx,edx
    div r14                             ; rax = LBA
    mov rdi,r12                         ; This
    mov esi,[r13+0]                     ; MediaId
    mov rdx,rax                         ; LBA
    mov ecx,4096                        ; BufferSize
    lea r8,[q35_sb_buf]                 ; Buffer
    mov rax,[r12+24]                    ; ReadBlocks
    call efi_call
    test rax,rax
    js .bio_next

    ; Check magic "ASMLGGUF"
    mov rax,'ASMLGGUF'
    cmp [q35_sb_buf+0],rax
    je .bio_found

.bio_next:
    inc rbx
    jmp .bio_lp

.none:
    xor ecx,ecx
    ret
.bio_found:
    jmp q35_pick_model

; ----------------------------------------------------------------------------
; q35_stream_region: RBX bytes from byte offset RDX of the medium -> RAM R15,
; with r12-r14 from q35_find_media
; ----------------------------------------------------------------------------
q35_stream_region:
    push rbp
    mov rbp,rbx                         ; total bytes for progress
    mov rax,rdx
    xor edx,edx
    div r14                             ; rax = cur LBA
    mov [q35_cur_lba],rax
    mov qword [q35_done_mb],0
.rd_lp:
    test rbx,rbx
    jz .rd_done
    mov rcx,Q35_READ_CHUNK
    cmp rbx,rcx
    cmovb rcx,rbx
    mov [q35_chunk_act],rcx
    lea rax,[rcx+r14-1]
    xor edx,edx
    div r14
    mov [q35_chunk_blks],rax
    mov rcx,rax
    imul rcx,r14

    mov rdi,r12
    mov esi,[r13+0]
    mov rdx,[q35_cur_lba]
    mov r8,r15
    mov rax,[r12+24]
    call efi_call
    checked

    mov rax,[q35_chunk_blks]
    add [q35_cur_lba],rax
    mov rax,[q35_chunk_act]
    add r15,rax
    sub rbx,rax

    mov rax,rbp
    sub rax,rbx
    shr rax,20
    mov rcx,rax
    sub rcx,[q35_done_mb]
    cmp rcx,256
    jb .rd_lp
    mov [q35_done_mb],rax
    mov al,'.'
    call emit
    jmp .rd_lp
.rd_done:
    pop rbp
    ret

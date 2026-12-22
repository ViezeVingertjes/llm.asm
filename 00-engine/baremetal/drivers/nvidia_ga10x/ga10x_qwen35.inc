; ============================================================================
; gpu/ga102_qwen35.inc - Zero-Linux Bare-Metal Qwen3.5 (0.8B / 35B-A3B) Bridge
;
; Included only when assembling with -DQWEN35_ENGINE.
; 1. Pre-ExitBootServices: loads GSP.DAT from ESP + >4 GiB GGUF via UEFI
;    EFI_BLOCK_IO_PROTOCOL (scanning fixed 104 MiB "ASMLGGUF" superblock).
; 2. Post-M2: copies 337 KB qwen35_bm.bin to mapped VA 0x400000 and provides
;    the bare-metal gpu_alloc / gpu_dma_copy / gpu_submit_compute / GOP UI ABI.
; ============================================================================

%define Q35_ARENA_PAGES     8192                ; 32 MiB CPU arena mapped at VA 0x400000
%define Q35_SYSPOOL_PAGES   16384               ; 64 MiB identity-mapped coherent sysmem pool

; ----------------------------------------------------------------------------
; load_qwen35_payloads() - called BEFORE ExitBootServices (replaces M0 MODEL.DAT)
; Loads GSP.DAT from FAT ESP, allocates 32 MiB engine arena + 32 MiB sysmem
; pool, and streams arbitrary-size (>4 GiB) GGUF from BlockIO into RAM!
; ----------------------------------------------------------------------------
load_qwen35_payloads:
%ifdef GPU_SIM
    call sim_reserve
%else
    ; 1. Load GSP.DAT (manifest entry #1) into payloads[1] using existing load_file
    lea r12,[manifest]
    ; Skip entry #0 (MODEL.DAT)
    lea r12,[r12+16]
.sk0:
    add r12,2
    cmp word [r12-2],0
    jne .sk0
    add r12,7
    and r12,-8
    lea r13,[payloads+16]
    call load_file
%endif

    ; Close FAT volume handle
    mov rdi,[volume]
    mov rax,[rdi+16]
    call efi_call
    checked

    ; 2. Allocate 32 MiB engine arena (mapped to VA 0x400000 in build_tables)
    xor edi,edi                         ; AllocateAnyPages
    mov esi,2                           ; EfiLoaderData
    mov edx,Q35_ARENA_PAGES
    lea rcx,[q35_arena_pa]
    boot_call 40
    checked

    ; 3. Allocate 32 MiB identity-mapped coherent sysmem pool (<40-bit PA == GPU VA!)
    xor edi,edi
    mov esi,2
    mov edx,Q35_SYSPOOL_PAGES
    lea rcx,[q35_syspool_pa]
    boot_call 40
    checked

    ; 4. Find the medium with the model
    call q35_find_media                 ; rcx -> gguf_size, gguf_off, ple_size, ple_off
    test rcx,rcx
    jz fail
    mov rax,[rcx]
    mov [q35_gguf_size],rax
    mov rax,[rcx+8]
    mov [q35_gguf_off],rax
    mov rax,[rcx+16]
    mov [q35_ple_size],rax
    mov rax,[rcx+24]
    mov [q35_ple_off],rax
    mov qword [q35_ple_pa],0
    mov qword [q35_ple_va],0
    mov dword [q35_ple_nseg],0

    ; Reserve RAM for the model and the PLE shard before reading anything, so a
    ; machine without enough RAM stops in seconds with a message, not after the
    ; long USB read. The model takes (gguf_size + 65535) >> 12 contiguous pages.
    mov rdx,[q35_gguf_size]
    add rdx,65535
    shr rdx,12
    xor edi,edi
    mov esi,2
    lea rcx,[q35_gguf_pa]
    boot_call 40
    test rax,rax
    js .no_ram_gguf
    cmp qword [q35_ple_size],0
    je .ram_ok
    call q35_alloc_ple
    test rax,rax
    js .no_ram_ple
.ram_ok:

    say k_q35_loading
    mov rax,[q35_gguf_size]
    shr rax,20
    call print_dec
    say k_q35_mib

    ; Stream primary GGUF shard in 16 MiB chunks via BlockIo->ReadBlocks!
    mov r15,[q35_gguf_pa]
    mov rbx,[q35_gguf_size]
    mov rdx,[q35_gguf_off]
    call q35_stream_region
    call nl
    ; Verify GGUF v3 magic ("GGUF")
    mov rax,[q35_gguf_pa]
    cmp dword [rax],0x46554747
    jne fail
    say k_q35_loaded
    call q35_gguf_name_to_http          ; GET /v1/models names this file, GPU or not

    ; Optional secondary PLE N-gram GGUF shard (Qwen4-35B-A3B 11 GiB RAM table!)
    cmp qword [q35_ple_size],0
    je .bio_all_done
    cmp dword [q35_ple_nseg],0
    je .ple_one
    say k_q35_ple_segs
    mov eax,[q35_ple_nseg]
    call print_dec
    say k_q35_pieces
.ple_one:
    say k_q35_ple_load
    mov rax,[q35_ple_size]
    shr rax,20
    call print_dec
    say k_q35_mib

    cmp dword [q35_ple_nseg],0
    jne .ple_pieces
    mov r15,[q35_ple_pa]
    mov rbx,[q35_ple_size]
    mov rdx,[q35_ple_off]
    call q35_stream_region
    jmp .ple_read
.ple_pieces:
    ; Each piece but the last is a whole number of 2 MiB, so every read
    ; starts on a block boundary of the drive.
    xor ecx,ecx
    mov rdx,[q35_ple_off]
.ple_piece:
    push rcx
    push rdx
    shl ecx,4
    lea rax,[q35_ple_segs]
    mov r15,[rax+rcx]
    mov rbx,[rax+rcx+8]
    call q35_stream_region
    pop rdx
    pop rcx
    shl ecx,4
    lea rax,[q35_ple_segs]
    add rdx,[rax+rcx+8]
    shr ecx,4
    inc ecx
    cmp ecx,[q35_ple_nseg]
    jb .ple_piece
.ple_read:
    call nl
    mov rax,[q35_ple_pa]
    cmp dword [rax],0x46554747
    jne fail
    say k_q35_ple_ok
.bio_all_done:
    ret

.no_ram_gguf:
    say k_q35_noram
    say k_q35_nr_gguf
    mov rax,[q35_gguf_size]
    shr rax,20
    call print_dec
    say k_q35_nr_mib
    call nl
    call q35_report_free_ram
    jmp .no_ram_total
.no_ram_ple:
    say k_q35_noram
    say k_q35_nr_ple
    mov rax,[q35_ple_size]
    shr rax,20
    call print_dec
    say k_q35_nr_mib
    mov al,' '
    call emit
    say k_q35_nr_ple2
    mov rax,[q35_ple_tmp]               ; bytes q35_alloc_ple could place
    shr rax,20
    call print_dec
    say k_q35_nr_mib
    say k_q35_nr_ple3
    mov rax,[q35_gguf_size]
    shr rax,20
    call print_dec
    say k_q35_nr_mib
    say k_q35_nr_close
    call nl
.no_ram_total:
    say k_q35_nr_total
    mov rax,[q35_gguf_size]
    add rax,[q35_ple_size]
    shr rax,20
    call print_dec
    say k_q35_nr_hint
    jmp halt

; ----------------------------------------------------------------------------
; q35_alloc_ple() - reserve RAM for the PLE shard (before ExitBootServices).
; Takes one contiguous block when the firmware has one. Otherwise takes up to
; Q35_PLE_MAX_SEGS pieces, each 2 MiB aligned, that build_tables maps back to
; back at Q35_PLE_VA; the engine only reads the table from the CPU, so it needs
; one virtual range, not one physical one. A 32 GB machine rarely has a free
; 10.7 GiB block left after the 19 GiB Qwen4 model takes the largest one.
; Sets q35_ple_pa (first byte), q35_ple_va, q35_ple_nseg, q35_ple_segs.
; Returns rax >= 0 on success; rax < 0 when RAM runs out, with the bytes it
; could place in q35_ple_tmp.
; ----------------------------------------------------------------------------
; 160 MiB kept free while placing PLE: 128 MiB for later allocations (16 MiB
; page tables, memory map, and 80+ MiB frame_alloc copies GSP into) plus 32 MiB
; so even a full overlap with the [4 MiB, 36 MiB) engine window excluded by
; runtime.inc:frame_alloc still leaves 128 MiB of runtime-usable pages.
%define Q35_PLE_RESERVE_PAGES 40960

q35_alloc_ple:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov qword [q35_ple_tmp],0
    xor edi,edi
    mov esi,2
    mov edx,Q35_PLE_RESERVE_PAGES
    lea rcx,[q35_ple_rsv_pa]
    boot_call 40
    test rax,rax
    js .out

    mov rdx,[q35_ple_size]
    add rdx,65535
    jc .pieces
    shr rdx,12
    xor edi,edi
    mov esi,2
    lea rcx,[q35_ple_pa]
    boot_call 40
    test rax,rax
    js .pieces
    mov rax,[q35_ple_pa]
    mov [q35_ple_va],rax
    mov rdi,[q35_ple_rsv_pa]
    mov esi,Q35_PLE_RESERVE_PAGES
    boot_call 48                        ; FreePages: hand the headroom back
    xor eax,eax
    jmp .out

.pieces:
    xor r14d,r14d                       ; r14 = bytes placed so far
    mov r12,[q35_ple_size]
    add r12,0x1fffff
    jc .short
    shr r12,21                          ; r12 = 2 MiB units still to place
    mov r13,r12                         ; r13 = units to ask for now
.try:
    cmp dword [q35_ple_nseg],Q35_PLE_MAX_SEGS
    jae .short
    mov rdx,r13
    shl rdx,9
    add rdx,511                         ; slack to align the piece to 2 MiB
    xor edi,edi
    mov esi,2
    lea rcx,[q35_ple_tmp]
    boot_call 40
    test rax,rax
    jns .got
    shr r13,1                           ; no block that big: ask for half
    jnz .try
    jmp .short
.got:
    mov ebx,[q35_ple_nseg]
    shl ebx,4
    lea r15,[q35_ple_segs]
    add r15,rbx
    mov rax,[q35_ple_tmp]
    add rax,0x1fffff
    and rax,-0x200000
    mov [r15],rax                       ; piece PA, 2 MiB aligned
    mov rax,r13
    shl rax,21
    mov rcx,[q35_ple_size]
    sub rcx,r14                         ; bytes still to place
    cmp rax,rcx
    cmova rax,rcx
    mov [r15+8],rax                     ; piece bytes
    add r14,rax
    inc dword [q35_ple_nseg]
    sub r12,r13
    mov r13,r12
    jnz .try

    mov rax,[q35_ple_segs]
    mov [q35_ple_pa],rax
    mov rax,Q35_PLE_VA
    mov [q35_ple_va],rax
    mov rdi,[q35_ple_rsv_pa]
    mov esi,Q35_PLE_RESERVE_PAGES
    boot_call 48                        ; FreePages: hand the headroom back
    xor eax,eax
    jmp .out
.short:
    mov rdi,[q35_ple_rsv_pa]
    mov esi,Q35_PLE_RESERVE_PAGES
    boot_call 48
    mov [q35_ple_tmp],r14               ; bytes found, for the out-of-RAM message
    mov rax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; q35_report_free_ram() - print free system RAM and the largest free block,
; from a UEFI memory map snapshot (EfiConventionalMemory only). Prints
; nothing if the map does not fit in q35_mm_buf.
; ----------------------------------------------------------------------------
q35_report_free_ram:
    push rbx
    push r12
    push r13
    mov qword [q35_mm_len],Q35_MM_BUF_SIZE
    lea rdi,[q35_mm_len]
    lea rsi,[q35_mm_buf]
    lea rdx,[q35_mm_key]
    lea rcx,[q35_mm_dsize]
    lea r8,[q35_mm_dver]
    boot_call 56                        ; GetMemoryMap
    test rax,rax
    js .done
    mov rcx,[q35_mm_dsize]
    cmp rcx,40                          ; EFI_MEMORY_DESCRIPTOR is at least 40 bytes
    jb .done
    cmp qword [q35_mm_len],Q35_MM_BUF_SIZE
    ja .done
    lea rbx,[q35_mm_buf]
    mov rdx,rbx
    add rdx,[q35_mm_len]
    xor r12d,r12d                       ; total free pages
    xor r13d,r13d                       ; largest free block, pages
.desc:
    lea rax,[rbx+rcx]
    cmp rax,rdx
    ja .sum_done
    cmp dword [rbx],7                   ; EfiConventionalMemory
    jne .next
    mov rax,[rbx+24]                    ; NumberOfPages
    add r12,rax
    cmp rax,r13
    cmova r13,rax
.next:
    add rbx,rcx
    jmp .desc
.sum_done:
    say k_q35_nr_free
    mov rax,r12
    shr rax,8                           ; pages -> MiB
    call print_dec
    say k_q35_nr_big
    mov rax,r13
    shr rax,8
    call print_dec
    say k_q35_nr_mib
    call nl
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; bm_gpu_alloc(rdi=size, rsi=flags) -> rax=gpu_va (0 on failure)
;   flags & 2 (GPU_ALLOC_CPU): identity-mapped coherent sysmem (<40-bit VA==PA)
;   else:                      sub-2 MiB bump allocator backed by 2 MiB GDDR6X!
; ----------------------------------------------------------------------------
bm_gpu_alloc:
    push rbx
    push r12
    push r13
    push r14
    test esi,2
    jnz .alloc_sys

    ; Pure GDDR6X VRAM bump allocation (256-byte aligned, backed by 2 MiB huge pages)
    lea r12,[rdi+255]
    and r12,-256
    test r12,r12
    jnz .vsz_ok
    mov r12d,256
.vsz_ok:
    mov rbx,[bm_vram_va_cur]
    lea r13,[rbx+r12]                   ; new_cur
    cmp r13,[bm_vram_va_mapped]
    jbe .vram_ok

    ; Need to map additional 2 MiB GDDR6X pages
    mov rax,r13
    sub rax,[bm_vram_va_mapped]
    add rax,0x1fffff
    shr rax,21                          ; n2m pages
    mov r14,rax
    shl rax,21
    mov rcx,[m2_vram_cur]
    add rcx,rax
    cmp rcx,[m2_vram_limit]
    ja .oom

    mov rdi,[bm_vram_va_mapped]
    mov rsi,[m2_vram_cur]
    mov rdx,r14
    xor ecx,ecx                         ; aperture=0 (GDDR6X VIDMEM)
    xor r8d,r8d                         ; vol=0 (GPU L2 cacheable!)
    call m2_map_pages_2m
    test eax,eax
    jz .oom
    shl r14,21
    add [bm_vram_va_mapped],r14
    add [m2_vram_cur],r14
    call m2_tlb_invalidate

.vram_ok:
    mov [bm_vram_va_cur],r13
    mov rax,rbx
    jmp .out

.alloc_sys:
    ; Coherent sysmem pool (CPU_VA == GPU_VA == PA, <40-bit!)
    lea r12,[rdi+4095]
    and r12,-4096
    test r12,r12
    jnz .ssz_ok
    mov r12d,4096
.ssz_ok:
    mov rbx,[bm_sys_cur]
    lea r13,[rbx+r12]
    cmp r13,[bm_sys_end]
    ja .oom

    ; Zero newly allocated sysmem
    mov rdi,rbx
    mov rcx,r12
    shr rcx,3
    xor eax,eax
    rep stosq
    sfence

    ; Map identity GPU_VA == PA in Ampere GMMU v2 (aperture=2 COH_SYS, vol=1)
    mov rdi,rbx
    mov rsi,rbx
    mov rdx,r12
    shr rdx,12
    mov ecx,2
    mov r8d,1
    call m2_map_pages_4k
    test eax,eax
    jz .oom
    call m2_tlb_invalidate

    mov [bm_sys_cur],r13
    mov rax,rbx
    jmp .out

.oom:
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; ga102_run_qwen35() -> copies 337 KB qwen35_bm.bin to mapped VA 0x400000,
;                       initializes bm_env, and launches Qwen3.5 bare-metal!
; ----------------------------------------------------------------------------
ga102_run_qwen35:
    push rbx
    push r12
    push r13

    ; Initialize sysmem & VRAM allocators
    mov rax,[q35_syspool_pa]
    mov [bm_sys_cur],rax
    add rax,Q35_SYSPOOL_PAGES * 4096
    mov [bm_sys_end],rax

    mov rax,0x0000002100000000
    mov [bm_vram_va_cur],rax
    mov [bm_vram_va_mapped],rax

    ; Zero 32 MiB mapped engine arena at VA 0x400000..0x2400000
    mov edi,0x400000
    mov ecx,(Q35_ARENA_PAGES * 4096) / 8
    xor eax,eax
    rep stosq

    ; Copy embedded qwen35_bm.bin straight to VA 0x400000
    mov edi,0x400000
    lea rsi,[q35_engine_bin]
    mov ecx,Q35_ENGINE_BIN_SIZE
    rep movsb
    sfence

    ; Zero shared HUD metrics, llm_ops_table, and llm_info_cur
    lea rdi,[q35_hud_metrics]
    xor eax,eax
    mov ecx,128/8
    rep stosq
    lea rdi,[llm_ops_table]
    mov ecx,LLM_OPS_TABLE_SIZE/8
    rep stosq
    lea rdi,[llm_info_cur]
    mov ecx,128/8
    rep stosq

    ; Populate bm_env struct
    lea rbx,[q35_env]
    mov rax,[q35_gguf_pa]
    mov [rbx+0],rax
    mov rax,[q35_gguf_size]
    mov [rbx+8],rax
    lea rax,[bm_gpu_alloc]
    mov [rbx+16],rax
    lea rax,[engine_gpu_copy]
    mov [rbx+24],rax
    lea rax,[m2_submit_comp]
    mov [rbx+32],rax
    lea rax,[engine_gpu_wait]
    mov [rbx+40],rax
%ifdef GPU_SIM
    call sim_env
%endif
    lea rax,[m2_fill_qmd_base]
    mov [rbx+48],rax
    lea rax,[emit]
    mov [rbx+56],rax
    lea rax,[emit_serial_only]
    mov [rbx+64],rax
    lea rax,[ui_enter_chat_hdr]
    mov [rbx+72],rax
    lea rax,[read_line_dual]
    mov [rbx+80],rax
    lea rax,[ui_set_fg]
    mov [rbx+88],rax
    lea rax,[reboot]
    mov [rbx+96],rax
    lea rax,[poweroff]
    mov [rbx+104],rax
    movzx eax,word [timer_port]
    mov [rbx+112],rax
    lea rax,[tui_draw_chrome]
    mov [rbx+120],rax
    lea rax,[tui_clear_chat]
    mov [rbx+128],rax
    lea rax,[tui_hud_refresh]
    mov [rbx+136],rax
    lea rax,[q35_hud_metrics]
    mov [rbx+144],rax
    mov rax,[m2_vram_limit]
    sub rax,[m2_vram_cur]
    mov [rbx+152],rax                   ; ENV_VRAM_FREE: exact usable GDDR6X bytes!
    lea rax,[net_poll]
    mov [rbx+160],rax                   ; ENV_NET_POLL
    lea rax,[http_register_engine]
    mov [rbx+168],rax                   ; ENV_NET_REGISTER
    lea rax,[net_print_status]
    mov [rbx+176],rax                   ; ENV_NET_INFO
    lea rax,[engine_poll]
    mov [rbx+184],rax                   ; ENV_NET_POLL_RX
    lea rax,[net_arp_announce]
    mov [rbx+192],rax                   ; ENV_NET_ANNOUNCE
    lea rax,[net_stack_init]
    mov [rbx+200],rax                   ; ENV_NET_INIT
    lea rax,[llm_ops_table]
    mov [rbx+208],rax                   ; ENV_LLM_OPS
    lea rax,[os_main_run]
    mov [rbx+216],rax                   ; ENV_OS_RUN
    mov rax,[q35_ple_va]
    mov [rbx+224],rax                   ; ENV_PLE_BASE (0 if no PLE shard)
    mov rax,[q35_ple_size]
    mov [rbx+232],rax                   ; ENV_PLE_SIZE
    lea rax,[engine_fail]
    mov [rbx+376],rax                   ; ENV_FATAL
    call engine_init

    ; Jump into Qwen3.5 bare-metal engine at VA 0x400000!
    mov rdi,rbx
    mov eax,0x400000
    call rax

    ; Unregister HTTP inference callback & restore 1x console mode cleanly
    mov qword [http_gen_fn],0
    mov byte [tui_active],0
    mov byte [font_scale],1
    mov dword [scroll_top],0
    mov dword [background],0x000a0f18
    mov dword [foreground],0x00ffffff
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; q35_gguf_name_to_http: read general.name from the GGUF in RAM and hand a
; printable copy to http_set_model_name, so GET /v1/models (and the "model"
; field of completions) names the loaded file even when no engine is running.
; Every read is bounded by q35_gguf_size; a malformed or unusual header (nested
; arrays, unknown types) just leaves the existing fallback in place.
; '"' and '\' become '_' because the name is emitted inside a JSON string.
; Clobbers nothing.
; ============================================================================
q35_gguf_name_to_http:
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    mov rsi,[q35_gguf_pa]
    mov r11,[q35_gguf_size]
    cmp r11,24
    jb .out
    add r11,rsi                         ; r11 = end of file in RAM
    jc .out
    cmp dword [rsi],0x46554747          ; "GGUF"
    jne .out
    mov r9,[rsi+16]                     ; metadata KV count
    lea rdi,[rsi+24]
.kv:
    test r9,r9
    jz .out
    dec r9
    lea rax,[rdi+8]                     ; key: u64 length + bytes
    cmp rax,r11
    ja .out
    mov rcx,[rdi]
    mov rdx,r11
    sub rdx,rax
    cmp rcx,rdx
    ja .out
    mov r8,rax                          ; key bytes
    lea rdi,[rax+rcx]
    lea rax,[rdi+4]                     ; value type: u32
    cmp rax,r11
    ja .out
    mov ebx,[rdi]
    mov rdi,rax
    cmp rcx,12
    jne .skip
    cmp ebx,8                           ; GGUF_TYPE_STRING
    jne .skip
    mov rax,'general.'
    cmp [r8],rax
    jne .skip
    cmp dword [r8+8],'name'
    jne .skip
    lea rax,[rdi+8]                     ; string value: u64 length + bytes
    cmp rax,r11
    ja .out
    mov rcx,[rdi]
    mov rdx,r11
    sub rdx,rax
    cmp rcx,rdx
    ja .out
    cmp rcx,Q35_MODEL_NAME_MAX
    jbe .len_ok
    mov ecx,Q35_MODEL_NAME_MAX
.len_ok:
    mov rsi,rax
    lea rdi,[q35_model_name]
    xor edx,edx
.cp:
    cmp rdx,rcx
    jae .cp_end
    mov al,[rsi+rdx]
    cmp al,32
    jb .cp_end
    cmp al,126
    ja .cp_end
    cmp al,'"'
    je .cp_sub
    cmp al,'\'
    jne .cp_put
.cp_sub:
    mov al,'_'
.cp_put:
    mov [rdi+rdx],al
    inc rdx
    jmp .cp
.cp_end:
    mov byte [rdi+rdx],0
    test rdx,rdx
    jz .out
    call http_set_model_name            ; rdi = q35_model_name
    jmp .out
.skip:
    mov eax,ebx
    call q35_gguf_skip_value
    jnc .kv
.out:
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

; rdi = value, eax = GGUF type, r11 = end -> rdi past the value, CF=1 if it
; runs past r11 or is not skippable (nested array, unknown type).
; Clobbers rax, rcx, rdx, r8, r10.
q35_gguf_skip_value:
    cmp eax,8
    je .str
    cmp eax,9
    je .arr
    call q35_gguf_scalar_size
    test ecx,ecx
    jz .bad
    lea rax,[rdi+rcx]
    cmp rax,r11
    ja .bad
    mov rdi,rax
    clc
    ret
.str:
    lea rax,[rdi+8]
    cmp rax,r11
    ja .bad
    mov rcx,[rdi]
    mov rdx,r11
    sub rdx,rax
    cmp rcx,rdx
    ja .bad
    lea rdi,[rax+rcx]
    clc
    ret
.arr:
    lea rax,[rdi+12]                    ; u32 element type + u64 count
    cmp rax,r11
    ja .bad
    mov r10d,[rdi]
    mov r8,[rdi+4]
    mov rdi,rax
    cmp r10d,8
    je .arr_str
    mov eax,r10d
    call q35_gguf_scalar_size
    test ecx,ecx
    jz .bad
    mov rax,r11
    sub rax,rdi
    xor edx,edx
    div rcx                             ; rax = elements that still fit
    cmp r8,rax
    ja .bad
    imul r8,rcx
    add rdi,r8
    clc
    ret
.arr_str:
    test r8,r8
    jz .arr_done
    lea rax,[rdi+8]
    cmp rax,r11
    ja .bad
    mov rcx,[rdi]
    mov rdx,r11
    sub rdx,rax
    cmp rcx,rdx
    ja .bad
    lea rdi,[rax+rcx]
    dec r8
    jmp .arr_str
.arr_done:
    clc
    ret
.bad:
    stc
    ret

; eax = GGUF scalar type -> ecx = byte size, 0 if not a scalar.
q35_gguf_scalar_size:
    xor ecx,ecx
    cmp eax,12
    ja .done
    mov ecx,eax
    push rdx
    lea rdx,[rel q35_gguf_tsize]        ; [table+rcx] would be a disp32 absolute: wrong above 4 GiB
    movzx ecx,byte [rdx+rcx]
    pop rdx
.done:
    ret

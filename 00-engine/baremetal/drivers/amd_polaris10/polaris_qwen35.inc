; ============================================================================
; drivers/amd_polaris10/polaris_qwen35.inc - qwen35 engine bridge for Polaris
;
; Included with -DGPU_TARGET_POLARIS -DQWEN35_ENGINE. The engine itself is
; qwen35/build/qwen35_bm.bin built with GPU_ISA=gfx803 (gfx803 kernels and
; kernels/gfx803/host_device_gfx803.asm).
;
; 1. Before ExitBootServices: allocate the 32 MiB engine arena (mapped at VA
;    0x400000 by build_tables) and read \EFI\llmasm\QWEN35.GGUF from the boot
;    volume into RAM.
; 2. After M3b: alias the VRAM BAR at its MC address for the CPU (so one VA
;    works for both, as the engine expects), set up the allocators, fill the
;    bm_env table with the Polaris HAL and jump to the engine at 0x400000.
;
; GPU memory for the engine:
;   flags & 2 without 16 : sysmem pool (CPU VA == PA == GPU AGP address)
;   flags & 16           : VRAM inside BAR0 (CPU-visible through the alias)
;   otherwise            : VRAM past the BAR (weights, KV, activations)
; ============================================================================

POL_Q35_ARENA_PAGES  equ 8192            ; 32 MiB at VA 0x400000
POL_Q35_READ_CHUNK   equ (16 << 20)

; ----------------------------------------------------------------------------
; pol_q35_load_payloads - before ExitBootServices
; ----------------------------------------------------------------------------
pol_q35_load_payloads:
%ifdef GPU_SIM
    call sim_reserve
%endif
    xor edi,edi                         ; AllocateAnyPages
    mov esi,2                           ; EfiLoaderData
    mov edx,POL_Q35_ARENA_PAGES
    lea rcx,[q35_arena_pa]
    boot_call 40
    checked
    mov qword [q35_gguf_pa],0
    mov qword [pol_disk_map],0
    mov qword [pol_ple_map],0
    call pol_disk_load_map              ; a model too big for RAM: on disk
    jnc .map
    push rbx
    push r12
    push r13
    push r14
    push r15
    call pol_q35_load_packed            ; packed onto the raw medium (any size)
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    jnc .loaded
    mov rdi,[volume]
    lea rsi,[file_handle]
    lea rdx,[k_pol_q35_path]
    mov ecx,1                           ; EFI_FILE_MODE_READ
    xor r8d,r8d
    mov rax,[rdi+8]                     ; Open
    call efi_call
    test rax,rax
    js .missing
    mov qword [io_len],512
    mov rdi,[file_handle]
    lea rsi,[file_info_guid]
    lea rdx,[io_len]
    lea rcx,[file_info]
    mov rax,[rdi+64]                    ; GetInfo
    call efi_call
    checked
    mov rax,[file_info+8]
    mov [q35_gguf_size],rax
    cmp rax,GGUF_MIN_HDR                ; magic, version and the two counts
    jb fail
    say k_pol_q35_loading
    call pol_q35_gguf_ram
    jc .overlap
    mov rdi,[q35_gguf_pa]
    mov rsi,[q35_gguf_size]
    call pol_q35_read_file
.loaded:
    mov rax,[q35_gguf_pa]
    test rax,rax
    jz .overlap
    cmp dword [rax],0x46554747          ; "GGUF"
    jne fail
    say k_q35_loaded
    ret
.map:
    call pol_disk_load_ple_map         ; Qwen4: the PLE table shard, rows read per token
    ret
.missing:
    say k_pol_q35_missing
    ret
.overlap:
    mov qword [q35_gguf_pa],0
    say k_pol_q35_overlap
    ret

; pol_q35_gguf_ram: print [q35_gguf_size] and allocate that much RAM, up to a
; 64 KiB boundary -> [q35_gguf_pa]; CF set when it is where the engine arena
; goes (VA 0x400000..0x2400000): the GGUF is used identity-mapped
pol_q35_gguf_ram:
    mov rax,[q35_gguf_size]
    shr rax,20
    call print_dec
    say k_q35_mib
    mov rdx,[q35_gguf_size]
    add rdx,65535
    shr rdx,12
    xor edi,edi
    mov esi,2
    lea rcx,[q35_gguf_pa]
    boot_call 40
    checked
    mov rdi,[q35_gguf_pa]
    mov rsi,[q35_gguf_size]
    jmp pol_q35_clear_of_arena

; pol_q35_load_packed -> CF clear: the medium has a packed model, now in RAM
; ([q35_gguf_pa] = 0: there was no room for it). Clobbers rbx, r12-r15.
pol_q35_load_packed:
    call q35_find_media
    test rcx,rcx
    jz .none
    mov rax,[rcx]
    mov [q35_gguf_size],rax
    mov rax,[rcx+8]
    mov [q35_gguf_off],rax
    cmp qword [rcx+16],0
    jne .ple
    say k_q35_loading
    call pol_q35_gguf_ram
    jc .overlap
    mov r15,[q35_gguf_pa]
    mov rbx,[q35_gguf_size]
    mov rdx,[q35_gguf_off]
    call q35_stream_region
    call nl
    clc
    ret
.ple:
    say k_pol_q35_ple                   ; only the disk map (polaris_disk.inc) serves one
    jmp halt
.overlap:
    mov qword [q35_gguf_pa],0
    clc
    ret
.none:
    stc
    ret

; pol_q35_read_file(rdi = destination, rsi = bytes): read [file_handle] in
; 16 MiB chunks (a dot on serial each), then close it
pol_q35_read_file:
    push r14
    push r15
    mov r15,rdi
    lea r14,[rdi+rsi]
.read:
    mov rcx,r14
    sub rcx,r15
    jz .done
    mov eax,POL_Q35_READ_CHUNK
    cmp rcx,rax
    cmova rcx,rax
    mov [io_len],rcx
    mov [requested],rcx
    mov rdi,[file_handle]
    lea rsi,[io_len]
    mov rdx,r15
    mov rax,[rdi+32]                    ; Read
    call efi_call
    checked
    mov rax,[io_len]
    test rax,rax
    jz fail
    cmp rax,[requested]
    ja fail
    add r15,rax
    mov al,'.'
    call emit_serial_only
    jmp .read
.done:
    mov rdi,[file_handle]
    mov rax,[rdi+16]                    ; Close
    call efi_call
    call nl
    pop r15
    pop r14
    ret

; CF set when [rdi, rdi+rsi) intersects [0x400000, 0x2400000)
pol_q35_clear_of_arena:
    cmp rdi,0x2400000
    jae .clear
    add rsi,rdi
    cmp rsi,0x400000
    jbe .clear
    stc
    ret
.clear:
    clc
    ret

; ----------------------------------------------------------------------------
; pol_q35_alloc(rdi = bytes, rsi = flags) -> rax = GPU VA (== CPU VA), 0 = OOM
; ----------------------------------------------------------------------------
pol_q35_alloc:
    test esi,16
    jnz .bar
    test esi,2
    jz .vram
    jmp pol_hal_alloc                   ; zeroed sysmem
.bar:
    xor esi,esi
    jmp pol_hal_alloc                   ; BAR0 VRAM bump
.vram:
    lea rdx,[rdi+255]
    and rdx,-256
    jnz .sz
    mov edx,256
.sz:
    mov rax,[pol_q35_vram_cur]
    add rdx,rax
    jc .oom
    cmp rdx,[pol_q35_vram_end]
    ja .oom
    mov [pol_q35_vram_cur],rdx
    ret
.oom:
    xor eax,eax
    ret

; pol_q35_submit(rdi = IB VA, esi = dwords) -> eax 1 done / 0 timeout
pol_q35_submit:
    call pol_hal_submit
    test rax,rax
    jz .bad
    mov rsi,rax
    mov rdi,[pol_work_cpu]
    add rdi,POL_W_HAL_FENCE
    call pol_hal_wait_u64
    test eax,eax
    jz pol_q35_hung
    ret
.bad:
    xor eax,eax
    ret

; pol_q35_hung(rdi = fence address, rsi = value waited for) -> eax 0: which
; card timed out, where its compute queue stopped (IB read pointer = the
; dispatch it is on), what the CP / shader arrays are doing, and whether the
; fence still arrives within 2 s more (slow) or not (hung)
pol_q35_hung:
    push r15
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
    lea rdi,[k_pol_card]
    mov esi,[pol_dev_cur]
    call pol_field
    lea rdi,[k_pol_fwant]
    mov rsi,r13
    call pol_field
    lea rdi,[k_pol_fhave]
    mov rsi,[r12]
    call pol_field
    call nl
    mov r15,[pol_mmio]
    call pol_cp_dump
    PWR mmSRBM_GFX_CNTL,SRBM_SEL(1,0,0,0)   ; the queue's own CP_HQD registers
    PSHOW k_pol_ibbase,mmCP_HQD_IB_BASE_ADDR
    PSHOW k_pol_ibbasehi,mmCP_HQD_IB_BASE_ADDR_HI
    PSHOW k_pol_ibrptr,mmCP_HQD_IB_RPTR
    lea rdi,[k_pol_ibsize]              ; dwords of this card's last submit
    mov esi,[pol_hal_pkt+40]
    and esi,0xfffff
    call pol_field
    PSHOW k_pol_pqrptr,mmCP_HQD_PQ_RPTR
    PSHOW k_pol_pqwptr,mmCP_HQD_PQ_WPTR
    PWR mmSRBM_GFX_CNTL,0
    PSHOW k_pol_wfact,mmSPI_CSQ_WF_ACTIVE_STATUS
    call nl
    mov rdi,r12
    mov rsi,r13
    call pol_hal_wait_u64
    lea rdi,[k_pol_flate]
    mov esi,eax
    call pol_field
    lea rdi,[k_pol_fhave]
    mov rsi,[r12]
    call pol_field
    call nl
    pop r13
    pop r12
    pop r15
    xor eax,eax
    ret

; pol_q35_dma(rdi = dst, rsi = src, rdx = bytes) -> eax
pol_q35_dma:
    test rdx,rdx
    jz .none
    jmp pol_sdma_copy
.none:
    mov eax,1
    ret

pol_q35_wait:
    mov eax,1                           ; submits are synchronous
    ret

; pol_q35_submit_async(rdi = IB VA, esi = dwords) -> rax = fence value of the
; selected card, 0 error (ENV_GPU_SUBMIT_ASYNC); pol_q35_wait_fence(rdi =
; fence) -> eax 1 reached / 0 timeout, on the selected card (ENV_GPU_WAIT_FENCE)
pol_q35_submit_async:
    call pol_hal_submit
    test rax,rax
    jnz .ok
    ; the ring did not drain: the card is still on an earlier submit
    mov rdi,[pol_work_cpu]
    add rdi,POL_W_HAL_FENCE
    mov rsi,[pol_hal_seq]
    call pol_q35_hung
.ok:
    ret
pol_q35_wait_fence:
    mov rsi,rdi
    mov rdi,[pol_work_cpu]
    add rdi,POL_W_HAL_FENCE
    call pol_hal_wait_u64
    test eax,eax
    jz pol_q35_hung
    ret

; pol_q35_select(edi = engine device 0..ndev-1): later alloc, DMA and submit
; calls go to that card
pol_q35_select:
    push r15
    mov eax,edi
    lea rcx,[pol_q35_devs]
    movzx ecx,byte [rcx+rax]
    call pol_dev_select
    pop r15
    ret

; ----------------------------------------------------------------------------
; pol_run_qwen35 - after M3b passed
; ----------------------------------------------------------------------------
pol_run_qwen35:
    push rbx
    push r12
    push r13
    cmp qword [q35_gguf_pa],0
    je .out
    cmp qword [pol_disk_map],0
    je .in_ram
    call pol_disk_open
    test eax,eax
    jz .out
.in_ram:
    mov rdi,[pol_sys_pa]
    mov esi,POL_SYSPOOL_PAGES*4096
    call pol_q35_clear_of_arena
    jnc .pool_ok
    say k_pol_q35_overlap
    jmp .out
.pool_ok:
    ; the M2c..M3b test buffers are done with: the engine gets the whole
    ; sysmem pool past the M2b area (with several cards those tests leave too
    ; little for the hidden-state bounce of a wide model)
    mov rax,[pol_sys_pa]
    add rax,0x400000
    mov [pol_sys_cur],rax
    ; every card that passed M2..M3b is an engine device: CPU alias of its
    ; BAR window and its engine VRAM range (each card's VRAM has its own MC
    ; address, pol_fb_relocate, so one VA means one card)
    mov dword [pol_q35_ndev],0
    xor r12d,r12d
.dev:
    cmp r12d,[pol_dev_count]
    jae .devs_done
    lea rax,[pol_dev_ok]
    cmp byte [rax+r12],0
    je .dev_next
    test r12d,r12d
    jnz .dev_take
    test dword [pol_gpus_want],0x100    ; LlmGpus bit 8: leave card 0 out (tests)
    jnz .dev_next
.dev_take:
    mov ecx,r12d
    call pol_dev_select
    mov eax,[pol_q35_ndev]
    lea rdx,[pol_q35_devs]
    mov [rdx+rax],r12b
    inc dword [pol_q35_ndev]
    ; CPU alias: VA [pol_fb_mc] -> BAR0, write-combined
    mov rdi,[pol_fb_mc]
    mov rsi,[pol_vram_bar]
    mov r8,[pol_vram_bar_len]
    shr r8,12
    mov r9d,WC_BITS
    call map_pages
    ; engine VRAM: everything past the BAR window
    mov rax,[pol_vram_bar_len]
    add rax,0x1fffff
    and rax,-0x200000
    add rax,[pol_fb_mc]
    mov [pol_q35_vram_cur],rax
    mov rax,[pol_fb_mc]
    add rax,[pol_vram_bytes]
    mov [pol_q35_vram_end],rax
    sub rax,[pol_q35_vram_cur]
    mov ecx,[pol_q35_ndev]
    lea rdx,[pol_q35_free]
    mov [rdx+rcx*8-8],rax               ; ENV_VRAM_FREE_DEV of this engine device
    lea rdi,[k_pol_card]
    mov esi,r12d
    call pol_field
    lea rdi,[k_pol_q35_vram]
    mov rsi,[pol_q35_vram_end]
    sub rsi,[pol_q35_vram_cur]
    call pol_field
    lea rdi,[k_pol_q35_at]
    mov rsi,[pol_q35_vram_cur]
    call pol_field
    call nl
.dev_next:
    inc r12d
    jmp .dev
.devs_done:
    mov rax,cr3
    mov cr3,rax
    movzx ecx,byte [pol_q35_devs]       ; engine device 0
    call pol_dev_select
    ; zero the arena and copy the engine to VA 0x400000
    mov edi,0x400000
    mov ecx,(POL_Q35_ARENA_PAGES * 4096) / 8
    xor eax,eax
    rep stosq
    mov edi,0x400000
    lea rsi,[q35_engine_bin]
    mov ecx,Q35_ENGINE_BIN_SIZE
    rep movsb
    sfence
    lea rdi,[q35_hud_metrics]
    xor eax,eax
    mov ecx,128/8
    rep stosq
    lea rbx,[q35_env]
    mov rax,[q35_gguf_pa]
    mov [rbx+0],rax
    mov rax,[q35_gguf_size]
    mov [rbx+8],rax
    lea rax,[pol_q35_alloc]
    mov [rbx+16],rax
    lea rax,[engine_gpu_copy]
    mov [rbx+24],rax
    lea rax,[engine_gpu_submit]
    mov [rbx+32],rax
    lea rax,[pol_q35_wait]
    mov [rbx+40],rax
    lea rax,[pol_hal_fill_launch]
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
    mov rax,[pol_q35_vram_end]
    sub rax,[pol_q35_vram_cur]
    mov [rbx+152],rax                   ; ENV_VRAM_FREE
    lea rax,[net_poll]
    mov [rbx+160],rax
    lea rax,[http_register_engine]
    mov [rbx+168],rax
    lea rax,[net_print_status]
    mov [rbx+176],rax
    lea rax,[engine_poll]
    mov [rbx+184],rax
    lea rax,[net_arp_announce]
    mov [rbx+192],rax
    lea rax,[net_stack_start]
    mov [rbx+200],rax
    lea rax,[llm_ops_table]
    mov [rbx+208],rax                   ; ENV_LLM_OPS
    lea rax,[os_main_run]
    mov [rbx+216],rax                   ; ENV_OS_RUN
    xor eax,eax
    xor ecx,ecx
    xor edx,edx
    mov rsi,[pol_ple_map]
    test rsi,rsi
    jz .env_ple
    mov rax,[rsi+48]
    add rax,rsi                         ; the shard's GGUF header copy
    mov rcx,[rsi+8]
    lea rdx,[pol_ple_read]
    lea rdi,[pol_ple_read_multi]
    mov [rbx+288],rdi                   ; ENV_PLE_READ_MULTI
.env_ple:
    mov [rbx+224],rax                   ; ENV_PLE_BASE (0: no PLE table)
    mov [rbx+232],rcx                   ; ENV_PLE_SIZE
    mov [rbx+280],rdx                   ; ENV_PLE_READ: rows come from the disk
    lea rax,[pol_q35_select]
    mov [rbx+240],rax                   ; ENV_GPU_SELECT
    movzx eax,byte [pol_gpus_want]
    shl rax,32
    mov ecx,[pol_q35_ndev]
    or rax,rcx
    mov [rbx+248],rax                   ; ENV_GPU_COUNT: devices | wanted << 32
    xor eax,eax
    xor ecx,ecx
    cmp qword [pol_disk_map],0
    je .env_disk
    lea rax,[pol_disk_read]
    mov rcx,[pol_disk_buf]
.env_disk:
    mov [rbx+256],rax                   ; ENV_DISK_READ (0: the GGUF is in RAM)
    mov [rbx+264],rcx                   ; ENV_DISK_BUF
    lea rax,[pol_q35_free]
    mov [rbx+272],rax                   ; ENV_VRAM_FREE_DEV
    lea rax,[engine_gpu_submit_async]
    mov [rbx+296],rax                   ; ENV_GPU_SUBMIT_ASYNC
    lea rax,[engine_gpu_wait_fence]
    mov [rbx+304],rax                   ; ENV_GPU_WAIT_FENCE
    lea rax,[engine_fail]
    mov [rbx+376],rax                   ; ENV_FATAL: past the slots of the multi-card engine
    call engine_init
    lea rdi,[k_pol_q35_go]
    call puts
    call nl
    mov rdi,rbx
    mov eax,0x400000
    call rax
    mov qword [http_gen_fn],0
    mov byte [net_in_infer],0           ; a fatal error inside a request: keep serving /log
    mov byte [tui_active],0
    mov byte [font_scale],1
    mov dword [scroll_top],0
    mov dword [background],0x000a0f18
    mov dword [foreground],0x00ffffff
.out:
    pop r13
    pop r12
    pop rbx
    ret

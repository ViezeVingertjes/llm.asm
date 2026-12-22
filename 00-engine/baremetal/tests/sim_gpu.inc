; ============================================================================
; sim_gpu.inc - A stand-in GPU for running the real Qwen engine in QEMU
;
; Never part of a hardware image: only built with -DGPU_SIM (make engine-test).
; It replaces the GPU bring-up and the five functions through which the engine
; reaches the GPU (bm_env). GPU memory is RAM, a copy is a copy, and waiting for
; a launch completes it after SIM_LAUNCH_MS. Everything else is the code of the
; hardware image: boot, model load, tokenizer, graph building, chat, HTTP.
;
; No shader runs, so all logits are zero and the generated tokens mean nothing.
; ============================================================================

%define SIM_LAUNCH_MS 2
; -DSIM_FAULT=...: what goes wrong once an HTTP request has been answered
%ifndef SIM_FAULT
%define SIM_FAULT 0
%endif
%define SIM_SLOW  1
%define SIM_CRASH 2
%define SIM_HANG  3
%define SIM_VRAM_PAGES 0x20000          ; 512 MiB

; Before ExitBootServices
sim_reserve:
    xor edi,edi                         ; AllocateAnyPages
    mov esi,2                           ; EfiLoaderData
    mov edx,SIM_VRAM_PAGES
    lea rcx,[m2_vram_cur]
    boot_call 40
    checked
    mov rax,[m2_vram_cur]
    add rax,SIM_VRAM_PAGES*4096
    mov [m2_vram_limit],rax
    ret

%ifdef GPU_TARGET_POLARIS
SIM_FB_MC equ 0xf400000000              ; where the RX 580 has its VRAM
SIM_BAR   equ SIM_VRAM_PAGES*4096/2     ; half of it behind the BAR

; In place of gpu_probe: what the bring-up leaves for pol_run_qwen35
sim_probe:
    say k_sim_gpu
    mov rdi,[m2_vram_cur]
    mov [pol_vram_bar],rdi
    mov ecx,SIM_VRAM_PAGES*4096/8
    xor eax,eax
    rep stosq
    mov qword [pol_vram_bar_len],SIM_BAR
    mov qword [pol_vram_bytes],SIM_VRAM_PAGES*4096
    mov rdi,SIM_FB_MC
    mov [pol_fb_mc],rdi
    mov [m2_vram_cur],rdi
    add rdi,SIM_BAR
    mov [m2_vram_limit],rdi
    ; Only the GPU reaches the rest on a real card. Here sim_copy does.
    mov rsi,[pol_vram_bar]
    add rsi,SIM_BAR
    mov r8d,SIM_BAR/4096
    xor r9d,r9d
    call map_pages
    mov rax,[pol_sys_pa]
    mov [pol_sys_cur],rax
    add rax,POL_SYSPOOL_PAGES*4096
    mov [pol_sys_end],rax
    mov dword [pol_dev_count],1
    mov byte [pol_dev_ok],1
    jmp pol_run_qwen35
%else
; In place of gpu_probe
sim_probe:
    say k_sim_gpu
    jmp ga102_run_qwen35

; rbx = bm_env: replace the functions that touch the GPU
sim_env:
    lea rax,[sim_alloc]
    mov [rbx+16],rax
    lea rax,[sim_submit]
    mov [rbx+32],rax
    ret

; rdi = bytes, esi = flags (2: CPU-visible) -> rax = zeroed memory, or 0
sim_alloc:
    lea r8,[m2_vram_cur]
    mov rdx,[m2_vram_limit]
    test esi,2
    jz .pool
    lea r8,[bm_sys_cur]
    mov rdx,[bm_sys_end]
.pool:
    lea rcx,[rdi+4095]
    and rcx,-4096
    mov rdi,[r8]
    lea rax,[rdi+rcx]
    cmp rax,rdx
    ja .oom
    mov [r8],rax
    mov rdx,rdi
    xor eax,eax
    rep stosb
    mov rax,rdx
    ret
.oom:
    xor eax,eax
    ret
%endif

; rdi = destination, rsi = source, rdx = bytes
sim_copy:
%if SIM_FAULT==SIM_HANG
    xor eax,eax
    cmp qword [http_req_count],0
    jne .ret
%endif
    mov rcx,rdx
    rep movsb
    mov eax,1
.ret:
    ret

sim_submit:
%ifdef GPU_TARGET_POLARIS
    lea rdi,[sim_fence]                 ; submits and waits: eax = 1 done, 0 timeout
    jmp sim_wait
%else
    ret
%endif

; rdi = semaphore, rsi = value the launch would write
sim_wait:
    mov ecx,SIM_LAUNCH_MS
%if SIM_FAULT
    cmp qword [http_req_count],0        ; armed by the first HTTP request
    je .healthy
%if SIM_FAULT==SIM_SLOW
    mov ecx,200
%elif SIM_FAULT==SIM_CRASH
    ud2
%elif SIM_FAULT==SIM_HANG
    xor eax,eax                         ; as after the 15 s timeout of m2_wait_u64
    ret
%endif
.healthy:
%endif
    call net_now_ms
    lea r8,[rax+rcx]
.busy:
    pause
    call net_now_ms
    cmp rax,r8
    jb .busy
    mov [rdi],rsi
    mov eax,1
    ret

align 8, db 0
sim_fence: dq 0
k_sim_gpu: db `GPU: SIMULATED, no shader runs, output is meaningless\r\n`,0

%ifndef GPU_TARGET_POLARIS
; What build/ga102_blobs.inc defines, so that the NVIDIA bring-up assembles
; without NVIDIA's firmware. It is never called.
ga102_booter_load_img:
ga102_booter_load_sigs:
ga102_gsp_rm_boot_img:
BOOTER_LOAD_CODE_OFF equ 0
BOOTER_LOAD_DATA_OFF equ 0
BOOTER_LOAD_DMEM_SIZE equ 0
BOOTER_LOAD_ENG_MASK equ 0
BOOTER_LOAD_IMEM_SIZE equ 0
BOOTER_LOAD_NUM_SIGS equ 0
BOOTER_LOAD_PATCH_LOC equ 0
BOOTER_LOAD_SIG_DMEM equ 0
BOOTER_LOAD_SIG_SIZE equ 0
BOOTER_LOAD_SIZE equ 0
BOOTER_LOAD_UCODE_ID equ 0
GSPRM_BOOT_APP_VER equ 0
GSPRM_BOOT_CODE_OFF equ 0
GSPRM_BOOT_DATA_OFF equ 0
GSPRM_BOOT_MANIFEST_OFF equ 0
GSPRM_BOOT_SIZE equ 0
%endif

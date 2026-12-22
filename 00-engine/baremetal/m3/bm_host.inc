; What the engine blobs m3 (dense) and m5 (qwen35-moe) need from the host: the GPU
; entry points, the Linux calls their code makes, and logging. BM_GETRANDOM adds
; SYS_getrandom.

; ---------------------------------------------------------------------------
; GPU entry points on the HAL (nvrm.o's are weak in the blob).
gpu_init:
    lea rax,[rel g_gpu]
    mov dword [rax+GPU_COMPUTE_CLASS],0xcec0   ; clcec0.h BLACKWELL_COMPUTE_B
    mov dword [rax+GPU_SASS_VERSION],QMD_SASS_SM120
    mov dword [rax+GPU_COPY_CLASS],0xcab5      ; clcab5.h BLACKWELL_DMA_COPY_B
    mov rax,[rel env]
    call [rax+M3E_GPU_INIT]
    test eax,eax
    jz .fail
    xor eax,eax
    ret
.fail:
    mov rax,-13
    ret

%macro via_env 2
%1:
    mov rax,[rel env]
    jmp [rax+%2]
%endmacro
via_env gpu_alloc, M3E_ALLOC
via_env gpu_submit_compute, M3E_SUBMIT_COMP
via_env gpu_submit_copy, M3E_SUBMIT_COPY
via_env gpu_wait_u64, M3E_WAIT_U64
via_env gpu_dma_copy, M3E_DMA_COPY

; ---------------------------------------------------------------------------
; bm_linux_syscall: rax = Linux x86-64 number, arguments rdi rsi rdx r10 r8
; r9; rax = result. Keeps every other register (a real syscall clobbers rcx
; and r11; keeping them is stricter).
bm_linux_syscall:
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push r12
    push rbp
    mov rbp,rsp                         ; Linux keeps the vector registers across
    and rsp,-16                         ; a syscall; firmware calls (MS ABI) may
    sub rsp,512                         ; not (xmm0-5), so save them here
    fxsave64 [rsp]
    mov rbx,[rel env]
    cmp eax,SYS_write
    je .write
    cmp eax,SYS_openat
    je .open
    cmp eax,SYS_close
    je .zero
    cmp eax,SYS_fstat
    je .fstat
    cmp eax,SYS_mmap
    je .mmap
    cmp eax,SYS_munmap
    je .munmap
    cmp eax,SYS_madvise
    je .zero
    cmp eax,SYS_clock_gettime
    je .clock
%ifdef BM_GETRANDOM
    cmp eax,SYS_getrandom
    je .getrandom
%endif
    cmp eax,SYS_exit_group
    je .exit
    cmp eax,SYS_exit
    je .exit
    ; anything else is a path the M3 blob does not expect: say so, ENOSYS
    mov r12d,eax
    lea rdi,[rel k_sys_bad]
    call log_cstr
    mov eax,r12d
    call log_dec
    mov rax,-38
    jmp .ret
.write:
    mov r12,rdx
    cmp edi,1
    jne .log
    cmp qword [rel sink_cb],0
    je .log
    mov rdi,rsi                         ; token bytes -> HTTP stream callback
    mov esi,edx
    mov rdx,[rel sink_ctx]
    call [rel sink_cb]
    cmp eax,1
    je .written
    mov qword [rel sink_stop],1
    cmp eax,-1
    jne .written
    mov qword [rel sink_stop],2
    jmp .written
.log:
    mov rdi,rsi
    mov rsi,rdx
    call [rbx+M3E_WRITE]
.written:
    mov rax,r12
    jmp .ret
.open:
    mov eax,3                           ; the model file
    jmp .ret
.fstat:
    cmp edi,3
    jne .ebadf
    mov rdi,rsi
    xor eax,eax
    mov ecx,144 / 8
    rep stosq
    mov rax,[rbx+M3E_GGUF_SIZE]
    mov [rsi+48],rax                    ; st_size
    xor eax,eax
    jmp .ret
.mmap:
    test r10d,0x20                      ; MAP_ANONYMOUS
    jnz .anon
    cmp r8d,3
    jne .ebadf
    mov rax,[rbx+M3E_GGUF_BASE]
    add rax,r9
    jmp .ret
.anon:
    mov rdi,rsi
    call [rbx+M3E_PAGES]
    test rax,rax
    jnz .ret
    mov rax,-12                         ; ENOMEM
    jmp .ret
.munmap:
    mov rax,rdi
    sub rax,[rbx+M3E_GGUF_BASE]
    cmp rax,[rbx+M3E_GGUF_SIZE]
    jb .zero                            ; the model stays where [bm-load] put it
    call [rbx+M3E_FREE]
    jmp .zero
.clock:
    mov r12,rsi
    rdtsc
    shl rdx,32
    or rax,rdx
    mov ecx,1000000
    mul rcx
    div qword [rbx+M3E_TSC_MS]          ; ns
    xor edx,edx
    mov ecx,1000000000
    div rcx
    mov [r12],rax
    mov [r12+8],rdx
    xor eax,eax
    jmp .ret
%ifdef BM_GETRANDOM
.getrandom:
    ; Fill rsi bytes at rdi using TSC-seeded xorshift64 (nonzero).
    mov r12,rsi
    rdtsc
    shl rdx,32
    or rax,rdx
    or rax,1
    xor ecx,ecx
.gr_lp:
    cmp rcx,r12
    jae .gr_done
    mov rdx,rax
    shr rdx,12
    xor rax,rdx
    mov rdx,rax
    shl rdx,25
    xor rax,rdx
    mov rdx,rax
    shr rdx,27
    xor rax,rdx
    mov [rdi+rcx],al
    inc rcx
    jmp .gr_lp
.gr_done:
    mov rax,r12
    jmp .ret
%endif
.exit:
    movsxd rax,edi
    neg rax
    sub rax,1000
    mov rsp,[rel exit_rsp]
    jmp blob_out
.ebadf:
    mov rax,-9
    jmp .ret
.zero:
    xor eax,eax
.ret:
    fxrstor64 [rsp]
    mov rsp,rbp
    pop rbp
    pop r12
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    ret

; log_cstr(rdi = NUL-terminated) / log_dec(eax): straight to the env
; console, for the emulator's own messages.
log_cstr:
    mov rsi,rdi
.len:
    cmp byte [rsi],0
    je .go
    inc rsi
    jmp .len
.go:
    sub rsi,rdi
    mov rax,[rel env]
    jmp [rax+M3E_WRITE]
log_dec:
    sub rsp,40
    lea rdi,[rsp+31]
    mov byte [rdi],10
    mov ecx,10
.d:
    xor edx,edx
    div ecx
    add dl,'0'
    dec rdi
    mov [rdi],dl
    test eax,eax
    jnz .d
    lea rsi,[rsp+32]
    sub rsi,rdi
    mov rax,[rel env]
    call [rax+M3E_WRITE]
    add rsp,40
    ret

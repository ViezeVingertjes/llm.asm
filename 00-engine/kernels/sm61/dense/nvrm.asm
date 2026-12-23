; Linux GPU driver for Pascal GP102 (GTX 1080 Ti), NVIDIA 580.x. The sm70 driver without nvidia-uvm:
; the resource manager (RM) in nvidia.ko owns the page tables and the channels run in its default address space.
;
; Same calls as sm70/dense/nvrm.asm, with these differences:
;   - gpu_init is gpu_open, gpu_open_compute, gpu_start_compute and gpu_open_copy; each returns 0 or a negative step
;   - no channel group: each channel has an engine of its own, as in NVIDIA's nvidia-push
;   - command rings are in system memory, USERD belongs to RM, and GPPut in USERD starts the work: no doorbell
;   - a semaphore holds 32 bits
;   - a pushbuffer starts on 128 bytes and has room up to the next multiple of 128 (hardware bug 1667921)

bits 64
default rel

%define NVRM_RM_ONLY
%include "nvrm_consts.inc"
%include "nvrm_consts_sm61.inc"

%macro NOTE_CALL 1
%ifidn %1, ioctl
    cmp     esi, IOCTL_NV_RM_FREE       ; follows a failed call; that one counts
    je      %%skip
    mov     [rel g_last_call], esi
    mov     rax, [rdx + 8]              ; holds the class of an alloc, the command of a control
    mov     [rel g_last_args], rax
%else
    mov     dword [rel g_last_call], CALL_%1
    mov     [rel g_last_args], rsi      ; the path of an open
%endif
    mov     dword [rel g_last_errno], 0
    mov     dword [rel g_gpu + GPU_LAST_ERR], 0
%%skip:
%endmacro

%macro NOTE_ERRNO 0
    test    rax, rax
    jns     %%ok
    mov     [rel g_last_errno], eax
%%ok:
%endmacro

%include "pb_sm61.inc"
%include "nvrm_rm.inc"

%define CH_HANDLE       0       ; u32
%define CH_ENGINE       4       ; u32
%define CH_PUT          8       ; u32
%define CH_RING         16      ; u64
%define CH_USERD        24      ; u64
%define CH_NOTIFIER     32      ; u64, 0 until the channel exists
%define CH_SIZE         40

%define LMEM_SIZE       (16 << 20)
; GP102 has one SM of 64 warps per TPC. 8 KiB per warp: QMD_CRS_SIZE and 192 bytes per thread, which no QMD gives out yet.
; Mesa (nvk_queue.c) aligns it to 0x8000 and before Volta sets THROTTLED to the same value.
%define LMEM_PER_TPC    0x80000

; RM reports a hung engine after about 4.3 seconds (nvrm_registry.h); a shorter wait would miss the reason.
%define WAIT_SECONDS    8

section .rodata
str_channel_error:  db "[ERR] GPU channel error", 10
str_channel_error_len equ $ - str_channel_error
str_bad_qmd:        db "[ERR] QMD: program not in the first 4 GiB of the low window, or too much shared memory", 10
str_bad_qmd_len equ $ - str_bad_qmd

section .bss
alignb 8
g_ch_comp:      resb CH_SIZE
g_ch_copy:      resb CH_SIZE
global g_last_call, g_last_args, g_last_errno, g_gpu_rc, g_ce_caps
g_last_args:    resq 1
g_last_call:    resd 1
g_last_errno:   resd 1
g_gpu_rc:       resd 1                  ; reason of a channel error (nverror.h)
g_ce_caps:      resw COPY_ENGINES       ; per copy engine 0x100 + first capability byte, 0 if RM does not know it

section .text
global rm_control
global gpu_open
global gpu_open_compute
global gpu_start_compute
global gpu_open_copy

; Submit the pushbuffer at r8 with rcx dwords and a release of %1's semaphore, then wait for it
%macro PB_RUN 1
    lea     r9, [r8 + 0x8000]
    inc     qword [rbx + GPU_SEM_SEQ]
    mov     r10, [rbx + GPU_SEM_SEQ]
    PB_RELEASE_SEM
    mov     rdi, r8
    mov     rsi, rcx
    call    %1
    mov     rdi, r9
    mov     rsi, r10
    call    gpu_wait_u64
    test    rax, rax
%endmacro

; ============================================================================
; gpu_submit_compute / gpu_submit_copy(rdi = pushbuf_va, rsi = num_dwords)
; ============================================================================
gpu_submit_copy:
    lea     r8, [rel g_ch_copy]
    jmp     submit
gpu_submit_compute:
    lea     r8, [rel g_ch_comp]
submit:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .ret
    mov     rax, rsi
.pad:
    test    al, 31
    jz      .padded
    mov     dword [rdi + rax*4], NVC06F_PB_NOP
    inc     rax
    jmp     .pad
.padded:
    ; gpentry = pushbuf_va | (num_dwords << 42) | (1 << 41)
    shl     rax, 42
    bts     rax, 41
    or      rax, rdi
    mov     ecx, [r8 + CH_PUT]
    mov     rdx, [r8 + CH_RING]
    mov     [rdx + rcx*8], rax
    inc     ecx
    and     ecx, GPFIFO_MASK
    mov     [r8 + CH_PUT], ecx
    mov     rdx, [r8 + CH_USERD]
    sfence
    mov     [rdx + USERD_GPPUT], ecx
    sfence
.ret:
    ret

; channel_error() -> eax = reason of the first channel error, 0 if both channels are well
channel_error:
    mov     rdx, [rel g_ch_comp + CH_NOTIFIER]
    test    rdx, rdx
    jz      .copy
    cmp     word [rdx + NOTIFIER_STATUS], 0
    jne     .bad
.copy:
    xor     eax, eax
    mov     rdx, [rel g_ch_copy + CH_NOTIFIER]
    test    rdx, rdx
    jz      .ret
    cmp     word [rdx + NOTIFIER_STATUS], 0
    je      .ret
.bad:
    mov     eax, [rdx + NOTIFIER_INFO32]
    test    eax, eax
    jnz     .ret
    dec     eax
.ret:
    ret

; ============================================================================
; gpu_wait_u64(rdi = cpu_ptr_to_sem, rsi = target_val) -> rax (0 ok, GPU_ERR_TIMEOUT, GPU_ERR_CHANNEL)
; The name is sm70's; the value is 32 bits here and may wrap.
; ============================================================================
gpu_wait_u64:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .poisoned
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16
    mov     r12, rdi
    mov     r13d, esi
    call    .seconds
    lea     rbx, [rax + WAIT_SECONDS + 1]   ; the clock is cut to whole seconds
    xor     r8d, r8d
.spin:
    mov     eax, [r12]
    sub     eax, r13d
    jns     .done
    pause
    inc     r8d
    test    r8d, 0x3ffff
    jnz     .spin
    call    channel_error
    test    eax, eax
    jnz     .channel_error
    call    .seconds
    cmp     rax, rbx
    jb      .spin
    lea     rsi, [rel str_gpu_timeout]
    mov     edx, str_gpu_timeout_len
    mov     ebx, GPU_ERR_TIMEOUT
    jmp     .fail
.channel_error:
    mov     [rel g_gpu_rc], eax
    lea     rsi, [rel str_channel_error]
    mov     edx, str_channel_error_len
    mov     ebx, GPU_ERR_CHANNEL
.fail:
    lock or dword [rel g_gpu_poisoned], 1
    mov     edi, 2
    mov     eax, SYS_write
    syscall
    movsxd  rax, ebx
    jmp     .ret
.done:
    lfence
    xor     eax, eax
.ret:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret
.poisoned:
    mov     rax, GPU_ERR_TIMEOUT
    ret
.seconds:                               ; -> rax; the frame's 16 bytes are above the return address
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [rsp + 8]
    mov     eax, SYS_clock_gettime
    syscall
    mov     rax, [rsp + 8]
    ret

%define DMA_COPY_LAUNCH NVC1B5_DMA_COPY_PITCH_NP_FLUSH
%include "nvrm_dma.inc"

; ============================================================================
; gpu_fill_qmd_base(rdi = qmd_ptr, rsi = prog_va, rdx = prog_sz,
;                   rcx = cbuf0_va, r8d = regs_count, r9d = shmem_bytes)
; A 256-byte QMD v02_01 for one thread; the caller sets grid, block, release and arguments.
; -> rax = 0, or GPU_ERR_QMD: then nothing is written and no later submit or wait works.
; ============================================================================
gpu_fill_qmd_base:
    mov     rax, PROGRAM_REGION
    sub     rsi, rax
    lea     rax, [rsi + rdx]
    or      rax, rsi
    shr     rax, 32
    jnz     .bad
    cmp     r9d, QMD_SHARED_MAX
    ja      .bad
    add     r9d, 0xff
    and     r9d, ~0xff
    mov     rdx, rcx
    mov     ecx, QMD_SIZE
    call    zero_mem

    mov     dword [rdi + 4*4], QMD_DW4_FLAGS
    mov     dword [rdi + 5*4], QMD_DW5_INVALIDATE
    mov     [rdi + 8*4], esi            ; PROGRAM_OFFSET
    mov     dword [rdi + 11*4], QMD_DW11_FLAGS
    mov     dword [rdi + 12*4], 1       ; grid
    mov     dword [rdi + 13*4], 1
    mov     dword [rdi + 14*4], 1
    mov     [rdi + 17*4], r9d           ; SHARED_MEMORY_SIZE
    mov     dword [rdi + 18*4], (1 << 16) | QMD_VERSION_V02_01
    mov     dword [rdi + 19*4], 0x00010001
    mov     dword [rdi + 20*4], 1       ; CONSTANT_BUFFER_VALID(0)
    mov     dword [rdi + 29*4], (1 << 27)   ; BARRIER_COUNT
    shl     r8d, 24
    mov     [rdi + 30*4], r8d           ; REGISTER_COUNT
    mov     dword [rdi + 31*4], QMD_CRS_SIZE
    mov     [rdi + 32*4], edx           ; CONSTANT_BUFFER 0, 768 bytes
    shr     rdx, 32
    or      edx, (0x30 << 19)
    mov     [rdi + 33*4], edx
    xor     eax, eax
    ret
.bad:
    lock or dword [rel g_gpu_poisoned], 1
    lea     rsi, [rel str_bad_qmd]
    mov     edx, str_bad_qmd_len
    mov     edi, 2
    mov     eax, SYS_write
    syscall
    mov     rax, GPU_ERR_QMD
    ret

; open_channel(rdi = channel struct, esi = engine type) -> eax = 1, or 0 on failure
open_channel:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     rbx, [rel g_active_gpu]
    mov     [r12 + CH_ENGINE], esi

    mov     edi, GPFIFO_NUM_ENTRIES * 8
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [r12 + CH_RING], rax

    mov     edi, 0x1000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_CACHED
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     qword [rax], 0
    mov     qword [rax + 8], 0
    mov     r13, rax
    push    rdx                         ; notifier handle

    lea     rdi, [rel g_tmp_params]
    mov     ecx, NVCHAN_SIZE
    call    zero_mem
    mov     rdx, rdi
    pop     rax
    mov     [rdx + NVCHAN_HOBJ_ERR], eax
    mov     eax, [rbx + GPU_HVIRTMEM]
    mov     [rdx + NVCHAN_HOBJ_BUF], eax
    mov     rax, [r12 + CH_RING]
    mov     [rdx + NVCHAN_GPFIFO_OFF], rax
    mov     dword [rdx + NVCHAN_GPFIFO_ENT], GPFIFO_NUM_ENTRIES
    mov     eax, [r12 + CH_ENGINE]
    mov     [rdx + NVCHAN_ENGINETYPE], eax
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, PASCAL_CHANNEL_GPFIFO_A
    mov     ecx, NVCHAN_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .fail
    mov     [r12 + CH_HANDLE], eax
    mov     [r12 + CH_NOTIFIER], r13

    lea     rdx, [rel g_tmp_params]
    mov     ecx, [r12 + CH_ENGINE]
    mov     [rdx], ecx
    mov     edi, eax
    mov     esi, NVA06F_CTRL_CMD_BIND
    mov     ecx, CTRL_BIND_SIZE
    call    rm_control
    test    eax, eax
    jnz     .fail

    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], 1              ; bEnable
    mov     edi, [r12 + CH_HANDLE]
    mov     esi, NVA06F_CTRL_CMD_GPFIFO_SCHEDULE
    mov     ecx, CTRL_SCHED_ACTUAL_SIZE
    call    rm_control
    test    eax, eax
    jnz     .fail

    ; Mapping the channel itself gives its USERD.
    mov     edi, [r12 + CH_HANDLE]
    mov     esi, USERD_SIZE
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    gpu_map_to_cpu
    test    rax, rax
    js      .fail
    add     rax, rdx
    mov     [r12 + CH_USERD], rax
    mov     eax, 1
    jmp     .ret
.fail:
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; find_copy_engine() -> eax = type of the first copy engine that does not share the graphics runlist, 0 if none
find_copy_engine:
    push    rbx
    push    r12
    mov     rbx, [rel g_active_gpu]
    mov     r12d, ENGINE_TYPE_COPY0
.next:
    lea     rdx, [rel g_tmp_params]
    mov     [rdx + CTRL_CE_CAPS_ENGINE], r12d
    mov     dword [rdx + CTRL_CE_CAPS_TBL], 0
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_CE_GET_CAPS_V2
    mov     ecx, CTRL_CE_CAPS_SIZE
    call    rm_control
    test    eax, eax
    jnz     .skip
    movzx   eax, byte [rel g_tmp_params + CTRL_CE_CAPS_TBL]
    bts     eax, 8
    lea     rdx, [rel g_ce_caps]
    mov     [rdx + r12*2 - ENGINE_TYPE_COPY0*2], ax
    test    al, CE_CAPS_GRCE
    jz      .found
.skip:
    inc     r12d
    cmp     r12d, ENGINE_TYPE_COPY0 + COPY_ENGINES
    jb      .next
    xor     r12d, r12d
.found:
    mov     eax, r12d
    pop     r12
    pop     rbx
    ret

; ============================================================================
; gpu_init(rdi = gpu_index) -> rax = 0 on success, negative error step on fail
; ============================================================================
gpu_init:
    call    gpu_open
    test    rax, rax
    js      .ret
    call    gpu_open_compute
    test    rax, rax
    js      .ret
    call    gpu_start_compute
    test    rax, rax
    js      .ret
    call    gpu_open_copy
.ret:
    ret

%macro ERR_RET 1-*
%rep %0
.err%1:
    mov     rax, -%1
    jmp     .ret
%rotate 1
%endrep
%endmacro

; gpu_open(rdi = gpu_index): client, device, subdevice and address space. After it gpu_alloc works.
gpu_open:
    push    rbx
    push    r12
    lea     rbx, [rel g_gpu]
    mov     [rel g_active_gpu], rbx
    cmp     rdi, 64
    jae     .err7
    mov     r12d, edi
    mov     rdi, rbx
    mov     ecx, GPU_CTX_SIZE
    call    zero_mem
    mov     rax, GPU_LOW_VA_BASE
    mov     [rbx + GPU_LOW_VA_CUR], rax
    mov     rax, GPU_HIGH_VA_BASE
    mov     [rbx + GPU_HIGH_VA_CUR], rax

    lea     rdi, [rel str_dev_ctl]
    call    open_rw
    test    rax, rax
    js      .err1
    mov     [rbx + GPU_FD_CTL], eax

    xor     edi, edi
    mov     esi, NV01_ROOT_CLIENT
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    rm_alloc
    test    eax, eax
    jz      .err4
    mov     [rbx + GPU_HROOT], eax

%include "nvrm_card.inc"

    xor     eax, eax
    jmp     .ret
ERR_RET 1, 4, 6, 7, 8, 9, 10, 11, 12
.ret:
    pop     r12
    pop     rbx
    ret

; gpu_open_compute(): a channel on the graphics engine, and the pushbuffer that gpu_dma_copy also uses
gpu_open_compute:
    push    rbx
    mov     rbx, [rel g_active_gpu]
    mov     edi, 0x10000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    gpu_alloc
    test    rax, rax
    jz      .err20
    mov     [rbx + GPU_INIT_PB_VA], rax
    mov     qword [rax + 0x8000], 0

    lea     rdi, [rel g_ch_comp]
    mov     esi, ENGINE_TYPE_GRAPHICS
    call    open_channel
    test    eax, eax
    jz      .err21

    ; Highest clocks; without the boost the card works too.
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + CTRL_BOOST_FLAGS], PERF_BOOST_FLAGS
    mov     dword [rdx + CTRL_BOOST_DURATION], 0xffffffff
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_PERF_BOOST
    mov     ecx, CTRL_BOOST_SIZE
    call    rm_control
    xor     eax, eax
    jmp     .ret
ERR_RET 20, 21
.ret:
    pop     rbx
    ret

; gpu_start_compute(): the compute class on that channel, with its memory windows
gpu_start_compute:
    push    rbx
    mov     rbx, [rel g_active_gpu]
    mov     edi, LMEM_SIZE
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err22
    mov     [rbx + GPU_LMEM_VA], rax

    mov     edi, [rel g_ch_comp + CH_HANDLE]
    mov     esi, PASCAL_COMPUTE_B
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err23

    mov     r8, [rbx + GPU_INIT_PB_VA]
    xor     ecx, ecx
    PB      NVM_HDR(1, NVC3C0_SET_OBJECT, 1), PASCAL_COMPUTE_B
    PB      NVM_HDR(1, NVC1C0_SET_SHADER_EXCEPTIONS, 1), 1
    PB      NVM_HDR(1, NVC1C0_SET_PROGRAM_REGION_A, 2), PROGRAM_REGION >> 32, PROGRAM_REGION & 0xffffffff
    PB      NVM_HDR(1, NVC3C0_SET_SHADER_LOCAL_MEM_WIN_A, 2), GPU_LOCAL_MEM_WINDOW >> 32, GPU_LOCAL_MEM_WINDOW & 0xffffffff
    PB      NVM_HDR(1, NVC3C0_SET_SHADER_SHARED_MEM_WIN_A, 2), GPU_SHARED_MEM_WINDOW >> 32, GPU_SHARED_MEM_WINDOW & 0xffffffff
    mov     rdx, [rbx + GPU_LMEM_VA]
    mov     rax, rdx
    shr     rax, 32
    PB      NVM_HDR(1, NVC3C0_SET_SHADER_LOCAL_MEM_A, 2), eax, edx
    PB      NVM_HDR(1, NVC3C0_SET_SHADER_LOCAL_MEM_NT_A, 3), 0, LMEM_PER_TPC, 0xff
    PB      NVM_HDR(1, NVC1C0_SET_SHADER_LOCAL_MEM_T_A, 3), 0, LMEM_PER_TPC, 0xff
    PB_RUN  gpu_submit_compute
    jnz     .err24
    xor     eax, eax
    jmp     .ret
ERR_RET 22, 23, 24
.ret:
    pop     rbx
    ret

; gpu_open_copy(): a channel on a copy engine. After it gpu_dma_copy works.
gpu_open_copy:
    push    rbx
    mov     rbx, [rel g_active_gpu]
    call    find_copy_engine
    test    eax, eax
    jz      .err25
    lea     rdi, [rel g_ch_copy]
    mov     esi, eax
    call    open_channel
    test    eax, eax
    jz      .err26

    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + NVCOPY_VERSION], 1
    mov     eax, [rel g_ch_copy + CH_ENGINE]
    mov     [rdx + NVCOPY_ENGINETYPE], eax
    mov     edi, [rel g_ch_copy + CH_HANDLE]
    mov     esi, PASCAL_DMA_COPY_B
    mov     ecx, NVCOPY_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err27

    mov     r8, [rbx + GPU_INIT_PB_VA]
    xor     ecx, ecx
    PB      NVM_HDR(4, NVC3C0_SET_OBJECT, 1), PASCAL_DMA_COPY_B
    PB_RUN  gpu_submit_copy
    jnz     .err28
    xor     eax, eax
    jmp     .ret
ERR_RET 25, 26, 27, 28
.ret:
    pop     rbx
    ret

%include "nvrm_print.inc"

section .rodata
str_gpu_timeout: db "[ERR] GPU wait timeout (8s)!", 10
str_gpu_timeout_len equ $ - str_gpu_timeout

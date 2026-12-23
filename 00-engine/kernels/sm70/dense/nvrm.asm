; ============================================================================
; nvrm.asm - Pure x86-64 NASM NVIDIA 580.x Volta GV100 NVRM/UVM GPU Driver
;
; Zero libcuda.so. Zero libcudart. Zero libc. Zero C code.
; Talks directly to /dev/nvidiactl, /dev/nvidia<N>, and /dev/nvidia-uvm
; using raw Linux x86-64 syscalls (openat, ioctl, mmap, close).
;
; Exports:
;   gpu_init(rdi = gpu_index) -> rax (0 on success, <0 error stage code)
;   gpu_alloc(rdi = size, rsi = flags) -> rax = gpu_va (0 on fail), rdx = hMemory
;       flags bit 0: 1 = sysmem (uncached PCI), 0 = VRAM (GDDR6X)
;       flags bit 1: 1 = cpu_access (mmap at same VA -> CPU ptr == GPU VA!)
;       flags bit 2: 1 = contiguous
;       flags bit 3: 1 = force_low VA (<40-bit, required for semaphores/GPFIFO)
;       flags bit 4: 1 = write-combined CPU mapping
;   gpu_submit_compute(rdi = pushbuf_va, rsi = num_dwords) -> void
;   gpu_submit_copy(rdi = pushbuf_va, rsi = num_dwords) -> void
;   gpu_wait_u64(rdi = cpu_ptr_to_sem, rsi = target_val) -> rax (0 on ok, GPU_ERR_TIMEOUT on timeout/poisoned)
;   gpu_dma_copy(rdi = dst_va, rsi = src_va, rdx = size_bytes) -> rax (0 on ok, GPU_ERR_TIMEOUT on timeout/poisoned)
;   gpu_fill_qmd_base(rdi = qmd_ptr, rsi = prog_va, rdx = prog_sz,
;                     rcx = cbuf0_va, r8 = regs_bar_packed, r9 = shmem_bytes)
;   g_gpu - global GPU context struct
; ============================================================================

bits 64
default rel

%include "nvrm_consts.inc"
%include "pb_sem.inc"

%include "pb.inc"
%include "nvrm_rm.inc"

; GPFIFO layout inside 3 MiB buffer:
;   Compute ring:  offset 0x000000 (0x10000 entries * 8B = 0x80000)
;   Compute USERD: offset 0x080000 (GPPut at +140)
;   Copy ring:     offset 0x100000 (0x10000 entries * 8B = 0x80000)
;   Copy USERD:    offset 0x180000 (GPPut at +140)
%define GPFIFO_COMP_OFF     0x000000
%define GPFIFO_COMP_USERD   0x080000
%define GPFIFO_COPY_OFF     0x100000
%define GPFIFO_COPY_USERD   0x180000

; ============================================================================
; gpu_submit_compute(rdi = pushbuf_va, rsi = num_dwords)
; ============================================================================
gpu_submit_compute:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sc_poisoned
    push    r9
    push    r10
    mov     r8, [rel g_active_gpu]
    mov     rcx, [r8 + GPU_COMP_PUT]
    mov     r9, rcx
    and     r9, GPFIFO_MASK             ; slot = put & 0xffff
    ; gpentry = pushbuf_va | (num_dwords << 42) | (1 << 41)
    mov     rax, rsi
    shl     rax, 42
    mov     rdx, (1 << 41)
    or      rax, rdx
    or      rax, rdi
    mov     r10, [r8 + GPU_GPFIFO_VA]
    mov     [r10 + r9*8 + GPFIFO_COMP_OFF], rax
    inc     rcx
    mov     [r8 + GPU_COMP_PUT], rcx
    and     ecx, GPFIFO_MASK
    sfence
    mov     dword [r10 + GPFIFO_COMP_USERD + USERD_GPPUT], ecx
    sfence
    mov     r11, [r8 + GPU_MMIO_PTR]
    mov     eax, [r8 + GPU_TOKEN_COMP]
    mov     dword [r11 + USERMODE_DOORBELL_OFF], eax
    sfence
    pop     r10
    pop     r9
.sc_poisoned:
    ret

; ============================================================================
; gpu_submit_copy(rdi = pushbuf_va, rsi = num_dwords)
; ============================================================================
gpu_submit_copy:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sy_poisoned
    push    r9
    push    r10
    mov     r8, [rel g_active_gpu]
    mov     rcx, [r8 + GPU_COPY_PUT]
    mov     r9, rcx
    and     r9, GPFIFO_MASK
    mov     rax, rsi
    shl     rax, 42
    mov     rdx, (1 << 41)
    or      rax, rdx
    or      rax, rdi
    mov     r10, [r8 + GPU_GPFIFO_VA]
    mov     [r10 + r9*8 + GPFIFO_COPY_OFF], rax
    inc     rcx
    mov     [r8 + GPU_COPY_PUT], rcx
    and     ecx, GPFIFO_MASK
    sfence
    mov     dword [r10 + GPFIFO_COPY_USERD + USERD_GPPUT], ecx
    sfence
    mov     r11, [r8 + GPU_MMIO_PTR]
    mov     eax, [r8 + GPU_TOKEN_COPY]
    mov     dword [r11 + USERMODE_DOORBELL_OFF], eax
    sfence
    pop     r10
    pop     r9
.sy_poisoned:
    ret

; ============================================================================
; gpu_wait_u64(rdi = cpu_ptr_to_sem, rsi = target_val) -> rax (0 ok, GPU_ERR_TIMEOUT)
; ============================================================================
gpu_wait_u64:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .poisoned_fast
    push    rbx
    push    r12
    push    r13
    sub     rsp, 32
    mov     r12, rdi
    mov     r13, rsi
    ; Record start time (CLOCK_MONOTONIC)
    mov     edi, CLOCK_MONOTONIC
    mov     rsi, rsp
    mov     eax, SYS_clock_gettime
    syscall
    mov     rbx, [rsp]                  ; start tv_sec
    add     rbx, 3                      ; 3-second hard timeout
    xor     ecx, ecx
    lfence
.spin:
    mov     rax, [r12]
    cmp     rax, r13
    jae     .done
    pause
    inc     ecx
    test    ecx, 0x3ffff
    jnz     .spin
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [rsp + 16]
    mov     eax, SYS_clock_gettime
    syscall
    cmp     [rsp + 16], rbx
    jb      .spin
    ; Timeout! Latch sticky poison flag atomically, warn on stderr, and return GPU_ERR_TIMEOUT
    lock or dword [rel g_gpu_poisoned], 1
    mov     edi, 2
    lea     rsi, [rel str_gpu_timeout]
    mov     edx, str_gpu_timeout_len
    mov     eax, SYS_write
    syscall
    mov     rax, GPU_ERR_TIMEOUT
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret
.poisoned_fast:
    mov     rax, GPU_ERR_TIMEOUT
    ret
.done:
    lfence
    xor     eax, eax
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret

; PB_SEM_REL64 and a non-stalling interrupt
%macro PB_RELEASE_SEM 0
    PB_SEM_REL64 NVC36F_SEM_ADDR_LO, NVC36F_SEM_EXEC_REL64

    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC36F_NON_STALL_INTR, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
%endmacro

%define DMA_COPY_LAUNCH NVC3B5_DMA_COPY_PITCH_NP
%include "nvrm_dma.inc"

; ============================================================================
; gpu_fill_qmd_base(rdi = qmd_ptr, rsi = prog_va, rdx = prog_sz,
;                   rcx = cbuf0_va, r8d = regs_count, r9d = shmem_bytes)
; Initializes a 256-byte Volta NVC3C0_QMDV02_02 struct + cbuf0 driver window headers.
; Caller then sets grid (dw12/13/14), block (dw18/19), args at cbuf0+0x160,
; and optional release0 or dependent_qmd0.
; ============================================================================
gpu_fill_qmd_base:
    push    rbx
    push    r12
    mov     rbx, rdi                    ; qmd_ptr
    mov     r12, rcx                    ; cbuf0_va

    ; Zero 256-byte QMD
    mov     rcx, 256
    call    zero_mem

    ; dw4, dw5, dw11: standard Volta sm_70 QMDv02_02 flags
    mov     dword [rbx + 4*4],  QMD_DW4_FLAGS
    mov     dword [rbx + 5*4],  QMD_DW5_INVALIDATE
    mov     dword [rbx + 11*4], QMD_DW11_FLAGS

    ; Default grid = (1, 1, 1)
    mov     dword [rbx + 12*4], 1
    mov     dword [rbx + 13*4], 1
    mov     dword [rbx + 14*4], 1

    ; Uniform 32KB SMEM / 96KB L1 carveout (smem_cfg = 9) on Volta (max = 0x19 = 96KB)
    cmp     r9d, 0x400
    jae     .smem_min_ok
    mov     r9d, 0x400
.smem_min_ok:
    mov     eax, 9                      ; 32KB SMEM / 96KB L1
    ; dw17: shmem[17:0] | (smem_cfg << 18) | (0x19 << 25)
    mov     ecx, r9d
    and     ecx, 0x3ffff
    mov     r10d, eax
    shl     r10d, 18
    or      ecx, r10d
    or      ecx, (QMD_MAX_SMEM_CFG_VOLTA << 25)
    mov     [rbx + 17*4], ecx

    ; dw18: QMDv02_02 (0x22) | (block_x=1 << 16)
    mov     dword [rbx + 18*4], (1 << 16) | QMD_VERSION_V02_02
    ; dw19: (block_y=1) | (block_z=1 << 16)
    mov     dword [rbx + 19*4], 0x00010001

    ; dw20: CBUF0_VALID(1) | (regs << 8) | (smem_cfg << 17)
    mov     ecx, r8d
    and     ecx, 0x1ff
    shl     ecx, 8
    or      ecx, 1
    shl     eax, 17
    or      ecx, eax
    mov     [rbx + 20*4], ecx

    ; dw29: SHADER_LOCAL_MEM_LOW_SIZE=0 | BARRIER_COUNT=1 (bit 27 -> 0x08000000)
    mov     dword [rbx + 29*4], (1 << 27)

    ; dw30: SHADER_LOCAL_MEM_HIGH_SIZE=0 | REGISTER_COUNT[31:24] (legacy 8-bit regs)
    mov     ecx, r8d
    cmp     ecx, 255
    jbe     .reg8_ok
    mov     ecx, 255
.reg8_ok:
    shl     ecx, 24
    mov     [rbx + 30*4], ecx

    ; dw31: SHADER_LOCAL_MEM_CRS_SIZE=0 | SASS_VERSION[31:24] = 0x70 (Volta SM70!)
    mov     dword [rbx + 31*4], (QMD_SASS_SM70 << 24)

    ; dw32, dw33: CONSTANT_BUFFER_0 (addr = cbuf0_va, inv=0, size_sh4 = 0x30 -> 768B)
    mov     [rbx + 32*4], r12d
    mov     rax, r12
    shr     rax, 32
    and     eax, 0x1ffff
    or      eax, (0x30 << 19)
    mov     [rbx + 33*4], eax

    ; dw48, dw49: 64-bit PROGRAM_ADDRESS = prog_va (Volta QMDv02_02!)
    mov     [rbx + 48*4], esi
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0x1ffff
    mov     [rbx + 49*4], eax

    ; Populate cbuf0 driver window headers at +0x18..+0x2c
    mov     rax, GPU_SHARED_MEM_WINDOW
    mov     [r12 + 0x18], rax
    mov     rax, GPU_LOCAL_MEM_WINDOW
    mov     [r12 + 0x20], rax
    mov     qword [r12 + 0x28], 0xfffdc0

    pop     r12
    pop     rbx
    ret

; ============================================================================
; gpu_init(rdi = gpu_index) -> rax = 0 on success, negative error step on fail
; ============================================================================
gpu_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    lea     rbx, [rel g_gpu]
    mov     [rel g_active_gpu], rbx
    cmp     rdi, 64                     ; requested gpu_index (0..63)
    jae     .err7
    mov     r12d, edi
    mov     rdi, rbx
    mov     rcx, GPU_CTX_SIZE
    call    zero_mem

    mov     rax, GPU_LOW_VA_BASE
    mov     [rbx + GPU_LOW_VA_CUR], rax
    mov     rax, GPU_HIGH_VA_BASE
    mov     [rbx + GPU_HIGH_VA_CUR], rax

    ; Step 1: Open /dev/nvidiactl, /dev/nvidia-uvm (x2)
    lea     rdi, [rel str_dev_ctl]
    call    open_rw
    test    rax, rax
    js      .err1
    mov     [rbx + GPU_FD_CTL], eax

    lea     rdi, [rel str_dev_uvm]
    call    open_rw
    test    rax, rax
    js      .err2
    mov     [rbx + GPU_FD_UVM], eax

    lea     rdi, [rel str_dev_uvm]
    call    open_rw
    test    rax, rax
    js      .err3
    mov     [rbx + GPU_FD_UVM2], eax

    ; Step 2: RM_ALLOC(NV01_ROOT_CLIENT)
    xor     edi, edi
    mov     esi, NV01_ROOT_CLIENT
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    rm_alloc
    test    eax, eax
    jz      .err4
    mov     [rbx + GPU_HROOT], eax

    ; Step 3: UVM_INITIALIZE + UVM_MM_INITIALIZE (ignore MM_INIT error like CUDA/tinygrad)
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_INIT_SIZE
    call    zero_mem
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_INITIALIZE
    lea     rdx, [rel g_tmp_params]
    call    do_ioctl
    test    rax, rax
    js      .err5
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_INIT_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err5

    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_FD_UVM]
    mov     [rdx + UVM_MM_INIT_FD], eax
    mov     dword [rdx + UVM_MM_INIT_STATUS], 0
    mov     edi, [rbx + GPU_FD_UVM2]
    mov     rsi, IOCTL_UVM_MM_INITIALIZE
    call    do_ioctl                    ; non-fatal if EBUSY / already initialized

    ; Steps 4-6: pick the card, then its device, subdevice and virtual memory object
%include "nvrm_card.inc"

    ; Alloc VOLTA_USERMODE_A (0xC361) and map BAR0 doorbell (64KB)
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, VOLTA_USERMODE_A
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err13
    mov     [rbx + GPU_HUSERMODE], eax

    mov     edi, eax
    mov     rsi, 0x10000
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d                    ; device MMIO (not sysmem)
    call    gpu_map_to_cpu
    test    rax, rax
    js      .err14
    mov     [rbx + GPU_MMIO_PTR], rax

    ; Step 7: PERF_BOOST to max P0 clocks!
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + CTRL_BOOST_FLAGS], PERF_BOOST_FLAGS
    mov     dword [rdx + CTRL_BOOST_DURATION], 0xffffffff
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_PERF_BOOST
    mov     ecx, CTRL_BOOST_SIZE
    call    rm_control                  ; ignore failure on non-boostable configs

    ; Step 8: Alloc FERMI_VASPACE_A + Get GPU UUID + UVM_REGISTER_GPU + UVM_REGISTER_GPU_VASPACE
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVVASPACE_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + NVVASPACE_FLAGS], VASPACE_FLAGS_UVM
    mov     rax, 0x0001fffffb000000
    mov     [rdx + NVVASPACE_VASIZE], rax
    mov     qword [rdx + NVVASPACE_VABASE], 0x1000
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, FERMI_VASPACE_A
    mov     ecx, NVVASPACE_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err15
    mov     [rbx + GPU_HVASPACE], eax

    ; Get binary 16-byte GPU UUID
    lea     rdi, [rel g_tmp_params]
    mov     rcx, CTRL_GID_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + CTRL_GID_FLAGS], 2         ; FORMAT_BINARY
    mov     dword [rdx + CTRL_GID_LENGTH], 16
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_GPU_GET_GID_INFO
    mov     ecx, CTRL_GID_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err16
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rdx + CTRL_GID_DATA]
    mov     [rbx + GPU_UUID], rax
    mov     rax, [rdx + CTRL_GID_DATA + 8]
    mov     [rbx + GPU_UUID + 8], rax

    ; UVM_REGISTER_GPU
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGGPU_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGGPU_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGGPU_UUID + 8], rax
    mov     dword [rdx + UVM_REGGPU_RMFD], -1
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_GPU
    call    do_ioctl
    test    rax, rax
    js      .err17
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGGPU_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err17

    ; UVM_REGISTER_GPU_VASPACE
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGVA_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGVA_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGVA_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGVA_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGVA_HCLIENT], eax
    mov     eax, [rbx + GPU_HVASPACE]
    mov     [rdx + UVM_REGVA_HVASPACE], eax
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_GPU_VASPACE
    call    do_ioctl
    test    rax, rax
    js      .err18
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGVA_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err18

    ; Step 9: Alloc KEPLER_CHANNEL_GROUP_A + FERMI_CONTEXT_SHARE_A
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHGRP_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + NVCHGRP_ENGINETYPE], ENGINE_TYPE_GRAPHICS
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, KEPLER_CHANNEL_GROUP_A
    mov     ecx, NVCHGRP_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err19
    mov     [rbx + GPU_HCHGRP], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCTXSHARE_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_HVASPACE]
    mov     [rdx + NVCTXSHARE_HVASPACE], eax
    mov     dword [rdx + NVCTXSHARE_FLAGS], CTXSHARE_FLAGS_ASYNC
    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, FERMI_CONTEXT_SHARE_A
    mov     ecx, NVCTXSHARE_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err20
    mov     [rbx + GPU_HCTXSHARE], eax

    ; Step 10: Allocate 3 MiB contiguous VRAM for GPFIFO rings + USERD (CPU WC mapped)
    mov     rdi, (3 << 20)
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_CONTIG | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .err21
    mov     [rbx + GPU_GPFIFO_VA], rax
    mov     [rbx + GPU_GPFIFO_HMEM], edx

    ; Allocate 4 MiB sysmem error notifier for Compute channel
    mov     rdi, (4 << 20)
    mov     rsi, GPU_ALLOC_SYSMEM
    call    gpu_alloc
    test    rax, rax
    jz      .err22
    mov     r13d, edx                   ; r13d = hMem_notifier_comp

    ; Create Compute GPFIFO channel (VOLTA_CHANNEL_GPFIFO_A = 0xC36F)
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHAN_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     [rdx + NVCHAN_HOBJ_ERR], r13d
    mov     eax, [rbx + GPU_GPFIFO_HMEM]
    mov     [rdx + NVCHAN_HOBJ_BUF], eax
    mov     [rdx + NVCHAN_HUSERD_MEM], eax
    mov     rax, [rbx + GPU_GPFIFO_VA]
    add     rax, GPFIFO_COMP_OFF
    mov     [rdx + NVCHAN_GPFIFO_OFF], rax
    mov     dword [rdx + NVCHAN_GPFIFO_ENT], GPFIFO_NUM_ENTRIES
    mov     eax, [rbx + GPU_HCTXSHARE]
    mov     [rdx + NVCHAN_HCTXSHARE], eax
    mov     qword [rdx + NVCHAN_USERD_OFF], GPFIFO_COMP_USERD

    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, VOLTA_CHANNEL_GPFIFO_A
    mov     ecx, NVCHAN_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err23
    mov     [rbx + GPU_HCH_COMP], eax

    ; Attach VOLTA_COMPUTE_A (0xC3C0) to Compute channel
    mov     edi, eax
    mov     esi, VOLTA_COMPUTE_A
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err24
    mov     [rbx + GPU_HOBJ_COMP], eax

    ; Get work submit token for Compute channel
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], -1
    mov     edi, [rbx + GPU_HCH_COMP]
    mov     esi, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN
    mov     ecx, CTRL_TOKEN_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err25
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx]
    mov     [rbx + GPU_TOKEN_COMP], eax

    ; UVM_REGISTER_CHANNEL for Compute channel (64MB low VA range)
    mov     rdi, 0x4000000
    mov     rsi, 0x1000
    mov     edx, 1
    call    alloc_va
    mov     r14, rax
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGCH_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGCH_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGCH_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGCH_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGCH_HCLIENT], eax
    mov     eax, [rbx + GPU_HCH_COMP]
    mov     [rdx + UVM_REGCH_HCHAN], eax
    mov     [rdx + UVM_REGCH_BASE], r14
    mov     qword [rdx + UVM_REGCH_LENGTH], 0x4000000
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_CHANNEL
    call    do_ioctl
    test    rax, rax
    js      .err26
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGCH_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err26

    ; Step 11: Create Copy GPFIFO channel + VOLTA_DMA_COPY_A (0xC3B5)
    mov     rdi, (4 << 20)
    mov     rsi, GPU_ALLOC_SYSMEM
    call    gpu_alloc
    test    rax, rax
    jz      .err27
    mov     r13d, edx

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHAN_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     [rdx + NVCHAN_HOBJ_ERR], r13d
    mov     eax, [rbx + GPU_GPFIFO_HMEM]
    mov     [rdx + NVCHAN_HOBJ_BUF], eax
    mov     [rdx + NVCHAN_HUSERD_MEM], eax
    mov     rax, [rbx + GPU_GPFIFO_VA]
    add     rax, GPFIFO_COPY_OFF
    mov     [rdx + NVCHAN_GPFIFO_OFF], rax
    mov     dword [rdx + NVCHAN_GPFIFO_ENT], GPFIFO_NUM_ENTRIES
    mov     eax, [rbx + GPU_HCTXSHARE]
    mov     [rdx + NVCHAN_HCTXSHARE], eax
    mov     qword [rdx + NVCHAN_USERD_OFF], GPFIFO_COPY_USERD

    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, VOLTA_CHANNEL_GPFIFO_A
    mov     ecx, NVCHAN_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err28
    mov     [rbx + GPU_HCH_COPY], eax

    mov     edi, eax
    mov     esi, VOLTA_DMA_COPY_A
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err29
    mov     [rbx + GPU_HOBJ_COPY], eax

    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], -1
    mov     edi, [rbx + GPU_HCH_COPY]
    mov     esi, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN
    mov     ecx, CTRL_TOKEN_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err30
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx]
    mov     [rbx + GPU_TOKEN_COPY], eax

    ; UVM_REGISTER_CHANNEL for Copy channel
    mov     rdi, 0x4000000
    mov     rsi, 0x1000
    mov     edx, 1
    call    alloc_va
    mov     r14, rax
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGCH_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGCH_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGCH_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGCH_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGCH_HCLIENT], eax
    mov     eax, [rbx + GPU_HCH_COPY]
    mov     [rdx + UVM_REGCH_HCHAN], eax
    mov     [rdx + UVM_REGCH_BASE], r14
    mov     qword [rdx + UVM_REGCH_LENGTH], 0x4000000
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_CHANNEL
    call    do_ioctl
    test    rax, rax
    js      .err31
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGCH_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err31

    ; Step 12: Schedule channel group (bEnable = 1)
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], 1
    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE
    mov     ecx, CTRL_SCHED_ACTUAL_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err32

    ; Step 13: Alloc 16 MiB VRAM for shader local memory + 64 KiB sysmem for init pushbuf & semaphores
    mov     rdi, (16 << 20)
    xor     esi, esi                    ; pure VRAM
    call    gpu_alloc
    test    rax, rax
    jz      .err33
    mov     [rbx + GPU_LMEM_VA], rax

    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .err34
    mov     [rbx + GPU_INIT_PB_VA], rax
    ; Zero semaphore at +0x8000
    mov     qword [rax + 0x8000], 0
    mov     qword [rbx + GPU_SEM_SEQ], 0

    ; Step 14: Initialize COMPUTE subchannel 1 (SET_OBJECT, memory windows, local mem) & wait
    mov     r8, rax                     ; pushbuf
    lea     r9, [r8 + 0x8000]           ; sem
    inc     qword [rbx + GPU_SEM_SEQ]
    mov     r10, [rbx + GPU_SEM_SEQ]

    xor     ecx, ecx
    ; SET_OBJECT(VOLTA_COMPUTE_A = 0xC3C0)
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SET_OBJECT, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], VOLTA_COMPUTE_A
    inc     ecx

    ; SET_SHADER_LOCAL_MEMORY_WINDOW_A/B
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SET_SHADER_LOCAL_MEM_WIN_A, 2)
    inc     ecx
    mov     rax, GPU_LOCAL_MEM_WINDOW
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], (GPU_LOCAL_MEM_WINDOW & 0xffffffff)
    inc     ecx

    ; SET_SHADER_SHARED_MEMORY_WINDOW_A/B
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SET_SHADER_SHARED_MEM_WIN_A, 2)
    inc     ecx
    mov     rax, GPU_SHARED_MEM_WINDOW
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], (GPU_SHARED_MEM_WINDOW & 0xffffffff)
    inc     ecx

    ; SET_SHADER_LOCAL_MEMORY_A/B
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SET_SHADER_LOCAL_MEM_A, 2)
    inc     ecx
    mov     rax, [rbx + GPU_LMEM_VA]
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     eax, [rbx + GPU_LMEM_VA]
    mov     [r8 + rcx*4], eax
    inc     ecx

    ; SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A/B/C (256KB per TPC, 0xff max SMs)
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SET_SHADER_LOCAL_MEM_NT_A, 3)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], 0x40000
    inc     ecx
    mov     dword [r8 + rcx*4], 0xff
    inc     ecx

    ; Release semaphore on subchannel 0
    PB_RELEASE_SEM

    mov     rdi, r8
    mov     rsi, rcx
    call    gpu_submit_compute

    mov     rdi, r9
    mov     rsi, r10
    call    gpu_wait_u64
    test    rax, rax
    js      .err36

    ; Step 15: Initialize COPY subchannel 4 (SET_OBJECT = 0xC3B5) & wait
    mov     r8, [rbx + GPU_INIT_PB_VA]
    lea     r9, [r8 + 0x8000]
    inc     qword [rbx + GPU_SEM_SEQ]
    mov     r10, [rbx + GPU_SEM_SEQ]

    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(4, NVC3C0_SET_OBJECT, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], VOLTA_DMA_COPY_A
    inc     ecx
    PB_RELEASE_SEM

    mov     rdi, r8
    mov     rsi, rcx
    call    gpu_submit_copy

    mov     rdi, r9
    mov     rsi, r10
    call    gpu_wait_u64
    test    rax, rax
    js      .err37

    xor     eax, eax                    ; SUCCESS!
    jmp     .ret

%macro ERR_RET 1
.err%1:
    mov     rax, -%1
    jmp     .ret
%endmacro
ERR_RET 1
ERR_RET 2
ERR_RET 3
ERR_RET 4
ERR_RET 5
ERR_RET 6
ERR_RET 7
ERR_RET 8
ERR_RET 9
ERR_RET 10
ERR_RET 11
ERR_RET 12
ERR_RET 13
ERR_RET 14
ERR_RET 15
ERR_RET 16
ERR_RET 17
ERR_RET 18
ERR_RET 19
ERR_RET 20
ERR_RET 21
ERR_RET 22
ERR_RET 23
ERR_RET 24
ERR_RET 25
ERR_RET 26
ERR_RET 27
ERR_RET 28
ERR_RET 29
ERR_RET 30
ERR_RET 31
ERR_RET 32
ERR_RET 33
ERR_RET 34
ERR_RET 36
ERR_RET 37

.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%include "nvrm_print.inc"

section .rodata
str_gpu_timeout: db "[ERR] GPU wait timeout (3s)!", 10
str_gpu_timeout_len equ $ - str_gpu_timeout
section .text

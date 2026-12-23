; State, RM calls and memory, shared by sm70 (nvrm.asm) and sm61.
; NVRM_RM_ONLY leaves nvidia-uvm out: the driver then owns the page tables.
; An includer may define NOTE_CALL and NOTE_ERRNO to record the last system call for its error text.
%ifnmacro NOTE_CALL 1
%macro NOTE_CALL 1
%endmacro
%endif
%ifnmacro NOTE_ERRNO 0
%macro NOTE_ERRNO 0
%endmacro
%endif

%include "nvrm_defs.inc"

; Entries of a command ring
%define GPFIFO_NUM_ENTRIES  0x10000
%define GPFIFO_MASK         0x0ffff

section .rodata
str_dev_ctl:    db "/dev/nvidiactl", 0
%ifndef NVRM_RM_ONLY
str_dev_uvm:    db "/dev/nvidia-uvm", 0
%endif
str_dev_pfx:    db "/dev/nvidia", 0

section .bss
alignb 64
global g_gpu
global g_gpu_poisoned
g_gpu:          resb GPU_CTX_SIZE
g_active_gpu:   resq 1
g_gpu_poisoned: resd 1              ; sticky 1 once gpu_wait_u64 hits a timeout

; Static ioctl scratch buffers (zero stack bloat!)
alignb 64
g_card_info:    resb CARDINFO_SIZE * 64         ; 4608 bytes
%ifndef NVRM_RM_ONLY
alignb 64
g_uvm_mapext:   resb UVM_MAPEXT_SIZE            ; 9264 bytes
%endif
alignb 64
g_tmp_params:   resb 512                        ; generic params scratch
g_dev_path:     resb 32                         ; "/dev/nvidiaX\0"

section .text
global gpu_init
global gpu_alloc
global gpu_submit_compute
global gpu_submit_copy
global gpu_wait_u64
global gpu_fill_qmd_base
global gpu_dma_copy
global sys_write_str
global sys_print_u64
global sys_print_hex64

; ----------------------------------------------------------------------------
; Internal helpers
; ----------------------------------------------------------------------------

; zero_mem(rdi = ptr, rcx = bytes)
zero_mem:
    push    rdi
    xor     eax, eax
    rep     stosb
    pop     rdi
    ret

; open_rw(rdi = path) -> rax = fd (or <0)
open_rw:
    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    mov     rdx, O_RDWR_CLOEXEC
    xor     r10d, r10d
    NOTE_CALL open
    mov     eax, SYS_openat
    syscall
    NOTE_ERRNO
    ret

; do_ioctl(rdi = fd, rsi = req, rdx = arg) -> rax
do_ioctl:
    NOTE_CALL ioctl
    mov     eax, SYS_ioctl
    syscall
    NOTE_ERRNO
    ret

; open_gpu_dev_fd() -> rax = fd (opens /dev/nvidia<minor> and registers ctl_fd)
open_gpu_dev_fd:
    push    rbx
    push    rsi
    push    rdi
    sub     rsp, 16
    mov     rbx, [rel g_active_gpu]
    lea     rdi, [rel g_dev_path]
    lea     rsi, [rel str_dev_pfx]
    mov     rcx, 11
    rep     movsb
    mov     eax, [rbx + GPU_MINOR]
    cmp     eax, 10
    jb      .od_1d
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    stosb
    mov     al, dl
.od_1d:
    add     al, '0'
    stosb
    mov     byte [rdi], 0
    lea     rdi, [rel g_dev_path]
    call    open_rw
    test    rax, rax
    js      .fail
    mov     rbx, rax
    mov     rcx, [rel g_active_gpu]
    mov     edx, [rcx + GPU_FD_CTL]
    mov     [rsp], edx
    mov     rdi, rbx
    mov     rsi, IOCTL_NV_REGISTER_FD
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .fail_close
    mov     rax, rbx
    add     rsp, 16
    pop     rdi
    pop     rsi
    pop     rbx
    ret
.fail_close:
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
    mov     rax, -1
.fail:
    add     rsp, 16
    pop     rdi
    pop     rsi
    pop     rbx
    ret

; rm_alloc(edi = hParent, esi = hClass, rdx = pParams, ecx = paramsSize, r8d = hRoot) -> eax = hNew (0 on error)
rm_alloc:
    push    rbx
    sub     rsp, NVOS21_SIZE + 8        ; 40B -> aligned
    mov     dword [rsp + NVOS21_HROOT], r8d
    mov     dword [rsp + NVOS21_HPARENT], edi
    mov     dword [rsp + NVOS21_HNEW], 0
    mov     dword [rsp + NVOS21_HCLASS], esi
    mov     qword [rsp + NVOS21_PPARMS], rdx
    mov     dword [rsp + NVOS21_PARMSSIZE], ecx
    mov     dword [rsp + NVOS21_STATUS], 0

    mov     rbx, [rel g_active_gpu]
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_ALLOC
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .err
    mov     eax, [rsp + NVOS21_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err
    mov     eax, [rsp + NVOS21_HNEW]
    add     rsp, NVOS21_SIZE + 8
    pop     rbx
    ret
.err:
    xor     eax, eax
    add     rsp, NVOS21_SIZE + 8
    pop     rbx
    ret

; rm_control(edi = hObject, esi = cmd, rdx = pParams, ecx = paramsSize) -> eax = status (0 = OK)
rm_control:
    push    rbx
    sub     rsp, NVOS54_SIZE + 8
    mov     rbx, [rel g_active_gpu]
    mov     eax, [rbx + GPU_HROOT]
    mov     dword [rsp + NVOS54_HCLIENT], eax
    mov     dword [rsp + NVOS54_HOBJECT], edi
    mov     dword [rsp + NVOS54_CMD], esi
    mov     dword [rsp + NVOS54_FLAGS], 0
    mov     qword [rsp + NVOS54_PARAMS], rdx
    mov     dword [rsp + NVOS54_PARAMSSIZE], ecx
    mov     dword [rsp + NVOS54_STATUS], 0

    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_CONTROL
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .err_sys
    mov     eax, [rsp + NVOS54_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    add     rsp, NVOS54_SIZE + 8
    pop     rbx
    ret
.err_sys:
    mov     dword [rbx + GPU_LAST_ERR], eax
    mov     eax, -1
    add     rsp, NVOS54_SIZE + 8
    pop     rbx
    ret

; gpu_map_to_cpu(edi = hMemory, rsi = size, rdx = target_va_or_0, ecx = map_flags, r8d = is_sysmem) -> rax = cpu_addr (or <0)
gpu_map_to_cpu:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, NVOS33FD_SIZE + 8      ; 5 pushes + 64 + 8 = 112 (16B aligned)
    mov     r12d, edi                   ; hMemory
    mov     r13, rsi                    ; size
    mov     r14, rdx                    ; target_va
    mov     r15d, ecx                   ; map_flags

    ; Open fresh fd: /dev/nvidiactl if sysmem, else /dev/nvidia<minor> + REGISTER_FD
    test    r8d, r8d
    jnz     .open_ctl
    call    open_gpu_dev_fd
    jmp     .got_fd
.open_ctl:
    lea     rdi, [rel str_dev_ctl]
    call    open_rw
.got_fd:
    test    rax, rax
    js      .fail
    mov     ebx, eax                    ; map_fd

    ; Zero NVOS33FD struct
    mov     rdi, rsp
    mov     rcx, NVOS33FD_SIZE
    call    zero_mem

    mov     r9, [rel g_active_gpu]
    mov     eax, [r9 + GPU_HROOT]
    mov     [rsp + NVOS33_HCLIENT], eax
    mov     eax, [r9 + GPU_HDEVICE]
    mov     [rsp + NVOS33_HDEVICE], eax
    mov     [rsp + NVOS33_HMEMORY], r12d
    mov     qword [rsp + NVOS33_OFFSET], 0
    mov     [rsp + NVOS33_LENGTH], r13
    mov     [rsp + NVOS33_FLAGS], r15d
    mov     [rsp + NVOS33_FD], ebx

    mov     edi, [r9 + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_MAP_MEMORY
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .fail_close
    mov     r9, [rel g_active_gpu]
    mov     eax, [rsp + NVOS33_STATUS]
    mov     [r9 + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail_close

    ; mmap(target_va, size, PROT_RW, MAP_SHARED | (MAP_FIXED if target_va), map_fd, 0)
    mov     r10d, MAP_SHARED
    test    r14, r14
    jz      .do_mmap
    or      r10d, MAP_FIXED
.do_mmap:
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, PROT_RW
    mov     r8d, ebx
    xor     r9d, r9d
    NOTE_CALL mmap
    mov     eax, SYS_mmap
    syscall
    NOTE_ERRNO
    ; Close map_fd after mmap (kernel holds mapping ref)
    push    rax
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    pop     rax
    test    rax, rax
    js      .fail
%ifdef NVRM_RM_ONLY
    ; A channel's USERD does not start on a page boundary; mmap returns the page.
    mov     edx, [rsp + NVOS33_PLINEAR]
    and     edx, 0xfff                  ; rdx = offset in the page
%endif
    jmp     .done

.fail_close:
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
.fail:
    mov     rax, -1
.done:
    add     rsp, NVOS33FD_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; alloc_va(rdi = size, rsi = align, edx = force_low) -> rax = va
alloc_va:
    lea     rcx, [rel g_gpu]
    test    edx, edx
    jnz     .low
    mov     rax, [rcx + GPU_HIGH_VA_CUR]
    dec     rsi
    add     rax, rsi
    not     rsi
    and     rax, rsi
    lea     r8, [rax + rdi]
    mov     [rcx + GPU_HIGH_VA_CUR], r8
    ret
.low:
    mov     rax, [rcx + GPU_LOW_VA_CUR]
    dec     rsi
    add     rax, rsi
    not     rsi
    and     rax, rsi
    lea     r8, [rax + rdi]
    mov     [rcx + GPU_LOW_VA_CUR], r8
    ret

; ============================================================================
; gpu_alloc(rdi = size, rsi = flags) -> rax = gpu_va (0 on error), rdx = hMemory
; ============================================================================
gpu_alloc:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, NVMEMALLOC_SIZE + 72   ; space for NVMEMALLOC(128) + NVOS46(64) + align

    mov     r12, rdi                    ; requested size
    mov     r13d, esi                   ; flags

    ; Determine page_size: 2 MiB if (!sysmem && size >= 8 MiB), else 4 KiB
    mov     r14, 0x1000                 ; page_size = 4KB
    test    r13d, GPU_ALLOC_SYSMEM
    jnz     .pg_ready
    cmp     r12, (8 << 20)
    jb      .pg_ready
    mov     r14, (2 << 20)              ; 2MB huge pages for big VRAM buffers
.pg_ready:
    ; Round size up to page_size
    lea     rax, [r14 - 1]
    add     r12, rax
    not     rax
    and     r12, rax                    ; r12 = aligned size

    ; Reserve GPU VA (low if cpu_access or LOW_VA flag)
    mov     edx, r13d
    and     edx, (GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    mov     rdi, r12
    mov     rsi, r14
    call    alloc_va
    mov     r15, rax                    ; r15 = va_addr

    ; Fill NV_MEMORY_ALLOCATION_PARAMS at [rsp]
    mov     rdi, rsp
    mov     rcx, NVMEMALLOC_SIZE
    call    zero_mem

    mov     rbx, [rel g_active_gpu]
    mov     eax, [rbx + GPU_HROOT]
    mov     [rsp + NVMEMALLOC_OWNER], eax
    mov     dword [rsp + NVMEMALLOC_FORMAT], 6
    mov     [rsp + NVMEMALLOC_MEMSIZE], r12
    mov     [rsp + NVMEMALLOC_ALIGN], r14
    lea     rax, [r12 - 1]
    mov     [rsp + NVMEMALLOC_LIMIT], rax

    test    r13d, GPU_ALLOC_SYSMEM
    jnz     .setup_sysmem

    ; VRAM allocation
    mov     dword [rsp + NVMEMALLOC_TYPE], NVOS32_TYPE_IMAGE
    mov     dword [rsp + NVMEMALLOC_FLAGS], NVOS32_FL_VRAM
    cmp     r14, (2 << 20)
    je      .vram_2m
    mov     eax, NVOS32_ATTR_VRAM_4K
    test    r13d, GPU_ALLOC_CONTIG
    jz      .vram_4k_set
    mov     eax, NVOS32_ATTR_VRAM_4K_C
.vram_4k_set:
    mov     dword [rsp + NVMEMALLOC_ATTR], eax
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_VRAM_4K
    jmp     .do_rm_alloc_mem
.vram_2m:
    mov     dword [rsp + NVMEMALLOC_ATTR], NVOS32_ATTR_VRAM_2M
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_VRAM_2M
.do_rm_alloc_mem:
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_LOCAL_USER
    jmp     .call_alloc_mem

.setup_sysmem:
    mov     dword [rsp + NVMEMALLOC_TYPE], NVOS32_TYPE_NOTIFIER
    mov     dword [rsp + NVMEMALLOC_FLAGS], NVOS32_FL_SYSMEM
    mov     dword [rsp + NVMEMALLOC_ATTR], NVOS32_ATTR_SYSMEM_4K
    test    r13d, GPU_ALLOC_CACHED
    jz      .sysmem_attr_ready
    or      dword [rsp + NVMEMALLOC_ATTR], 1 << 29 ; NVOS32_ATTR_COHERENCY_CACHED
.sysmem_attr_ready:
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_SYSMEM_4K
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_SYSTEM

.call_alloc_mem:
    mov     rdx, rsp
    mov     ecx, NVMEMALLOC_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .fail
    mov     ebp, eax                    ; ebp = hMemory

    ; Optional CPU mapping at exact same VA (MAP_FIXED)!
    test    r13d, GPU_ALLOC_CPU
    jz      .uvm_map
    mov     edi, ebp
    mov     rsi, r12
    mov     rdx, r15
    xor     ecx, ecx
    test    r13d, GPU_ALLOC_WC
    jz      .no_wc
    mov     ecx, NVOS33_FLAGS_WC
.no_wc:
    mov     r8d, r13d
    and     r8d, GPU_ALLOC_SYSMEM
    call    gpu_map_to_cpu
    cmp     rax, r15
    jne     .release_unmapped

.uvm_map:
%ifndef NVRM_RM_ONLY
    ; 1. UVM_CREATE_EXTERNAL_RANGE
    lea     rdi, [rsp + 128]
    mov     rcx, UVM_EXTRANGE_SIZE
    call    zero_mem
    mov     [rsp + 128 + UVM_EXTRANGE_BASE], r15
    mov     [rsp + 128 + UVM_EXTRANGE_LENGTH], r12
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_CREATE_EXTERNAL_RANGE
    lea     rdx, [rsp + 128]
    call    do_ioctl
    test    rax, rax
    js      .release_unmapped
    mov     eax, [rsp + 128 + UVM_EXTRANGE_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .release_unmapped
%endif

    ; 2. NV_ESC_RM_MAP_MEMORY_DMA (bind hMemory into virtmem at dmaOffset=va)
    lea     rdi, [rsp + 128]
    mov     rcx, NVOS46_SIZE
    call    zero_mem
    mov     eax, [rbx + GPU_HROOT]
    mov     [rsp + 128 + NVOS46_HCLIENT], eax
    mov     eax, [rbx + GPU_HDEVICE]
    mov     [rsp + 128 + NVOS46_HDEVICE], eax
    mov     eax, [rbx + GPU_HVIRTMEM]
    mov     [rsp + 128 + NVOS46_HDMA], eax
    mov     [rsp + 128 + NVOS46_HMEMORY], ebp
    mov     [rsp + 128 + NVOS46_LENGTH], r12
%ifdef NVRM_RM_ONLY
    ; The channel runs on this mapping, so its page size counts.
    mov     eax, NVOS46_FLAGS_MAP
    cmp     r14, 0x1000
    je      .page_flags
    mov     eax, NVOS46_FLAGS_MAP_2M
.page_flags:
    mov     [rsp + 128 + NVOS46_FLAGS], eax
%else
    mov     dword [rsp + 128 + NVOS46_FLAGS], NVOS46_FLAGS_MAP
%endif
    mov     [rsp + 128 + NVOS46_DMAOFFSET], r15
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_MAP_MEMORY_DMA
    lea     rdx, [rsp + 128]
    call    do_ioctl
    test    rax, rax
    js      .release_unmapped
    mov     eax, [rsp + 128 + NVOS46_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .release_unmapped

%ifndef NVRM_RM_ONLY
    ; 3. UVM_MAP_EXTERNAL_ALLOCATION
    lea     rdi, [rel g_uvm_mapext]
    mov     rcx, UVM_MAPEXT_SIZE
    call    zero_mem
    lea     rdi, [rel g_uvm_mapext]
    mov     [rdi + UVM_MAPEXT_BASE], r15
    mov     [rdi + UVM_MAPEXT_LENGTH], r12
    mov     rax, [rbx + GPU_UUID]
    mov     [rdi + UVM_MAPEXT_ATTRS], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdi + UVM_MAPEXT_ATTRS + 8], rax
    mov     dword [rdi + UVM_MAPEXT_ATTR_MTYPE], 1  ; ReadWrite
    mov     qword [rdi + UVM_MAPEXT_ATTR_CNT], 1
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdi + UVM_MAPEXT_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdi + UVM_MAPEXT_HCLIENT], eax
    mov     [rdi + UVM_MAPEXT_HMEMORY], ebp

    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_MAP_EXTERNAL_ALLOCATION
    lea     rdx, [rel g_uvm_mapext]
    call    do_ioctl
    test    rax, rax
    js      .release_unmapped
    lea     rdi, [rel g_uvm_mapext]
    mov     eax, [rdi + UVM_MAPEXT_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .release_unmapped
%endif

    mov     rax, r15                    ; return GPU VA (== CPU ptr if GPU_ALLOC_CPU)
    mov     edx, ebp                    ; return hMemory in rdx
    jmp     .ret

.release_unmapped:
    ; A failed BAR mapping still owns its RM allocation. Return it before
    ; the caller retries with an unmapped VRAM object and staged DMA.
    mov     eax,[rbx+GPU_HROOT]
    mov     [rsp],eax
    mov     eax,[rbx+GPU_HDEVICE]
    mov     [rsp+4],eax
    mov     [rsp+8],ebp
    mov     dword [rsp+12],0
    mov     edi,[rbx+GPU_FD_CTL]
    mov     esi,IOCTL_NV_RM_FREE
    mov     rdx,rsp
    call    do_ioctl
.fail:
    xor     eax, eax
    xor     edx, edx
.ret:
    add     rsp, NVMEMALLOC_SIZE + 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

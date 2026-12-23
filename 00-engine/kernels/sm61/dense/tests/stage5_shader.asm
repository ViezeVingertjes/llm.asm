; Stage 5: one thread of a shader stores a constant to memory.
%define STAGE "5 shader"
%include "stage.inc"

%define QMD         0x0000
%define CBUF        0x0100
%define PUSHBUF     0x1000
%define SEM         0x2000
%define OUT         0x3000
%define SHADER_ARGS 0x140       ; sm_61: the parameters start here in c[0x0]

section .rodata
%include "const_kernel.inc"

section .text
stage:
    MUST    gpu_open
    MUST    gpu_open_compute
    MUST    gpu_start_compute

    mov     edi, 0x1000
    mov     esi, GPU_ALLOC_CPU
    call    must_alloc
    mov     r13, rax                    ; the shader, in video memory
    mov     rdi, rax
    lea     rsi, [rel const_kernel]
    mov     ecx, const_kernel_end - const_kernel
    rep     movsb

    mov     edi, 0x10000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    must_alloc
    mov     r12, rax
    mov     dword [r12 + SEM], 0
    mov     dword [r12 + OUT], 0

    lea     rdi, [r12 + QMD]
    mov     rsi, r13
    mov     edx, const_kernel_end - const_kernel
    lea     rcx, [r12 + CBUF]
    mov     r8d, 16
    xor     r9d, r9d
    MUST    gpu_fill_qmd_base
    lea     rax, [r12 + OUT]
    mov     [r12 + CBUF + SHADER_ARGS], rax
    ; The shader's end flushes its writes to system memory, then writes 1 to the semaphore.
    mov     dword [r12 + QMD + 11*4], QMD_DW11_SYSMEMBAR
    or      dword [r12 + QMD + 4*4], QMD_DW4_REL0_EN
    lea     rax, [r12 + SEM]
    mov     [r12 + QMD + QMD_REL0_ADDR_LO_OFF], eax
    shr     rax, 32
    or      eax, QMD_REL0_STRUCT_1W
    mov     [r12 + QMD + QMD_REL0_ADDR_HI_OFF], eax
    mov     dword [r12 + QMD + QMD_REL0_PAYLOAD_OFF], 1

    lea     r8, [r12 + PUSHBUF]
    xor     ecx, ecx
    lea     rax, [r12 + QMD]
    shr     rax, 8
    PB      NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1), NVC3C0_INV_ALL_CACHES_VAL
    PB      NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1), 0
    PB      NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1), eax
    PB      NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1), NVC3C0_PCAS_INVALIDATE_SCHEDULE
    mov     rdi, r8
    mov     esi, ecx
    call    gpu_submit_compute
    lea     rdi, [r12 + SEM]
    mov     esi, 1
    MUST    gpu_wait_u64

    mov     ebx, [r12 + OUT]
    cmp     ebx, CONST_KERNEL_VALUE
    je      pass
    SAY     "FAIL ", STAGE, ": the shader ended, but memory holds "
    mov     edi, ebx
    call    say_hex
    SAY     " and not "
    mov     edi, CONST_KERNEL_VALUE
    call    say_hex
    jmp     end_fail

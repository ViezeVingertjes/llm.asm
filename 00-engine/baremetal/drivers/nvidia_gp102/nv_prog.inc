; ============================================================================
; nv_prog.inc - Run programs written for NVIDIA's Linux driver on the card
;
; They are those of kernels/sm61/dense, unchanged. Their system calls come here
; (nv_prog.asm), and what they ask of /dev/nvidiactl goes to the core as a call from
; within the kernel. One program runs at a time, in the thread that has the card.
;
; Linux gives memory the same address in the program as on the card. We do that too,
; with a second mapping, so nothing of ours may be at those addresses.
; ============================================================================
%include "../kernels/sm70/dense/nvrm_consts.inc"

PROG_SYSCALL    equ 0                   ; its head, see nv_prog.asm
PROG_START      equ 8
PROG_PAGES      equ 16
PROG_BASE       equ 24

NV_OPS_SIZE     equ 8+128               ; nvidia_kernel_rmapi_ops_t: dd op, 8: parameters
NV_OP_FREE      equ 0                   ; NVOS00_PARAMETERS
NV_OP_ALLOC     equ 0x15                ; NVOS64_PARAMETERS
NV_OP_MAP       equ 0x21                ; NVOS33_PARAMETERS
NV_OP_MAP_DMA   equ 0x2e                ; NVOS46_PARAMETERS
NV_OP_CONTROL   equ 0x36                ; NVOS54_PARAMETERS
O64_PARAMS      equ 16
O64_PARAMS_SIZE equ 32
O64_STATUS      equ 40

; rdi = stack for the core: run all programs until one fails -> eax = number that passed
nv_progs_run:
    push rbx
    push r12
    mov [nv_prog_stack],rdi
    lea rbx,[nv_progs]
    xor r12d,r12d
.next:
    mov edi,[rbx]
    mov esi,[rbx+4]
    lea rax,[image]
    add rdi,rax
    call nv_prog_run
    test eax,eax
    jnz .ret
    inc r12d
    add rbx,8
    lea rax,[nv_progs_end]
    cmp rbx,rax
    jb .next
.ret:
    mov eax,r12d
    pop r12
    pop rbx
    ret

%ifdef QWEN35_ENGINE
; rdi = stack for the core: run the engine and all that uses it, in this thread. It is a
; program like the others, but it is linked to its place in low memory (ga102_run_qwen35).
ENGINE_STACK    equ 32                  ; pages
nv_engine_run:
    push rbx
    push rbp
    mov byte [nv_engine_ran],1
    mov [nv_prog_stack],rdi
    mov edi,ENGINE_STACK
    mov rsi,-1
    call pages_alloc
    test rax,rax
    jz .no_memory
    mov rbx,rax
    call nv_prog_begin
    mov rbp,rsp
    lea rsp,[rbx+ENGINE_STACK*4096]
    call os_enable_console_access       ; the core has done so already, if all went well
    call ga102_run_qwen35
    mov rsp,rbp
    call nv_prog_clean
    mov rdi,rbx
    mov esi,ENGINE_STACK
    call pages_free
.ret:
    pop rbp
    pop rbx
    ret
.no_memory:
    nv_say k_nv_no_memory
    jmp .ret
%endif

; A program starts: it has nothing yet. Clobbers rax.
nv_prog_begin:
    mov dword [nv_prog_root],0
    mov rax,GPU_LOW_VA_BASE
    mov [nv_prog_top],rax
    ret

; The program has ended: undo its mappings, and free all that the core has for it
nv_prog_clean:
    mov rdi,GPU_LOW_VA_BASE             ; the program takes addresses in ascending order
    mov rsi,[nv_prog_top]
    call also_unmap
    mov eax,[nv_prog_root]
    test eax,eax
    jz .ret
    lea rdi,[nv_ops]
    mov dword [rdi],NV_OP_FREE
    mov [rdi+8],eax
    mov dword [rdi+12],0
    mov [rdi+16],eax
    mov dword [rdi+20],0
    call nv_op
.ret:
    ret

; rdi = program, esi = its bytes -> eax = what it ended with, or -1: could not start
nv_prog_run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13d,esi
    mov rbx,[rdi+PROG_PAGES]
    mov r15d,-1
    mov rdi,rbx
    mov rsi,-1
    call pages_alloc
    mov r14,rax
    test rax,rax
    jz .no_memory
    mov rdi,rax
    mov rcx,rbx
    shl rcx,9
    xor eax,eax
    rep stosq
    mov rdi,r14
    mov rsi,r12
    mov ecx,r13d
    rep movsb
    lea rax,[nv_syscall]
    mov [r14+PROG_SYSCALL],rax
    mov rdi,[r14+PROG_BASE]
    mov rsi,r14
    mov rdx,rbx
    xor ecx,ecx
    call pages_map
    test rax,rax
    jz .free
    call nv_prog_begin
    push rbx
    push r14
    mov [nv_prog_sp],rsp
    and rsp,-16
    push 0
    push 1                              ; arguments: its name only
    jmp [r14+PROG_START]
.exit:                                  ; from nv_syscall. edi = its result
    mov rsp,[nv_prog_sp]
    pop r14
    pop rbx
    mov r15d,edi
    call nv_prog_clean
    mov rdi,[r14+PROG_BASE]
    mov rdx,rbx
    call pages_unmap
.free:
    mov rdi,r14
    mov rsi,rbx
    call pages_free
.ret:
    mov eax,r15d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.no_memory:
    nv_say k_nv_no_memory
    jmp .ret

; Do what is in nv_ops
nv_op:
    mov rdi,[nv_prog_stack]
    lea rsi,[nv_ops]
    nv_call rm_kernel_rmapi_op
    ret

; A program makes a system call: eax = number, rdi, rsi, rdx, r10, r8, r9 -> rax.
; Preserves the other registers, but for rcx and r11.
nv_syscall:
    push rdi
    push rsi
    push rdx
    push r8
    push r9
    push r10
    cmp eax,SYS_ioctl
    je .ioctl
    cmp eax,SYS_clock_gettime
    je .clock
    cmp eax,SYS_write
    je .write
    cmp eax,SYS_mmap
    je .mmap
    cmp eax,SYS_exit_group
    je nv_prog_run.exit
    cmp eax,SYS_openat                  ; all its files are the driver
    je .zero
    cmp eax,SYS_close
    je .zero
    mov rax,-38                         ; ENOSYS
    jmp .ret
.zero:
    xor eax,eax
.ret:
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rsi
    pop rdi
    ret

.write:                                 ; (file, text, bytes)
    push rdx
.part:
    mov ecx,NV_TEXT-1
    cmp rdx,rcx
    cmovb ecx,edx
    sub rdx,rcx
    lea rdi,[nv_text]
    rep movsb
    mov byte [rdi],0
    push rsi
    push rdx
    lea rdi,[nv_text]
    call out_string
    pop rdx
    pop rsi
    test rdx,rdx
    jnz .part
    pop rax
    jmp .ret

.clock:                                 ; (which, seconds and nanoseconds *)
    push rsi
    call thread_yield_if                ; it may be waiting: let the others run
    call nv_now_ns
    pop rsi
    xor edx,edx
    mov ecx,1000000000
    div rcx
    mov [rsi],rax
    mov [rsi+8],rdx
    jmp .zero

.mmap:                                  ; (address, bytes, , flags): what RM_MAP_MEMORY gave
    mov rax,[nv_prog_linear]
    and rax,-4096
    test r10d,MAP_FIXED
    jz .ret
    lea rdx,[rsi+4095]
    and rdx,-4096
    lea rcx,[rdi+rdx]
    push rcx
    shr rdx,12
    mov rsi,rax
    call pages_also
    pop rcx
    test rax,rax
    jz .no_place
    mov [nv_prog_top],rcx
    jmp .ret
.no_place:
    mov rax,-12                         ; ENOMEM
    jmp .ret

.ioctl:                                 ; (file, request, parameters *)
    call on_started_cpu                 ; the core and its threads are the boot CPU's
    jc .wrong_cpu
    cmp esi,IOCTL_NV_RM_ALLOC
    je .alloc
    cmp esi,IOCTL_NV_CARD_INFO
    je .card
    cmp esi,IOCTL_NV_REGISTER_FD
    je .zero
    lea r8,[nv_requests]
.find:
    cmp esi,[r8]
    je .found
    add r8,12
    lea rax,[nv_requests_end]
    cmp r8,rax
    jb .find
    mov rax,-25                         ; ENOTTY
    jmp .ret
.wrong_cpu:
    mov rax,-1                          ; EPERM
    jmp .ret
.found:                                 ; the core takes the same structure
    mov eax,[r8+4]
    mov [nv_ops],eax
    mov ecx,[r8+8]
    lea rdi,[nv_ops+8]
    push rsi
    push rdx
    push rcx
    mov rsi,rdx
    rep movsb
    call nv_op
    pop rcx
    pop rdi
    lea rsi,[nv_ops+8]
    rep movsb
    pop rsi
    cmp esi,IOCTL_NV_RM_MAP_MEMORY
    jne .zero
    mov rax,[nv_ops+8+NVOS33_PLINEAR]
    mov [nv_prog_linear],rax
    jmp .zero

.alloc:
    lea rdi,[nv_ops]
    mov dword [rdi],NV_OP_ALLOC
    mov rax,[rdx]                       ; root, parent
    mov [rdi+8],rax
    mov rax,[rdx+8]                     ; new object, class
    mov [rdi+16],rax
    mov rax,[rdx+NVOS21_PPARMS]
    mov [rdi+8+O64_PARAMS],rax
    mov qword [rdi+8+O64_PARAMS+8],0    ; rights
    mov eax,[rdx+NVOS21_PARMSSIZE]
    mov [rdi+8+O64_PARAMS_SIZE],rax     ; and no flags
    mov dword [rdi+8+O64_STATUS],0
    push rdx
    call nv_op
    pop rdx
    mov ecx,[nv_ops+8+NVOS21_HNEW]
    mov eax,[nv_ops+8+O64_STATUS]
    mov [rdx+NVOS21_HNEW],ecx
    mov [rdx+NVOS21_STATUS],eax
    test eax,eax
    jnz .zero
    cmp dword [rdx+NVOS21_HCLASS],NV01_ROOT_CLIENT
    jne .zero
    mov [nv_prog_root],ecx
    jmp .zero

.card:                                  ; ours is the only one; the rest is 0
    lea rsi,[nv_gpu]
    mov byte [rdx+CARDINFO_VALID],1
    mov eax,[rsi+NV_SEGMENT]
    mov [rdx+CARDINFO_PCI_DOMAIN],eax
    movzx eax,word [rsi+NV_BUS]
    mov [rdx+CARDINFO_PCI_BUS],ax
    mov eax,[rsi+NV_GPU_ID]
    mov [rdx+CARDINFO_GPU_ID],eax
    jmp .zero

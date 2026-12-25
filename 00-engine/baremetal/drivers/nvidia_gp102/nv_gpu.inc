; ============================================================================
; nv_gpu.inc - Start the GTX 1080 Ti with NVIDIA's core
;
; The order is that of the FreeBSD adapter: nvidia_pci_attach, nvidia_open_dev and
; back. But after rm_init_adapter failed there is nothing to shut down:
; rm_disable_adapter would crash, and Linux does not call it.
; ============================================================================
; nv_state_t of nv.h
NV_OS_STATE     equ 8                   ; dq
NV_FLAGS        equ 16                  ; dd
NV_OPEN         equ 1
NV_SEGMENT      equ 20                  ; dd
NV_BUS          equ 24                  ; db
NV_SLOT         equ 25                  ; db
NV_VENDOR       equ 28                  ; dw, and the device ID
NV_SUBSYSTEM    equ 32                  ; dw ID, vendor
NV_GPU_ID       equ 36                  ; dd, set by the core
NV_HANDLE       equ 72                  ; dq
NV_BARS         equ 144                 ; 3: dq address, size, dd offset
NV_BAR_SIZE     equ 40
NV_REGS         equ 264                 ; dq the first one
NV_FB           equ 320                 ; dq the second one
NV_IRQ          equ 380                 ; dd
NV_RC_TIMER     equ 656                 ; dd
NV_STATE_SIZE   equ 784

; At boot and for the `gpu` command: only tell if there is a card, so that the core
; finds it as the firmware left it.
gpu_probe:
    cmp qword [gpu_pci_record],0
    je .none
    say k_nv_found
    mov rax,[gpu_pci_record]
    mov eax,[rax]
    call hex
    call nl
%ifdef QWEN35_ENGINE
    call nv_load
    test eax,eax
    jz .ret
    lea rdi,[nv_session]
    mov rsi,[gpu_pci_record]
    call threads_run
.ret:
    ret
%else
    say k_nv_hint
    ret
%endif
.none:
    say k_no_gpu
    ret

; %1 = format. Print it with al -> ZF = 1 if that is 0. Clobbers rbp.
%macro nv_step 1
    movzx ebp,al
    mov edx,ebp
    nv_say %1
    test ebp,ebp
%endmacro

; Call the function %1 of the core for the card: (stack, nv)
%macro card_call 1
    mov rdi,r13
    mov rsi,rbx
    nv_call %1
%endmacro

; rdi = pci_list entry of the card, rsi = stack for the core
nv_gpu_run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r15,[rdi+PCI_ECAM]
    lea rbx,[nv_gpu]

    push 1                              ; tell if it is too old
    movzx edi,byte [r15+11]             ; class
    movzx esi,byte [r15+10]
    movzx edx,word [r15]
    movzx ecx,word [r15+2]
    movzx r8d,word [r15+0x2c]           ; subsystem
    movzx r9d,word [r15+0x2e]
    nv_call rm_is_supported_pci_device
    pop rcx
    nv_step k_nv_listed
    movzx edi,word [r15+2]
    movzx esi,word [r15+0x2c]
    movzx edx,word [r15+0x2e]
    nv_call rm_get_device_name
    test rax,rax
    jz .fill
    mov rdx,rax
    nv_say k_nv_name

.fill:
    mov [rbx+NV_OS_STATE],rbx
    mov eax,[r12]                       ; device and function, bus, segment
    mov [rbx+NV_BUS],ah
    movzx ecx,al
    shr ecx,3
    mov [rbx+NV_SLOT],cl
    shr eax,16
    mov [rbx+NV_SEGMENT],eax
    mov eax,[r15]
    mov [rbx+NV_VENDOR],eax
    mov eax,[r15+0x2c]
    rol eax,16
    mov [rbx+NV_SUBSYSTEM],eax
    mov [rbx+NV_HANDLE],r15
    lea r14,[rbx+NV_BARS]
    mov [rbx+NV_REGS],r14
    lea rax,[r14+NV_BAR_SIZE]
    mov [rbx+NV_FB],rax
    lea rbp,[nv_bars]
.bar:
    mov edx,[rbp]                       ; its number
    lea rcx,[r12+rdx*8+8]
    mov rax,[rcx]
    test rax,rax
    jz .no_bar
    mov [r14],rax
    lea eax,[rdx*4+0x10]
    mov [r14+16],eax
    mov rax,[rcx+bar_lengths-pci_list]
    test rax,rax
    jnz .length
    mov ecx,[rbp+4]
    nv_say k_nv_no_length
    mov eax,[rbp+4]
    shl rax,20
.length:
    mov [r14+8],rax
    add r14,NV_BAR_SIZE
    add rbp,8
    lea rax,[nv_bars_end]
    cmp rbp,rax
    jb .bar

    ; Is our screen on this card, but where the core does not expect it?
    mov rdi,rbx
    call nv_has_screen
    je .enable
    lea rcx,[rbx+NV_BARS]
.screen:
    mov rdx,rax
    sub rdx,[rcx]
    cmp rdx,[rcx+8]
    jb .lose_screen
    add rcx,NV_BAR_SIZE
    cmp rcx,r14
    jb .screen
    jmp .enable
.lose_screen:
    mov byte [nv_screen_lost],1

.enable:
    or word [r15+PCI_COMMAND],PCI_MASTER|2
    card_call rm_is_supported_device    ; reads its first register
    mov ebp,eax
    mov edx,eax
    nv_say k_nv_supported
    test ebp,ebp
    jnz .disable
    mov rax,1<<32
    mov [nv_dma_end],rax                ; until the core knows better
    card_call rm_init_private_state
    nv_step k_nv_private
    jz .disable
    card_call rm_init_event_locks
    nv_step k_nv_locks
    jz .private
    lea rdi,[nv_irq]
    lea rsi,[nv_irq_run]
    mov edx,-1
    call nv_helper_start
    test eax,eax
    jz .locks
    mov rdi,r15
    lea rsi,[nv_irq]
    call irq_start
    mov [rbx+NV_IRQ],eax
    nv_step k_nv_vector
    jz .irq                             ; the core tests it, and cannot do without
    card_call rm_set_rm_firmware_requested
    nv_say k_nv_starting
    cmp byte [nv_screen_lost],0
    je .start
    nv_say k_nv_screen
    call os_disable_console_access
.start:
    card_call rm_init_adapter
    nv_step k_nv_adapter
    jz .timer
    or dword [rbx+NV_FLAGS],NV_OPEN
    mov rdi,r13
    mov rsi,[rbx+NV_BARS]
    call nv_sensors
    test eax,eax
    jnz .stop
    mov rdi,r13
%ifdef QWEN35_ENGINE
    mov rax,[rbx+NV_BARS]
    mov [nv_regs],rax
    mov eax,[r15]
    mov [gpu_pci_id],eax
    call nv_engine_run
    xor eax,eax
    mov [nv_regs],rax
    mov [nv_pstate_fn],rax
%else
    call nv_progs_run
    mov edx,eax
    mov ecx,(nv_progs_end-nv_progs)/8
    nv_say k_nv_passed
%endif

.stop:
    nv_say k_nv_stopping
    card_call rm_disable_adapter
    card_call rm_shutdown_adapter
    and dword [rbx+NV_FLAGS],~NV_OPEN
    nv_say k_nv_closed
.timer:
    mov byte [nv_screen_lost],0
    call os_enable_console_access
    mov rdi,rbx
    call nv_stop_rc_timer               ; a start that failed late leaves it running
.irq:
    mov rdi,r15
    mov esi,[rbx+NV_IRQ]
    call irq_stop
    lea rdi,[nv_irq]
    call nv_helper_stop
.locks:
    card_call rm_destroy_event_locks
.private:
    card_call rm_free_private_state
.disable:
    and word [r15+PCI_COMMAND],~PCI_MASTER
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.no_bar:
    nv_say k_nv_no_bar
    jmp .ret

; Helper nv_irq: handle an interrupt of the card. rdi = stack for the core
nv_irq_run:
    push rbx
    mov rbx,rdi
    push 0                              ; is there more to do?
    lea rsi,[nv_gpu]
    mov rdx,rsp
    nv_call rm_isr
    pop rax
    test eax,eax
    jz .ret
    push 0                              ; faults
    mov rdi,rbx
    lea rsi,[nv_gpu]
    mov rdx,rsp
    nv_call rm_gpu_copy_mmu_faults
    pop rax
    mov rdi,rbx
    lea rsi,[nv_gpu]
    nv_call rm_isr_bh                   ; gives back the lock that rm_isr took
.ret:
    pop rbx
    ret

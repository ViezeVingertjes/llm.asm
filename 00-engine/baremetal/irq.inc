; ============================================================================
; irq.inc - Interrupts from PCI devices (MSI)
;
; A device's interrupt only raises a semaphore. The work is done by a thread that
; waits on it, so drivers need no code that can run at any time. Interrupts stay
; masked as in idle.inc: they arrive while the CPU sleeps, and each time threads_run
; picks the next thread. A driver that waits for one has to call thread_yield,
; thread_sleep or sem_down.
; ============================================================================

PCI_NO_INTX     equ 1<<10
PCI_MASTER      equ 1<<2
CAP_MSI         equ 5
MSI_CONTROL     equ 2                   ; in the capability; then the address
MSI_ENABLE      equ 1
MSI_64          equ 1<<7
MSI_MASKABLE    equ 1<<8

; rdi = configuration space of a device (PCI_ECAM), rsi = semaphore: from now on,
; each MSI of the device raises it -> eax = vector for irq_stop, or 0: not possible.
; Lets the device write to memory (bus master), which is what an MSI is.
; Call it from a thread: the CPU that runs threads gets the interrupts. Before the
; last thread ends, or before starting it again, irq_stop has to follow.
irq_start:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    cmp qword [lapic_base],0
    je .none
    mov dl,CAP_MSI
    call pci_cap
    jz .none
    mov r13,rax
    this_apic_id
    mov edx,eax
    cmp edx,255
    jae .none                           ; needs interrupt remapping
    cmp dword [cpu_count],0
    je .thread                          ; no other CPU to be told apart from
    cmp edx,[threads_cpu]
    jne .none
.thread:
    lea rcx,[irq_sems]
    mov edi,VEC_IRQ_FIRST
.vector:
    xor eax,eax
    lock cmpxchg [rcx],r12
    je .found
    add rcx,8
    inc edi
    cmp edi,VEC_IRQ_LAST
    jbe .vector
.none:
    xor eax,eax
    jmp .ret
.found:
    movzx ecx,word [r13+MSI_CONTROL]
    and ecx,~(MSI_ENABLE|0x70)          ; and one message only
    mov [r13+MSI_CONTROL],cx
    or word [rbx+PCI_COMMAND],PCI_NO_INTX|PCI_MASTER
    shl edx,12
    or edx,0xfee00000
    mov [r13+4],edx
    lea rdx,[r13+8]
    test ecx,MSI_64
    jz .data
    mov dword [rdx],0
    add rdx,4
.data:
    mov [rdx],di                        ; fixed, edge
    test ecx,MSI_MASKABLE
    jz .enable
    and dword [rdx+4],~1
.enable:
    or ecx,MSI_ENABLE
    mov [r13+MSI_CONTROL],cx
    mov eax,edi
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; rdi = configuration space, esi = vector from irq_start, or 0: no more interrupts.
; Call it from a thread, so that none is being handled.
irq_stop:
    test esi,esi
    jz .ret
    mov dl,CAP_MSI
    call pci_cap
    jz .free
    and word [rax+MSI_CONTROL],~MSI_ENABLE
    movzx eax,word [rax+MSI_CONTROL]    ; not before the device knows
.free:
    lea rax,[irq_sems]
    mov qword [rax+rsi*8-VEC_IRQ_FIRST*8],0
.ret:
    ret

; The `irqs` command: run irqs_test with QEMU's "edu" device, on this CPU and then
; on another one. Prints the parts passed as bits.
EDU_ID          equ 0x11e81234
EDU_FACTORIAL   equ 0x08                ; takes a while, then sends an interrupt
EDU_STATUS      equ 0x20                ; bit 7: if this is set
EDU_REASONS     equ 0x24
EDU_RAISE       equ 0x60                ; send one with these reasons
EDU_ACK         equ 0x64
irqs_status:
    mov edi,EDU_ID
    call pci_find
    test rax,rax
    jz .none
    push rbx
    push r12
    mov rcx,[rax+8]
    mov [edu_bar],rcx
    mov rax,[rax+PCI_ECAM]
    mov [edu_config],rax
    or word [rax+PCI_COMMAND],2         ; its registers
    call .job
    mov r12,rax
    field k_threads_here,r12
    xor r12d,r12d
    call first_ready_cpu
    mov rbx,rax
    test rax,rax
    jz .print
    mov rdi,rax
    lea rsi,[.job]
    call cpu_run
    mov rdi,rbx
    call cpu_wait
    jc .print
    mov r12,rax
.print:
    field k_threads_other,r12
    pop r12
    pop rbx
    jmp nl
.none:
    say k_irqs_none
    ret
.job:
    lea rdi,[test_state]
    xor eax,eax
    mov [edu_end],eax
    mov ecx,(test_state_end-test_state)/4
    rep stosd
    lea rdi,[irqs_test]
    call threads_run                    ; it may refuse
    mov eax,[test_passed]
    ret

irqs_test:
    push rbx
    push rbp
    push r12
    push r13
    mov rbx,[edu_bar]
    mov rdi,[edu_config]
    lea rsi,[test_sem]
    call irq_start
    mov ebp,eax
    test eax,eax
    jz .ret
    lea rdi,[.thread]
    call thread_start
    ; 1: they arrive while a thread is always ready to run
    mov r12d,1
.raise:
    mov [rbx+EDU_RAISE],r12d
    lea r13d,[r12*2-1]                  ; all so far
    call .await
    jne .busy
    add r12d,r12d
    cmp r12d,4
    jbe .raise
    or dword [test_passed],1
.busy:
    ; 2: one ends the sleep of the CPU
    mov dword [test_sum],0
    mov qword [test_done+SEM_COUNT],0
    call net_now_ms
    mov r12,rax
    mov dword [rbx+EDU_STATUS],0x80
    mov dword [rbx+EDU_FACTORIAL],5
    lea rdi,[test_done]
    mov esi,2000
    call sem_down_ms
    test eax,eax
    jz .asleep
    call net_now_ms
    sub rax,r12
    cmp rax,500
    ja .asleep
    cmp dword [test_sum],1
    jne .asleep
    or dword [test_passed],2
.asleep:
    ; 4: none after irq_stop, not even one that nobody expects
    mov dword [test_sum],0
    mov rdi,[edu_config]
    mov esi,ebp
    call irq_stop
    mov r12,[idle_stray]
    mov dword [rbx+EDU_RAISE],8
    mov edi,5
    call thread_sleep
    mov dword [rbx+EDU_ACK],8
    cmp dword [test_sum],0
    jne .stopped
    cmp r12,[idle_stray]
    jne .stopped
    or dword [test_passed],4
.stopped:
    ; 8: not without an MSI capability, and not more than there are vectors
    mov rdi,[pci_list+PCI_ECAM]         ; the host bridge
    lea rsi,[test_sem]
    call irq_start
    mov r12d,eax
    xor r13d,r13d
.fill:
    mov rdi,[edu_config]
    lea rsi,[test_sem]
    call irq_start
    test eax,eax
    jz .full
    inc r13d
    jmp .fill
.full:
    mov ebp,VEC_IRQ_LAST+1
.empty:
    dec ebp
    mov rdi,[edu_config]
    mov esi,ebp
    call irq_stop
    cmp ebp,VEC_IRQ_FIRST
    ja .empty
    test r12d,r12d
    jnz .end
    cmp r13d,VEC_IRQ_LAST-VEC_IRQ_FIRST+1
    jne .end
    or dword [test_passed],8
.end:
    mov dword [edu_end],1
    lea rdi,[test_sem]
    call sem_up
.ret:
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Let others run, up to a second, until the reasons seen are r13d -> ZF = 1 if so
.await:
    push r12
    call net_now_ms
    lea r12,[rax+1000]
.yield:
    call thread_yield
    cmp [test_sum],r13d
    je .seen
    call net_now_ms
    cmp rax,r12
    jb .yield
    cmp [test_sum],r13d
.seen:
    pop r12
    ret

; Handles the interrupts
.thread:
    lea rdi,[test_sem]
    call sem_down
    cmp dword [edu_end],0
    jne .over
    mov rdx,[edu_bar]
    mov eax,[rdx+EDU_REASONS]
    add [test_sum],eax
    mov [rdx+EDU_ACK],eax
    lea rdi,[test_done]
    call sem_up
    jmp .thread
.over:
    ret

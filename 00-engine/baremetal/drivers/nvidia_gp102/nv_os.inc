; ============================================================================
; nv_os.inc - The functions of nv_imports.inc, for NVIDIA's core
;
; Called by C: arguments in rdi, rsi, rdx, rcx, r8, r9, then on the stack; the upper
; bits of a narrow one are undefined. They do what NVIDIA's FreeBSD adapter does
; (nvidia_os.c, nvidia_subr.c), which is where to look for the details.
;
; The core runs in threads of one CPU only, so nothing else runs until a thread
; waits. Its interrupt handler is a thread too, nv_irq, and may not sleep.
; ============================================================================
NV_ERR_GENERIC          equ 0xffff
NV_ERR_INVALID_REQUEST  equ 0x3f
NV_ERR_NO_MEMORY        equ 0x51
NV_ERR_NOT_SUPPORTED    equ 0x56
NV_ERR_TIMEOUT_RETRY    equ 0x66
NV_ISR_DELAY_US         equ 20000       ; the longest delay in the interrupt thread

; -> ZF = 1 in the interrupt thread. Clobbers rax.
nv_in_isr:
    mov rax,[thread_cur]
    cmp rax,[nv_irq+H_THREAD]
    ret

nv_no_memory:
    mov eax,NV_ERR_NO_MEMORY
    ret

nv_ok:
    xor eax,eax
    ret

; --- Memory ---

; (address *, bytes)
os_alloc_mem:
    push rdi
    mov rdi,rsi
    call mem_alloc
    pop rdi
    mov [rdi],rax
    test rax,rax
    jz nv_no_memory
    inc qword [nv_blocks]
    jmp nv_ok

; (address)
os_free_mem:
    test rdi,rdi
    jz nv_ok
    dec qword [nv_blocks]
    jmp mem_free

; What the core gets from nv_alloc_pages
P_ADDRESS       equ 0                   ; dq
P_PAGES         equ 8                   ; dq
P_TYPE          equ 16                  ; dd as for memory_type
P_SIZE          equ 24

; (nv, pages, page size, contiguous, cache type, zeroed, unencrypted, node,
; addresses *, block *). They always are contiguous, so that they have their
; address in the kernel too.
nv_alloc_pages:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov ebx,esi
    movzx r14d,cl
    movzx r15d,r9b
    mov ecx,WC_BITS
    mov eax,UC_BITS
    cmp r8d,2
    cmove eax,ecx                       ; NV_MEMORY_WRITECOMBINED
    xor ecx,ecx
    test r8d,r8d                        ; NV_MEMORY_CACHED
    cmove eax,ecx
    cmp r8d,5                           ; NV_MEMORY_WRITEBACK
    cmove eax,ecx
    cmp r8d,6                           ; NV_MEMORY_DEFAULT
    cmove eax,ecx
    mov ebp,eax
    mov rsi,-1
    lea rax,[nv_gpu]
    cmp rdi,rax
    jne .allocate
    mov rsi,[nv_dma_end]
.allocate:
    mov rdi,rbx
    call pages_alloc
    mov r12,rax
    test rax,rax
    jz .none
    mov edi,P_SIZE
    call mem_alloc
    mov r13,rax
    test rax,rax
    jz .free
    mov [r13+P_ADDRESS],r12
    mov [r13+P_PAGES],rbx
    mov [r13+P_TYPE],ebp
    test r15d,r15d
    jz .type
    mov rdi,r12
    mov rcx,rbx
    shl rcx,9
    xor eax,eax
    rep stosq
.type:
    test ebp,ebp
    jz .typed
    mov rdi,r12
    mov rsi,rbx
    shl rsi,12
    mov edx,ebp
    call memory_type
    test rax,rax
    jz .free_both
.typed:
    mov rdi,[rsp+72]
    mov rax,r12
    test r14d,r14d
    jz .address
    mov ebx,1                           ; one address tells all then
.address:
    stosq
    add rax,4096
    dec ebx
    jnz .address
    mov rax,[rsp+80]
    mov [rax],r13
    inc qword [nv_blocks]
    xor eax,eax
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.free_both:
    mov rdi,r13
    call mem_free
.free:
    mov rdi,r12
    mov rsi,rbx
    call pages_free
.none:
    mov eax,NV_ERR_NO_MEMORY
    jmp .ret

; (nv, pages, contiguous, cache type, block)
nv_free_pages:
    push rbx
    mov rbx,r8
    cmp dword [rbx+P_TYPE],0
    je .free
    mov rdi,[rbx+P_ADDRESS]
    mov rsi,[rbx+P_PAGES]
    shl rsi,12
    xor edx,edx
    call memory_type
.free:
    mov rdi,[rbx+P_ADDRESS]
    mov rsi,[rbx+P_PAGES]
    call pages_free
    mov rdi,rbx
    call os_free_mem
    pop rbx
    jmp nv_ok

; (nv, block, page, offset, bytes, private *) -> address
nv_alloc_kernel_mapping:
    mov qword [r9],0
    shl rdx,12
    add rdx,[rsi+P_ADDRESS]
    mov eax,ecx
    add rax,rdx
    ret

; (nv, bits)
nv_set_dma_address_size:
    mov ecx,esi
    mov rax,-1
    cmp ecx,63
    ja .set
    mov eax,1
    shl rax,cl
.set:
    mov [nv_dma_end],rax
    ret

; (physical address, bytes, cache type) -> address, or 0. The type stays when the
; core unmaps it: only one mapping of the same memory is possible.
os_map_kernel_space:
    cmp rdi,4096                        ; see nv_load
    jb .refuse
    mov eax,edx
    mov edx,WC_BITS
    cmp eax,2                           ; NV_MEMORY_WRITECOMBINED
    je memory_type
    xor edx,edx
    test eax,eax                        ; NV_MEMORY_CACHED
    jz memory_type
    mov edx,UC_BITS
    jmp memory_type
.refuse:
    xor eax,eax
    ret

os_flush_cpu_write_combine_buffer:
    sfence
    ret

; --- Locks ---

M_OWNER         equ SEM_SIZE            ; dq thread, or 0
M_DEPTH         equ SEM_SIZE+8          ; dd how often it has the mutex
M_SIZE          equ SEM_SIZE+16

; (mutex *)
os_alloc_mutex:
    push rdi
    mov esi,M_SIZE
    call os_alloc_mem
    pop rdi
    test eax,eax
    jnz .ret
    mov rcx,[rdi]
    mov qword [rcx+SEM_COUNT],1
.ret:
    ret

os_free_mutex equ os_free_mem

; (mutex)
os_cond_acquire_mutex:
    xor esi,esi
    jmp os_acquire_mutex.within
os_acquire_mutex:
    mov esi,-1
.within:
    call nv_in_isr
    je nv_refuse
    cmp [rdi+M_OWNER],rax
    je .owned
    push rdi
    call sem_down_ms
    pop rdi
    test eax,eax
    jz nv_retry
    mov rax,[thread_cur]
    mov [rdi+M_OWNER],rax
.owned:
    inc dword [rdi+M_DEPTH]
    jmp nv_ok

nv_refuse:
    mov eax,NV_ERR_INVALID_REQUEST
    ret
nv_retry:
    mov eax,NV_ERR_TIMEOUT_RETRY
    ret

; (mutex)
os_release_mutex:
    dec dword [rdi+M_DEPTH]
    jnz nv_ok
    mov qword [rdi+M_OWNER],0
    jmp sem_up

; (count) -> semaphore, or 0
os_alloc_semaphore:
    push rdi
    push 0
    mov rdi,rsp
    mov esi,SEM_SIZE
    call os_alloc_mem
    pop rax
    pop rcx
    test rax,rax
    jz .ret
    mov ecx,ecx
    mov [rax+SEM_COUNT],rcx
.ret:
    ret

os_free_semaphore equ os_free_mem

; (semaphore). Another thread may release what one has taken.
os_acquire_semaphore:
    call sem_down
    jmp nv_ok
os_cond_acquire_semaphore:
    xor esi,esi
    call sem_down_ms
    test eax,eax
    jz nv_retry
    jmp nv_ok
os_release_semaphore:
    call sem_up
    jmp nv_ok

; A spinlock is never taken when somebody else asks for it, as threads that hold
; one do not wait: see nv_spinlocks in os_delay_us. It is a count of its holders.
; (spinlock *)
os_alloc_spinlock:
    mov esi,4
    jmp os_alloc_mem

; (spinlock). The core holds it then.
os_free_spinlock:
    test rdi,rdi
    jz nv_ok
    mov eax,[rdi]
    sub [nv_spinlocks],eax
    jmp os_free_mem

os_acquire_spinlock:
    inc dword [rdi]
    inc dword [nv_spinlocks]
    jmp nv_ok

os_release_spinlock:
    dec dword [rdi]
    dec dword [nv_spinlocks]
    ret

R_STATE         equ SEM_SIZE            ; dd readers, or -1: a writer
R_WAITERS       equ SEM_SIZE+4          ; dd
R_SIZE          equ SEM_SIZE+8

; -> lock, or 0
os_alloc_rwlock:
    push 0
    mov rdi,rsp
    mov esi,R_SIZE
    call os_alloc_mem
    pop rax
    ret

os_free_rwlock equ os_free_mem

; (lock)
os_cond_acquire_rwlock_read:
    xor esi,esi
    jmp os_acquire_rwlock_read.within
os_acquire_rwlock_read:
    mov esi,-1
.within:
    call nv_in_isr
    je nv_refuse
.look:
    cmp dword [rdi+R_STATE],0
    jl .wait
    inc dword [rdi+R_STATE]
    jmp nv_ok
.wait:
    test esi,esi
    jz nv_retry
    call rwlock_wait
    jmp .look

os_cond_acquire_rwlock_write:
    xor esi,esi
    jmp os_acquire_rwlock_write.within
os_acquire_rwlock_write:
    mov esi,-1
.within:
    call nv_in_isr
    je nv_refuse
.look:
    cmp dword [rdi+R_STATE],0
    jne .wait
    mov dword [rdi+R_STATE],-1
    jmp nv_ok
.wait:
    test esi,esi
    jz nv_retry
    call rwlock_wait
    jmp .look

; Wait until the lock rdi is free, or was. Preserves rdi and rsi.
rwlock_wait:
    inc dword [rdi+R_WAITERS]
    push rdi
    push rsi
    call sem_down
    pop rsi
    pop rdi
    ret

os_release_rwlock_read:
    dec dword [rdi+R_STATE]
    jz rwlock_wake
    ret
os_release_rwlock_write:
    mov dword [rdi+R_STATE],0
rwlock_wake:                            ; all look again who is first
    push rbx
    mov rbx,rdi
.next:
    sub dword [rbx+R_WAITERS],1
    jb .done
    mov rdi,rbx
    call sem_up
    jmp .next
.done:
    mov dword [rbx+R_WAITERS],0
    pop rbx
    ret

os_is_isr:
    call nv_in_isr
    sete al
    movzx eax,al
    ret

; Not with a spinlock either: this decides how os_delay waits
os_semaphore_may_sleep:
    call nv_in_isr
    setne al
    cmp dword [nv_spinlocks],0
    sete cl
    and al,cl
    movzx eax,al
    ret

; --- Threads and work ---

; (id *)
os_get_current_thread:
    call nv_in_isr
    jne .known
    xor eax,eax
.known:
    mov [rdi],rax
    jmp nv_ok

os_schedule:
    mov edi,1
    call thread_sleep
    jmp nv_ok

W_DATA          equ 8                   ; dq, after T_NEXT
W_SIZE          equ 16

; (queue, data): there is one queue only
os_queue_work_item:
    push rsi
    push 0
    mov rdi,rsp
    mov esi,W_SIZE
    call os_alloc_mem
    pop rdx
    pop rsi
    test eax,eax
    jnz .ret
    mov [rdx+W_DATA],rsi
    mov rax,rdx
    lea rdi,[nv_work]
    call threadq_push
    inc dword [nv_work_left]
    lea rdi,[nv_worker]
    call sem_up
    xor eax,eax
.ret:
    ret

; (queue, the driver ends)
os_flush_work_queue:
    mov [nv_flushing],sil
    mov rax,[thread_cur]
    cmp rax,[nv_worker+H_THREAD]
    je .own
.look:
    cmp dword [nv_work_left],0
    je .empty
    mov edi,1
    call thread_sleep
    jmp .look
.empty:
    mov byte [nv_flushing],0
    jmp nv_ok
.own:                                   ; the worker cannot wait for itself: do the
    push rbx                            ; rest here, on another stack for the core
    call nv_stack_new
    mov rbx,rax
    test rax,rax
    jz .none
.more:
    mov rdi,rbx
    call nv_work_run
    test eax,eax
    jnz .more
    mov rdi,rbx
    call mem_free
    pop rbx
    jmp .empty
.none:
    pop rbx
    mov byte [nv_flushing],0
    jmp nv_no_memory

os_is_queue_flush_ongoing:
    movzx eax,byte [nv_flushing]
    ret

; Helper nv_worker: do the first item of the queue. rdi = stack for the core
; -> eax = 0 if there was none
nv_work_run:
    push rbx
    push rdi
    lea rdi,[nv_work]
    call threadq_pop
    pop rdi
    test rax,rax
    jz .ret
    mov rbx,rax
    mov rsi,[rax+W_DATA]
%ifdef NV_FAKE_GPU
    call nv_test_item
    je .done
%endif
    nv_call rm_execute_work_item
.done:
    mov rdi,rbx
    call os_free_mem
    dec dword [nv_work_left]
    mov eax,1
.ret:
    pop rbx
    ret

; --- Time ---

; -> rax = nanoseconds since the clock was started. Clobbers rcx, rdx.
os_get_monotonic_time_ns_hr:
os_get_monotonic_time_ns:
nv_now_ns:
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,[net_tsc_base]
    mov ecx,1000000
    mul rcx
    div qword [net_tsc_per_ms]
    ret

; (seconds *, microseconds *): since then too, as we do not know the date
os_get_system_time:
    call nv_now_ns
    mov ecx,1000
    xor edx,edx
    div rcx
    mov ecx,1000000
    xor edx,edx
    div rcx
    mov [rdi],eax
    mov [rsi],edx
    jmp nv_ok

; The core drops the last digits
os_get_cpu_frequency:
    imul rax,[net_tsc_per_ms],1000
    add rax,4999
    ret

; (milliseconds)
os_delay:
    push rdi
    call os_semaphore_may_sleep
    pop rdi
    test eax,eax
    jz .busy
    call thread_sleep
    jmp nv_ok
.busy:
    mov edi,edi
    imul rdi,rdi,1000
    jmp nv_delay

; (microseconds). The core also waits for its interrupt handler with this, so let
; the other threads run.
os_delay_us:
    mov edi,edi
nv_delay:
    call nv_in_isr
    jne .start
    cmp rdi,NV_ISR_DELAY_US
    ja .too_long
.start:
    push rbx
    imul rbx,rdi,1000
    call nv_now_ns
    add rbx,rax
.wait:
    call os_semaphore_may_sleep
    test eax,eax
    jz .busy
    call thread_yield
    jmp .look
.busy:
    pause
.look:
    call nv_now_ns
    cmp rax,rbx
    jb .wait
    pop rbx
    jmp nv_ok
.too_long:
    mov eax,NV_ERR_GENERIC
    ret

; (nv) -> not 0 if it runs already
nv_start_rc_timer:
    cmp dword [rdi+NV_RC_TIMER],0
    jne .refuse
    push rdi
    lea rdi,[nv_timer]
    lea rsi,[nv_timer_run]
    mov edx,1000
    call nv_helper_start
    pop rdi
    test eax,eax
    jz .refuse
    mov dword [rdi+NV_RC_TIMER],1
    jmp nv_ok
.refuse:
    mov eax,-1
    ret

; (nv) -> not 0 if it does not run. It has ended when this returns.
nv_stop_rc_timer:
    cmp dword [rdi+NV_RC_TIMER],0
    je nv_start_rc_timer.refuse
    push rdi
    lea rdi,[nv_timer]
    call nv_helper_stop
    pop rdi
    mov dword [rdi+NV_RC_TIMER],0
    jmp nv_ok

; Helper nv_timer: once per second, as long as the core wants. rdi = stack for it
nv_timer_run:
    lea rsi,[nv_gpu]
    nv_call rm_run_rc_callback
    test eax,eax
    jz .ret
    mov dword [nv_timer+H_PERIOD],-1
.ret:
    ret

; --- PCI and I/O ports ---

; (segment, bus, device, function, vendor *, device ID *) -> address of its
; configuration space, or 0
os_pci_init_handle:
    shl edi,16
    movzx eax,sil
    shl eax,8
    or edi,eax
    movzx eax,dl
    shl eax,3
    or edi,eax
    movzx eax,cl
    or edi,eax
    lea rdx,[pci_list]
    mov ecx,[pci_count]
.next:
    sub ecx,1
    jb .none
    cmp [rdx],edi
    je .found
    add rdx,64
    jmp .next
.found:
    mov eax,[rdx+4]
    test r8,r8
    jz .device
    mov [r8],ax
.device:
    test r9,r9
    jz .handle
    shr eax,16
    mov [r9],ax
.handle:
    mov rax,[rdx+PCI_ECAM]
    ret
.none:
    xor eax,eax
    ret

; (handle, offset, value *), and (handle, offset, value). As there, not the extended
; configuration space.
%macro pci_access 2
os_pci_read_%1:
    mov esi,esi
    mov %2,-1
    cmp esi,0x100
    jae .put
    mov %2,[rdi+rsi]
.put:
    mov [rdx],%2
    jmp nv_pci_status
os_pci_write_%1:
    mov esi,esi
    cmp esi,0x100
    jae nv_pci_status
    mov eax,edx
    mov [rdi+rsi],%2
    jmp nv_ok
; (port), and (port, value)
os_io_read_%1:
    mov edx,edi
    xor eax,eax
    in %2,dx
    ret
os_io_write_%1:
    mov edx,edi
    mov eax,esi
    out dx,%2
    ret
%endmacro
    pci_access byte,al
    pci_access word,ax
    pci_access dword,eax

nv_pci_status:
    xor eax,eax
    cmp esi,0x100
    jb .ret
.refuse:
    mov eax,NV_ERR_NOT_SUPPORTED
.ret:
    ret

; --- Memory blocks and strings ---

; (to, from, bytes) -> to. In dwords, as either may be registers of the GPU.
os_mem_copy:
    mov rax,rdi
    mov ecx,edx
    shr ecx,2
    rep movsd
    mov ecx,edx
    and ecx,3
    rep movsb
    ret

os_memcpy_from_user:
os_memcpy_to_user:
    call os_mem_copy
    jmp nv_ok

; (address, byte, bytes) -> address
os_mem_set:
    mov r8,rdi
    movzx eax,sil
    imul eax,eax,0x01010101
    mov ecx,edx
    shr ecx,2
    rep stosd
    mov ecx,edx
    and ecx,3
    rep stosb
    mov rax,r8
    ret

; (a, b, bytes) -> below, equal to or above 0
os_mem_cmp:
    xchg rdi,rsi
    mov ecx,edx
    xor eax,eax                         ; and ZF = 1
    repe cmpsb
    je .ret
    sbb eax,eax
    or eax,1
.ret:
    ret

; (a, b)
os_string_compare:
    movzx eax,byte [rdi]
    movzx ecx,byte [rsi]
    inc rdi
    inc rsi
    sub eax,ecx
    jnz .ret
    test ecx,ecx
    jnz os_string_compare
.ret:
    ret

; (to, from) -> to
os_string_copy:
    mov rdx,rdi
.next:
    lodsb
    stosb
    test al,al
    jnz .next
    mov rax,rdx
    ret

; (string)
os_string_length:
    xor eax,eax
.next:
    cmp byte [rdi+rax],0
    je .ret
    inc eax
    jmp .next
.ret:
    ret

; (address, bytes)
os_get_random_bytes:
    push rbx
    mov eax,1
    cpuid
    pop rbx
    bt ecx,30                           ; RDRAND
    jnc nv_pci_status.refuse
    movzx esi,si
.next:
    sub esi,1
    jb nv_ok
    mov ecx,100
.again:
    rdrand eax
    jc .got
    dec ecx
    jnz .again
    mov eax,NV_ERR_GENERIC
    ret
.got:
    stosb
    jmp .next

; --- The rest ---

; The core calls this from rm_init_rm, and needs another stack for these calls
os_registry_init:
    push rbx
    push r12
    call nv_stack_new
    mov r12,rax
    test rax,rax
    jz .none
    mov rbx,NV_PARMS                    ; dq name, address of the value
.next:
    mov rdx,[rbx]
    test rdx,rdx
    jz .done
    mov rcx,[rbx+8]
    mov ecx,[rcx]
    mov rdi,r12
    xor esi,esi
    nv_call rm_write_registry_dword
    add rbx,16
    jmp .next
.done:
    mov rdi,r12
    call mem_free
    pop r12
    pop rbx
    jmp nv_ok
.none:
    pop r12
    pop rbx
    jmp nv_no_memory

; (level): see nv_printf
os_dbg_set_level:
    mov [nv_level],edi
    ret

; (code, text)
os_bug_check:
    mov edx,edi
    mov rcx,rsi
    nv_say k_nv_bug
    ret

; (address *): it only takes 32 bits, so nv_load has made a copy
os_get_acpi_rsdp_from_uefi:
    mov eax,[nv_rsdp]
    mov [rdi],eax
    jmp nv_ok

nv_get_ctl_state:
    lea rax,[nv_ctl]
    ret

; (segment, bus, device) -> nv, or 0
nv_get_adapter_state:
    lea rcx,[nv_gpu]
    xor eax,eax
    cmp qword [rcx+NV_HANDLE],0
    je .ret
    cmp [rcx+NV_SEGMENT],edi
    jne .ret
    cmp [rcx+NV_BUS],sil
    jne .ret
    cmp [rcx+NV_SLOT],dl
    jne .ret
    mov rax,rcx
.ret:
    ret

; rdi = nv -> ZF = 1 if the screen is where this kind of card has it: at the start of the
; video memory, or of what BAR 3 shows of it. The core uses the first 16 MiB there.
; Clobbers rax and rcx.
nv_has_screen:
    mov rax,[fb]
    cmp rax,[rdi+NV_BARS+NV_BAR_SIZE]
    je .ret
    mov rcx,[rdi+NV_BARS+2*NV_BAR_SIZE]
    add rcx,0x1000000
    cmp rax,rcx
.ret:
    ret

; (nv, address *, width *, height *, depth *, pitch *, bytes *): of the firmware's
; screen, or zeros if it is on another card
nv_get_screen_info:
    push rbx
    mov rbx,[rsp+16]
    xor eax,eax
    mov [rsi],rax
    mov [rdx],eax
    mov [rcx],eax
    mov [r8],eax
    mov [r9],eax
    mov [rbx],rax
    mov r10,rcx
    call nv_has_screen
    jne .ret
    mov [rsi],rax
    mov eax,[width]
    mov [rdx],eax
    mov dword [r8],32
    mov eax,[stride]
    shl eax,2
    mov [r9],eax
    mov edx,[height]
    mov [r10],edx
    imul rax,rdx
    mov [rbx],rax
.ret:
    pop rbx
    ret

; Until the core gives the screen back, keep what it prints: see out_string
os_disable_console_access:
    cmp byte [nv_screen_off],0
    jne .ret
    mov dword [nv_kept_count],0
    mov byte [nv_screen_off],1
    mov al,[draw_enabled]
    mov [nv_screen_drew],al
    test al,al
    jz .ret
    lea rax,[nv_show_newest]
    mov [screen_lent],rax
    mov byte [draw_enabled],0
.ret:
    ret

os_enable_console_access:
    cmp byte [nv_screen_lost],0
    jne .ret
    cmp byte [nv_screen_off],0
    je .ret
    mov byte [nv_screen_off],0
    mov qword [screen_lent],0
    mov al,[nv_screen_drew]
    mov [draw_enabled],al
    push rbx
    mov ebx,[nv_kept_count]
    sub ebx,NV_KEPT                     ; the last ones
    jae .show
    xor ebx,ebx
.show:
    call nv_show_kept
    pop rbx
.ret:
    ret

; After a crash: show the last lines, but not more than fit below its own
nv_show_newest:
    push rbx
    mov ebx,[nv_kept_count]
    mov ecx,800                         ; characters
    mov edx,10                          ; ends of lines
    lea rsi,[nv_kept]
.back:
    test ebx,ebx
    jz .show
    lea eax,[rbx-1]
    and eax,NV_KEPT-1
    cmp byte [rsi+rax],10
    jne .take
    dec edx
    jz .show
.take:
    dec ebx
    dec ecx
    jnz .back
.show:
    call nv_show_kept
    pop rbx
    ret

; Draw what was kept from character ebx on; the serial port has it. Clobbers rbx.
nv_show_kept:
    cmp ebx,[nv_kept_count]
    je .ret
    mov ecx,ebx
    and ecx,NV_KEPT-1
    lea rdx,[nv_kept]
    mov al,[rdx+rcx]
    call emit.chk_draw
    inc ebx
    jmp nv_show_kept
.ret:
    ret

; (buffer, bytes)
os_get_current_process_name:
    lea rdx,[k_nv_process]              ; it has no arguments
    jmp nv_format

os_get_max_user_va:
    mov rax,0x00007ffffffff000
    ret

; (id *)
os_get_euid:
nv_acpi_methods_init:                   ; (which exist *)
    mov dword [rdi],0
    jmp nv_ok

; (nv, id *, id *)
nv_get_disp_smmu_stream_ids:
    mov dword [rsi],-1
    mov dword [rdx],-1
    ret

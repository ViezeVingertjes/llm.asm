; ============================================================================
; tests/nv_os_test.inc - Test the functions of nv_os.inc without the core, or with
; what it cannot be made to do in QEMU (-DNV_FAKE_GPU). Uses the fake GPU.
; ============================================================================

; %1 = condition that must hold now, else print the line. Preserves all registers.
%macro expect 1.nolist
    j%1 %%ok
    push __?LINE?__
    call nv_test_failed
%%ok:
%endmacro
%macro expect_eax 1.nolist
    cmp eax,%1
    expect e
%endmacro

; function, what it must return, arguments: &x is the address of x. Expected can be a
; number for eax, a 64-bit register, or `error` (not 0), or `any`.
%macro check 2-8.nolist
%define %%function %1
%define %%expected %2
%rotate 2
%assign %%n 1
%rep %0-2
%defstr %%text %1
%substr %%first %%text 1
%if %%n==1
%define %%reg rdi
%elif %%n==2
%define %%reg rsi
%elif %%n==3
%define %%reg rdx
%elif %%n==4
%define %%reg rcx
%elif %%n==5
%define %%reg r8
%else
%define %%reg r9
%endif
%if %%first=='&'
%substr %%rest %%text 2,-1
%deftok %%label %%rest
    lea %%reg,[%%label]
%else
    mov %%reg,%1
%endif
%assign %%n %%n+1
%rotate 1
%endrep
    call %%function
%ifidn %%expected,error
    test eax,eax
    expect nz
%elifnidn %%expected,any
%ifnum %%expected
    cmp eax,%%expected
%else
    cmp rax,%%expected
%endif
    expect e
%endif
%endmacro

; Let the other threads run until condition %1 holds for cmp %2,%3: up to 30 s, as
; the host of the test may be busy
%macro wait_until 3.nolist
    mov dword [nv_test_wait],30000
%%again:
    cmp %2,%3
    j%1 %%ok
    call os_schedule
    dec dword [nv_test_wait]
    jnz %%again
%%ok:
    cmp %2,%3
    expect %1
%endmacro

nv_test_failed:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    inc dword [nv_test_errors]
    mov edx,[rsp+80]
    nv_say k_nv_test_failed
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret 8

k_nv_test_failed: db `NVIDIA: test failed, nv_os_test.inc line %u\n`,0
k_nv_test_done: db `NVIDIA: functions tested, errors: %u\n`,0
align 8,db 0
nv_test_errors: dd 0
nv_test_count:  dd 0
nv_test_wait:   dd 0
nv_test_go:     dd 0
nv_test_value:  dq 0
nv_test_lock:   dq 0
nv_test_rwlock: dq 0
nv_test_sem:    dq 0
nv_test_block:  dq 0,0
nv_test_pages:  times 8 dq 0
nv_test_text:   times 64 db 0

; Thread
nv_os_test:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov dword [nv_test_errors],0
    call .reset
    check nv_helper_start,1,&nv_worker,&nv_work_run,-1
    call .memory
    call .locks
    call .interrupt
    call .time
    call .timer
    call .work
    call .pci
    call .strings
    call .screen
    call .sensors
    call .rest
    check nv_helper_stop,any,&nv_worker
    cmp dword [nv_spinlocks],0
    expect e
    mov edx,[nv_test_errors]
    nv_say k_nv_test_done
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; The core starts with the .data and .bss it came with
.reset:
    mov rdi,NV_DATA
    not qword [rdi+64]
    mov rdi,NV_BSS
    mov qword [rdi+64],5
    mov ebx,[nv_run]
    call nv_reset
    cmp ebx,[nv_run]
    expect ne
    mov rdi,NV_DATA
    mov rsi,[nv_data]
    mov ecx,(NV_DATA_END-NV_DATA)/8
    repe cmpsq
    expect e
    mov rdi,NV_BSS
    cmp qword [rdi+64],0
    expect e
    xor edi,edi                         ; page 0 is not mapped
    call translate_cpu
    test edx,edx
    expect z
    check os_map_kernel_space,0,0,4096,1
    ret

; nv_sensors.inc, with registers that are memory, and the instruction in the core
.sensors:
    mov rbx,[gpu_pci_record]
    mov rbx,[rbx+8]
    mov dword [nv_blind],0
    mov byte [nv_sensor_step],STEP_LOOK
    call nv_sensors_apply
    call nv_sensors_original            ; the core is the one we know, and unchanged
    expect e

    call .sources_good
    check nv_sensors_read,0
    mov dword [rbx+MISSING_PARTS],2     ; a part is missing: an unknown chip
    check nv_sensors_read,-1
    mov dword [rbx+MISSING_PARTS],0
    mov dword [rbx+SHARED_SENSOR],0     ; nothing else to look at
    check nv_sensors_read,-1
    call .sources_good
    mov dword [rbx+SOURCE_REGS+2*SOURCE_STEP+SOURCE_REQUEST],0x97d  ; does not follow it
    check nv_sensors_read,-1
    mov dword [rbx+SOURCE_REGS+2*SOURCE_STEP+SOURCE_REQUEST],0xbadf1100
    check nv_sensors_read,-1
    call .sources_good
    xor ecx,ecx
.all_silent:
    mov dword [rbx+rcx+SOURCE_REGS+SOURCE_SENSOR],0
    add ecx,SOURCE_STEP
    cmp ecx,SENSOR_PARTS*SOURCE_STEP
    jb .all_silent
    check nv_sensors_read,-1
    call .sources_good
    mov dword [rbx+SOURCE_REGS+1*SOURCE_STEP+SOURCE_SENSOR],0
    mov dword [rbx+SOURCE_REGS+4*SOURCE_STEP+SOURCE_SENSOR],0
    check nv_sensors_read,0x12

    mov eax,-1                          ; unknown, or all good: no change
    call nv_sensors_judge
    expect_eax 0
    xor eax,eax
    call nv_sensors_judge
    expect_eax 0
    cmp byte [nv_sensor_step],STEP_LOOK
    expect e
    mov rdi,NV_HOOK                     ; another core: no change either
    inc byte [rdi+4]
    mov eax,0x12
    call nv_sensors_judge
    expect_eax 0
    mov rdi,NV_HOOK
    dec byte [rdi+4]
    mov dword [rbx+SOURCE_REGS+3*SOURCE_STEP+SOURCE_REQUEST],0x977  ; another ROM: nor here
    mov eax,0x12
    call nv_sensors_judge
    expect_eax 0
    mov dword [rbx+SOURCE_REGS+3*SOURCE_STEP+SOURCE_REQUEST],0x975
    cmp dword [nv_blind],0
    expect e
    mov eax,0x12
    call nv_sensors_judge
    expect_eax 1
    cmp byte [nv_sensor_step],STEP_CHANGED
    expect e
    cmp dword [nv_blind],0x12
    expect e

    call nv_sensors_apply
    mov r14d,1<<4|1<<7                  ; ids of parts 1 and 4
    call .instruction
    mov dword [rbx+SOURCE_REGS+1*SOURCE_STEP+SOURCE_REQUEST],0x977
    mov dword [rbx+SOURCE_REGS+4*SOURCE_STEP+SOURCE_REQUEST],0x977
    mov eax,0x12                        ; the registers show it: go on
    call nv_sensors_judge
    expect_eax 0
    cmp byte [nv_sensor_step],STEP_CHANGED
    expect e
    mov dword [rbx+SOURCE_REGS+4*SOURCE_STEP+SOURCE_REQUEST],0x975
    mov eax,0x12                        ; they do not
    call nv_sensors_judge
    expect_eax 1
    mov dword [rbx+SOURCE_REGS+4*SOURCE_STEP+SOURCE_REQUEST],0x977
    mov dword [rbx+SOURCE_REGS+4*SOURCE_STEP+SOURCE_RESULT],0x3700  ; as slow as before
    mov eax,0x12
    call nv_sensors_judge
    expect_eax 1
    mov dword [rbx+SOURCE_REGS+4*SOURCE_STEP+SOURCE_RESULT],0x9600
    mov eax,0x12
    call nv_sensors_judge
    expect_eax 0
    mov eax,0x32                        ; another one is broken
    call nv_sensors_judge
    expect_eax 1
    mov eax,-1
    call nv_sensors_judge
    expect_eax 1

    mov dword [nv_blind],0
    call nv_sensors_apply               ; the instruction of the core is back
    call nv_sensors_original
    expect e
    xor r14d,r14d
    call .instruction

    call .sources_good
    xor edi,edi                         ; without a card: one session
    call .sessions
    mov edi,2                           ; the second start has the change, and works
    call .sessions
    mov edi,3                           ; it fails: the third goes without

; edi = the session in which the card is used, or 0
.sessions:
    mov ebp,edi
    mov dword [nv_test_count],0
    lea rsi,[.one_session]
    call nv_sensors_sessions
    mov eax,1
    test ebp,ebp
    cmovnz eax,ebp
    cmp [nv_test_count],eax
    expect e
    ret
.one_session:                           ; edi = as above
    inc dword [nv_test_count]
    test edi,edi
    jz .session_ret
    mov eax,[nv_test_count]
    dec eax
    cmp [nv_sensor_step],al             ; STEP_LOOK, STEP_CHANGED, STEP_OFF
    expect e
    mov rcx,NV_HOOK
    cmp byte [rcx],0xe8
    sete cl
    cmp al,STEP_CHANGED
    sete dl
    cmp cl,dl
    expect e
    inc eax
    cmp eax,edi
    jne .not_used
    mov byte [nv_sensor_ran],1
    ret
.not_used:
    cmp eax,1
    jne .session_ret                    ; the start failed
    mov eax,0x12
    jmp nv_sensors_judge
.session_ret:
    ret

; All follow the voltage, look at both sensors, and those have given a value
.sources_good:
    xor ecx,ecx
.source:
    mov dword [rbx+rcx+SOURCE_REGS+SOURCE_REQUEST],0x975
    mov dword [rbx+rcx+SOURCE_REGS+SOURCE_RESULT],0x9700
    mov dword [rbx+rcx+SOURCE_REGS+SOURCE_SENSOR],1
    add ecx,SOURCE_STEP
    cmp ecx,SENSOR_PARTS*SOURCE_STEP
    jb .source
    mov dword [rbx+SHARED_SENSOR],1
    ret

; Run the instruction where it is in the core, for all ids. r14d = ids that must change
.instruction:
    push rbx
    push r12
    push r13
    mov rbx,NV_HOOK
    mov r13b,[rbx+5]
    mov byte [rbx+5],0xc3               ; ret
    lea r12,[nv_test_text]
    xor ecx,ecx
.id:
    mov [r12+0x20],cl
    mov rax,0x5a00000000000a01
    mov [r12+0x30],rax
    lea rdx,[rax+2]
    bt r14d,ecx
    cmovnc rdx,rax
    cmp ecx,32                          ; bt takes the id modulo 32
    cmovae rdx,rax
    mov esi,ecx
    call rbx
    cmp rax,rdx
    expect e
    cmp ecx,esi                         ; nothing else changes
    expect e
    inc ecx
    cmp ecx,256
    jb .id
    mov [rbx+5],r13b
    pop r13
    pop r12
    pop rbx
    ret

.memory:
    check os_alloc_mem,0,&nv_test_value,100
    check os_free_mem,any,[nv_test_value]
    check os_alloc_mem,NV_ERR_NO_MEMORY,&nv_test_value,1<<50
    check os_free_mem,any,0

    lea r14,[nv_test_types]
.type:
    check nv_set_dma_address_size,any,&nv_gpu,32
    mov r12d,1                          ; one block, then an address per page
.contiguous:
    lea rdi,[nv_gpu]
    call .pages_new
    expect_eax 0
    mov rbx,[nv_test_pages]
    lea rax,[rbx+3*4096]
    shr rax,32
    expect z                            ; within the limit
    test r12d,r12d
    jnz .one
    mov rax,[nv_test_pages+16]
    sub rax,rbx
    expect_eax 0x2000
.one:
    mov rdi,rbx                         ; zeroed
    mov ecx,3*512
    xor eax,eax
    repe scasq
    expect e
    mov r15d,3                          ; its type
    mov r13,rbx
.typed:
    mov rdi,r13
    call translate_cpu
    test edx,edx
    expect nz
    call leaf_type
    cmp eax,[r14+4]
    expect e
    add r13,4096
    dec r15d
    jnz .typed
    lea r13,[rbx+0x1010]
    check nv_alloc_kernel_mapping,r13,&nv_gpu,[nv_test_block],1,16,8,&nv_test_value
    mov rdi,rbx                         ; not zero for the next one
    mov ecx,3*512
    mov eax,1
    rep stosq
    mov edx,r12d
    mov ecx,[r14]
    check nv_free_pages,0,&nv_gpu,3,rdx,rcx,[nv_test_block]
    mov rdi,rbx                         ; cached again
    call translate_cpu
    call leaf_type
    expect_eax 0
    dec r12d
    jz .contiguous
    add r14,8
    lea rax,[nv_test_types_end]
    cmp r14,rax
    jb .type

    check nv_set_dma_address_size,any,&nv_gpu,20 ; no memory of ours is that low
    lea r14,[nv_test_types]
    lea rdi,[nv_gpu]
    call .pages_new
    expect_eax NV_ERR_NO_MEMORY
    lea rdi,[nv_ctl]                    ; which counts for the card only
    call .pages_new
    expect_eax 0
    check nv_free_pages,0,&nv_ctl,3,0,0,[nv_test_block]
    check nv_set_dma_address_size,any,&nv_gpu,64
    cmp qword [nv_dma_end],-1
    expect e
    check nv_set_dma_address_size,any,&nv_gpu,47
    mov rax,1<<47
    cmp [nv_dma_end],rax
    expect e

    call page_alloc                     ; types of os_map_kernel_space
    mov rbx,rax
    lea r14,[nv_test_maps]
.map:
    mov edx,[r14]
    check os_map_kernel_space,rbx,rbx,4096,rdx
    mov rdi,rbx
    call translate_cpu
    call leaf_type
    cmp eax,[r14+4]
    expect e
    add r14,8
    lea rax,[nv_test_maps_end]
    cmp r14,rax
    jb .map
    check pages_free,any,rbx,1
    jmp os_flush_cpu_write_combine_buffer

; Allocate 3 zeroed pages for rdi, r12d = contiguous, [r14] = type
.pages_new:
    lea rax,[nv_test_block]
    push rax
    lea rax,[nv_test_pages]
    push rax
    push -1                             ; node
    push 0
    mov esi,3
    mov edx,4096
    mov ecx,r12d
    mov r8d,[r14]
    mov r9d,1
    call nv_alloc_pages
    add rsp,32
    ret

.locks:
    mov dword [nv_test_count],0
    mov dword [nv_test_go],0
    check os_alloc_mutex,0,&nv_test_lock
    call os_alloc_rwlock
    mov [nv_test_rwlock],rax
    check os_alloc_semaphore,any,0
    mov [nv_test_sem],rax
    check os_cond_acquire_semaphore,NV_ERR_TIMEOUT_RETRY,[nv_test_sem]
    check os_acquire_mutex,0,[nv_test_lock]
    check os_cond_acquire_mutex,0,[nv_test_lock] ; once more by the same thread
    check os_acquire_rwlock_write,0,[nv_test_rwlock]
    check os_cond_acquire_rwlock_read,NV_ERR_TIMEOUT_RETRY,[nv_test_rwlock]
    check os_cond_acquire_rwlock_write,NV_ERR_TIMEOUT_RETRY,[nv_test_rwlock]
    mov ebx,3
.start:
    check thread_start,any,&.locker
    dec ebx
    jnz .start
    wait_until e,dword [nv_test_count],3 ; all found the mutex taken
    mov dword [nv_test_count],0
    check os_release_mutex,any,[nv_test_lock]
    call os_schedule
    cmp dword [nv_test_count],0         ; it is still ours
    expect e
    check os_release_mutex,any,[nv_test_lock]
    wait_until e,dword [nv_test_count],3 ; one after the other had it
    check os_release_rwlock_write,any,[nv_test_rwlock]
    wait_until e,dword [nv_test_count],6 ; and now all three read
    check os_cond_acquire_rwlock_read,0,[nv_test_rwlock] ; with us
    check os_release_rwlock_read,any,[nv_test_rwlock]
    check os_cond_acquire_rwlock_write,NV_ERR_TIMEOUT_RETRY,[nv_test_rwlock]
    mov dword [nv_test_go],1
    check os_acquire_rwlock_write,0,[nv_test_rwlock] ; waits for them
    cmp dword [nv_test_count],9
    expect e
    check os_release_rwlock_write,any,[nv_test_rwlock]
    check os_acquire_rwlock_read,0,[nv_test_rwlock]
    check os_release_rwlock_read,any,[nv_test_rwlock]
    mov ebx,3
.join:
    check os_acquire_semaphore,0,[nv_test_sem]
    dec ebx
    jnz .join
    check os_release_semaphore,any,[nv_test_sem]
    check os_cond_acquire_semaphore,0,[nv_test_sem]
    check os_free_semaphore,any,[nv_test_sem]
    check os_free_rwlock,any,[nv_test_rwlock]
    check os_free_mutex,any,[nv_test_lock]
    ret

.locker:
    check os_cond_acquire_mutex,NV_ERR_TIMEOUT_RETRY,[nv_test_lock]
    inc dword [nv_test_count]
    check os_acquire_mutex,0,[nv_test_lock]
    check os_delay,0,2
    inc dword [nv_test_count]
    check os_release_mutex,any,[nv_test_lock]
    check os_acquire_rwlock_read,0,[nv_test_rwlock]
    inc dword [nv_test_count]
    wait_until e,dword [nv_test_go],1
    inc dword [nv_test_count]
    check os_release_rwlock_read,any,[nv_test_rwlock]
    check os_release_semaphore,any,[nv_test_sem]
    ret

; What the helper for interrupts may do
.interrupt:
    mov dword [nv_test_count],0
    check os_is_isr,0
    check os_semaphore_may_sleep,1
    check os_alloc_mutex,0,&nv_test_lock
    call os_alloc_rwlock
    mov [nv_test_rwlock],rax
    check nv_helper_start,1,&nv_irq,&.handler,-1
    check sem_up,any,&nv_irq
    wait_until e,dword [nv_test_count],1
    check nv_helper_stop,any,&nv_irq
    cmp qword [nv_irq+H_THREAD],0
    expect e
    check os_free_rwlock,any,[nv_test_rwlock]
    check os_free_mutex,any,[nv_test_lock]
    ret
.handler:
    check os_is_isr,1
    check os_semaphore_may_sleep,0
    check os_acquire_mutex,NV_ERR_INVALID_REQUEST,[nv_test_lock]
    check os_acquire_rwlock_read,NV_ERR_INVALID_REQUEST,[nv_test_rwlock]
    check os_acquire_rwlock_write,NV_ERR_INVALID_REQUEST,[nv_test_rwlock]
    check os_delay_us,NV_ERR_GENERIC,20001
    check os_delay,0,1
    check os_get_current_thread,any,&nv_test_value
    cmp qword [nv_test_value],0
    expect e
    inc dword [nv_test_count]
    ret

.time:
    check os_get_current_thread,any,&nv_test_value
    mov rax,[thread_cur]
    cmp [nv_test_value],rax
    expect e
    call os_get_cpu_frequency
    mov ecx,1000
    xor edx,edx
    div rcx
    sub rax,[net_tsc_per_ms]
    cmp rax,5
    expect be
    check os_get_system_time,any,&nv_test_pages,&nv_test_pages+8
    call os_get_monotonic_time_ns
    xor edx,edx
    mov rcx,1000000000
    div rcx
    sub eax,[nv_test_pages]
    cmp eax,30
    expect be
    cmp dword [nv_test_pages+8],1000000
    expect b

    mov dword [nv_test_count],0         ; os_delay_us lets another thread run
    check thread_start,any,&.counter
    call os_get_monotonic_time_ns_hr
    mov rbx,rax
    check os_delay_us,0,2000
    call os_get_monotonic_time_ns_hr
    sub rax,rbx
    cmp rax,2000000
    expect ae
    cmp dword [nv_test_count],0
    expect ne
    check os_alloc_spinlock,0,&nv_test_lock ; but not with a spinlock held
    check os_acquire_spinlock,0,[nv_test_lock]
    check os_semaphore_may_sleep,0
    mov r12d,[nv_test_count]
    check os_delay_us,0,2000
    check os_delay,0,1
    cmp r12d,[nv_test_count]
    expect e
    check os_release_spinlock,any,[nv_test_lock]
    wait_until ne,r12d,[nv_test_count]
    mov dword [nv_test_count],-1        ; ends it
    wait_until e,dword [nv_test_count],-2
    check os_acquire_spinlock,0,[nv_test_lock] ; freed while held
    check os_free_spinlock,any,[nv_test_lock]
    cmp dword [nv_spinlocks],0
    expect e
    ret
.counter:
    cmp dword [nv_test_count],-1
    je .counted
    inc dword [nv_test_count]
    call thread_yield
    jmp .counter
.counted:
    mov dword [nv_test_count],-2
    ret

.timer:
    check nv_stop_rc_timer,error,&nv_gpu
    check nv_start_rc_timer,0,&nv_gpu
    check nv_start_rc_timer,error,&nv_gpu
    check nv_stop_rc_timer,0,&nv_gpu    ; before its first time
    check nv_start_rc_timer,0,&nv_gpu
    cmp dword [nv_timer+H_PERIOD],1000
    expect e
    wait_until e,dword [nv_timer+H_PERIOD],-1 ; the core has no such card, so no more
    check nv_stop_rc_timer,0,&nv_gpu
    cmp dword [nv_gpu+NV_RC_TIMER],0
    expect e
    ret

.work:
    mov dword [nv_test_count],0
    mov ebx,5
.queue:
    check os_queue_work_item,0,0,&nv_test_items
    dec ebx
    jnz .queue
    cmp dword [nv_test_count],0
    expect e
    check os_flush_work_queue,0,0,1
    cmp dword [nv_test_count],5
    expect e
    check os_is_queue_flush_ongoing,0
    mov dword [nv_test_count],0         ; the first of these flushes the others
    check os_queue_work_item,0,0,&nv_test_items+1
    check os_queue_work_item,0,0,&nv_test_items
    check os_queue_work_item,0,0,&nv_test_items
    wait_until e,dword [nv_work_left],0
    cmp dword [nv_test_count],12
    expect e
    ret

.pci:
    mov rbx,[gpu_pci_record]
    mov r12,[rbx+PCI_ECAM]
    check os_pci_init_handle,r12,0,FAKE_BDF>>8,0,0,&nv_test_value,&nv_test_value+2
    cmp dword [nv_test_value],FAKE_ID
    expect e
    check os_pci_init_handle,0,0,FAKE_BDF>>8,1,0,0,0
%macro test_pci 3
    check os_pci_write_%1,0,r12,0x40,0x12345678
    mov qword [nv_test_value],-1
    check os_pci_read_%1,0,r12,0x40,&nv_test_value
    mov rcx,%2
    cmp [nv_test_value],rcx
    expect e
    check os_pci_write_%1,NV_ERR_NOT_SUPPORTED,r12,0x100,5
    mov qword [nv_test_value],0
    check os_pci_read_%1,NV_ERR_NOT_SUPPORTED,r12,0x100,&nv_test_value
    mov rcx,%3
    cmp [nv_test_value],rcx
    expect e
%endmacro
    test_pci byte,0xffffffffffffff78,0xff
    test_pci word,0xffffffffffff5678,0xffff
    test_pci dword,0xffffffff12345678,0xffffffff
    cmp dword [r12+0x100],0
    expect e
    mov dword [r12+0x40],0
    check os_io_write_dword,any,0xcf8,0x80000000 ; the host bridge, through I/O ports
    check os_io_read_dword,0x80000000,0xcf8
    check os_io_write_word,any,0xcfc,0  ; its vendor, which stays
    check os_io_read_word,any,0xcfc
    mov rcx,[pci_list+PCI_ECAM]
    cmp ax,[rcx]
    expect e
    check os_io_write_byte,any,0x3ff,0x5a ; a register for anything
    check os_io_read_byte,0x5a,0x3ff
    ret

.strings:
    lea rbx,[nv_test_formats]
.format:
    lea rdi,[nv_test_text]
    mov dword [rdi],'----'
    movzx esi,byte [rbx]                ; size
    mov ecx,[rbx+1]
    lea rdx,[rbx+5]
    mov r8,rdx                          ; the text after it is an argument too
.format_end:
    inc r8
    cmp byte [r8-1],0
    jne .format_end
    push r8
    call os_snprintf
    pop rdi
    mov r12d,eax
    call os_string_length
    mov r13d,eax
    lea rsi,[nv_test_text]
    push rdi
    cmp byte [rbx],0
    jne .fits
    cmp dword [rsi],'----'
    expect e
    jmp .formatted
.fits:
    check os_string_compare,0
    cmp byte [rbx],64
    jne .formatted                      ; cut off
    cmp r12d,r13d
    expect e
.formatted:
    pop rbx
    lea rbx,[rbx+r13+1]
    lea rax,[nv_test_formats_end]
    cmp rbx,rax
    jb .format
    check os_snprintf,7,0,0,&k_nv_process ; to nowhere
    check os_get_current_process_name,any,&nv_test_text,64
    check os_mem_cmp,0,&nv_test_text,&k_nv_process,8
    lea rbx,[nv_test_text]
    check os_mem_set,rbx,rbx,'x',7
    cmp dword [rbx+3],'xxxx'
    expect e
    cmp byte [rbx+7],0
    expect e
    check os_string_compare,any,&k_nv_process,rbx
    test eax,eax
    expect s
    check os_memcpy_from_user,0,rbx,&k_nv_process,3
    check os_memcpy_to_user,0,&nv_test_text+3,&k_nv_process+3,5
    check os_string_copy,any,&nv_test_text+16,rbx
    check os_string_compare,0,rax,&k_nv_process
    check os_mem_copy,any,rbx,&nv_test_text+16,8
    check os_string_compare,0,rbx,&k_nv_process
    mov qword [rbx],0
    check os_get_random_bytes,0,rbx,7
    mov rax,[rbx]
    test rax,rax
    expect nz
    shr rax,56
    expect z
    ret

; What the core prints while it has the screen shows when it gives it back
.screen:
    push qword [draw_enabled]
    mov byte [draw_enabled],1
    call os_disable_console_access
    call os_disable_console_access
    cmp byte [draw_enabled],0
    expect e
    cmp qword [screen_lent],0           ; a crash would still be drawn
    expect ne
    mov r12d,[cursor_x]
    mov ebx,5                           ; more than it can keep
.print:
    check nv_printf,any,3,&.line,rbx
    dec ebx
    jnz .print
    check out_string,any,&.last
    cmp r12d,[cursor_x]
    expect e
    call os_enable_console_access
    cmp byte [draw_enabled],1
    expect e
    cmp qword [screen_lent],0
    expect e
    lea eax,[r12+5*8]                   ; the last text has no end of line
    cmp [cursor_x],eax
    expect e
    cmp dword [nv_kept+(5*1002-3)%NV_KEPT],`1\r\ns`
    expect e
    mov byte [draw_enabled],0           ; it stays off if it was
    call os_disable_console_access
    cmp qword [screen_lent],0
    expect e
    call os_enable_console_access
    cmp byte [draw_enabled],0
    expect e
    call os_enable_console_access
    pop rax
    mov [draw_enabled],al
    lea rdi,[k_nv_newline]
    jmp out_string
.line: db `%1000u\n`,0
.last: db 'shown',0

.rest:
    check os_bug_check,any,0x1234,&k_nv_process
    push qword 0                        ; a va_list
    push rsp
    push rsp
    push qword 48
    mov dword [rsp],48
    check nv_log_error,any,0,79,&k_nv_process,rsp
    add rsp,32
    check os_dbg_set_level,any,0x20     ; prints levels from 2 on
    check nv_printf,0,1,&k_nv_process
    check nv_printf,1,2,&k_nv_newline
    check os_dbg_set_level,any,0xffffffff
    check os_get_acpi_rsdp_from_uefi,any,&nv_test_value
    mov eax,[nv_test_value]
    mov rcx,'RSD PTR '
    cmp [rax],rcx
    expect e
    mov ecx,36
    xor edx,edx
.sum:
    add dl,[rax+rcx-1]
    dec ecx
    jnz .sum
    test dl,dl
    expect z
    lea rbx,[nv_gpu]                    ; the card, before and after it is known
    check nv_get_adapter_state,0,0,FAKE_BDF>>8,0
    mov [rbx+NV_HANDLE],rbx
    mov byte [rbx+NV_BUS],FAKE_BDF>>8
    check nv_get_adapter_state,rbx,0,FAKE_BDF>>8,0
    mov qword [rbx+NV_HANDLE],0
    call .info
    cmp qword [nv_test_pages],0         ; the screen is on another card
    expect e
    mov rax,[fb]
    mov [rbx+NV_BARS+NV_BAR_SIZE],rax
    call .info
    mov qword [rbx+NV_BARS+NV_BAR_SIZE],0
    call .is_ours
    mov rax,[fb]
    sub rax,0x1000000
    mov [rbx+NV_BARS+2*NV_BAR_SIZE],rax
    call .info
    mov qword [rbx+NV_BARS+2*NV_BAR_SIZE],0
.is_ours:
    mov rax,[fb]
    cmp [nv_test_pages],rax
    expect e
    mov eax,[width]
    cmp [nv_test_pages+8],eax
    expect e
    mov eax,[height]
    cmp [nv_test_pages+16],eax
    expect e
    cmp dword [nv_test_pages+24],32
    expect e
    imul eax,[nv_test_pages+32]
    cmp [nv_test_pages+40],rax
    expect e
    ret
.info:
    lea rax,[nv_test_pages+40]
    push rax
    check nv_get_screen_info,any,rbx,&nv_test_pages,&nv_test_pages+8,&nv_test_pages+16,&nv_test_pages+24,&nv_test_pages+32
    pop rax
    ret

; For the worker: do the item rsi, if it is one of ours -> ZF = 1 then. Preserves rdi
; and rsi if not.
nv_test_item:
    lea rax,[nv_test_items]
    cmp rsi,rax
    je .count
    inc rax
    cmp rsi,rax
    jne .ret
    xor edi,edi
    xor esi,esi
    call os_flush_work_queue
    add dword [nv_test_count],10
    cmp eax,eax
.ret:
    ret
.count:
    inc dword [nv_test_count]
    cmp eax,eax
    ret
nv_test_items: dw 0                     ; the second one flushes the queue

align 4,db 0
nv_test_types:                          ; NV_MEMORY_*, and what they become
    dd 0,0,5,0,6,0,2,WC_BITS,1,UC_BITS
nv_test_types_end:
nv_test_maps:
    dd 2,WC_BITS,1,UC_BITS,6,UC_BITS,0,0
nv_test_maps_end:

; size, argument, format, what comes out
%macro test_format 4
    db %1
    dd %2
    db %3,0,%4,0
%endmacro
nv_test_formats:
    test_format 64,42,'%d','42'
    test_format 64,-42,'%5d|','  -42|'
    test_format 64,-42,'%-5d|','-42  |'
    test_format 64,-42,'%05d','-0042'
    test_format 64,42,'%+d%%','+42%'
    test_format 64,42,'% .4d',' 0042'
    test_format 64,-1,'%u','4294967295'
    test_format 64,0xbeef,'%#x','0xbeef'
    test_format 64,0xbeef,'%08X','0000BEEF'
    test_format 64,0xbeef,'%#10x|','    0xbeef|'
    test_format 64,0xbeef,'%llx','beef'
    test_format 64,0xbeef,'%p','0xbeef'
    test_format 64,0,'%#x','0'
    test_format 64,'A','<%c>','<A>'
    test_format 64,0,'(%s)','((null))'
    test_format 64,7,'%u %.2s','7 7 '
    test_format 5,1234567,'%d','1234'
    test_format 1,1234567,'%d',''
    test_format 0,1234567,'%d','1234567'
nv_test_formats_end:

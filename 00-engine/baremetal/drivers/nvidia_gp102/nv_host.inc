; ============================================================================
; nv_host.inc - Run NVIDIA's own driver core, for the GTX 1080 Ti (GP102)
;
; nv-kernel.o is what NVIDIA's driver has in common on all systems. It is linked
; into this image from the user's download (nv_core.ld), and gets what it needs from
; the operating system through nv_near.asm and nv_os.inc. Release 580.196.11 only:
; its functions and structures change with every release.
;
; Everything of it runs in threads, on one CPU. The interrupt handler does too.
; ============================================================================
%include "build/nv_core.inc"            ; addresses: rm_*, NV_*

; Call a function of the core. Arguments as in C, up to seven: the last one is what
; the caller has on top of its stack.
%macro nv_call 1
    mov rax,%1
    call nv_enter
%endmacro
nv_enter:
    push rbp
    mov rbp,rsp
    and rsp,-16
    sub rsp,8
    push qword [rbp+16]
    call rax
    leave
    ret

%include "drivers/nvidia_gp102/nv_format.inc"
%include "drivers/nvidia_gp102/nv_os.inc"
%include "drivers/nvidia_gp102/nv_gpu.inc"
%include "drivers/nvidia_gp102/nv_prog.inc"
%include "drivers/nvidia_gp102/nv_sensors.inc"

%ifdef NV_FAKE_GPU
%include "tests/nv_fake_gpu.inc"
%include "tests/nv_os_test.inc"
%endif

; A stack for the core, nvidia_stack_t: each thread that calls it needs one, and also
; a call from within one of our functions -> rax = it, for mem_free, or 0
NV_STACK        equ 12288
nv_stack_new:
    mov edi,NV_STACK
    call mem_alloc
    test rax,rax
    jz .none
    mov dword [rax],NV_STACK-16         ; size
    lea rdx,[rax+NV_STACK]
    mov [rax+8],rdx                     ; top
    ret
.none:
    nv_say k_nv_no_memory
    xor eax,eax
    ret

; A helper is a thread that works for the core each time its semaphore is raised,
; and also when its period is over. It has a stack for the core.
H_SEM           equ 0
H_ENDED         equ SEM_SIZE            ; semaphore: it is gone
H_THREAD        equ 2*SEM_SIZE          ; dq, or 0: does not run
H_STACK         equ H_THREAD+8          ; dq
H_WORK          equ H_THREAD+16         ; dq function: rdi = the stack
H_PERIOD        equ H_THREAD+24         ; dd ms, or -1
H_STOP          equ H_THREAD+28         ; dd
H_SIZE          equ H_THREAD+32

; rdi = helper, rsi = function, edx = period -> eax = 1, or 0: not possible
nv_helper_start:
    push rbx
    mov rbx,rdi
    xor eax,eax
    mov ecx,H_SIZE/8
    rep stosq
    mov [rbx+H_WORK],rsi
    mov [rbx+H_PERIOD],edx
    call nv_stack_new
    test rax,rax
    jz .ret
    mov [rbx+H_STACK],rax
    lea rdi,[nv_helper]
    mov rsi,rbx
    call thread_start
    mov [rbx+H_THREAD],rax
    test rax,rax
    jz .none
    mov eax,1
.ret:
    pop rbx
    ret
.none:
    mov rdi,[rbx+H_STACK]
    call mem_free
    xor eax,eax
    pop rbx
    ret

; rdi = helper: end it, after what it is doing. Returns once it is gone.
nv_helper_stop:
    mov dword [rdi+H_STOP],1
    push rdi
    call sem_up
    pop rdi
    add rdi,H_ENDED
    jmp sem_down

nv_helper:
    push rbx
    mov rbx,rdi
.next:
    mov rdi,rbx
    mov esi,[rbx+H_PERIOD]
    call sem_down_ms
    cmp dword [rbx+H_STOP],0
    jne .end
    mov rdi,[rbx+H_STACK]
    call [rbx+H_WORK]
    jmp .next
.end:
    mov rdi,[rbx+H_STACK]
    call mem_free
    mov qword [rbx+H_THREAD],0
    lea rdi,[rbx+H_ENDED]
    pop rbx
    jmp sem_up

; A stub of nv_near.asm was called. rax = its value, the last run that reported it,
; its name
nv_stub:
    mov ecx,[nv_run]
    cmp [rax+4],ecx
    je .value
    mov [rax+4],ecx
    push rax
    lea rdx,[rax+8]
    nv_say k_nv_stub
    pop rax
.value:
    mov eax,[rax]
    ret

; Map the core where it is linked to, once -> eax = 1, or 0: something is there, or
; there is no memory
nv_load:
    cmp byte [nv_engine_ran],0
    je .first
    say k_nv_again                      ; other CPUs still run the engine's workers
    xor eax,eax
    ret
.first:
    cmp byte [nv_loaded],0
    jne .loaded
    mov edi,NV_DATA_END-NV_DATA
    call mem_alloc
    test rax,rax
    jz .no_memory
    mov [nv_data],rax
    mov rdi,rax
    lea rsi,[nv_core+(NV_DATA-NV_BASE)]
    mov ecx,(NV_DATA_END-NV_DATA)/8
    rep movsq
    mov edi,1
    mov rsi,1<<32
    call pages_alloc
    test rax,rax
    jz .no_memory
    mov [nv_rsdp],eax
    mov rdi,rax
    mov rsi,[rsdp]
    mov ecx,36
    rep movsb
    mov rdi,NV_BASE
    lea rsi,[nv_core]
    mov edx,(nv_core_end-nv_core)/4096
    xor ecx,ecx
    call pages_map
    test rax,rax
    jz .no_place
    mov rdi,NV_BSS
    lea rsi,[nv_bss]
    mov edx,(NV_END-NV_BSS)/4096
    xor ecx,ecx
    call pages_map
    test rax,rax
    jz .no_place
    ; Nothing of ours is in page 0: let the core stop where it uses a null pointer
    call tables_acquire
    mov eax,1
    call tables_short
    jc .page_0
    xor edi,edi
    mov r11d,12
    call pte_slot
    mov qword [rax],0
    call tlb_flush
.page_0:
    call tables_release
    lea r8,[image]
    mov rdi,NV_STUB
    lea rax,[nv_stub]
    mov [rdi],rax
    mov rdi,NV_IMPORTS
    lea rsi,[nv_imports]
    mov ecx,(nv_imports_end-nv_imports)/4
.next:
    lodsd
    add rax,r8
    stosq
    dec ecx
    jnz .next
    mov byte [nv_loaded],1
.loaded:
    mov eax,1
    ret
.no_memory:
    say k_nv_no_memory
    jmp .failed
.no_place:
    say k_nv_no_place
.failed:
    xor eax,eax
    ret

; Make all as if the core had just been loaded
nv_reset:
    mov rdi,NV_BSS
    mov ecx,(NV_END-NV_BSS)/8
    xor eax,eax
    rep stosq
    mov rdi,NV_DATA
    mov rsi,[nv_data]
    mov ecx,(NV_DATA_END-NV_DATA)/8
    rep movsq
    lea rdi,[nv_session_state]
    mov ecx,nv_session_state_end-nv_session_state
    rep stosb
    dec dword [nv_level]                ; only errors
    inc dword [nv_run]
    lea rax,[nv_ctl]
    mov [rax+NV_OS_STATE],rax
    ret

; The `nvidia` command: start the core and end it, twice, and with the card, if there
; is one. blocks= and pages= are what it did not give back.
gpu_command:
    push rbx
    push r12
    call nv_load
    test eax,eax
    jz .ret
%ifdef NV_FAKE_GPU
    call nv_fake_gpu
    lea rdi,[nv_os_test]
    xor esi,esi
    call .run
    jc .refused
%endif
    mov ebx,2
.next:
    xor esi,esi
    call .session
    jc .refused
    dec ebx
    jnz .next
    mov rsi,[gpu_pci_record]
    test rsi,rsi
    jz .no_card
    call .session
    jnc .ret
.refused:
    say k_nv_no_threads
    jmp .ret
.no_card:
    say k_no_gpu
.ret:
    pop r12
    pop rbx
    ret

; rsi = pci_list entry of the card, or 0: without -> CF = 1 if there are no threads
.session:
    lea rdi,[nv_session]
.run:
    mov r12,[pages_left]
    add r12,[heap_pages]
    call threads_run
    jc .ended
    field k_nv_altstack,[nv_altstack]
    field k_nv_init,[nv_inited]
    field k_nv_blocks,[nv_blocks]
    sub r12,[pages_left]
    sub r12,[heap_pages]
    field k_nv_pages,r12
    call nl
    clc
.ended:
    ret

; Thread: all that happens from loading NVIDIA's module to unloading it.
; rdi = pci_list entry of the card, or 0
nv_session_once:
    push rbx
    push r12
    mov r12,rdi
    call nv_reset
    nv_call rm_is_altstack_in_use
    mov [nv_altstack],al
    call nv_stack_new
    mov rbx,rax
    test rax,rax
    jz .ret
    lea rdi,[nv_worker]
    lea rsi,[nv_work_run]
    mov edx,-1
    call nv_helper_start
    test eax,eax
    jz .free
    mov rdi,rbx
    nv_call rm_init_rm
    test al,al
    jz .end_worker
    mov rdi,rbx
    lea rsi,[nv_ctl]
    nv_call rm_init_event_locks
    mov [nv_inited],al
    test al,al
    jz .shutdown
    test r12,r12
    jz .no_card
    mov rdi,r12
    mov rsi,rbx
    call nv_gpu_run
.no_card:
%ifdef NV_FAKE_GPU
    mov rdi,rbx                         ; the first program: it finds no card
    call nv_progs_run
    mov rdi,rbx                         ; and neither does this
    xor esi,esi
    call nv_sensors
%endif
    mov rdi,rbx
    lea rsi,[nv_ctl]
    nv_call rm_destroy_event_locks
.shutdown:
    mov rdi,rbx
    nv_call rm_shutdown_rm
.end_worker:
    xor esi,esi
    call os_flush_work_queue
    lea rdi,[nv_worker]
    call nv_helper_stop
.free:
    mov rdi,rbx
    call mem_free
.ret:
    pop r12
    pop rbx
    ret

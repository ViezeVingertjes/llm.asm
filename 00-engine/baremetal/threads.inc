; ============================================================================
; threads.inc - Threads, and semaphores to wait on
;
; threads_run makes the calling CPU run threads until the last one ends. They
; take turns: one runs until it waits, sleeps, yields or returns, so threads
; need no locks between them, and code that never waits works as before.
;
; sem_up may also be called by other CPUs and interrupt handlers. A semaphore of
; count 1 is a mutex; waiting with a time limit on one that ends the thread
; makes a periodic timer.
;
; A crash on a started CPU that runs threads, or that holds the scheduler's lock,
; ends all threads for good: threads_run returns and then refuses, and sem_up does
; nothing.
; ============================================================================

; Each THREAD_AREA is an unmapped page, which an overrun of the stack hits, then
; the stack, then these T_SIZE bytes. A thread is known by their address.
%define HAVE_THREADS 1
T_SIZE          equ 64
T_NEXT          equ 0                   ; dq next in the queue it is on
T_RSP           equ 8                   ; dq while it does not run
T_SEM           equ 16                  ; dq semaphore it waits on
T_WAKE          equ 24                  ; dq when to stop waiting in ms, or 0
T_STATE         equ 32                  ; dd THREAD_*
T_RESULT        equ 36                  ; dd what sem_down_ms returns
THREAD_FREE     equ 0
THREAD_LIVE     equ 1
THREAD_ENDED    equ 2

Q_HEAD          equ 0
Q_TAIL          equ 8
SEM_COUNT       equ 16                  ; after the queue of waiting threads
SEM_SIZE        equ 24                  ; zeroed: a semaphore of count 0

; Unmap the page below each stack. Runs before the page tables are in use.
threads_init:
    push rbx
    lea rdi,[threads_area]
    mov ebx,THREAD_MAX
.next:
    mov r11d,12
    call pte_slot
    mov qword [rax],0
    add rdi,THREAD_AREA
    dec ebx
    jnz .next
    mov dword [threads_cpu],-1
    mov qword [threads_until],-1
    pop rbx
    ret

; The queues, counts and states below change under this lock only. After a crash
; nobody uses them any more: this does not return to a thread or threads_run then,
; but ends threads_run. Elsewhere it returns ZF = 0, without the lock.
sched_acquire:
    spin_acquire sched_lock,[threads_dead]
    cmp dword [threads_dead],0
    jne .dead
    ret
.dead:
    this_apic_id
    cmp eax,[threads_cpu]
    jne .ret
    mov dword [threads_cpu],-1
    mov qword [thread_cur],0
    mov rsp,[threads_rsp]
    stc
    jmp threads_run.restore
.ret:
    ret

sched_release:
    spin_release sched_lock
    ret

; rax = CPU_AREA of a CPU that crashed. If it ran threads or held the lock, there
; are no more threads.
threads_cpu_dead:
    mov edx,[threads_cpu]               ; -1 if there are no threads
    cmp edx,[rax+CPU_ID]
    je .dead
    cmp [sched_lock+LOCK_OWNER],rax
    jne .ret
.dead:
    mov dword [threads_dead],1
    cmp edx,-1
    jne wake_cpu                        ; it may be asleep, and must stop them
.ret:
    ret

; rdi = queue, rax = thread. Clobbers rcx.
threadq_push:
    mov qword [rax+T_NEXT],0
    mov rcx,[rdi+Q_TAIL]
    mov [rdi+Q_TAIL],rax
    test rcx,rcx
    jz .first
    mov [rcx+T_NEXT],rax
    ret
.first:
    mov [rdi+Q_HEAD],rax
    ret

; rdi = queue -> rax = its first thread, taken off, or 0. Clobbers rcx, and rdx
; if there is one.
threadq_pop:
    mov rax,[rdi+Q_HEAD]
    test rax,rax
    jnz threadq_remove
    ret

; rdi = queue, rax = a thread on it. Clobbers rcx and rdx.
threadq_remove:
    xor edx,edx                         ; the one before
    mov rcx,[rdi+Q_HEAD]
.find:
    cmp rcx,rax
    je .found
    mov rdx,rcx
    mov rcx,[rcx+T_NEXT]
    jmp .find
.found:
    mov rcx,[rax+T_NEXT]
    test rdx,rdx
    jz .first
    mov [rdx+T_NEXT],rcx
    jmp .tail
.first:
    mov [rdi+Q_HEAD],rcx
.tail:
    cmp [rdi+Q_TAIL],rax
    jne .ret
    mov [rdi+Q_TAIL],rdx
.ret:
    ret

; rdi = function, rsi = its argument (in rdi there). Runs it as a thread on this
; CPU, and all threads started since, until the last one ends. CF = 1 if some CPU
; runs threads already, or after a crash.
threads_run:
    mov eax,1
    xchg [threads_busy],eax
    test eax,eax
    jnz .busy
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    cmp dword [cpu_count],0
    je .start                           ; no other CPU to be told apart from
    this_apic_id
    mov [threads_cpu],eax
.start:
    mov [threads_rsp],rsp
    call thread_start
.next:
    sti                                 ; let interrupts in, also when some thread is
    nop                                 ; always ready
    cli
    call sched_acquire
    call wake_sleepers
    lea rdi,[threads_ready]
    call threadq_pop
    test rax,rax
    jz .idle
    call sched_release
    mov [thread_cur],rax
    mov rsp,[rax+T_RSP]
    jmp .restore
.switched:                              ; the thread called thread_switch
    mov rax,[thread_cur]
    mov qword [thread_cur],0
    cmp dword [rax+T_STATE],THREAD_ENDED
    jne .next
    dec dword [threads_live]            ; off its stack now: others may have it
    mov dword [rax+T_STATE],THREAD_FREE
    jmp .next
.idle:
    cmp dword [threads_live],0
    je .done
    mov dword [threads_asleep],1
    call sched_release
    cmp rdx,-1
    je .no_limit
    mov rdi,rdx
    call cpu_idle_ms
    jmp .awake
.no_limit:
    call cpu_halt                       ; only sem_up elsewhere can end this
.awake:
    mov dword [threads_asleep],0
    jmp .next
.done:
    call sched_release
    mov dword [threads_cpu],-1          ; first: after this others may set it
    mov dword [threads_busy],0
    clc
    jmp .restore
.busy:
    stc
    ret
.restore:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Leave the running thread; returns once threads_run resumes it
thread_switch:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rax,[thread_cur]
    mov [rax+T_RSP],rsp
    mov rsp,[threads_rsp]
    jmp threads_run.switched

; End the waits whose time is over -> rdx = ms to the next one, or -1
wake_sleepers:
    push rbx
    push r12
    push r13
    mov rdx,-1
    mov r13,[threads_until]
    cmp r13,rdx
    je .ret                             ; nobody has a time limit
    call net_now_ms
    mov r12,rax
    cmp r12,r13
    jb .left
    mov r13,rdx
    lea rbx,[threads_area+THREAD_AREA-T_SIZE]
.next:
    mov rax,[rbx+T_WAKE]
    test rax,rax
    jz .skip
    cmp r12,rax
    jae .wake
    cmp r13,rax
    cmova r13,rax
    jmp .skip
.wake:
    mov qword [rbx+T_WAKE],0
    mov dword [rbx+T_RESULT],0
    mov rax,rbx
    mov rdi,[rbx+T_SEM]
    call threadq_remove
    lea rdi,[threads_ready]
    call threadq_push
.skip:
    add rbx,THREAD_AREA
    lea rax,[threads_area+THREAD_MAX*THREAD_AREA]
    cmp rbx,rax
    jb .next
    mov [threads_until],r13
    mov rdx,-1
    cmp r13,rdx
    je .ret
.left:
    mov rdx,r13
    sub rdx,r12
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; rdi = function, rsi = its argument -> rax = thread, or 0 if there are too many.
; Call it from a thread.
thread_start:
    call sched_acquire
    lea rax,[threads_area+THREAD_AREA-T_SIZE]
    mov ecx,THREAD_MAX
.find:
    cmp dword [rax+T_STATE],THREAD_FREE
    je .found
    add rax,THREAD_AREA
    dec ecx
    jnz .find
    xor eax,eax
    jmp sched_release
.found:
    mov dword [rax+T_STATE],THREAD_LIVE
    mov qword [rax+T_WAKE],0
    lea rdx,[rax-56]                    ; what thread_switch leaves
    mov [rax+T_RSP],rdx
    mov [rdx+24],rsi                    ; r12
    mov [rdx+40],rdi                    ; rbx
    lea rcx,[thread_entry]
    mov [rdx+48],rcx
    inc dword [threads_live]
    lea rdi,[threads_ready]
    call threadq_push
    jmp sched_release

thread_entry:
    mov rdi,r12
    call rbx
    mov rax,[thread_cur]
    mov dword [rax+T_STATE],THREAD_ENDED
    jmp thread_switch

; Let the other threads that are ready run first
thread_yield:
    call sched_acquire
    lea rdi,[threads_ready]
    mov rax,[thread_cur]
    call threadq_push
    call sched_release
    jmp thread_switch

; The same for code that also runs outside a thread, where it does nothing
thread_yield_if:
    call on_started_cpu
    jc .ret                             ; threads run on the boot CPU only
    cmp qword [thread_cur],0
    jne thread_yield
.ret:
    ret

; edi = ms to sleep, at least
thread_sleep:
    mov esi,edi
    lea rdi,[sleep_sem]                 ; nobody raises it
    jmp sem_down_ms

; Take one from the semaphore rdi, waiting until there is one
sem_down:
    mov esi,-1
; The same, but wait up to esi ms (0: do not wait, -1: no limit) -> eax = 1, or 0
; when the time was over. Only threads may wait.
sem_down_ms:
    call sched_acquire
    cmp qword [rdi+SEM_COUNT],0
    je .none
    dec qword [rdi+SEM_COUNT]
    mov eax,1
    jmp sched_release
.none:
    xor eax,eax
    test esi,esi
    jz sched_release
    mov rax,[thread_cur]
    mov [rax+T_SEM],rdi
    call threadq_push
    cmp esi,-1
    je .wait
    mov rdx,rax
    call net_now_ms
    lea rax,[rax+rsi+1]                 ; + 1: part of this ms is over
    mov [rdx+T_WAKE],rax
    cmp rax,[threads_until]
    jae .wait
    mov [threads_until],rax
.wait:
    call sched_release
    call thread_switch
    mov rax,[thread_cur]
    mov eax,[rax+T_RESULT]
    ret

; Add one to the semaphore rdi: the thread that waited longest gets it
sem_up:
    test byte [rdi],0                   ; a bad address must not crash with the lock
    call sched_acquire
    jne .ret
    call threadq_pop
    test rax,rax
    jnz .wake
    inc qword [rdi+SEM_COUNT]
    jmp sched_release
.wake:
    mov qword [rax+T_WAKE],0
    mov dword [rax+T_RESULT],1
    lea rdi,[threads_ready]
    call threadq_push
    mov eax,[threads_asleep]            ; or about to be: the IPI ends its HLT then
    call sched_release
    test eax,eax
    jz .ret
    cmp dword [cpu_count],0
    je .ret                             ; called by a handler: the HLT is over
    this_apic_id
    mov edx,[threads_cpu]
    cmp eax,edx
    jne wake_cpu
.ret:
    ret

; The `threads` command: run threads_test on this CPU, then on another one while
; this CPU raises a semaphore it waits on. Prints the parts passed as bits.
threads_status:
    push rbx
    push r12
    xor r12d,r12d
    mov [test_passed],r12d              ; threads_run may refuse
    lea rdi,[threads_test]
    lea rsi,[threads_raise]             ; by a thread of its own
    call threads_run
    mov ebx,[test_passed]
    field k_threads_here,rbx
    call first_ready_cpu
    test rax,rax
    jz .print
    mov rbx,rax
%if CPU_FAULT_TEST == 2
    mov rdi,rbx
    lea rsi,[.crash_locked]             ; while a thread here waits for ever
    call cpu_run
    lapic_set LAPIC_TMR_INIT,0          ; only the crash may wake this CPU
    lea rdi,[sem_down]                  ; waits for ever
    lea rsi,[test_sem]
    call threads_run
    setnc r12b                          ; it must report the crash
    jmp .wait
.crash_locked:
    pause
    cmp dword [threads_dead],0
    jne .crashed                        ; no thread will wait any more
    cmp dword [threads_asleep],0
    je .crash_locked
    call sched_acquire
    ud2
.crashed:
    ret
%endif
    mov dword [test_asks],0
    mov dword [test_passed],0
    mov rdi,rbx
    lea rsi,[.job]
    call cpu_run
.asks:
    pause
    cmp dword [rbx+CPU_STATE],CPU_BUSY
    jne .wait
    cmp dword [test_asks],0
    je .asks
    call threads_raise
.asleep:
    pause                               ; until it waits for the one still to come
    cmp dword [rbx+CPU_STATE],CPU_BUSY
    jne .wait
    cmp qword [test_sem+Q_HEAD],0
    je .asleep
    call net_now_ms
    lea r12,[rax+3]
.pause:
    call net_now_ms                     ; and its CPU sleeps, with no timer set
    cmp rax,r12
    jb .pause
    xor r12d,r12d
    lea rdi,[test_sem]
    call sem_up
.wait:
    mov rdi,rbx
    call cpu_wait
    jc .print
    mov r12d,[test_passed]
.print:
    lea rdi,[test_sem]                  ; must return, crash or not
    call sem_up
    field k_threads_other,r12
    pop r12
    pop rbx
    jmp nl
.job:
%if CPU_FAULT_TEST
    lea rdi,[.overrun]
%else
    lea rdi,[threads_test]
%endif
    xor esi,esi
    jmp threads_run
%if CPU_FAULT_TEST
.overrun:
    call sched_acquire
.deeper:
    call .deeper
%endif

TEST_WORKERS    equ 8
TEST_ROUNDS     equ 100
TEST_RAISES     equ 1000

; rdi = function to start as the thread that raises test_sem, or 0
threads_test:
    push rbx
    push r12
    mov r12,rdi
    lea rdi,[test_state]
    mov ecx,test_state_end-test_state
    xor eax,eax
    rep stosb
    ; 1: workers that yield between reading and writing a sum, under a mutex
    mov qword [test_mutex+SEM_COUNT],1
    mov ebx,TEST_WORKERS
.start:
    lea rdi,[.worker]
    call thread_start
    dec ebx
    jnz .start
    mov ebx,TEST_WORKERS
.join:
    lea rdi,[test_done]
    call sem_down
    dec ebx
    jnz .join
    cmp dword [test_sum],TEST_WORKERS*TEST_ROUNDS
    jne .limit
    or dword [test_passed],1
.limit:
    ; 2: a wait that nobody ends takes its time, and one that a thread ends does not
    call net_now_ms
    mov rbx,rax
    push qword [idle_sleeps]
    lea rdi,[test_done]
    mov esi,20
    call sem_down_ms
    pop rcx
    test eax,eax
    jnz .raises
    sub rcx,[idle_sleeps]
    cmp rcx,-4                          ; asleep in one go, or nearly
    jl .raises
    call net_now_ms
    sub rax,rbx
    cmp rax,20
    jb .raises
    lea rdi,[test_done]
    call sem_up                         ; nobody waits any more: it must stay up
    lea rdi,[test_done]
    xor esi,esi
    call sem_down_ms
    test eax,eax
    jz .raises
    lea rdi,[.sleeper]
    call thread_start
    lea rdi,[test_done]
    mov esi,10000
    call sem_down_ms
    test eax,eax
    jz .raises
    lea rdi,[thread_sleep]              ; its end must not cancel this longer sleep
    mov esi,10
    call thread_start
    mov edi,30
    call thread_sleep
    or dword [test_passed],2
.raises:
    ; 3: every raise by someone else arrives
    test r12,r12
    jz .ask
    mov rdi,r12
    call thread_start
.ask:
    mov dword [test_asks],1
    mov ebx,TEST_RAISES
    cmp r12,1
    adc ebx,0                           ; threads_status raises it once more
.raise:
    lea rdi,[test_sem]
    call sem_down
    dec ebx
    jnz .raise
    or dword [test_passed],4
    ; 4: one thread too many is refused, and the others' areas are reused
    call thread_yield                   ; let the last ones end
    xor ebx,ebx
.fill:
    lea rdi,[thread_yield]
    call thread_start
    test rax,rax
    jz .full
    inc ebx
    jmp .fill
.full:
    cmp ebx,THREAD_MAX-1
    jne .ret
    or dword [test_passed],8
.ret:
    pop r12
    pop rbx
    ret

.worker:
    push rbx
    push r12
    mov ebx,TEST_ROUNDS
.round:
    lea rdi,[test_mutex]
    call sem_down
    mov r12d,[test_sum]
    call thread_yield
    inc r12d
    mov [test_sum],r12d
    lea rdi,[test_mutex]
    call sem_up
    dec ebx
    jnz .round
    pop r12
    pop rbx
    lea rdi,[test_done]
    jmp sem_up
.sleeper:
    mov edi,10
    call thread_sleep
    lea rdi,[test_done]
    jmp sem_up

threads_raise:
    push rbx
    mov ebx,TEST_RAISES
.next:
    lea rdi,[test_sem]
    call sem_up
    dec ebx
    jnz .next
    pop rbx
    ret

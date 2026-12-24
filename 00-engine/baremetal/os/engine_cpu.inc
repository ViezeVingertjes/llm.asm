; ============================================================================
; engine_cpu.inc - Run the engine on a CPU of its own, and survive its failure
;
; The engine calls that wait for the GPU (reset, prefill, greedy_head,
; decode_step, commit_last) run as a job on a second CPU. Meanwhile the boot CPU
; serves the network, HTTP requests other than chats, the keyboard and the
; screen, and sleeps in between. It still makes every engine call, one at a
; time, so the engine's state needs no locks. With a single CPU, or when no
; other one started, the calls run on the boot CPU. One call can go on while the
; user types: engine_start. The next call waits for its end.
;
; When the engine fails, only the engine ends: chats get HTTP 503, and all else
; goes on. A fatal error it reports or a GPU that no longer answers unwinds to
; engine_run; a crash stops the engine's CPU (on a single CPU: everything).
; ============================================================================

; Choose the engine's CPU: the first one that is ready
engine_init:
    mov qword [engine_rsp],0
    mov byte [engine_dead],0
    mov byte [engine_stop],0
    mov byte [engine_ahead],0
    call first_ready_cpu
    mov [engine_area],rax
    ret

; rax = engine function, rdi and rsi = its arguments -> rax = its result, or 0
; with engine_dead set
engine_run:
    call engine_wait
    call engine_set_call
    mov rdi,[engine_area]
    test rdi,rdi
    jnz .remote
    call engine_job
    jmp .check
.remote:
    call engine_launch
    call engine_await
.done:
    mov rdi,[engine_area]
    mov byte [net_in_infer],0
    call cpu_wait
    jc .dead
.check:
    cmp byte [engine_dead],0
    jne .dead
    ret
.dead:
    ; Its state and the GPU's are unknown: only a reboot brings the engine back.
    ; Without these pointers, chats are refused and engine calls do nothing.
    mov byte [engine_dead],1
    mov qword [engine_area],0
    mov qword [http_gen_fn],0
    lea rdi,[llm_ops_table]
    mov ecx,LLM_OPS_TABLE_SIZE/8
    xor eax,eax
    xor edx,edx
    rep stosq
    ret

engine_set_call:
    mov [engine_fn],rax
    mov [engine_args],rdi
    mov [engine_args+8],rsi
    ret

; Do everything else until the engine's CPU is done
engine_await:
    call engine_serve
    mov rdi,[engine_area]
    cmp dword [rdi+CPU_STATE],CPU_BUSY
    jne .ret
    call cpu_idle                       ; the end of the job wakes this CPU
    jmp engine_await
.ret:
    ret

; rdi = the engine's CPU_AREA: make the call there
engine_launch:
    mov byte [net_in_infer],NET_INFER_REPLY ; new chats wait
    lea rsi,[engine_job]
    jmp cpu_run

; As engine_run, but it only starts the call, which needs an engine_area. The prompt's
; loop calls engine_ahead_poll until it has ended.
engine_start:
    call engine_set_call
    mov byte [engine_stop],0
    mov byte [net_chat_waits],0
    mov byte [engine_ahead],1
    mov dword [q35_hud_metrics+HM_INFERRING],1
    mov rdi,[engine_area]
    call engine_launch
    mov byte [net_in_infer],NET_INFER_AHEAD
    ret

engine_ahead_poll:
    cmp byte [engine_ahead],0
    je .ret
    mov al,[net_chat_waits]             ; that chat needs the engine, and an empty context
    or [engine_stop],al
    mov rdi,[engine_area]
    cmp dword [rdi+CPU_STATE],CPU_BUSY
    jne .end
%ifdef GPU_TARGET_GP102
    call gpu_sample
%endif
    ret
.end:
    mov byte [engine_ahead],0
    mov dword [q35_hud_metrics+HM_INFERRING],0
    call engine_run.done
    mov al,[engine_stop]
    or al,[engine_dead]
    jz .show
    mov byte [agent_kv_started],AGENT_KV_EMPTY
.show:
    xor edi,edi
    jmp tui_hud_refresh
.ret:
    ret

; End the call of engine_start early, if one runs
engine_cancel:
    cmp byte [engine_ahead],0
    je engine_wait.ret
    mov byte [engine_stop],1
    mov dword [q35_hud_metrics+HM_INFERRING],0 ; leave the keys for the prompt
; Wait for its end. Preserves rax, rcx, rdx, rdi and rsi.
engine_wait:
    cmp byte [engine_ahead],0
    je .ret
    push rax
    push rcx
    push rdx
    push rdi
    push rsi
    call engine_await
    call engine_ahead_poll.end
    pop rsi
    pop rdi
    pop rdx
    pop rcx
    pop rax
.ret:
    ret

; As engine_run, for the short calls that do not use the GPU: always on this CPU.
; Passes rdx and rcx on, and returns the function's rdx.
engine_run_here:
    call engine_wait
    call engine_set_call
    call engine_job
    jmp engine_run.check

; Make the call, on whichever CPU runs the engine
engine_job:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [engine_rsp],rsp
    mov rdi,[engine_args]
    mov rsi,[engine_args+8]
    call [engine_fn]
.return:
    mov qword [engine_rsp],0
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; The engine cannot continue: abandon its call. Outside of one, while the engine
; is still starting, this returns eax = 0.
engine_fail:
    xor eax,eax
    mov rcx,[engine_rsp]
    test rcx,rcx
    jz .ret
    mov rsp,rcx
    mov byte [engine_dead],1
    jmp engine_job.return
.ret:
    ret

%ifdef GPU_TARGET_GP102
; The engine's workers: CPUs that run one function for good. Those whose core does
; nothing else go first.

; r8 = CPU_AREA -> CF = 1 if it is ready, and its core has no other work: not the boot
; CPU's, the engine's or a worker's. Preserves all but rax, rcx, rdx, r9-r11.
core_free:
    cmp dword [r8+CPU_STATE],CPU_READY
    jne .no
    mov cl,[core_shift]
    mov r9d,[r8+CPU_ID]
    shr r9d,cl
    mov eax,[boot_cpu_id]
    shr eax,cl
    cmp eax,r9d
    je .no
    mov r10,[cpu_areas]
    mov r11d,[cpu_count]
.next:
    sub r11d,1
    jb .yes
    mov eax,[r10+CPU_ID]
    shr eax,cl
    cmp eax,r9d
    jne .other
    cmp r10,[engine_area]
    je .no
    cmp dword [r10+CPU_STATE],CPU_BUSY
    je .no
.other:
    add r10,CPU_AREA
    jmp .next
.yes:
    stc
    ret
.no:
    clc
    ret

; -> eax = number of cores that are free
engine_free_cores:
    push rbx
    push r12
    push r13
    mov byte [core_shift],0             ; bits of the APIC ID that tell its threads apart
    xor eax,eax
    cpuid
    cmp eax,11
    jb .count
    mov eax,11
    xor ecx,ecx
    cpuid
    test ebx,ebx
    jz .count
    and al,31
    mov [core_shift],al
.count:
    xor r12d,r12d
    mov r8,[cpu_areas]
    mov ebx,[cpu_count]
.next:
    sub ebx,1
    jb .ret
    call core_free
    jnc .skip
    mov r13,[cpu_areas]                 ; count each core once: at its first CPU
.first:
    cmp r13,r8
    je .new
    mov eax,[r13+CPU_ID]
    xor eax,[r8+CPU_ID]
    mov cl,[core_shift]
    shr eax,cl
    jz .skip
    add r13,CPU_AREA
    jmp .first
.new:
    inc r12d
.skip:
    add r8,CPU_AREA
    jmp .next
.ret:
    mov eax,r12d
    pop r13
    pop r12
    pop rbx
    ret

; rdi = function, rsi = its argument -> eax = 1, or 0: no CPU is left for it
engine_cpu_start:
    push rbx
    mov r8,[cpu_areas]
    mov ebx,[cpu_count]
.core:
    sub ebx,1
    jb .any
    call core_free
    jc .found
    add r8,CPU_AREA
    jmp .core
.any:
    mov r8,[cpu_areas]
    mov ebx,[cpu_count]
.next:
    sub ebx,1
    jb .none
    cmp r8,[engine_area]
    je .skip
    cmp dword [r8+CPU_STATE],CPU_READY
    je .found
.skip:
    add r8,CPU_AREA
    jmp .next
.found:
    mov rdx,rsi
    mov rsi,rdi
    mov rdi,r8
    call cpu_run
    mov eax,1
    pop rbx
    ret
.none:
    xor eax,eax
    pop rbx
    ret
%else
; Wait for the GPU or copy with it, see m2_wait_u64 and m2_dma_copy. The engine
; ignores the results and would go on with whatever is in memory, so a timeout
; ends it here.
%ifdef GPU_SIM
%define GPU_WAIT sim_wait
%define GPU_COPY sim_copy
%else
%define GPU_WAIT m2_wait_u64
%define GPU_COPY m2_dma_copy
%endif
engine_gpu_copy:
    call GPU_COPY
    jmp engine_gpu_wait.check
engine_gpu_wait:
    call GPU_WAIT
.check:
    test eax,eax
    jnz engine_fail.ret
    say k_engine_gpu
    jmp engine_fail
%endif

; The engine calls this between two chunks of a prompt, edi = tokens left
; -> eax = 1 to skip the rest
engine_poll:
    mov [prompt_left],edi
    call on_started_cpu
    jc .stop
    call net_poll_rx_only
.stop:
    xor eax,eax
    cmp byte [agent_kv_started],AGENT_KV_CHAT
    je .ret                             ; half a message would stay in the conversation
    mov al,[engine_stop]
.ret:
    ret

; Keep the panels moving during a reply, also while its prompt is read
engine_show:
    call net_now_ms
    mov rcx,rax
    sub rcx,[engine_shown_ms]
    cmp rcx,250
    jb .ret
    mov [engine_shown_ms],rax
    xor edi,edi
    jmp tui_hud_refresh
.ret:
    ret

; One round of everything else, on the boot CPU while the engine works. Sets
; engine_stop, for the rest of the reply, once nobody wants it any more.
engine_serve:
%ifdef GPU_TARGET_GP102
    call gpu_sample
%endif
    call net_poll
    cmp dword [q35_hud_metrics+HM_INFERRING],0
    je .ret                             ; no reply to stop: leave the keys for the prompt
    call engine_show
    call wm_bg_pump
    mov rdi,[http_chat_tcb]
    test rdi,rdi
    jnz .http
    mov al,[ag_stop_req]                ; Esc
    or [engine_stop],al
.ret:
    ret
.http:
    cmp byte [rdi+TCB_STATE],TCP_CLOSED ; not CLOSE_WAIT: that client may still read
    jne .ret
    mov byte [engine_stop],1
    ret

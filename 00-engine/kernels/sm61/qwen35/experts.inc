; The experts: as many as fit in video memory, the rest computed by the CPU.
;
; A layer has the same number of places in video memory as every other. An expert lies there
; as gate, up and down, one after another, as in the file. expert_table_va has its address
; per layer and expert, 0 when it is not there; expert_at is our copy of that table.
;
; experts_serve runs beside the card. Per layer it waits for the picks, computes those that
; the card does not hold, and hands over the sum. Then it looks after the cache: every pick
; adds 1 to an expert's score, which fades by 2% per token, and an expert that was missed
; takes the place of the lowest scorer once its own score is clearly higher.
;
; The card reads layer L's table only between its picks and our sum of layer L. So when the
; picks of L are in, the tables of all other layers are free to change.
;
; The front end supplies workers_start(rdi = function, esi = n): it calls function(edi = i)
; on n processors, for good. SPIN_IDLE address, register is what a worker does after a long
; wait: rest until the number at the address is no longer that in the register, or less long.

%define MAX_WORKERS     62
%define UNIT_ROWS       64              ; rows per piece of work
%define OWN_HIDDEN      UNIT_ROWS*8     ; in the frame of do_job: its copy of h, then of the sums
%define UPLOADS         4               ; experts on their way at the same time
%define UP_FREE         0
%define UP_READ         1               ; the uploader copies it from the file
%define UP_READY        2
%define UP_SENT         3               ; the copy engine has it
%define VRAM_RESERVE    (256 << 20)     ; left free
%define FB_GET_INFO     0x20801303
%define FB_HEAP_FREE    0x16            ; in KiB

section .rodata
align 32
score_fade:     dd 0.98
score_margin:   dd 1.0                  ; a newcomer must lead by this much

section .bss
alignb 64
expert_at:      resq 256 * MAX_LAYERS
expert_score:   resd 256 * MAX_LAYERS
expert_pending: resb 256 * MAX_LAYERS
place_expert:   resb 256 * MAX_LAYERS   ; which expert is at a place
layer_base:     resq MAX_LAYERS         ; places in video memory
expert_bytes:   resq MAX_LAYERS
expert_table_va: resq 1
expert_places:  resq 1                  ; per layer
gate_bytes:     resq 1                  ; of one expert's gate, and of its up
worker_count:   resq 1                  ; besides the caller; set by the front end
stat_picks:     resq 1
stat_misses:    resq 1
stat_uploads:   resq 1

; The job: written by experts_serve, read by the workers
alignb 64
job_number:     resd 1
alignb 64
job_left:       resd 1                  ; workers that are done with it
alignb 64
job_next_1:     resd 1
alignb 64
job_done_1:     resd 1
alignb 64
job_next_2:     resd 1
alignb 64
job_done_2:     resd 1
alignb 64
job_units_1:    resd 1
job_units_2:    resd 1
job_down_fn:    resq 1
job_sums_fn:    resq 1
job_sums_shift: resd 1
job_groups:     resd 1
job_gate:       resq 1                  ; in the file
job_up:         resq 1
job_down:       resq 1
job_down_bytes: resq 1
job_down_row:   resq 1
group_expert:   resd 256
group_first:    resd 256                ; first pair, a pair being token * topk + rank
pair_next:      resd CHUNK * 8          ; -1 ends the list
group_of:       resd 256                ; 1 + group of an expert, 0 = none
alignb 64
x_sums:         resd CHUNK * 4096 / 32
hidden:         resd CHUNK * 8 * MAX_HIDDEN
hidden_sums:    resd CHUNK * 8 * MAX_HIDDEN / 16

struc upload
    .state:     resd 1
    .layer:     resd 1
    .expert:    resd 1
    .place:     resd 1
    .buffer:    resq 1                  ; system memory
    .sem:       resq 1
    .pb:        resq 1
    .number:    resd 1
    .unused:    resd 1
endstruc
alignb 64
uploads:        resb upload_size * UPLOADS
alignb 64
upload_asked:   resd 1                  ; how often one went to UP_READ
sum_dirty:      resd 1                  ; floats at the start of host_sum that may not be 0

; TIMED adds the clock cycles since the last TIMED to a counter (with -DENGINE_TIMES)
%ifdef ENGINE_TIMES
section .bss
alignb 8
time_last: resq 1
time_picks: resq 1
time_prepare: resq 1
time_compute: resq 1
time_tend: resq 1
%macro TIMED 1
    rdtsc
    shl rdx,32
    or rax,rdx
    mov rdx,rax
    sub rdx,[time_last]
    mov [time_last],rax
    add [%1],rdx
%endmacro
%else
%macro TIMED 1
%endmacro
%endif

section .text
; rdi = layer, rsi = expert -> r8, r9, r10 = gate, up and down in the file, rcx = the
; layer's tensors. Clobbers rax.
expert_in_file:
    imul rcx,rdi,LAYER_BYTES
    lea rax,[layers]
    add rcx,rax
%macro PART 2
    mov rax,[rcx+%2]
    mov %1,[rax+tensor.row]
    push rcx
    mov ecx,[rax+tensor.n]
    imul %1,rcx
    pop rcx
    imul %1,rsi
    add %1,[rax+tensor.offset]
    add %1,[data_base]
%endmacro
    PART r8,EG
    PART r9,EU
    PART r10,ED
    ret

; gather(rdi = to, rsi = expert, edx = layer): the three parts one after another
gather_expert:
    push rbx
    mov rbx,rdi
    mov edi,edx
    push rdx
    call expert_in_file
    pop rdx
    mov rdi,rbx
    mov rsi,r8
    mov rcx,[gate_bytes]
    rep movsb
    mov rsi,r9
    mov rcx,[gate_bytes]
    rep movsb
    lea rax,[expert_bytes]
    mov rcx,[rax+rdx*8]
    sub rcx,[gate_bytes]
    sub rcx,[gate_bytes]
    mov rsi,r10
    rep movsb
    pop rbx
    ret

; edx = layer, ecx = place -> rax = its address in video memory
place_address:
    lea rax,[expert_bytes]
    mov rax,[rax+rdx*8]
    push rcx
    mov ecx,ecx
    imul rax,rcx
    pop rcx
    lea r8,[layer_base]
    add rax,[r8+rdx*8]
    ret

; set_expert(edx = layer, esi = expert, rax = address or 0)
set_expert:
    mov ecx,edx
    shl ecx,8
    add ecx,esi
    lea r8,[expert_at]
    mov [r8+rcx*8],rax
    mov r8,[expert_table_va]
    mov [r8+rcx*8],rax
    sfence
    ret

; -> rax = bytes of video memory that are free
vram_free:
    sub rsp,1032
    mov rdi,rsp
    xor eax,eax
    mov ecx,129
    rep stosq
    mov dword [rsp],1
    mov dword [rsp+4],FB_HEAP_FREE
    mov edi,[g_gpu+GPU_HSUBDEV]
    mov esi,FB_GET_INFO
    mov rdx,rsp
    mov ecx,1028
    call rm_control
    test eax,eax
    jnz fail_gpu
    mov eax,[rsp+8]
    shl rax,10
    add rsp,1032
    ret

experts_init:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov eax,1                           ; what cpu_rows.inc uses
    cpuid
    and ecx,1 << 12 | 1 << 29           ; FMA, F16C
    cmp ecx,1 << 12 | 1 << 29
    jne .old_cpu
    xor eax,eax
    cpuid
    cmp eax,7
    jb .old_cpu
    mov eax,7
    xor ecx,ecx
    cpuid
    test ebx,1 << 5                     ; AVX2
    jnz .cpu_fits
.old_cpu:
    lea rdi,[cpu_err]
    jmp fatal
.cpu_fits:
    mov rdi,[layers+EG]
    mov eax,[rdi+tensor.n]
    imul rax,[rdi+tensor.row]
    mov [gate_bytes],rax
    mov edi,256*8*MAX_LAYERS
    mov esi,GPU_ALLOC_CPU | GPU_ALLOC_WC
    call alloc_checked
    mov [expert_table_va],rax
    mov rdi,rax
    mov ecx,256*MAX_LAYERS
    xor eax,eax
    rep stosq
    lea rbx,[uploads]
    mov r12d,UPLOADS
.upload:
    mov edi,4 << 20
    mov esi,GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call alloc_checked
    mov [rbx+upload.buffer],rax
    lea rcx,[rax+(4 << 20) - 0x1000]
    mov [rbx+upload.pb],rcx
    add rcx,0x800
    mov [rbx+upload.sem],rcx
    mov dword [rcx],0
    add rbx,upload_size
    dec r12d
    jnz .upload

    xor r12d,r12d                       ; bytes for one place in every layer
    xor r13d,r13d
.size:
    imul rcx,r12,LAYER_BYTES
    lea rax,[layers]
    mov rdi,[rax+rcx+ED]
    mov eax,[rdi+tensor.n]
    imul rax,[rdi+tensor.row]
    add rax,[gate_bytes]
    add rax,[gate_bytes]
    cmp rax,(4 << 20) - 0x1000
    ja bad_shape
    lea rcx,[expert_bytes]
    mov [rcx+r12*8],rax
    add r13,rax
    inc r12
    cmp r12,[nlayer]
    jb .size

    call vram_free
    mov rcx,rax
    mov rax,[nlayer]                    ; each layer's block is rounded up to 2 MiB
    shl rax,21
    add rax,VRAM_RESERVE
    sub rcx,rax
    jbe fail_gpu
    mov rax,rcx
    xor edx,edx
    div r13
    cmp rax,[experts]
    cmova rax,[experts]
    cmp qword [place_limit],0
    je .no_limit
    cmp rax,[place_limit]
    cmova rax,[place_limit]
.no_limit:
    mov [expert_places],rax
    imul r13,rax
    add [weight_bytes],r13

    xor r12d,r12d                       ; fill the places with the first experts
.layer:
    lea rax,[expert_bytes]
    mov rdi,[rax+r12*8]
    imul rdi,[expert_places]
    test rdi,rdi
    jz .next_layer
    add rdi,256                         ; Q6_K rows are read a little past the end
    xor esi,esi
    call alloc_checked
    lea rcx,[layer_base]
    mov [rcx+r12*8],rax
    xor r14d,r14d
.expert:
    mov rdi,[stage]
    mov rsi,r14
    mov edx,r12d
    call gather_expert
    mov edx,r12d
    mov ecx,r14d
    call place_address
    mov r15,rax
    mov rdi,rax
    mov rsi,[stage]
    lea rax,[expert_bytes]
    mov rdx,[rax+r12*8]
    call gpu_dma_copy
    test rax,rax
    js fail_gpu
    mov rax,r15
    mov edx,r12d
    mov esi,r14d
    call set_expert
    mov ecx,r12d
    shl ecx,8
    add ecx,r14d
    lea rax,[place_expert]
    mov [rax+rcx],r14b
    inc r14
    cmp r14,[expert_places]
    jb .expert
.next_layer:
    inc r12
    cmp r12,[nlayer]
    jb .layer

    mov eax,[dim]
    shl eax,6                           ; all CHUNK rows, the first time
    mov [sum_dirty],eax
    lea rdi,[worker]
    mov esi,[worker_count]
    inc esi                             ; the last one is the uploader
    call workers_start
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------- the CPU's experts
worker:                                 ; edi = number
    cmp rdi,[worker_count]
    je uploader
    xor r12d,r12d                       ; last job seen
.wait:
    xor ecx,ecx
.spin:
    cmp [job_number],r12d
    jne .job
    pause
    inc ecx
    cmp ecx,200000
    jb .spin
    SPIN_IDLE job_number,r12d
    jmp .wait
.job:
    mov r12d,[job_number]
    call do_job
    lock inc dword [job_left]
    jmp .wait

uploader:
    xor r13d,r13d
.look:
    mov r14d,[upload_asked]
    lea rbx,[uploads]
    mov r12d,UPLOADS
.one:
    cmp dword [rbx+upload.state],UP_READ
    jne .next
    xor r13d,r13d
    mov rdi,[rbx+upload.buffer]
    mov esi,[rbx+upload.expert]
    mov edx,[rbx+upload.layer]
    push rbx
    call gather_expert
    pop rbx
    mov dword [rbx+upload.state],UP_READY
.next:
    add rbx,upload_size
    dec r12d
    jnz .one
    pause
    inc r13d
    cmp r13d,50000
    jb .look
    xor r13d,r13d
    SPIN_IDLE upload_asked,r14d
    jmp .look

; Phase 1, per expert and 64 rows: h = silu(gate . x) * (up . x) * share, for every token that
; picked it. Phase 2, per 64 rows of the result: the sum of down . h.
; Every worker reads all of h then, so it takes a copy first. Without one, Haswell kept losing
; the shared lines while it read them (machine_clears.memory_ordering): up to 1 ms per token,
; depending on where h happens to lie.
do_job:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbp,rsp
    sub rsp,OWN_HIDDEN + MAX_HIDDEN*4 + MAX_HIDDEN/16*4 + 64
    and rsp,-64
.unit_1:
    mov eax,1
    lock xadd [job_next_1],eax
    cmp eax,[job_units_1]
    jae .phase_2
    xor edx,edx
    mov ecx,[ffwidth]
    shr ecx,6
    div ecx                             ; eax = group, edx = piece of 64 rows
    mov r12d,edx
    shl r12d,6                          ; first row
    lea rcx,[group_expert]
    mov r13d,[rcx+rax*4]
    lea rcx,[group_first]
    mov r14d,[rcx+rax*4]                ; pair
    mov rax,[layers+EG]
    imul r13,[gate_bytes]
    mov rcx,[rax+tensor.row]
    imul rcx,r12
    add r13,rcx                         ; offset in all gates, and in all ups
.pair_1:
    mov eax,r14d
    xor edx,edx
    div dword [topk]
    mov r15d,eax                        ; token
    mov rsi,[dim]
    imul rsi,r15
    lea rdx,[x_sums]
    lea rax,[rsi]
    shr rax,5
    lea rdx,[rdx+rax*4]
    shl rsi,2
    add rsi,[host_x]
    mov rdi,[job_gate]
    add rdi,r13
    mov ecx,UNIT_ROWS
    mov r9d,[dim]
    shr r9d,8
    push rsi
    push rdx
    lea r8,[rsp+16]
    call cpu_rows_q4k
    pop rdx
    pop rsi
    mov rdi,[job_up]
    add rdi,r13
    mov ecx,UNIT_ROWS
    lea r8,[rsp+UNIT_ROWS*4]
    mov r9d,[dim]
    shr r9d,8
    call cpu_rows_q4k
    mov rax,[ffwidth]
    imul rax,r14
    add rax,r12
    lea rdx,[hidden]
    lea rdx,[rdx+rax*4]
    mov rcx,[host_prob]
    movss xmm0,[rcx+r14*4]
    mov rdi,rsp
    lea rsi,[rsp+UNIT_ROWS*4]
    mov ecx,UNIT_ROWS
    mov rbx,rdx
    call cpu_silu_mul
    mov rdi,rbx
    lea rax,[hidden]
    sub rbx,rax
    mov ecx,[job_sums_shift]
    shr rbx,cl
    lea rsi,[hidden_sums]
    add rsi,rbx
    mov edx,UNIT_ROWS
    call [job_sums_fn]
    lea rax,[pair_next]
    mov r14d,[rax+r14*4]
    test r14d,r14d
    jns .pair_1
    lock inc dword [job_done_1]
    jmp .unit_1

.phase_2:
    mov eax,[job_units_1]
.wait_1:
    cmp [job_done_1],eax
    je .unit_2
    pause
    jmp .wait_1
.unit_2:
    mov eax,1
    lock xadd [job_next_2],eax
    cmp eax,[job_units_2]
    jae .done
    mov r12d,eax
    shl r12d,6                          ; first row
    mov r15,[host_sum]                  ; clear these rows for all tokens
    lea r15,[r15+r12*4]
    mov rdx,r15
    mov r8d,[batch]
    vxorps ymm0,ymm0,ymm0
.clear:
%assign at 0
%rep UNIT_ROWS/8
    vmovups [rdx+at],ymm0
%assign at at+32
%endrep
    mov rax,[dim]
    lea rdx,[rdx+rax*4]
    dec r8d
    jnz .clear
    xor ebx,ebx                         ; group
.group:
    lea rcx,[group_expert]
    mov r13d,[rcx+rbx*4]
    imul r13,[job_down_bytes]
    mov rcx,[job_down_row]
    imul rcx,r12
    add r13,rcx
    add r13,[job_down]
    lea rcx,[group_first]
    mov r14d,[rcx+rbx*4]
.pair_2:
    mov rax,[ffwidth]
    imul rax,r14
    shl rax,2
    lea rsi,[hidden]
    add rsi,rax
    lea rdi,[rsp+OWN_HIDDEN]
    mov ecx,[ffwidth]
    rep movsd
    mov rdx,rdi
    mov ecx,[job_sums_shift]
    shr rax,cl
    lea rsi,[hidden_sums]
    add rsi,rax
    mov eax,[ffwidth]
    shr eax,cl
    mov ecx,eax
    rep movsd
    lea rsi,[rsp+OWN_HIDDEN]
    mov rdi,r13
    mov ecx,UNIT_ROWS
    mov r8,rsp
    mov r9d,[ffwidth]
    shr r9d,8
    call [job_down_fn]
    mov eax,r14d
    xor edx,edx
    div dword [topk]
    imul rax,[dim]
    lea rdx,[r15+rax*4]
%assign at 0
%rep UNIT_ROWS/8
    vmovups ymm0,[rdx+at]
    vaddps ymm0,ymm0,[rsp+at]
    vmovups [rdx+at],ymm0
%assign at at+32
%endrep
    lea rax,[pair_next]
    mov r14d,[rax+r14*4]
    test r14d,r14d
    jns .pair_2
    inc ebx
    cmp ebx,[job_groups]
    jb .group
    lock inc dword [job_done_2]
    jmp .unit_2
.done:
    vzeroupper
    mov rsp,rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------- beside the card
experts_serve:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r12d,r12d                       ; layer
    TIMED time_tend
.layer:
    mov rdi,[pick_sem]
    lea esi,[r12+1]
    call gpu_wait_u64
    push rax
    TIMED time_picks
    pop rax
    test rax,rax
    js fail_gpu
    ; Group the missing picks by expert
    xor r13d,r13d                       ; groups
    mov ebx,[batch]
    imul ebx,[topk]
    mov r14,[host_ids]
    lea r15,[expert_at]
    mov eax,r12d
    shl eax,11
    add r15,rax
    lea rbp,[group_of]
.pair:
    dec ebx
    js .grouped
    mov eax,[r14+rbx*4]
    cmp eax,256
    jae fail_gpu
    inc qword [stat_picks]
    cmp qword [r15+rax*8],0
    jne .pair
    inc qword [stat_misses]
    mov ecx,[rbp+rax*4]
    test ecx,ecx
    jnz .known
    lea rdx,[group_expert]
    mov [rdx+r13*4],eax
    lea rdx,[group_first]
    mov dword [rdx+r13*4],-1
    inc r13d
    mov ecx,r13d
    mov [rbp+rax*4],ecx
.known:
    lea rdx,[group_first]
    mov esi,[rdx+rcx*4-4]
    mov [rdx+rcx*4-4],ebx
    lea rdx,[pair_next]
    mov [rdx+rbx*4],esi
    jmp .pair
.grouped:
    test r13d,r13d
    jnz .compute
    mov ecx,[sum_dirty]
    test ecx,ecx
    jz .hand_over
    mov rdi,[host_sum]
    xor eax,eax
    rep stosd
    mov [sum_dirty],eax
    jmp .hand_over
.compute:
    mov eax,[batch]
    imul eax,[dim]
    cmp eax,[sum_dirty]
    cmovb eax,[sum_dirty]
    mov [sum_dirty],eax
    mov ecx,r13d                        ; empty the table for the next layer
.forget:
    lea rdx,[group_expert]
    mov eax,[rdx+rcx*4-4]
    mov dword [rbp+rax*4],0
    dec ecx
    jnz .forget
    mov eax,[worker_count]              ; everyone out of the last job
.leave:
    cmp dword [job_number],0
    je .left
    cmp [job_left],eax
    je .left
    pause
    jmp .leave
.left:
    mov edi,r12d
    xor esi,esi
    call expert_in_file
    mov [job_gate],r8
    mov [job_up],r9
    mov [job_down],r10
    mov rdx,[rcx+ED]
    mov rax,[rdx+tensor.row]
    mov [job_down_row],rax
    mov esi,[rdx+tensor.n]
    imul rax,rsi
    mov [job_down_bytes],rax
    lea rax,[cpu_rows_q4k]
    lea rsi,[cpu_sums_32]
    mov ecx,5
    cmp dword [rdx+tensor.type],T_Q6K
    jne .form
    lea rax,[cpu_rows_q6k]
    lea rsi,[cpu_sums_16]
    mov ecx,4
.form:
    mov [job_down_fn],rax
    mov [job_sums_fn],rsi
    mov [job_sums_shift],ecx
    mov rdi,[host_x]
    lea rsi,[x_sums]
    mov edx,[dim]
    imul edx,[batch]
    call cpu_sums_32
    mov [job_groups],r13d
    mov eax,[ffwidth]
    shr eax,6
    imul eax,r13d
    mov [job_units_1],eax
    mov eax,[dim]
    shr eax,6
    mov [job_units_2],eax
    mov dword [job_done_1],0
    mov dword [job_done_2],0
    mov dword [job_next_2],0
    mov dword [job_next_1],0
    mov dword [job_left],0
    TIMED time_prepare
    inc dword [job_number]
    call do_job
    mov eax,[job_units_2]
.finish:
    cmp [job_done_2],eax
    je .hand_over
    pause
    jmp .finish
.hand_over:
    mov rax,[cpu_sem]
    lea ecx,[r12+1]
    mov [rax],ecx
    TIMED time_compute
    mov [job_misses],r13d
    call tend_cache
    TIMED time_tend
    inc r12d
    cmp r12,[nlayer]
    jb .layer
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; tend_cache: r12 = the layer whose picks are in host_ids. The card may be reading its
; table, so it does not change now; the experts it missed wait in the list of the next call.
tend_cache:
    push rbx
    push rbp
    push r13
    push r14
    push r15
    ; Experts that are under way
    lea rbx,[uploads]
    mov ebp,UPLOADS
.upload:
    mov eax,[rbx+upload.state]
    cmp eax,UP_READY
    je .send
    cmp eax,UP_SENT
    jne .next_upload
    mov rcx,[rbx+upload.sem]
    mov eax,[rcx]
    cmp eax,[rbx+upload.number]
    jne .next_upload
    mov edx,[rbx+upload.layer]
    mov ecx,edx
    sub ecx,r12d
    cmp ecx,1                           ; the card is in this layer or in the next, for
    jbe .next_upload                    ; which it waits: neither table may change
    mov ecx,[rbx+upload.place]
    call place_address
    mov esi,[rbx+upload.expert]
    call set_expert
    lea rax,[expert_pending]
    mov byte [rax+rcx],0
    mov dword [rbx+upload.state],UP_FREE
    inc qword [stat_uploads]
    jmp .next_upload
.send:
    mov edx,[rbx+upload.layer]
    mov ecx,[rbx+upload.place]
    call place_address
    mov r13,rax
    mov r8,[rbx+upload.pb]
    mov r14,[rbx+upload.buffer]
    lea rax,[expert_bytes]
    mov r15,[rax+rdx*8]
    inc dword [rbx+upload.number]
    xor ecx,ecx
    PB NVM_HDR(4, NVC3B5_OFFSET_IN_UPPER, 4)
    mov rax,r14
    shr rax,32
    PB eax,r14d
    mov rax,r13
    shr rax,32
    PB eax,r13d
    PB NVM_HDR(4, NVC3B5_LINE_LENGTH_IN, 1),r15d
    PB NVM_HDR(4, NVC3B5_LAUNCH_DMA, 1),NVC1B5_DMA_COPY_PITCH_NP_FLUSH
    mov r9,[rbx+upload.sem]
    mov r10d,[rbx+upload.number]
    PB_RELEASE_SEM
    mov rdi,r8
    mov esi,ecx
    call gpu_submit_copy
    mov dword [rbx+upload.state],UP_SENT
.next_upload:
    add rbx,upload_size
    dec ebp
    jnz .upload

    ; Scores of this layer, and its misses for the next call
    mov rbx,[miss_layer]                ; the layer of the call before
    mov eax,r12d
    shl eax,10
    lea rdi,[expert_score]
    add rdi,rax
    mov ecx,32
    mov rdx,rdi
    vmovss xmm1,[one]                   ; a pass over a prompt has many tokens
    mov eax,[batch]
.power:
    vmulss xmm1,xmm1,[score_fade]
    dec eax
    jnz .power
    vbroadcastss ymm1,xmm1
.fade:
    vmulps ymm0,ymm1,[rdx]
    vmovaps [rdx],ymm0
    add rdx,32
    dec ecx
    jnz .fade
    vzeroupper
    mov ecx,[batch]
    imul ecx,[topk]
    mov rsi,[host_ids]
.score:
    mov eax,[rsi+rcx*4-4]
    movss xmm0,[rdi+rax*4]
    addss xmm0,[one]
    movss [rdi+rax*4],xmm0
    dec ecx
    jnz .score

    ; At most one new upload per call, for the layer of the call before
    cmp rbx,0
    jl .remember
    cmp rbx,r12
    je .remember
    cmp qword [expert_places],0
    je .remember
    lea rbp,[uploads]
    mov ecx,UPLOADS
.free:
    cmp dword [rbp+upload.state],UP_FREE
    je .have_free
    add rbp,upload_size
    dec ecx
    jnz .free
    jmp .remember
.have_free:
    mov r14d,ebx                        ; the best of its misses
    shl r14d,8
    lea r13,[expert_score]
    lea r13,[r13+r14*4]
    lea r15,[expert_pending]
    add r15,r14
    xorps xmm0,xmm0
    mov r8d,-1
    mov ecx,[miss_count]
.best:
    dec ecx
    js .best_done
    lea rax,[miss_list]
    mov eax,[rax+rcx*4]
    cmp byte [r15+rax],0
    jne .best
    comiss xmm0,[r13+rax*4]
    jae .best
    movss xmm0,[r13+rax*4]
    mov r8d,eax
    jmp .best
.best_done:
    test r8d,r8d
    js .remember
    lea rdi,[place_expert]
    add rdi,r14
    lea r10,[expert_at]
    lea r10,[r10+r14*8]
    subss xmm0,[score_margin]
    mov r9d,-1
    xor ecx,ecx
.worst:
    movzx eax,byte [rdi+rcx]
    cmp qword [r10+rax*8],0             ; a place that is being filled
    je .not_this
    comiss xmm0,[r13+rax*4]
    jbe .not_this
    movss xmm0,[r13+rax*4]
    mov r9d,ecx
.not_this:
    inc ecx
    cmp rcx,[expert_places]
    jb .worst
    test r9d,r9d
    js .remember
    movzx esi,byte [rdi+r9]
    mov [rdi+r9],r8b
    mov byte [r15+r8],1
    mov [rbp+upload.layer],ebx
    mov [rbp+upload.expert],r8d
    mov [rbp+upload.place],r9d
    mov edx,ebx
    xor eax,eax
    call set_expert                     ; the old one leaves before its place is written
    mov dword [rbp+upload.state],UP_READ
    inc dword [upload_asked]

.remember:
    mov [miss_layer],r12
    mov ecx,[job_misses]
    mov [miss_count],ecx
    lea rsi,[group_expert]
    lea rdi,[miss_list]
    rep movsd
    pop r15
    pop r14
    pop r13
    pop rbp
    pop rbx
    ret

section .data
align 8
miss_layer:     dq -1
place_limit:    dq 0                    ; most places per layer, 0 = as many as fit
section .bss
miss_count:     resd 1
job_misses:     resd 1                  ; experts in group_expert, for tend_cache
miss_list:      resd 256
section .text

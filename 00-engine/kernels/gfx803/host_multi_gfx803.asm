; ============================================================================
; host_multi_gfx803.asm - one model over several gfx803 cards (layer pipeline)
;
; The driver gives every card that passed bring-up as an engine device
; (ENV_GPU_COUNT) and switches alloc / DMA / submit to one of them
; (ENV_GPU_SELECT). Each card's VRAM has its own GPU address, which is also
; the CPU address of its BAR window, so a pointer names one card.
;
; g8_plan splits the layers into contiguous runs of about equal weight bytes,
; one run per card; card 0 also gets the embedding, the last card the final
; norm and the LM head. Each card holds:
;   - the byte range of the GGUF data its tensors cover ([weights] is biased
;     so tensor.offset + [weights] still works),
;   - its graph pools, kernel code, staging buffer, activations, logits and
;     RoPE table: the engine globals in g8_ctx_vars plus sx..s_moe_out,
;     swapped by g8_dev_switch like the driver swaps its per-card block,
;   - the KV / DeltaNet state of its layers.
; ctrl (token ids, positions, the argmax result) is sysmem, one for all.
;
; Emitting the forward pass walks the layers; at a card boundary the ops so
; far are run (dynamic graph) or baked into that card's decode pool (decode
; graph), and the hidden state sx moves to the next card: card A SDMA ->
; sysmem bounce buffer -> card B SDMA. Each submit invalidates L2 on entry
; and writes it back on exit, so the copy is seen by both sides.
; With one device nothing switches and the graph is the single-card one.
; ============================================================================

%define G8_MAXDEV       4
%define G8_CTX_Q        7               ; qwords in g8_ctx_vars
%define G8_NACT         26              ; sx .. s_moe_out (host_graph.asm)
%define G8_CTX_N        (G8_CTX_Q + G8_NACT)
%define G8_CTX_ROPE     6               ; rope_va's index in g8_ctx_vars
%define ENV_GPU_SELECT  240
%define ENV_GPU_COUNT   248

section .rodata
g8_m_hdr: db 'gfx803: model split over ',0
g8_m_cards: db ' cards',10,0
g8_m_card: db '  card ',0
g8_m_first: db ': layers from ',0
g8_m_bytes: db ', weights MiB ',0
g8_m_ops: db ' ops ',0
g8_m_pos: db ' position ',0
g8_m_batch: db ' batch ',0
g8_m_pool: db ' decode pool ',0
g8_m_dma: db 'gfx803: SDMA copy failed on card ',0
align 8
g8_ctx_vars: dq qmd_pool, dec_pool, program, stage, weights, logits, rope_va

section .data
g8_ndev: dd 1
g8_cur_dev: dd 0

section .bss
g8_layer_dev: resb 64
g8_ctx: resq G8_MAXDEV * G8_CTX_N
g8_act_off: resq G8_NACT
g8_bounce: resq 1
g8_w_lo: resq G8_MAXDEV
g8_w_hi: resq G8_MAXDEV
g8_nseg: resd 1                         ; decode graph: baked segments before the last
g8_seg_dev: resd G8_MAXDEV
g8_seg_cnt: resd G8_MAXDEV
g8_last_dev: resd 1                     ; card of the last segment (+ head)
g8_run_ops: resd 1
g8_run_pool: resq 1

section .text

; eax = device -> rdi = its context slot
g8_ctx_slot:
    imul eax,eax,G8_CTX_N*8
    lea rdi,[g8_ctx]
    add rdi,rax
    ret

; g8_dev_switch(edi = device): save this card's engine globals, load the
; other card's, point the driver at it. A target_pool naming this card's
; qmd or decode pool names the new card's afterwards.
g8_dev_switch:
    cmp edi,[g8_cur_dev]
    je .same
    push rbx
    push r12
    mov r12d,edi
    xor ebx,ebx
    mov rax,[target_pool]
    cmp rax,[qmd_pool]
    jne .t1
    mov ebx,1
.t1:
    cmp rax,[dec_pool]
    jne .t2
    mov ebx,2
.t2:
    mov eax,[g8_cur_dev]
    call g8_ctx_slot
    xor ecx,ecx
.save:
    mov rdx,[g8_ctx_vars+rcx*8]
    mov rdx,[rdx]
    mov [rdi+rcx*8],rdx
    inc ecx
    cmp ecx,G8_CTX_Q
    jb .save
    lea rsi,[sx]
    add rdi,G8_CTX_Q*8
    mov ecx,G8_NACT
    rep movsq
    mov [g8_cur_dev],r12d
    mov eax,r12d
    call g8_ctx_slot
    mov rsi,rdi
    xor ecx,ecx
.load:
    mov rdx,[g8_ctx_vars+rcx*8]
    mov rax,[rsi+rcx*8]
    mov [rdx],rax
    inc ecx
    cmp ecx,G8_CTX_Q
    jb .load
    add rsi,G8_CTX_Q*8
    lea rdi,[sx]
    mov ecx,G8_NACT
    rep movsq
    mov rax,[bm_env_ptr]
    mov edi,r12d
    call [rax+ENV_GPU_SELECT]
    cmp ebx,1
    jne .p2
    mov rax,[qmd_pool]
    mov [target_pool],rax
.p2:
    cmp ebx,2
    jne .p3
    mov rax,[dec_pool]
    mov [target_pool],rax
.p3:
    pop r12
    pop rbx
.same:
    ret

; g8_hop(edi = device): move [batch] rows of the hidden state from this
; card's sx to that card's sx, and switch to it
g8_hop:
    push r12
    push r13
    mov r12d,edi
    mov r13,[batch]
    imul r13,[dim]
    shl r13,2
    mov rdi,[g8_bounce]
    mov rsi,[sx]
    mov rdx,r13
    call g8_dma
    mov edi,r12d
    call g8_dev_switch
    mov rdi,[sx]
    mov rsi,[g8_bounce]
    mov rdx,r13
    call g8_dma
    pop r13
    pop r12
    ret

; gpu_dma_copy, fatal if it fails
g8_dma:
    call gpu_dma_copy
    test eax,eax
    jz .bad
    ret
.bad:
    lea rdi,[g8_m_dma]
    call sys_write_str
    mov edi,[g8_cur_dev]
    call sys_print_u64
    lea rdi,[g8_nl]
    jmp fatal

; g8_boundary(edi = device): the forward pass crosses to another card. A
; dynamic graph runs here and the hidden state follows; the decode graph
; keeps this segment in this card's decode pool (run_decode_pool hops).
g8_boundary:
    push r12
    mov r12d,edi
    mov rax,[target_pool]
    cmp rax,[dec_pool]
    je .bake
    call flush_graph
    mov edi,r12d
    call g8_hop
    pop r12
    ret
.bake:
    mov rdi,[dec_pool]
    call g8_upload
    mov eax,[g8_nseg]
    mov ecx,[g8_cur_dev]
    mov [g8_seg_dev+rax*4],ecx
    mov ecx,[pending]
    mov [g8_seg_cnt+rax*4],ecx
    inc dword [g8_nseg]
    mov qword [pending],0
    mov edi,r12d
    call g8_dev_switch
    pop r12
    ret

; g8_layer_bytes(edi = layer) -> rax: bytes of its tensors
g8_layer_bytes:
    imul edi,edi,320
    lea rsi,[layers]
    add rsi,rdi
    xor eax,eax
    xor ecx,ecx
.f:
    mov rdx,[rsi+rcx*8]
    test rdx,rdx
    jz .n
    add rax,[rdx+tensor.bytes]
.n:
    inc ecx
    cmp ecx,40
    jb .f
    ret

; g8_range_add(edi = device, rsi = tensor or 0): widen its weight range
g8_range_add:
    test rsi,rsi
    jz .out
    mov eax,edi
    mov rdx,[rsi+tensor.offset]
    cmp rdx,[g8_w_lo+rax*8]
    jae .lo_ok
    mov [g8_w_lo+rax*8],rdx
.lo_ok:
    add rdx,[rsi+tensor.bytes]
    cmp rdx,[g8_w_hi+rax*8]
    jbe .out
    mov [g8_w_hi+rax*8],rdx
.out:
    ret

; g8_plan: how many cards, which layers on each, which weight bytes on each.
; ENV_GPU_COUNT = devices | wanted << 32 (NV variable LlmGpus); wanted 0:
; the fewest cards whose share of the weights leaves 1 GiB of card 0's
; free VRAM for the rest.
g8_plan:
    push rbx
    push r12
    push r13
    push r14
    mov dword [g8_ndev],1
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_GPU_COUNT]
    mov r8d,ecx                         ; devices
    shr rcx,32                          ; wanted
    test r8d,r8d
    jz .ndev_done
    test ecx,ecx
    jnz .clamp
    mov r9,[rax+ENV_VRAM_FREE]
    mov ecx,1
.auto:
    cmp ecx,r8d
    jae .clamp
    mov rax,[data_bytes]
    xor edx,edx
    div rcx
    add rax,1<<30
    cmp rax,r9
    jbe .clamp
    inc ecx
    jmp .auto
.clamp:
    cmp ecx,r8d
    cmova ecx,r8d
    cmp ecx,G8_MAXDEV
    jbe .c1
    mov ecx,G8_MAXDEV
.c1:
    cmp rcx,[nlayer]
    jbe .c2
    mov ecx,[nlayer]
.c2:
    test ecx,ecx
    jz .ndev_done
    mov [g8_ndev],ecx
.ndev_done:
    ; layer l -> card floor((bytes before l + half of l) * ndev / total)
    xor r12d,r12d
    xor ebx,ebx
.tot:
    cmp rbx,[nlayer]
    jae .tot_done
    mov edi,ebx
    call g8_layer_bytes
    add r12,rax
    inc ebx
    jmp .tot
.tot_done:
    test r12,r12
    jnz .assign
    inc r12
.assign:
    xor r13d,r13d
    xor ebx,ebx
.as:
    cmp rbx,[nlayer]
    jae .as_done
    mov edi,ebx
    call g8_layer_bytes
    mov r14,rax
    shr rax,1
    add rax,r13
    mov ecx,[g8_ndev]
    mul rcx
    div r12
    mov ecx,[g8_ndev]
    dec ecx
    cmp eax,ecx
    cmova eax,ecx
    mov [g8_layer_dev+rbx],al
    add r13,r14
    inc ebx
    jmp .as
.as_done:
    ; weight byte ranges
    xor ebx,ebx
.init:
    mov qword [g8_w_lo+rbx*8],-1
    mov qword [g8_w_hi+rbx*8],0
    inc ebx
    cmp ebx,G8_MAXDEV
    jb .init
    cmp dword [g8_ndev],1
    jne .ranges
    mov qword [g8_w_lo],0               ; one card: all of it, as before
    mov rax,[data_bytes]
    mov [g8_w_hi],rax
    jmp .out
.ranges:
    xor edi,edi
    mov rsi,[embed]
    call g8_range_add
    mov edi,[g8_ndev]
    dec edi
    mov rsi,[final_norm]
    call g8_range_add
    mov edi,[g8_ndev]
    dec edi
    mov rsi,[lm_head]
    call g8_range_add
    xor ebx,ebx
.rl:
    cmp rbx,[nlayer]
    jae .rl_done
    imul r12d,ebx,320
    lea rax,[layers]
    add r12,rax
    xor r13d,r13d
.rf:
    movzx edi,byte [g8_layer_dev+rbx]
    mov rsi,[r12+r13*8]
    call g8_range_add
    inc r13d
    cmp r13d,40
    jb .rf
    inc ebx
    jmp .rl
.rl_done:
    lea rdi,[g8_m_hdr]
    call sys_write_str
    mov edi,[g8_ndev]
    call sys_print_u64
    lea rdi,[g8_m_cards]
    call sys_write_str
    xor ebx,ebx
.align:
    mov rax,[g8_w_lo+rbx*8]
    and rax,-4096
    mov [g8_w_lo+rbx*8],rax
    mov rax,[g8_w_hi+rbx*8]
    add rax,4095
    and rax,-4096
    cmp rax,[data_bytes]
    jbe .hi_ok
    mov rax,[data_bytes]
.hi_ok:
    mov [g8_w_hi+rbx*8],rax
    lea rdi,[g8_m_card]
    call sys_write_str
    mov edi,ebx
    call sys_print_u64
    lea rdi,[g8_m_first]
    call sys_write_str
    xor eax,eax
.first:
    cmp rax,[nlayer]
    jae .first_done
    cmp [g8_layer_dev+rax],bl
    je .first_done
    inc eax
    jmp .first
.first_done:
    mov rdi,rax
    call sys_print_u64
    lea rdi,[g8_m_bytes]
    call sys_write_str
    mov rdi,[g8_w_hi+rbx*8]
    sub rdi,[g8_w_lo+rbx*8]
    shr rdi,20
    call sys_print_u64
    lea rdi,[g8_nl]
    call sys_write_str
    inc ebx
    cmp ebx,[g8_ndev]
    jb .align
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; g8_alloc_acts(rdi = bytes): the activation block on every card; sx..
; hold offsets on entry, each card's addresses after
g8_alloc_acts:
    push rbx
    push r12
    mov r12,rdi
    lea rsi,[sx]
    lea rdi,[g8_act_off]
    mov ecx,G8_NACT
    rep movsq
    mov ebx,[g8_ndev]
.d:
    dec ebx
    mov edi,ebx
    call g8_dev_switch
    mov rdi,r12
    xor esi,esi
    call alloc_checked
    xor ecx,ecx
.r:
    mov rdx,[g8_act_off+rcx*8]
    add rdx,rax
    mov [sx+rcx*8],rdx
    inc ecx
    cmp ecx,G8_NACT
    jb .r
    test ebx,ebx
    jnz .d
    pop r12
    pop rbx
    ret

; g8_alloc_each(rdi = bytes, esi = flags, rdx = engine global in the
; context): one buffer per card; ends on card 0
g8_alloc_each:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13d,esi
    mov r14,rdx
    mov ebx,[g8_ndev]
.d:
    dec ebx
    mov edi,ebx
    call g8_dev_switch
    mov rdi,r12
    mov esi,r13d
    call alloc_checked
    mov [r14],rax
    test ebx,ebx
    jnz .d
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; g8_rope_upload(rsi = host table, rdx = bytes): to every card's RoPE buffer
g8_rope_upload:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13,rdx
    mov rdi,[rope_va]
    call stream_to_gpu
    mov ebx,[g8_ndev]
.d:
    dec ebx
    js .done
    cmp ebx,[g8_cur_dev]
    je .d
    mov eax,ebx
    call g8_ctx_slot
    mov rdi,[rdi+G8_CTX_ROPE*8]
    mov rsi,r12
    mov rdx,r13
    call stream_to_gpu
    jmp .d
.done:
    pop r13
    pop r12
    pop rbx
    ret

; g8_state_dev(edi = device): clear_state moves to the card of the next
; layer, with its staging buffer zeroed
g8_state_dev:
    cmp edi,[g8_cur_dev]
    je .out
    call g8_dev_switch
    mov rdi,[stage]
    xor eax,eax
    mov rcx,[ssm_bytes]
    cmp rcx,[conv_bytes]
    cmovb rcx,[conv_bytes]
    shr rcx,3
    rep stosq
    sfence
.out:
    ret

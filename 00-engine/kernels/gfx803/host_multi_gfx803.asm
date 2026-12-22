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
%define G8_NQ4          12              ; sR .. s_ple_hist (host_qwen4.asm)
%define G8_CTX_N        (G8_CTX_Q + G8_NACT + G8_NQ4)
%define G8_CTX_ROPE     6               ; rope_va's index in g8_ctx_vars
%define ENV_GPU_SELECT  240
%define ENV_GPU_COUNT   248
%define ENV_VRAM_FREE_DEV 272     ; free VRAM per engine device (qwords), 0: ENV_VRAM_FREE
%define ENV_PLE_READ_MULTI 288   ; 16 PLE rows at once (NCQ), 0: one at a time
%define ENV_PLE_READ      280     ; PLE row reader (rdi buf, rsi file offset, rdx bytes), 0: in RAM
%define ENV_GPU_SUBMIT_ASYNC 296  ; (rdi IB VA, esi dwords) -> rax fence on the selected card, 0: none
%define ENV_GPU_WAIT_FENCE 304    ; (rdi fence) -> eax 1 / 0 timeout, selected card
%define G8_LMS_WIN       0x80000   ; ctrl: the head halves' 128 argmax winners each
G8_TL_MAX equ 64*40 + 16
%define G8_L_QKV 16                ; host_graph.asm FIELD QKV (checked there)
G8_CTX_RESERVE equ (260+350)<<20   ; per card past its weights: activations, DeltaNet state, slack
G8_CTX_RESERVE_DENSE equ 260<<20   ; the same for a model without experts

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
g8_q4_out: dq out_hc_norm, out_hc_down, out_hc_up
g8_q4_ple: dq ple_key_t, ple_val_t, ple_nk_t, ple_nq_t, ple_nc_t, ple_conv_t

section .data
g8_ndev: dd 1
g8_planned: db 0
g8_tied: db 0                       ; lm_head is the token embedding
align 8, db 0
g8_alloc_req: dq 0,0                ; last alloc_checked request (diagnostics)
g8_lm_rec: times tensor_size db 0    ; lm_head when tied: the last card's copy of the embedding
g8_cur_dev: dd 0
g8_lm_half: times tensor_size db 0   ; G8_LMSPLIT: lm_head rows g8_lm_mh.. on card 0
g8_lm_lo: times tensor_size db 0     ; and rows 0 .. g8_lm_mh - 1 on the head's card ([lm_head])

section .bss
g8_layer_dev: resb 64
g8_ctx: resq G8_MAXDEV * G8_CTX_N
g8_act_off: resq G8_NACT
g8_bounce: resq 1
g8_w_lo: resq G8_MAXDEV
g8_w_hi: resq G8_MAXDEV
g8_w_bytes: resq G8_MAXDEV            ; weight bytes in each card's VRAM
g8_tl: resq G8_TL_MAX                  ; several cards: each tensor and its card
g8_tl_dev: resb G8_TL_MAX
g8_tl_n: resd 1
g8_nseg: resd 1                         ; decode graph: baked segments before the last
g8_seg_dev: resd G8_MAXDEV
g8_seg_cnt: resd G8_MAXDEV
g8_last_dev: resd 1                     ; card of the last segment (+ head)
g8_run_ops: resd 1
g8_run_pool: resq 1
g8_lm_mh: resd 1                        ; G8_LMSPLIT: rows of the head's card (0: no split)
g8_hd_pre: resd 1                       ; ops of the last segment before the head GEMV
g8_hd_end: resd 1                       ; .. through the head GEMV and its argmax p1
g8_hd_cnt: resd 1                       ; ops in card 0's head pool
g8_hd_pool: resq 1                      ; card 0's head pool
g8_pf_fence: resq G8_MAXDEV             ; prefill pipeline: the card's unwaited submit (0: none)
g8_pf_more: resb 1                      ; forward: more prompt chunks follow (async last flush)
g8_pf_par: resb 1                       ; the chunk's copy of state_va / token ids / RoPE / PLE
g8_pf_ple_done: resb 1                  ; the chunk's PLE rows are in already (g8_pf_ple_next)
alignb 8
g8_pf_nids: resq 1                      ; the next chunk's token ids
g8_pf_nn: resd 1                        ; and their count (0: last chunk)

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
    lea rsi,[sR]
    mov ecx,G8_NQ4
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
    lea rdi,[sR]
    mov ecx,G8_NQ4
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
    ; a prefill chunk still running on this card (g8_flush_async) ends first
    mov eax,r12d
    mov rdi,[g8_pf_fence+rax*8]
    test rdi,rdi
    jz .p4
    mov qword [g8_pf_fence+rax*8],0
    mov rax,[bm_env_ptr]
    call [rax+ENV_GPU_WAIT_FENCE]
    test eax,eax
    jz fail_gpu
.p4:
    pop r12
    pop rbx
.same:
    ret

; ----------------------------------------------------------------------------
; Prefill over several cards, pipelined (-DG8_PFPIPE): a prompt chunk's last card is
; submitted without waiting (g8_flush_async), so card 0 runs the next chunk
; while the last card finishes this one. g8_dev_switch waits for a card's
; outstanding chunk before anything else goes to it (the next chunk's hop).
; Consecutive chunks use two copies of what the host writes per chunk and
; every card reads (state_va, the token ids, the RoPE angles, Qwen4's PLE
; rows): g8_pf_parity. Card 0's part is submitted without waiting too, and
; the host reads the next chunk's PLE rows from the disk meanwhile
; (g8_boundary, g8_pf_ple_next).
; Off unless -DG8_PFPIPE: with both cards busy at their top clocks long
; prompts hang a card or give NaN logits; clean at 1257 MHz
; (-DPOL_M4_SCLK_CAP=6, PORTING_POLARIS.md).
; ----------------------------------------------------------------------------
%define G8_CTX_PLE      (G8_CTX_Q + G8_NACT + 5)    ; s_ple_emb in a card's context
%define G8_PF_STATE2    0x13000         ; ctrl: the second state_va (+0x100: ids)
%define G8_PF_ROPE2     0x40000         ; rope_va: the second copy's offset

; g8_pf_ok -> ZF clear when the pipeline is on: several cards, async submit
g8_pf_ok:
    cmp dword [g8_ndev],2
    jb .no
    mov rax,[bm_env_ptr]
    cmp qword [rax+ENV_GPU_SUBMIT_ASYNC],0
    je .no
    cmp byte [g8_prof_dyn],0
    jne .no
    or eax,1                            ; ZF = 0
    ret
.no:
    xor eax,eax                         ; ZF = 1
    ret

; g8_pf_parity(edi = 0 / 1): the host's per-chunk inputs move to that copy
g8_pf_parity:
    movzx eax,byte [g8_pf_par]
    cmp eax,edi
    je .out
    mov [g8_pf_par],dil
    mov rax,[ctrl]
    add rax,0x3000
    mov rdx,-G8_PF_ROPE2
    test edi,edi
    jz .st
    add rax,G8_PF_STATE2-0x3000
    neg rdx
.st:
    mov [state_va],rax
    add rax,0x100
    mov [token_ids_va],rax
    add [rope_va],rdx
    mov ecx,[g8_ndev]
.d:
    dec ecx
    js .ple
    cmp ecx,[g8_cur_dev]
    je .d
    imul eax,ecx,G8_CTX_N*8
    add [g8_ctx+rax+G8_CTX_ROPE*8],rdx
    jmp .d
.ple:
    ; Qwen4: s_ple_emb [CHUNK, dim] of the PLE card, its second half
    cmp byte [is_qwen4],0
    je .out
    call g8_pf_ple_half
    test edi,edi
    jnz .ple_up
    neg rax
.ple_up:
    movzx ecx,byte [g8_layer_dev+1]
    cmp ecx,[g8_cur_dev]
    jne .ple_ctx
    add [s_ple_emb],rax
    ret
.ple_ctx:
    imul ecx,ecx,G8_CTX_N*8
    add [g8_ctx+rcx+G8_CTX_PLE*8],rax
.out:
    ret

; -> rax: the offset of s_ple_emb's second copy (half of its CHUNK rows)
g8_pf_ple_half:
    mov rax,[dim]
    imul rax,rax,CHUNK*2
    ret

; g8_pf_ple_next: at the PLE card's boundary, while that card runs this
; chunk: the next chunk's PLE rows into the other copy of s_ple_emb
g8_pf_ple_next:
    mov edx,[g8_pf_nn]
    test edx,edx
    jz .out
    mov dword [g8_pf_nn],0
    call g8_pf_ple_half
    cmp byte [g8_pf_par],0
    je .up
    neg rax
.up:
    push rax
    add [s_ple_emb],rax
    mov rsi,[g8_pf_nids]
    call qwen4_ple_stage
    pop rax
    sub [s_ple_emb],rax
    mov byte [g8_pf_ple_done],1
.out:
    ret

; g8_flush_async: flush_graph without the wait; the fence goes to
; g8_pf_fence of this card
g8_flush_async:
    mov rax,[pending]
    test rax,rax
    jz .done
    mov rdi,[qmd_pool]
    call g8_upload
    mov esi,[pending]
    mov [g8_run_ops],esi
    mov qword [pending],0
    mov rdi,[qmd_pool]
    mov [g8_run_pool],rdi
    add rdi,G8_IB_OFF
    imul esi,esi,G8_OP_DW
    mov rax,[bm_env_ptr]
    call [rax+ENV_GPU_SUBMIT_ASYNC]
    test rax,rax
    jz fail_gpu
    mov ecx,[g8_cur_dev]
    mov [g8_pf_fence+rcx*8],rax
    inc qword [sequence]
.done:
    ret

; g8_hop(edi = device): move [batch] rows of the hidden state from this
; card to that card, and switch to it. Qwen4's state between layers is the
; four Hyper-Connection streams sR [batch, 4*dim], the others' sx.
g8_hop:
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13,[batch]
    lea r14,[sx]
    mov rax,[dim]
    cmp byte [is_qwen4],0
    je .sz
    lea r14,[sR]
    mov rax,[hc_dim]
.sz:
    imul r13,rax
    shl r13,2
    mov rdi,[g8_bounce]
    mov rsi,[r14]
    mov rdx,r13
    call g8_dma
    mov edi,r12d
    call g8_dev_switch
    mov rdi,[r14]
    mov rsi,[g8_bounce]
    mov rdx,r13
    call g8_dma
    pop r14
    pop r13
    pop r12
    ret

%ifdef G8_LMSPLIT
; ----------------------------------------------------------------------------
; The LM head over two cards (G8_LMSPLIT): the last card holds rows
; 0 .. g8_lm_mh - 1 ([lm_head] = g8_lm_lo), card 0 the rest (g8_lm_half).
; ----------------------------------------------------------------------------

; g8_lms_setup (g8_plan, several cards, before the layers are placed): split
; the head when the driver can submit without waiting -> rax = bytes card 0
; holds besides its layers (embedding + its head rows), rdx = the last
; card's head rows; 0, 0 without the split
g8_lms_setup:
    xor eax,eax
    xor edx,edx
    cmp dword [g8_ndev],2
    jb .out
    mov rcx,[bm_env_ptr]
    cmp qword [rcx+ENV_GPU_SUBMIT_ASYNC],0
    je .out
    mov rsi,[lm_head]
    mov ecx,[rsi+tensor.n]
    cmp ecx,65536
    jb .out
    shr ecx,1
    and ecx,-4
    mov [g8_lm_mh],ecx
    push rsi
    lea rdi,[g8_lm_half]
    mov ecx,tensor_size
    rep movsb
    pop rsi
    lea rdi,[g8_lm_lo]
    mov ecx,tensor_size
    rep movsb
    mov ecx,[g8_lm_mh]
    mov [g8_lm_lo+tensor.n],ecx
    mov rax,[g8_lm_lo+tensor.row]
    imul rax,rcx
    mov [g8_lm_lo+tensor.bytes],rax
    sub [g8_lm_half+tensor.n],ecx
    add [g8_lm_half+tensor.offset],rax
    mov eax,[g8_lm_half+tensor.n]
    imul rax,[g8_lm_half+tensor.row]
    mov [g8_lm_half+tensor.bytes],rax
    lea rcx,[g8_lm_lo]
    mov [lm_head],rcx
    mov rdx,[g8_lm_lo+tensor.bytes]
    mov rcx,[embed]
    add rax,[rcx+tensor.bytes]
.out:
    ret

; snorm (the head input) of the head's card -> card 0's, and switch to
; card 0; r12d = the head's card on return
g8_lms_to0:
    mov r12d,[g8_cur_dev]
    mov rdi,[g8_bounce]
    mov rsi,[snorm]
    mov rdx,[dim]
    shl rdx,2
    call g8_dma
    xor edi,edi
    call g8_dev_switch
    mov rdi,[snorm]
    mov rsi,[g8_bounce]
    mov rdx,[dim]
    shl rdx,2
    jmp g8_dma

; card 0's logits (rows g8_lm_mh..) -> the head's card's logits from row
; g8_lm_mh, from card 0; ends on card r12d
g8_lms_from0:
    mov rdi,[g8_bounce]
    mov rsi,[logits]
    mov edx,[g8_lm_half+tensor.n]
    shl rdx,2
    call g8_dma
    mov edi,r12d
    call g8_dev_switch
    mov eax,[g8_lm_mh]
    mov rdi,[logits]
    lea rdi,[rdi+rax*4]
    mov rsi,[g8_bounce]
    mov edx,[g8_lm_half+tensor.n]
    shl rdx,2
    jmp g8_dma

; g8_head_dyn (emit_project_head on a dynamic graph): the norm and rows
; 0 .. g8_lm_mh - 1 are emitted on the head's card; run them, run card 0's
; rows, and bring those logits back: [logits] then holds the whole vocabulary
g8_head_dyn:
    push r12
    call flush_graph
    call g8_lms_to0
    lea rdi,[g8_lm_half]
    mov rsi,[snorm]
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    call flush_graph
    call g8_lms_from0
    pop r12
    ret

; g8_head_split (run_decode_pool, decode graph with the head): the head's
; card has run its ops before the head GEMV. snorm goes to card 0, both
; cards run their rows of the head and a k_argmax_fast_p1 into ctrl +
; G8_LMS_WIN (128 winners each, card 0's ids from g8_lm_mh), submitted
; together and waited on together; the best winner (highest value, lowest
; id) becomes the token at [state_va + 12], as k_argmax_fast_p2 stores it.
; Sampling (temperature > 0) also gets card 0's logits back.
g8_head_split:
    push rbx
    push r12
    push r13
    call g8_lms_to0
    mov rdi,[g8_hd_pool]
    add rdi,G8_IB_OFF
    mov esi,[g8_hd_cnt]
    imul esi,esi,G8_OP_DW
    mov rax,[bm_env_ptr]
    call [rax+ENV_GPU_SUBMIT_ASYNC]
    test rax,rax
    jz fail_gpu
    mov r13,rax
    mov edi,r12d
    call g8_dev_switch
    mov eax,[g8_hd_pre]
    imul eax,eax,G8_OP_DW*4
    mov rdi,[dec_pool]
    add rdi,G8_IB_OFF
    add rdi,rax
    mov esi,[g8_hd_end]
    sub esi,[g8_hd_pre]
    imul esi,esi,G8_OP_DW
    mov rax,[bm_env_ptr]
    call [rax+ENV_GPU_SUBMIT_ASYNC]
    test rax,rax
    jz fail_gpu
    mov rdi,rax
    mov rax,[bm_env_ptr]
    call [rax+ENV_GPU_WAIT_FENCE]
    test eax,eax
    jz fail_gpu
    xor edi,edi
    call g8_dev_switch
    mov rdi,r13
    mov rax,[bm_env_ptr]
    call [rax+ENV_GPU_WAIT_FENCE]
    test eax,eax
    jz fail_gpu
    test dword [temperature],0x7fffffff
    jz .greedy
    call g8_lms_from0
    jmp .pick
.greedy:
    mov edi,r12d
    call g8_dev_switch
.pick:
    mov rsi,[ctrl]
    add rsi,G8_LMS_WIN
    mov r8d,-1                          ; best id
    mov eax,0xff800000
    movd xmm0,eax                       ; best value: -inf
    xor ecx,ecx
.w:
    movss xmm1,[rsi+rcx*8]
    mov edx,[rsi+rcx*8+4]
    cmp ecx,128
    jb .w_id
    add edx,[g8_lm_mh]
.w_id:
    ucomiss xmm1,xmm0
    jp .w_next                          ; NaN
    ja .w_take
    jne .w_next
    cmp edx,r8d
    jae .w_next
.w_take:
    movaps xmm0,xmm1
    mov r8d,edx
.w_next:
    inc ecx
    cmp ecx,256
    jb .w
    mov rax,[state_va]
    mov [rax+12],r8d
    pop r13
    pop r12
    pop rbx
    ret
%endif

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
%ifdef G8_PFPIPE
    ; a prompt chunk with more to come, leaving the PLE card: submit, read
    ; the next chunk's PLE rows meanwhile, then wait
    cmp dword [g8_pf_nn],0
    je .sync
    cmp byte [is_qwen4],0
    je .sync
    movzx eax,byte [g8_layer_dev+1]
    cmp eax,[g8_cur_dev]
    jne .sync
    call g8_flush_async
    call g8_pf_ple_next
    mov eax,[g8_cur_dev]
    mov rdi,[g8_pf_fence+rax*8]
    mov qword [g8_pf_fence+rax*8],0
    test rdi,rdi
    jz .hop
    mov rax,[bm_env_ptr]
    call [rax+ENV_GPU_WAIT_FENCE]
    test eax,eax
    jz fail_gpu
    jmp .hop
.sync:
%endif
    call flush_graph
.hop:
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

; g8_tl_add(edi = device, rsi = tensor or 0): widen its weight range
g8_tl_add:
    test rsi,rsi
    jz .out
    xor ecx,ecx
.seen:
    cmp ecx,[g8_tl_n]
    jae .new
    cmp [g8_tl+rcx*8],rsi
    je .out
    inc ecx
    jmp .seen
.new:
    cmp ecx,G8_TL_MAX
    jae .out
    mov [g8_tl+rcx*8],rsi
    mov [g8_tl_dev+rcx],dil
    inc dword [g8_tl_n]
    mov eax,edi
    mov rdx,[rsi+tensor.bytes]
    add rdx,255
    and rdx,-256
    add [g8_w_bytes+rax*8],rdx
.out:
    ret

; ----------------------------------------------------------------------------
; g8_ctx_size - after graph_init, before tokenizer_init: split the model
; (g8_plan) and pick the longest context (65536 down to 2048) whose FP16 KV
; fits on every card next to its share of the weights -> max_seq, kv_bytes
; ----------------------------------------------------------------------------
g8_ctx_size:
    push rbx
    push r12
    push r13
    call g8_plan
    mov byte [g8_planned],1
    mov r12d,65536
    xor ebx,ebx
.dev:
    cmp ebx,[g8_ndev]
    jae .done
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_VRAM_FREE_DEV]
    mov r13,[rax+ENV_VRAM_FREE]
    test rcx,rcx
    jz .free
    mov r13,[rcx+rbx*8]
.free:
    mov rax,[g8_w_bytes+rbx*8]
    mov edx,G8_CTX_RESERVE
    mov ecx,G8_CTX_RESERVE_DENSE
    cmp qword [experts],0
    cmove edx,ecx
    add rax,rdx
    sub r13,rax
    jbe .floor
    xor ecx,ecx                         ; full-attention layers on this card
    lea rdx,[layers]
    xor r8d,r8d
.l:
    cmp rcx,[nlayer]
    jae .l_done
    cmp [g8_layer_dev+rcx],bl
    jne .l_next
    cmp qword [rdx+G8_L_QKV],0
    jne .l_next
    inc r8d
.l_next:
    add rdx,320
    inc rcx
    jmp .l
.l_done:
    mov rax,[kvwidth]
    shl rax,2                           ; K and V, FP16
    imul rax,r8                         ; KV bytes per token on this card
    test rax,rax
    jz .next
.fit:
    mov rdx,rax
    imul rdx,r12
    cmp rdx,r13
    jbe .next
    shr r12d,1
    cmp r12d,2048
    jae .fit
.floor:
    mov r12d,2048
.next:
    inc ebx
    jmp .dev
.done:
    mov eax,2048
    cmp r12d,eax
    cmovb r12d,eax
    mov [max_seq],r12
    mov rax,[kvwidth]
    imul rax,r12
    shl rax,1                           ; FP16 bytes per K or V buffer
    mov [kv_bytes],rax
    pop r13
    pop r12
    pop rbx
    ret

; g8_plan: how many cards, which layers on each, which weight bytes on each.
; ENV_GPU_COUNT = devices | wanted << 32 (NV variable LlmGpus); wanted 0:
; the fewest cards whose share of the weights leaves 1 GiB of card 0's
; free VRAM for the rest.
g8_plan:
    cmp byte [g8_planned],0
    je .plan
    ret
.plan:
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
%ifdef G8_LMSPLIT
    ; with the head split, balance whole cards: card 0's embedding and head
    ; rows count before layer 0, the last card's head rows after the last
    call g8_lms_setup
    add r12,rax
    add r12,rdx
    mov r13,rax
%endif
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
    ; weights: the tensors each card needs, packed in its VRAM
    xor ebx,ebx
.init:
    mov qword [g8_w_bytes+rbx*8],0
    inc ebx
    cmp ebx,G8_MAXDEV
    jb .init
    mov dword [g8_tl_n],0
    cmp dword [g8_ndev],1
    jne .ranges
    mov qword [g8_w_lo],0               ; one card: the whole data, as before
    mov rax,[data_bytes]
    mov [g8_w_hi],rax
    mov [g8_w_bytes],rax
    jmp .out
.ranges:
    mov rsi,[lm_head]
    cmp rsi,[embed]
    jne .lm
    mov byte [g8_tied],1                ; tied: the last card gets its own copy
    lea rdi,[g8_lm_rec]
    mov ecx,tensor_size
    rep movsb
    lea rax,[g8_lm_rec]
    mov [lm_head],rax
.lm:
    xor edi,edi
    mov rsi,[embed]
    call g8_tl_add
    mov edi,[g8_ndev]
    dec edi
    mov rsi,[final_norm]
    call g8_tl_add
    mov edi,[g8_ndev]
    dec edi
    mov rsi,[lm_head]
    call g8_tl_add
%ifdef G8_LMSPLIT
    cmp dword [g8_lm_mh],0
    je .lms_done
    xor edi,edi                         ; rows g8_lm_mh.. of the head on card 0
    lea rsi,[g8_lm_half]
    call g8_tl_add
.lms_done:
%endif
    cmp byte [is_qwen4],0
    je .q4_done
    ; Qwen4 globals: the output Hyper-Connection on the head's card, the
    ; PLE block's tensors on layer 1's card
    xor ebx,ebx
.q4_out:
    mov edi,[g8_ndev]
    dec edi
    mov rsi,[g8_q4_out+rbx*8]
    mov rsi,[rsi]
    call g8_tl_add
    inc ebx
    cmp ebx,3
    jb .q4_out
    xor ebx,ebx
.q4_ple:
    movzx edi,byte [g8_layer_dev+1]
    mov rsi,[g8_q4_ple+rbx*8]
    mov rsi,[rsi]
    call g8_tl_add
    inc ebx
    cmp ebx,6
    jb .q4_ple
.q4_done:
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
    call g8_tl_add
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
    mov rdi,[g8_w_bytes+rbx*8]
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

; rdx = byte offset of a PLE row in the table -> rsi = the row (72 bytes).
; With ENV_PLE_READ the table stays on the disk (Qwen4's 10.7 GiB shard) and
; the row is read into ENV_DISK_BUF, free once the weights are uploaded.
; Keeps r8, r9 (and the callee-saved registers).
g8_ple_row:
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_PLE_READ]
    test rax,rax
    jnz .disk
    mov rsi,[ple_table_base]
    add rsi,rdx
    ret
.disk:
    push r8
    push r9
    mov rsi,[ple_table_base]
    sub rsi,[ple_file_base]
    add rsi,rdx                     ; offset in the shard file
    mov rdx,[ple_row_bytes]
    mov rdi,[bm_env_ptr]
    mov rdi,[rdi+264]               ; ENV_DISK_BUF
%ifdef G8_TRACE
    push rdi
    push rsi
    lea rdi,[g8_t_ple]
    call g8_trace
    pop rsi
    pop rdi
%endif
%ifdef G8_PROF_AUTO
    push rax
    push rdi
    push rsi
    push rdx
    call g8_pm_now
    mov [g8_ple_t0],eax
    pop rdx
    pop rsi
    pop rdi
    pop rax
    call rax
    push rax
    call g8_pm_now
    sub eax,[g8_ple_t0]
    and eax,0xffffff
    add [g8_ple_ticks],rax
    pop rax
%else
    call rax
%endif
    test rax,rax
    jz .fail
    mov rsi,rax
    pop r9
    pop r8
    ret
.fail:
    lea rdi,[g8_bad_ple]
    jmp fatal
g8_bad_ple: db 'gfx803: PLE row read from disk failed',10,0

%ifdef G8_PROBE
; g8_probe_layer(edi = layer): dynamic graph at position 0 only: run what is
; pending, copy row 0 of sR (Qwen4) and sx to the host, print
; "L<layer> R nan/inf <n> max*1000 <m>  X ..." (numerics hunt, -DG8_PROBE)
g8_probe_layer:
    cmp qword [position],0
    jne .out
    mov rax,[target_pool]
    cmp rax,[qmd_pool]
    jne .out
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r15d,edi
    call flush_graph
    lea rdi,[g8_pr_l]
    call sys_write_str
    mov edi,r15d
    call sys_print_u64
    cmp byte [is_qwen4],0
    je .x
    lea rdi,[g8_pr_r]
    mov rsi,[sR]
    mov rdx,[hc_dim]
    call .one
.x:
    lea rdi,[g8_pr_x]
    mov rsi,[sx]
    mov rdx,[dim]
    call .one
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
.out:
    ret
; rdi tag, rsi va, rdx floats
.one:
    push rdx
    push rsi
    call sys_write_str
    pop rsi
    pop rdx
    mov r12,rdx
    shl rdx,2
    mov rdi,[stage]
    call g8_dma
    mov rsi,[stage]
    xor ecx,ecx
    xor ebx,ebx                     ; nan/inf count
    xor r13d,r13d                   ; max |x| bits
.f:
    mov eax,[rsi+rcx*4]
    and eax,0x7fffffff
    cmp eax,0x7f800000
    jb .fin
    inc ebx
    jmp .nx
.fin:
    cmp eax,r13d
    cmova r13d,eax
.nx:
    inc rcx
    cmp rcx,r12
    jb .f
    mov edi,ebx
    call sys_print_u64
    lea rdi,[g8_pr_m]
    call sys_write_str
    movd xmm0,r13d
    mulss xmm0,[g8_pr_k]
    cvttss2si rdi,xmm0
    call sys_print_u64
    ret
g8_pr_k: dd 1000.0
g8_pr_l: db 10,'L',0
g8_pr_r: db ' R nan ',0
g8_pr_x: db ' X nan ',0
g8_pr_m: db ' max*1e3 ',0
%endif

%ifdef G8_PROBE
; g8_probe_head: after a decode graph with the head, first tokens only:
; "H<pos> N nan .. max*1e3 .. Z nan .. max*1e3 .. argmax <i> gpu <token>"
; (N: snorm, the head input; Z: logits)
g8_probe_head:
    cmp byte [g8_ph_cnt],3
    jae .out
    inc byte [g8_ph_cnt]
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rdi,[g8_ph_h]
    call sys_write_str
    mov rdi,[position]
    call sys_print_u64
    lea rdi,[g8_ph_R]
    mov rsi,[sR]
    mov rdx,[hc_dim]
    call g8_probe_layer.one
    lea rdi,[g8_ph_Q]
    mov rsi,[sR_norm]
    mov rdx,[hc_dim]
    call g8_probe_layer.one
    lea rdi,[g8_ph_O]
    mov rsi,[s_hc_lo]
    mov rdx,[hc_lr]
    call g8_probe_layer.one
    lea rdi,[g8_ph_G]
    mov rsi,[s_hc_gate]
    mov rdx,[hc_dim]
    call g8_probe_layer.one
    lea rdi,[g8_ph_n]
    mov rsi,[snorm]
    mov rdx,[dim]
    call g8_probe_layer.one
    lea rdi,[g8_ph_z]
    mov rsi,[logits]
    mov rdx,[vocab]
    call g8_probe_layer.one
    ; host argmax over the copied logits (finite values only)
    mov rsi,[stage]
    xor ecx,ecx
    xor r14d,r14d
    mov r15d,0xff800000             ; -inf
.a:
    mov eax,[rsi+rcx*4]
    mov edx,eax
    and edx,0x7fffffff
    cmp edx,0x7f800000
    jae .an
    movd xmm0,eax
    movd xmm1,r15d
    comiss xmm0,xmm1
    jbe .an
    mov r15d,eax
    mov r14,rcx
.an:
    inc rcx
    cmp rcx,[vocab]
    jb .a
    lea rdi,[g8_ph_a]
    call sys_write_str
    mov rdi,r14
    call sys_print_u64
    lea rdi,[g8_ph_g]
    call sys_write_str
    mov rax,[state_va]
    mov edi,[rax+12]
    call sys_print_u64
    lea rdi,[g8_nl]
    call sys_write_str
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
.out:
    ret
g8_ph_cnt: db 0
g8_ph_h: db 10,'H',0
g8_ph_n: db ' N nan ',0
g8_ph_R: db ' R nan ',0
g8_ph_Q: db ' Rn nan ',0
g8_ph_O: db ' lo nan ',0
g8_ph_G: db ' gate nan ',0
g8_ph_z: db ' Z nan ',0
g8_ph_a: db ' argmax ',0
g8_ph_g: db ' gpu ',0
%endif

; g8_ple_rows: the 16 PLE rows of a token at once. g8_ple_offs holds their
; byte offsets in the table; -> eax = 1 and g8_ple_offs their addresses
; (ENV_PLE_READ_MULTI), eax = 0: read them with g8_ple_row one at a time.
; Keeps r8, r9 (and the callee-saved registers).
g8_ple_rows:
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_PLE_READ_MULTI]
    test rax,rax
    jz .no
    push r8
    push r9
%ifdef G8_PLE_CHECK
    xor edx,edx
.keep:
    mov rcx,[g8_ple_offs+rdx*8]
    mov [g8_ple_chk_off+rdx*8],rcx
    inc edx
    cmp edx,16
    jb .keep
%endif
    mov rcx,[ple_table_base]
    sub rcx,[ple_file_base]
    xor edx,edx
.to_file:
    add [g8_ple_offs+rdx*8],rcx
    inc edx
    cmp edx,16
    jb .to_file
    push rcx
    mov rdi,[bm_env_ptr]
    mov rdi,[rdi+264]               ; ENV_DISK_BUF
    lea rsi,[g8_ple_offs]
    mov edx,16
    mov rcx,[ple_row_bytes]
%ifdef G8_PROF_AUTO
    push rax
    push rdi
    push rsi
    push rdx
    push rcx
    call g8_pm_now
    mov [g8_ple_t0],eax
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    pop rax
    call rax
    push rax
    call g8_pm_now
    sub eax,[g8_ple_t0]
    and eax,0xffffff
    add [g8_ple_ticks],rax
    pop rax
%else
    call rax
%endif
    pop rcx
    cmp eax,2
    je .disk_err
    test eax,eax
%ifdef G8_PLE_CHECK
    jz .no_chk
    ; read every row again one at a time and compare (72 bytes)
    push rbx
    push r12
    push r13
    xor ebx,ebx
    xor r13d,r13d                   ; mismatching rows
.chk:
    mov r12,[g8_ple_offs+rbx*8]     ; the NCQ row
    mov rdx,[g8_ple_chk_off+rbx*8]  ; its table offset
    call g8_ple_row                 ; -> rsi
    mov rdi,r12
    mov rcx,[ple_row_bytes]
    repe cmpsb
    setne al
    movzx eax,al
    add r13d,eax
    inc ebx
    cmp ebx,16
    jb .chk
    test r13d,r13d
    jz .chk_ok
    lea rdi,[g8_t_mis]
    mov esi,r13d
    call g8_trace
.chk_ok:
    pop r13
    pop r12
    pop rbx
    mov eax,1
    jmp .ok
.no_chk:
%endif
    jnz .ok
    xor edx,edx
.back:
    sub [g8_ple_offs+rdx*8],rcx     ; table offsets again for g8_ple_row
    inc edx
    cmp edx,16
    jb .back
.ok:
    pop r9
    pop r8
    ret
.no:
    xor eax,eax
    ret
.disk_err:
    lea rdi,[g8_m_ple_err]
    jmp fatal

section .data
%ifdef G8_PLE_CHECK
g8_t_mis: db ' M',0
section .bss
g8_ple_chk_off: resq 16
section .data
%endif
g8_m_ple_err: db 'gfx803: PLE rows: NCQ disk read failed (see the disk: line)',10,0
section .bss
g8_ple_offs: resq 16
g8_ple_ok: resb 1
section .text

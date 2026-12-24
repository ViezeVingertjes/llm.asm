; Speculative decoding with a DFlash draft model: a small network that sees what the big model
; saw (its hidden vectors at eight depths) and guesses the next tokens in one go.
;
; A round, in decode_step_and_head when the token it gets is not one we have already run:
;   commit  the recurrent states take in the tokens of the last pass that turned out right
;   draft   the draft model fills SPEC_TOKENS - 1 places after the token
;   check   one pass of the big model over the token and as many guesses as pay for their
;           time (choose_guesses); without any, the pass of plain decoding
; The calls that follow take their answer from that pass for as long as they bring the token
; that was guessed. So the caller sees plain decoding, however it chooses its tokens.
;
; The check leaves the states of the linear layers alone (held = 1) and keeps their inputs;
; the commit runs those updates again for the right tokens only. K and V need no such care:
; they lie at their position, and the next pass overwrites the wrong ones. That goes for the
; draft model's K and V too, which come from the hidden vectors (emit_inject).

%define SPEC_TOKENS     4               ; in a check. The batched kernels take tokens by fours
%define DRAFT_LAYERS    8               ; most
%define DRAFT_TENSORS   256
%define DRAFT_TAPS      16
%define DRAFT_TOP       16              ; candidates per place
%define DRAFT_RANK      256
%define T_I64           27
; Numbers of the command lists; a check and a commit add their tokens
L_DRAFT     equ 0
L_CHECK     equ L_DRAFT - 1             ; of 2 and more
L_COMMIT    equ L_CHECK + SPEC_TOKENS   ; of 1 and more
SPEC_LISTS  equ L_COMMIT + SPEC_TOKENS + 1

section .rodata
draft_err:  db 'The draft model is not a DFlash2 model, or not one for this model',10,0
arch_draft: db 'dflash',0
key_mask:   db 'tokenizer.ggml.mask_token_id',0
key_taps:   db 'dflash.target_layers',0
draft_names:
%assign layer_fields 0
    FIELD D_AN,'attn_norm.weight'
    FIELD D_ABASE,'attn_conv_base'
    FIELD D_APROJ,'attn_conv_proj.weight'
    FIELD D_Q,'attn_q.weight'
    FIELD D_K,'attn_k.weight'
    FIELD D_V,'attn_v.weight'
    FIELD D_QN,'attn_q_norm.weight'
    FIELD D_KN,'attn_k_norm.weight'
    FIELD D_O,'attn_output.weight'
    FIELD D_FN,'ffn_norm.weight'
    FIELD D_FBASE,'ffn_conv_base'
    FIELD D_FPROJ,'ffn_conv_proj.weight'
    FIELD D_G,'ffn_gate.weight'
    FIELD D_U,'ffn_up.weight'
    FIELD D_D,'ffn_down.weight'
DRAFT_FIELDS equ layer_fields
DRAFT_BYTES  equ 8 * layer_fields
name_fc:    db 'fc.weight',0
name_enorm: db 'enc.output_norm.weight',0
name_onorm: db 'output_norm.weight',0
name_out:   db 'output.weight',0
name_hid:   db 'selector_hidden.weight',0
name_pred:  db 'selector_predecessor.weight',0
name_succ:  db 'selector_successor.weight',0
name_d2t:   db 'd2t',0
align 4
least_score: dd -40.0
; At first: the time of a pass over 0 (a draft), 1, 2 .. tokens, over that of 1
pass_ratio: dd 0.25, 1.0, 1.25, 1.65, 1.9
time_most:  dd 1.3                      ; a longer time than expected counts as this many times
time_own:   dd 0.125                    ; how fast the times follow: of the pass that ran,
time_other: dd 0.015625                 ; and of the others
; The draft model is a little too sure: 0.55 is right 38 of 100 times, 0.85 is 77
sure_scale: dd 1.1
sure_shift: dd -0.1
sure_most:  dd 0.98
; Gains are parts of the time of a token. See choose_guesses.
gain_speed: dd 0.1
gain_least: dd -0.04                    ; below this the draft model pauses,
gain_after: dd -0.016                   ; and starts again from here
gain_good:  dd 0.12                     ; from here on the next pause is a short one again
zero:       dd 0.0
PAUSE_LEAST equ 4
PAUSE_MOST  equ 128

section .bss
alignb 8
draft_layers:   resq 1                  ; 0 = there is no draft model
draft_dim:      resq 1
draft_ff:       resq 1
draft_heads:    resq 1
draft_kv:       resq 1
draft_window:   resq 1
draft_theta:    resq 1
draft_eps:      resq 1
draft_mask:     resq 1
draft_ntaps:    resq 1
draft_ring:     resq 1                  ; positions in its cache
draft_temp:     resq 1
draft_count:    resq 1                  ; of draft_tensors
draft_rows:     resq 1                  ; of its output layer
draft_taps:     resd DRAFT_TAPS         ; the layers whose input it sees
draft_fields:   resb DRAFT_BYTES * DRAFT_LAYERS
draft_cache:    resq 2 * DRAFT_LAYERS   ; K and V
draft_tensors:  resb tensor_size * DRAFT_TENSORS    ; offset = the address in memory
d_fc: resq 1
d_enorm: resq 1
d_onorm: resq 1
d_out: resq 1
d_hid: resq 1
d_pred: resq 1
d_succ: resq 1
d_d2t: resq 1
; video memory
dtap: resq 1                            ; [CHUNK, taps, dim]: what the draft model sees of a token
dseen: resq 1                           ; [CHUNK, dim], what fc makes of it
dseen_norm: resq 1
dk: resq 1                              ; [layers, CHUNK, kv heads * 128]
dv: resq 1
dhid: resq 1                              ; [SPEC_TOKENS, dim], as those below
dh1: resq 1
dh2: resq 1
ddyn: resq 1
dq: resq 1
dsq: resq 1
dout: resq 1
dgate: resq 1
dup: resq 1
dlogits: resq 1
dtop: resq 1
spec_logits: resq 1
held_base: resq 1                       ; inputs of the states, per linear layer
held_bytes: resq 1                      ; of one layer
draft_rope_va: resq 1
inject_rope_va: resq 1
inject_state_va: resq 1
inject_pool: resq 1
spec_pool: resq 1
; system memory
spec_pb: resq 1                         ; the lists, PB_BYTES each, numbered L_DRAFT ..
inject_pb: resq 1
host_top: resq 1                        ; [SPEC_TOKENS, DRAFT_TOP] {score, row}
host_gate: resq 1                       ; [SPEC_TOKENS, DRAFT_RANK]

; A pass over one token only fills the next row of dtap; draft_inject does the rest when the
; draft model needs it, for all those tokens together.
taps_waiting: resd 1                    ; such rows, for the tokens before [position]
inject_batch: resd 1                    ; the list in inject_pb is for this many, 0 = none
inject_dwords: resd 1
alignb 8
tap_slot: resq DRAFT_TAPS               ; the launches that fill dtap, of the last list made
plain_tap_slot: resq DRAFT_TAPS         ; and of the list of plain decoding

stat_drafts: resq 1
stat_checks: resq 1                     ; passes with guesses
draft_pause: resd 1                     ; tokens to go without the draft model
pause_next: resd 1                      ; how long the next pause will be
pass_time: resd 1 + SPEC_TOKENS         ; clock cycles: of a draft, of a pass over 1, 2 .. tokens
alignb 8
time_start: resq 1
spec_used: resd 1                       ; tokens of the last check that the caller brought,
spec_count: resd 1                      ; of this many; clear_state clears both at once
spec_ids: resd SPEC_TOKENS
spec_dwords: resd SPEC_LISTS
swapped: resq 6
draft_freq: resd 64
spec_sure: resd SPEC_TOKENS             ; how likely the draft model thinks its guess at a place is
alignb 32
walk_row: resd DRAFT_RANK
walk_score: resd DRAFT_TOP

section .data
align 4
gain_mean:  dd 0.0
section .text
bad_draft:
    lea rdi,[draft_err]
    jmp fatal

; ---------------------------------------------------------------- the file
; draft_open(rdi = path), before gg_open: that one replaces the tables this reads
draft_open:
    push rbx
    push r12
    push r13
    push r14
    push r15
    call gg_index
    lea rdi,[arch_draft]
    call gg_equal
    jne bad_draft
%macro DRANGE 4                         ; variable, key, least, most
    PARAM %1,%2
    cmp qword [%1],%3
    jb bad_draft
    cmp qword [%1],%4
    ja bad_draft
%endmacro
    DRANGE draft_dim,'embedding_length',256,4096
    DRANGE draft_ff,'feed_forward_length',256,16384
    DRANGE draft_heads,'attention.head_count',1,64
    DRANGE draft_kv,'attention.head_count_kv',1,64
    DRANGE draft_temp,'attention.key_length',128,128
    DRANGE draft_temp,'rope.dimension_count',128,128
    DRANGE draft_temp,'conv_kernel_size',2,2
    DRANGE draft_temp,'conv_group_size',16,16
    DRANGE draft_temp,'selector_rank',DRAFT_RANK,DRAFT_RANK
    DRANGE draft_temp,'selector_top_k',DRAFT_TOP,DRAFT_TOP
    DRANGE draft_temp,'block_size',SPEC_TOKENS,65536
    DRANGE draft_window,'attention.sliding_window',1,65536
    PARAM draft_theta,'rope.freq_base'
    PARAM draft_eps,'attention.layer_norm_rms_epsilon'
    mov rax,[draft_heads]
    xor edx,edx
    div qword [draft_kv]
    test edx,edx
    jnz bad_draft
    lea rdi,[key_mask]
    call gg_meta
    test rax,rax
    jz bad_draft
    mov eax,[rax+4]
    mov [draft_mask],rax
    lea rdi,[key_taps]
    call gg_meta
    test rax,rax
    jz bad_draft
    cmp dword [rax],9                   ; an array of 32-bit numbers
    jne bad_draft
    mov ecx,[rax+4]
    sub ecx,4
    cmp ecx,1
    ja bad_draft
    mov rcx,[rax+8]
    lea rdx,[rcx-1]
    cmp rdx,DRAFT_TAPS-1
    ja bad_draft
    mov [draft_ntaps],rcx
    lea rsi,[rax+16]
    lea rdi,[draft_taps]
    rep movsd
    mov rcx,[tensor_count]
    cmp rcx,DRAFT_TENSORS
    ja bad_draft
    mov [draft_count],rcx
    lea rdi,[draft_tensors]
    lea rsi,[tensor_index]
.tensor:
    push rcx
    mov rdx,rdi
    mov ecx,tensor_size/8
    rep movsq
    mov rax,[data_base]
    add [rdx+tensor.offset],rax
    pop rcx
    dec rcx
    jnz .tensor
    DRANGE draft_layers,'block_count',1,DRAFT_LAYERS
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

draft_tensor:                           ; rdi = name -> rax = tensor
    lea r8,[draft_tensors]
    mov r9,[draft_count]
    mov r10d,tensor_size
    call gg_lookup
    test rax,rax
    jz bad_draft
    ret

; DSHAPE tensor, k, n, third size, type
%macro DSHAPE 5
    mov rdi,%1
    mov rax,%2
    cmp [rdi+tensor.k],eax
    jne bad_draft
    mov rax,%3
    cmp [rdi+tensor.n],eax
    jne bad_draft
    cmp dword [rdi+tensor.experts],%4
    jne bad_draft
    cmp dword [rdi+tensor.type],%5
    jne bad_draft
%endmacro
; DFIND variable, name, k, n, type
%macro DFIND 5
    lea rdi,[%2]
    call draft_tensor
    mov [%1],rax
    DSHAPE rax,%3,%4,1,%5
%endmacro

; draft_init, at the end of graph_init: does it fit the model?
draft_init:
    push rbp
    cmp qword [experts],0               ; experts_init checks the CPU for what draft_walk uses
    je bad_draft
    mov rax,[draft_dim]
    cmp rax,[dim]
    jne bad_draft
    mov eax,[draft_eps]
    cmp eax,[epsilon]
    jne bad_draft
    mov rax,[draft_mask]
    cmp rax,[vocab]
    jae bad_draft
    mov rcx,[draft_ntaps]
.tap:
    mov eax,[draft_taps+rcx*4-4]
    cmp rax,[nlayer]
    jae bad_draft
    dec rcx
    jnz .tap
    mov rax,[draft_window]
    add rax,CHUNK
    mov [draft_ring],rax
    mov r12,[draft_heads]               ; widths of q, and of k and v
    shl r12,7
    mov r13,[draft_kv]
    shl r13,7
    mov r14,[draft_dim]
    shr r14,2                           ; of the weights of a convolution
    mov rbx,[draft_ntaps]
    imul rbx,[dim]
    DFIND d_fc,name_fc,rbx,[dim],T_Q40
    DFIND d_enorm,name_enorm,[dim],1,0
    DFIND d_onorm,name_onorm,[dim],1,0
    DFIND d_hid,name_hid,[dim],DRAFT_RANK,T_F16
    DFIND d_pred,name_pred,DRAFT_RANK,[vocab],T_F16
    DFIND d_succ,name_succ,DRAFT_RANK,[vocab],T_F16
    lea rdi,[name_out]
    call draft_tensor
    mov [d_out],rax
    mov ecx,[rax+tensor.n]
    mov [draft_rows],rcx
    cmp ecx,131072                      ; 2048 / DRAFT_TOP tiles of 1024
    ja bad_draft
    DSHAPE rax,[dim],[draft_rows],1,T_Q40
    DFIND d_d2t,name_d2t,[draft_rows],1,T_I64
    xor ebx,ebx                         ; layer
    lea r15,[draft_fields]
.layer:
    lea rsi,[draft_names]
    mov ebp,DRAFT_FIELDS
.field:
    lea rdi,[keybuf]
    mov dword [rdi],'blk.'
    lea eax,[rbx+'0']
    mov [rdi+4],al
    mov byte [rdi+5],'.'
    add rdi,6
    call append_str
    push rsi
    lea rdi,[keybuf]
    call draft_tensor
    pop rsi
    mov [r15],rax
    add r15,8
    dec ebp
    jnz .field
%define DF r15-DRAFT_BYTES
    DSHAPE [DF+D_AN],[dim],1,1,0
    DSHAPE [DF+D_ABASE],[dim],2,2,0
    DSHAPE [DF+D_APROJ],[dim],r14,1,T_F16
    DSHAPE [DF+D_Q],[dim],r12,1,T_Q40
    DSHAPE [DF+D_K],[dim],r13,1,T_Q40
    DSHAPE [DF+D_V],[dim],r13,1,T_Q40
    DSHAPE [DF+D_QN],128,1,1,0
    DSHAPE [DF+D_KN],128,1,1,0
    DSHAPE [DF+D_O],r12,[dim],1,T_Q40
    DSHAPE [DF+D_FN],[dim],1,1,0
    DSHAPE [DF+D_FBASE],[dim],2,2,0
    DSHAPE [DF+D_FPROJ],[dim],r14,1,T_F16
    DSHAPE [DF+D_G],[dim],[draft_ff],1,T_Q40
    DSHAPE [DF+D_U],[dim],[draft_ff],1,T_Q40
    DSHAPE [DF+D_D],[draft_ff],[dim],1,T_Q40
    inc ebx
    cmp rbx,[draft_layers]
    jb .layer
    pop rbp
    ret

; ---------------------------------------------------------------- memory and weights
; Q4_0 has 32 weights after each scale; this makes eight such blocks one of 144 bytes, in the
; order of Q4_K. rdi = to, rsi = from, rcx = how many
pack_q40:
    pcmpeqd xmm7,xmm7
    psrlw xmm7,12
    movdqa xmm6,xmm7
    psllw xmm6,8
    por xmm7,xmm6                       ; 15 in every byte
.next:
%assign i 0
%rep 8
    mov ax,[rsi+18*i]
    mov [rdi+2*i],ax
%assign i i+1
%endrep
%assign i 0
%rep 4
    movdqu xmm0,[rsi+36*i+2]            ; weights 0-15 low, 16-31 high
    movdqu xmm1,[rsi+36*i+20]           ; 32-47, 48-63
    movdqa xmm2,xmm0
    movdqa xmm3,xmm1
    psrlw xmm2,4
    pand xmm0,xmm7
    pand xmm2,xmm7
    pand xmm1,xmm7
    psllw xmm1,4
    por xmm0,xmm1
    movdqa xmm4,xmm7
    pandn xmm4,xmm3
    por xmm2,xmm4
    movdqu [rdi+32*i+16],xmm0
    movdqu [rdi+32*i+32],xmm2
%assign i i+1
%endrep
    add rsi,8*18
    add rdi,144
    dec rcx
    jnz .next
    ret

; For every tensor that goes to the card: rdi = tensor, call rbp
each_draft_weight:
    push r12
    push r13
    lea r12,[draft_tensors]
    mov r13,[draft_count]
.next:
    cmp r12,[d_pred]                    ; draft_walk reads these three
    je .skip
    cmp r12,[d_succ]
    je .skip
    cmp r12,[d_d2t]
    je .skip
    mov rdi,r12
    call rbp
.skip:
    add r12,tensor_size
    dec r13
    jnz .next
    pop r13
    pop r12
    ret
.place:                                 ; rbx = bytes so far
    cmp dword [rdi+tensor.type],T_Q40
    jne .size
    test byte [rdi+tensor.k],255
    jnz bad_draft
    mov eax,[rdi+tensor.k]              ; as large as it was: 144 bytes per 256
    shr eax,8
    imul eax,eax,144
    mov [rdi+tensor.row],rax
.size:
    mov [rdi+tensor.imma],rbx
    add rbx,[rdi+tensor.bytes]
    add rbx,255
    and rbx,-256
    ret
.load:                                  ; rbx = the allocation
    add [rdi+tensor.imma],rbx
    mov rsi,[rdi+tensor.offset]
    mov rdx,[rdi+tensor.bytes]
    cmp dword [rdi+tensor.type],T_Q40
    mov rdi,[rdi+tensor.imma]
    jne copy_in
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
.piece:
    mov r15d,STAGE_BYTES/144*144
    cmp r15,r14
    cmova r15,r14
    mov rdi,[stage]
    mov rsi,r13
    mov rax,r15
    xor edx,edx
    mov ecx,144
    div rcx
    mov rcx,rax
    call pack_q40
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,r15
    call gpu_dma_copy
    test rax,rax
    js fail_gpu
    add r12,r15
    add r13,r15
    sub r14,r15
    jnz .piece
    pop r15
    pop r14
    pop r13
    pop r12
    ret

%macro SPEC_BUFFER 2                    ; name, floats per token
    mov rax,%2
    shl rax,2
    imul rax,SPEC_TOKENS
    BUFFER %1,rax
%endmacro

draft_alloc:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    xor ebx,ebx
    lea rbp,[each_draft_weight.place]
    call each_draft_weight
    add [weight_bytes],rbx
    mov rdi,rbx
    xor esi,esi
    call alloc_checked
    mov rbx,rax
    lea rbp,[each_draft_weight.load]
    call each_draft_weight

    mov r13,[draft_kv]                  ; its cache, f16
    shl r13,7
    imul r13,[draft_ring]
    add r13,r13
    mov rdi,[draft_layers]
    add rdi,rdi
    mov r14,rdi
    imul rdi,r13
    xor esi,esi
    call alloc_checked
    lea rcx,[draft_cache]
.cache:
    mov [rcx],rax
    add rcx,8
    add rax,r13
    dec r14
    jnz .cache

    xor r12d,r12d
    mov rbx,[draft_ntaps]
    imul rbx,[dim]
    ACTIVATION dtap,rbx
    ACTIVATION dseen,[dim]
    ACTIVATION dseen_norm,[dim]
    mov rbx,[draft_kv]
    shl rbx,7
    imul rbx,[draft_layers]
    ACTIVATION dk,rbx
    ACTIVATION dv,rbx
    SPEC_BUFFER dhid,[dim]
    SPEC_BUFFER dh1,[dim]
    SPEC_BUFFER dh2,[dim]
    SPEC_BUFFER ddyn,[dim]
    mov rbx,[draft_heads]
    shl rbx,7
    SPEC_BUFFER dq,rbx
    SPEC_BUFFER dsq,rbx
    SPEC_BUFFER dout,rbx
    SPEC_BUFFER dgate,[draft_ff]
    SPEC_BUFFER dup,[draft_ff]
    SPEC_BUFFER dlogits,[draft_rows]
    SPEC_BUFFER dtop,2048*2
    SPEC_BUFFER spec_logits,[vocab]
    mov rbx,[convwidth]                 ; sqkv, sq, sk and sv, sa, sb
    add rbx,[hvalue]
    shl rbx,1+2
    imul rbx,SPEC_TOKENS
    add rbx,255
    and rbx,-256
    mov [held_bytes],rbx
    imul rbx,[nlayer]
    BUFFER held_base,rbx
    mov rdi,r12
    xor esi,esi
    call alloc_checked
    REBASE dtap,dseen,dseen_norm,dk,dv,dhid,dh1,dh2,ddyn,dq,dsq,dout,dgate,dup,dlogits,dtop,spec_logits,held_base

    xor r12d,r12d
    BUFFER draft_rope_va,CHUNK*128*4
    BUFFER inject_rope_va,CHUNK*128*4
    BUFFER inject_state_va,64
    BUFFER inject_pool,MAX_LAUNCHES*SLOT_BYTES
    BUFFER spec_pool,SPEC_TOKENS*MAX_LAUNCHES*SLOT_BYTES
    mov rdi,r12
    mov esi,GPU_ALLOC_CPU | GPU_ALLOC_WC
    call alloc_checked
    REBASE draft_rope_va,inject_rope_va,inject_state_va,inject_pool,spec_pool

    xor r12d,r12d
    BUFFER host_top,SPEC_TOKENS*DRAFT_TOP*8
    BUFFER host_gate,SPEC_TOKENS*DRAFT_RANK*4
    BUFFER spec_pb,SPEC_LISTS*PB_BYTES
    BUFFER inject_pb,PB_BYTES
    mov rdi,r12
    mov esi,GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call alloc_checked
    REBASE host_top,host_gate,spec_pb,inject_pb

    lea rdi,[draft_freq]
    lea rsi,[draft_theta]
    mov edx,128
    call rope_frequencies
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------- command lists
; The draft model's K and V for the [batch] tokens of a pass, from dtap
emit_inject:
    push rbx
    push r12
    push r13
    push r14
    GEMV [d_fc],[dtap],[dseen],L_WAIT
    mov rdi,[dseen]
    mov rsi,[d_enorm]
    mov rdx,[dseen_norm]
    call emit_norm
    mov r13,[draft_kv]                  ; bytes of K per layer
    shl r13,7+2
    imul r13,r13,CHUNK
    mov r14d,L_WAIT
    xor ebx,ebx
    lea r12,[draft_fields]
.project:
    mov rdx,rbx
    imul rdx,r13
    add rdx,[dk]
    GEMV [r12+D_K],[dseen_norm],rdx,r14d
    mov rdx,rbx
    imul rdx,r13
    add rdx,[dv]
    GEMV [r12+D_V],[dseen_norm],rdx,0
    xor r14d,r14d
    add r12,DRAFT_BYTES
    inc ebx
    cmp rbx,[draft_layers]
    jb .project
    mov r14d,L_WAIT
    xor ebx,ebx
    lea r12,[draft_fields]
.store:
    mov rax,rbx
    imul rax,r13
    mov rcx,rax
    add rax,[dk]
    add rcx,[dv]
    mov [args+8],rax
    mov [args+0x10],rcx
    xor r8d,r8d
    mov ecx,r14d
    call emit_draft_qk
    xor r14d,r14d
    add r12,DRAFT_BYTES
    inc ebx
    cmp rbx,[draft_layers]
    jb .store
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; r12, rbx = the draft layer, r8d = heads of q, ecx = launch flags; [args] has q, k, v and sq
emit_draft_qk:
    mov [args+0x50],r8d
    lea rdx,[draft_cache]
    mov rsi,rbx
    shl rsi,4
    add rdx,rsi
    ARGQ 0x20,[rdx]
    ARGQ 0x28,[rdx+8]
    WEIGHT 0x30,D_QN
    WEIGHT 0x38,D_KN
    ARGQ 0x40,[draft_rope_va]
    ARGQ 0x48,[state_va]
    ARGD 0x54,[draft_kv]
    ARGD 0x58,[draft_ring]
    ARGD 0x5c,[draft_eps]
    mov eax,[draft_kv]
    lea r8d,[r8+rax*2]
    LAUNCH k_draft_qk,r8d,[batch],1,ecx
    ret

; The input of layer r13 goes to dtap if the draft model sees it. Beside the norm of sx.
emit_tap:
    mov rcx,[draft_layers]
    jrcxz .ret
    mov rcx,[draft_ntaps]
.look:
    cmp [draft_taps+rcx*4-4],r13d
    je .copy
    dec rcx
    jnz .look
.ret:
    ret
.copy:
    dec rcx
    lea rdx,[tap_slot]
    mov rax,[pool_at]
    mov [rdx+rcx*8],rax
    imul rcx,[dim]
    shl rcx,2
    add rcx,[dtap]
    ARGQ 0,[sx]
    mov [args+8],rcx
    mov eax,[dim]
    shr eax,2                           ; 16 bytes each
    mov [args+0x10],eax
    mov [args+0x14],eax
    lea r8d,[rax+127]
    imul eax,[draft_ntaps]
    mov [args+0x18],eax
    shr r8d,7
    LAUNCH k_copy_rows,r8d,[batch],1,0
    ret

emit_f16:                               ; rdi = tensor, rsi = x, rdx = y, ecx = launch flags
    mov [args+8],rsi
    mov [args+0x10],rdx
    ARGQ 0,[rdi+tensor.imma]
    ARGD 0x18,[rdi+tensor.n]
    ARGD 0x1c,[rdi+tensor.k]
    ARGD 0x20,[rdi+tensor.row]
    LAUNCH k_gemv_f16,[rdi+tensor.n],[batch],1,ecx
    ret

; The convolution before a part of a layer (r8d = 0: dh1 to dh2) or after it (r8d = 1: dh1 is
; added to dhid); rdi = tensor
emit_block_conv:
    ARGQ 0,[dh1]
    ARGQ 8,[ddyn]
    ARGQ 0x10,[rdi+tensor.imma]
    mov rax,[dh2]
    test r8d,r8d
    cmovnz rax,[dhid]
    mov [args+0x18],rax
    ARGD 0x20,[dim]
    mov [args+0x24],r8d
    mov [args+0x28],r8d
    mov r8d,[dim]
    shr r8d,8
    LAUNCH k_block_conv,r8d,[batch],1,L_WAIT
    ret

; norm of dhid, the weights of both convolutions, the first of them: r12+%1 .. = the tensors
%macro BLOCK_IN 3
    mov rdi,[dhid]
    mov rsi,[r12+%1]
    mov rdx,[dh1]
    call emit_norm
    mov rdi,[r12+%2]
    mov rsi,[dh1]
    mov rdx,[ddyn]
    mov ecx,L_WAIT
    call emit_f16
    mov rdi,[r12+%3]
    xor r8d,r8d
    call emit_block_conv
%endmacro

emit_draft:
    push rbx
    push r12
    mov rdi,[embed]
    ARGQ 0,[rdi+tensor.imma]
    ARGQ 0x10,[dhid]
    ARGQ 0x18,[token_ids_va]
    ARGQ 0x20,[dim]
    ARGQ 0x28,[rdi+tensor.row]
    LAUNCH k_embed_q4k,1,[batch],1,L_WAIT
    xor ebx,ebx
    lea r12,[draft_fields]
.layer:
    BLOCK_IN D_AN,D_APROJ,D_ABASE
    GEMV [r12+D_Q],[dh2],[dq],L_WAIT
    GEMV [r12+D_K],[dh2],[dk],0
    GEMV [r12+D_V],[dh2],[dv],0
    ARGQ 0,[dq]
    ARGQ 8,[dk]
    ARGQ 0x10,[dv]
    ARGQ 0x18,[dsq]
    mov r8d,[draft_heads]
    mov ecx,L_WAIT
    call emit_draft_qk
    lea rdx,[draft_cache]
    mov rcx,rbx
    shl rcx,4
    add rdx,rcx
    ARGQ 0,[dsq]
    ARGQ 8,[rdx]
    ARGQ 0x10,[rdx+8]
    ARGQ 0x18,[dout]
    ARGQ 0x20,[state_va]
    ARGD 0x30,[draft_kv]
    ARGD 0x34,[draft_ring]
    ARGD 0x38,[batch]
    ARGD 0x3c,[draft_window]
    ARGD 0x28,[draft_heads]
    xor edx,edx
    div dword [draft_kv]
    mov [args+0x2c],eax
    LAUNCH k_draft_attn,[draft_heads],[batch],1,L_WAIT
    GEMV [r12+D_O],[dout],[dh1],L_WAIT
    mov rdi,[r12+D_ABASE]
    mov r8d,1
    call emit_block_conv
    BLOCK_IN D_FN,D_FPROJ,D_FBASE
    GEMV [r12+D_G],[dh2],[dgate],L_WAIT
    GEMV [r12+D_U],[dh2],[dup],0
    ARGQ 0,[dup]
    ARGQ 8,[dgate]
    ARGQ 0x10,[dup]
    mov eax,[draft_ff]
    mov [args+0x18],eax
    mov [args+0x20],eax
    lea r8d,[rax+31]
    shr r8d,5
    LAUNCH k_swiglu,r8d,[batch],1,L_WAIT
    GEMV [r12+D_D],[dup],[dh1],L_WAIT
    mov rdi,[r12+D_FBASE]
    mov r8d,1
    call emit_block_conv
    add r12,DRAFT_BYTES
    inc ebx
    cmp rbx,[draft_layers]
    jb .layer
    ; What draft_walk needs
    mov rdi,[dhid]
    mov rsi,[d_onorm]
    mov rdx,[dh1]
    call emit_norm
    GEMV [d_out],[dh1],[dlogits],L_WAIT
    mov rdi,[d_hid]
    mov rsi,[dh1]
    mov rdx,[host_gate]
    mov ecx,L_HOST
    call emit_f16
    ARGQ 0,[dlogits]
    ARGQ 8,[dtop]
    mov eax,[draft_rows]
    mov [args+0x10],eax
    lea r8d,[rax+1023]
    shr r8d,10
    mov [args+0x14],r8d
    mov ebx,r8d
    LAUNCH k_top16_p1,r8d,[batch],1,L_WAIT
    ARGQ 0,[dtop]
    ARGQ 8,[host_top]
    shl ebx,4
    mov [args+0x10],ebx
    LAUNCH k_top16_p2,1,[batch],1,L_WAIT | L_HOST
    pop r12
    pop rbx
    ret

; The pass over [batch] tokens, with the logits and the best token after each
emit_check:
    push rbx
    mov dword [held],1
    call emit_layers
    mov dword [held],0
    mov rdi,[sx]
    mov rsi,[final_norm]
    mov rdx,[snorm]
    call emit_norm
    GEMV [lm_head],[snorm],[spec_logits],L_WAIT
    xor ebx,ebx
    mov ecx,L_WAIT
.best_of_part:
    mov rax,[vocab]
    shl rax,2
    imul rax,rbx
    add rax,[spec_logits]
    mov [args],rax
    mov eax,ebx
    shl eax,10
    add rax,[sgate]
    mov [args+8],rax
    ARGD 0x10,[vocab]
    LAUNCH k_argmax_fast_p1,128,1,1,ecx
    xor ecx,ecx
    inc ebx
    cmp ebx,[batch]
    jb .best_of_part
    xor ebx,ebx
    mov ecx,L_WAIT | L_HOST
.best:
    mov eax,ebx
    shl eax,10
    add rax,[sgate]
    mov [args],rax
    mov rax,[out_id]
    lea rax,[rax+rbx*4]
    mov [args+8],rax
    ARGD 0x10,128
    LAUNCH k_argmax_fast_p2,1,1,1,ecx
    mov ecx,L_HOST
    inc ebx
    cmp ebx,[batch]
    jb .best
    pop rbx
    ret

; Exchange the buffers that lead to the states with those of layer r13; again to undo it
swap_delta_buffers:
    cmp qword [swapped],0
    jne .back
%assign i 0
%macro KEEP 1-*
%rep %0
    mov rax,[%1]
    mov [swapped+8*i],rax
%assign i i+1
%rotate 1
%endrep
%endmacro
    KEEP sqkv,sq,sk,sv,sa,sb
    mov rax,[held_bytes]
    imul rax,r13
    add rax,[held_base]
%macro HOLD 2                           ; buffer, its floats per token
    mov [%1],rax
    mov rcx,[%2]
    shl rcx,2
    imul rcx,SPEC_TOKENS
    add rax,rcx
%endmacro
    HOLD sqkv,convwidth
    HOLD sq,keywidth
    HOLD sk,keywidth
    HOLD sv,valuewidth
    HOLD sa,hvalue
    HOLD sb,hvalue
    ret
.back:
%assign i 0
%macro RESTORE 1-*
%rep %0
    mov rax,[swapped+8*i]
    mov [%1],rax
%assign i i+1
%rotate 1
%endrep
%endmacro
    RESTORE sqkv,sq,sk,sv,sa,sb
    mov qword [swapped],0
    ret

; The states take in the first [batch] tokens of a check
emit_commit:
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rbx,[emit_state]                ; first S, from what is there already
.kind:
    mov r15d,L_WAIT
    xor r13d,r13d
    lea r12,[layers]
    lea r14,[state_ptrs]
.layer:
    cmp qword [r12+QKV],0
    je .next
    call swap_delta_buffers
    mov ecx,r15d                        ; the layers beside each other
    call rbx
    call swap_delta_buffers
    xor r15d,r15d
.next:
    add r12,LAYER_BYTES
    add r14,16
    inc r13d
    cmp r13,[nlayer]
    jb .layer
    lea rax,[emit_conv]                 ; then the inputs of the convolutions
    cmp rbx,rax
    mov rbx,rax
    jne .kind
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; list_at(rax = number) -> rdi = its pushbuffer, esi = its dwords
list_at:
    lea rsi,[spec_dwords]
    mov esi,[rsi+rax*4]
    shl eax,16
%if PB_BYTES != 1 << 16
%error list_at expects lists of 64 KB
%endif
    mov rdi,[spec_pb]
    add rdi,rax
    ret

draft_lists:
    push rbx
    lea rsi,[tap_slot]                  ; the list of plain decoding came just before
    lea rdi,[plain_tap_slot]
    mov ecx,DRAFT_TAPS
    rep movsq
    mov rax,[spec_pool]
    mov [pool_at],rax
    xor ebx,ebx
.list:
    mov eax,ebx
    call list_at
    mov rsi,rdi
    mov rdi,[pool_at]
    call begin_graph
    lea eax,[rbx-L_COMMIT]
    cmp ebx,L_COMMIT
    ja .commit
    lea eax,[rbx-L_CHECK]
    mov ecx,SPEC_TOKENS
    cmp ebx,L_DRAFT
    cmove eax,ecx
    mov [batch],rax
    je .draft
    call emit_check
    jmp .end
.draft:
    call emit_draft
.end:
    call end_graph
    jmp .done
.commit:                                ; no one waits for it: the next list does
    mov [batch],rax
    call emit_commit
    sfence
    mov eax,[pb_count]
.done:
    lea rcx,[spec_dwords]
    mov [rcx+rbx*4],eax
    mov rax,[pool_at]                   ; the next list may fill MAX_LAUNCHES more
    sub rax,[spec_pool]
    cmp rax,(SPEC_TOKENS-1)*MAX_LAUNCHES*SLOT_BYTES
    ja fail_gpu
    inc ebx
    cmp ebx,SPEC_LISTS
    jb .list
    mov dword [pause_next],PAUSE_LEAST
    pop rbx
    ret

; ---------------------------------------------------------------- rounds
; decode_step_and_head(edi = token) with a draft model
draft_step:
    mov eax,[spec_used]
    cmp eax,[spec_count]
    jae .round
    lea rcx,[spec_ids]
    cmp edi,[rcx+rax*4]
    jne .round
    inc qword [decode_steps]
.take:                                  ; eax = the place in the last check -> eax = the best token
    inc dword [spec_used]
    inc qword [position]
    mov rcx,[dim]
    shl rcx,2
    imul rcx,rax
    add rcx,[sx]
    mov [head_in],rcx
    mov rcx,[vocab]
    shl rcx,2
    imul rcx,rax
    add rcx,[spec_logits]
    mov [logits],rcx
    mov rcx,[out_id]
    mov eax,[rcx+rax*4]
    ret
.round:
    push rdi
    call draft_commit
    pop rdi
    mov rax,[position]
    add rax,SPEC_TOKENS
    cmp rax,[max_seq]
    ja decode_step_and_head.plain
    cmp dword [draft_pause],0
    je .draft
    dec dword [draft_pause]
    call start_time
    call decode_step_and_head.plain
    mov ecx,1
    jmp learn_time
.draft:
    push rdi
    call draft_inject
    call sys_clock_ns
    sub [decode_ns],rax
    call start_time
    pop rax
    lea rdi,[spec_ids]
    stosd
    mov eax,[draft_mask]
    mov ecx,SPEC_TOKENS-1
    rep stosd
    mov qword [batch],SPEC_TOKENS
    lea rsi,[spec_ids]
    call write_inputs
    mov eax,L_DRAFT
    call list_at
    call submit_graph
    call wait_graph
    call draft_walk
    inc qword [stat_drafts]
    xor ecx,ecx
    call learn_time
    call choose_guesses
    mov [batch],rax
    call start_time
    call sys_clock_ns
    add [decode_ns],rax
    cmp qword [batch],1
    jne .check
    call decode_step_and_head.run       ; the token and its place are written already
    mov ecx,1
    jmp learn_time
.check:
    sub [decode_ns],rax
    lea rsi,[spec_ids]
    mov rdi,[token_ids_va]
    mov ecx,[batch]
    rep movsd
    mov eax,[batch]
    add eax,L_CHECK
    call list_at
    call run_graph
    call sys_clock_ns
    add [decode_ns],rax
    inc qword [stat_checks]
    mov ecx,[batch]
    mov [spec_count],ecx
    call learn_time
    mov edi,[spec_ids]
    jmp draft_step

; The tokens of the last check that the caller brought go into the states
draft_commit:
    mov eax,[spec_used]
    mov qword [spec_used],0
    test eax,eax
    jz .ret
    add eax,L_COMMIT
    call list_at
    jmp gpu_submit_compute
.ret:
    ret

; Before the pass of plain decoding for the token at [position]: where its row of dtap is
place_taps:
    cmp dword [taps_waiting],CHUNK
    jb .room
    call draft_inject
.room:
    mov rdx,[dim]
    shl rdx,2                           ; bytes of one tap
    mov rax,[draft_ntaps]
    imul rax,rdx
    mov ecx,[taps_waiting]
    imul rax,rcx
    add rax,[dtap]
    lea rsi,[plain_tap_slot]
    mov rcx,[draft_ntaps]
.next:
    mov rdi,[rsi]
    mov [rdi+SLOT_CBUF+SHADER_ARGS+8],rax   ; CopyArgs.y
    add rsi,8
    add rax,rdx
    dec rcx
    jnz .next
    inc dword [taps_waiting]
    ret

; K and V of the draft model for the rows of dtap that wait. Does not wait for the card: what
; comes next does, and nothing else writes the inputs of this list.
draft_inject:
    mov ecx,[taps_waiting]
    test ecx,ecx
    jz .ret
    mov dword [taps_waiting],0
    push qword [batch]
    push qword [position]
    mov [batch],rcx
    sub [position],rcx
    mov eax,[position]
    mov rdi,[inject_state_va]
    mov [rdi+4],eax
    lea rsi,[draft_freq]
    mov edx,128
    mov rdi,[inject_rope_va]
    call write_rope
    mov eax,[batch]
    cmp eax,[inject_batch]
    je .same
    mov [inject_batch],eax
    call .exchange
    mov rdi,[inject_pool]
    mov rsi,[inject_pb]
    call begin_graph
    call emit_inject
    call .exchange
    mov eax,[pb_count]
    mov [inject_dwords],eax
.same:
    pop qword [position]
    pop qword [batch]
    mov rdi,[inject_pb]
    mov esi,[inject_dwords]
    sfence
    jmp gpu_submit_compute
.exchange:                              ; the inputs of a pass and those of this list
    mov rax,[state_va]
    xchg rax,[inject_state_va]
    mov [state_va],rax
    mov rax,[draft_rope_va]
    xchg rax,[inject_rope_va]
    mov [draft_rope_va],rax
.ret:
    ret

; forward(rsi = tokens, edx = how many) with a draft model -> carry when the last check had the
; token. Preserves rsi and rdx.
draft_forward:
    cmp edx,1
    jne .new_text
    mov eax,[spec_used]
    cmp eax,[spec_count]
    jae .commit
    lea rcx,[spec_ids]
    mov ecx,[rcx+rax*4]
    cmp ecx,[rsi]
    jne .commit
    call draft_step.take
    stc
    ret
.new_text:                              ; which may be easier to guess
    mov dword [draft_pause],0
    mov dword [pause_next],PAUSE_LEAST
.commit:
    push rsi
    push rdx
    call draft_inject                   ; the pass to come uses dtap
    call draft_commit
    pop rdx
    pop rsi
    clc
    ret

; ---------------------------------------------------------------- how many guesses
start_time:                             ; preserves rdi
    rdtsc
    shl rdx,32
    or rax,rdx
    mov [time_start],rax
    ret

; learn_time(ecx = tokens of the pass that began at start_time, 0 for a draft). Preserves rax.
; The other passes follow a little, so that one that seemed slow gets its chance again.
learn_time:
    push rax
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,[time_start]
    cvtsi2ss xmm0,rax                   ; its time
    lea rsi,[pass_time]
    lea rdi,[pass_ratio]
    movss xmm1,[rsi+rcx*4]
    comiss xmm1,[zero]
    jbe .first
    movaps xmm2,xmm1
    mulss xmm2,[time_most]
    minss xmm0,xmm2
    movaps xmm2,xmm0
    subss xmm2,xmm1
    mulss xmm2,[time_own]
    addss xmm1,xmm2
    movss [rsi+rcx*4],xmm1
    test ecx,ecx
    jz .done
    movss xmm3,[time_other]
    jmp .others
.first:
    movss [rsi+rcx*4],xmm0
    test ecx,ecx
    jz .done
    movss xmm3,[one]                    ; no pass has run yet, so none is known
.others:
    divss xmm0,[rdi+rcx*4]              ; what a pass over one token would take
    mov eax,SPEC_TOKENS
.other:
    cmp eax,ecx
    je .next
    movaps xmm1,xmm0
    mulss xmm1,[rdi+rax*4]
    subss xmm1,[rsi+rax*4]
    mulss xmm1,xmm3
    addss xmm1,[rsi+rax*4]
    movss [rsi+rax*4],xmm1
.next:
    dec eax
    jnz .other
.done:
    pop rax
    ret

; choose_guesses -> eax = tokens for the next pass: the last one and its guesses, or 1.
; A guess is worth the time of a token times the chance that it and those before it are right.
; When that has not paid for the draft lately, the draft model pauses, ever longer.
choose_guesses:
    mov eax,1
    movss xmm5,[pass_time+4]            ; time of one token
    xorps xmm4,xmm4                     ; best gain
    comiss xmm5,xmm4
    jbe .ret                            ; no pass has run yet: plain decoding measures it
    movss xmm0,[one]                    ; chance
    movaps xmm1,xmm0                    ; tokens to expect
    mov ecx,2
    lea rsi,[spec_sure]
    lea rdi,[pass_time]
.next:
    movss xmm2,[rsi+rcx*4-4]
    mulss xmm2,[sure_scale]
    addss xmm2,[sure_shift]
    maxss xmm2,[zero]                   ; the second one if the first is no number
    minss xmm2,[sure_most]
    mulss xmm0,xmm2
    addss xmm1,xmm0
    movaps xmm2,xmm1
    mulss xmm2,xmm5
    subss xmm2,[rdi+rcx*4]
    comiss xmm2,xmm4
    jbe .no
    movaps xmm4,xmm2
    mov eax,ecx
.no:
    inc ecx
    cmp ecx,SPEC_TOKENS
    jbe .next
    subss xmm4,[rdi]                    ; the draft
    divss xmm4,xmm5
    movss xmm0,[gain_mean]
    subss xmm4,xmm0
    mulss xmm4,[gain_speed]
    addss xmm0,xmm4
    comiss xmm0,[gain_least]
    jb .pause
    comiss xmm0,[gain_good]
    jb .keep
    mov dword [pause_next],PAUSE_LEAST
    jmp .keep
.pause:
    mov ecx,[pause_next]
    mov [draft_pause],ecx
    add ecx,ecx
    mov edx,PAUSE_MOST
    cmp ecx,edx
    cmova ecx,edx
    mov [pause_next],ecx
    movss xmm0,[gain_after]
.keep:
    movss [gain_mean],xmm0
.ret:
    ret
; The guesses, one place after another: of its candidates the one with the best sum of its
; score and of how well it follows the token before it, given the hidden vector of the place.
draft_walk:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,1                          ; place
    mov ebx,[spec_ids]                  ; the token before it
.place:
    mov rax,[d_pred]
    mov rsi,[rax+tensor.offset]
    mov eax,ebx
    shl rax,9
    add rsi,rax
    mov rdx,r12
    shl rdx,10
    add rdx,[host_gate]
    lea rdi,[walk_row]
    xor ecx,ecx
.weigh:
    vcvtph2ps ymm0,[rsi+rcx*2]
    vmulps ymm0,ymm0,[rdx+rcx*4]
    vmovaps [rdi+rcx*4],ymm0
    add ecx,8
    cmp ecx,DRAFT_RANK
    jb .weigh
    mov r13,r12
    shl r13,7
    add r13,[host_top]
    mov r14d,DRAFT_TOP
    xor ebx,ebx
    mov eax,0xff800000                  ; -infinity
    vmovd xmm3,eax
    lea r9,[walk_score]
.candidate:
    mov dword [r9],0xff800000
    mov eax,[r13+4]
    cmp rax,[draft_rows]
    jae .next
    mov rcx,[d_d2t]
    mov rcx,[rcx+tensor.offset]
    mov r8,[rcx+rax*8]
    cmp r8,[vocab]
    jae .next
    mov rax,[d_succ]
    mov rsi,[rax+tensor.offset]
    mov rax,r8
    shl rax,9
    add rsi,rax
    vxorps ymm0,ymm0,ymm0
    vxorps ymm1,ymm1,ymm1
    xor ecx,ecx
.follow:
    vcvtph2ps ymm2,[rsi+rcx*2]
    vfmadd231ps ymm0,ymm2,[rdi+rcx*4]
    vcvtph2ps ymm2,[rsi+rcx*2+16]
    vfmadd231ps ymm1,ymm2,[rdi+rcx*4+32]
    add ecx,16
    cmp ecx,DRAFT_RANK
    jb .follow
    vaddps ymm0,ymm0,ymm1
    vextractf128 xmm1,ymm0,1
    vaddps xmm0,xmm0,xmm1
    vhaddps xmm0,xmm0,xmm0
    vhaddps xmm0,xmm0,xmm0
    vaddss xmm0,xmm0,[r13]
    vmovss [r9],xmm0
    vcomiss xmm0,xmm3
    jbe .next
    vmovaps xmm3,xmm0
    mov ebx,r8d
.next:
    add r13,8
    add r9,4
    dec r14d
    jnz .candidate
    lea rax,[spec_ids]
    mov [rax+r12*4],ebx
    fldz                                ; the share of the best in the sum of e^score
    mov ecx,DRAFT_TOP
.share:
    sub r9,4
    vmovss xmm0,[r9]
    vsubss xmm0,xmm0,xmm3
    vcomiss xmm0,[least_score]
    jbe .no_share                       ; also for no candidate
    vmovss [temp],xmm0
    fldl2e
    fmul dword [temp]
    fld st0
    frndint
    fsub st1,st0
    fxch st1
    f2xm1
    fld1
    faddp
    fscale
    fstp st1
    faddp
.no_share:
    dec ecx
    jnz .share
    fld1
    fdivrp
    lea rax,[spec_sure]
    fstp dword [rax+r12*4]
    inc r12d
    cmp r12d,SPEC_TOKENS
    jb .place
    vzeroupper
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

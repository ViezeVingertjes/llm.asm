; The Qwen3.5 / Qwen3.5-MoE graph on Pascal: model geometry, weights, launches.
; Same entry points as sm86/qwen35-moe/host_graph.asm, so the tokenizer, the sampler and
; the front ends of that engine work with it.
;
; A pass over the tokens is one command list. In a mixture-of-experts layer the card hands
; its picks to the CPU, computes the experts it holds, and waits at a semaphore for the
; CPU's sum of the others (experts.inc).

%define CHUNK           64              ; most tokens in one pass
%define MAX_LAYERS      64
%define MAX_HIDDEN      2048            ; widest expert
%define SLOT_BYTES      1024            ; of a launch: QMD, then its constant buffer 0
%define SLOT_CBUF       256
%define SHADER_ARGS     0x140
%define ARGS_BYTES      256
%define MAX_LAUNCHES    2048            ; in one pass
%define PB_BYTES        0x10000
%define STAGE_BYTES     (32 << 20)
%define ATTN_LONG       2048            ; positions: see attention_slices
%define ATTN_LONGER     4096
%define ATTN_MOST       70              ; most (tokens + 1) * slices, each with 4 parts of 258 floats
%define ATTN_PARTS      (ATTN_MOST * 4 * 258 * 4) ; bytes per head
%define ROPE_MAX        256
%define SEM_ACQUIRE_GEQ 4               ; NVC06F_SEMAPHORED_OPERATION_ACQ_GEQ
%define T_F16           1
%define T_Q40           2               ; as draft.inc packs it
%define T_Q4K           12
%define T_Q6K           14

; Launch flags
%define L_WAIT          1               ; first wait for every launch before it
%define L_HOST          2               ; writes system memory
%define L_PICK          4               ; ends by setting the pick semaphore to [pick_value]

section .rodata
%macro KDEF 1
align 8
i_%1:
    dq %1 - code_begin, %1 %+ _end - %1
    dd %1 %+ _REGS, %1 %+ _SHARED, %1 %+ _BLOCK, %1 %+ _C2
%if %1 %+ _C2
    dq %1 %+ _c2 - code_begin
%else
    dq 0
%endif
%endmacro
struc kinfo
    .code:   resq 1
    .size:   resq 1
    .regs:   resd 1
    .shared: resd 1
    .block:  resd 1
    .c2size: resd 1
    .c2:     resq 1
endstruc

section .kernels progbits alloc noexec nowrite align=256
code_begin:
%include "kernels.inc"
code_end:

section .rodata
KDEF k_embed_q4k
KDEF k_rmsnorm_256
KDEF k_gemv_q4k_1w
KDEF k_gemv_q6k_1w
KDEF k_gemv_q4k_bt
KDEF k_gemv_q6k_bt
KDEF k_gemv_f32_4w
KDEF k_conv4_l2_fused
KDEF k_delta128_fast
KDEF k_rmsnorm_swiglu_heads
KDEF k_qk_norm_rope_kv_half
KDEF k_attn_gate_256_half
KDEF k_attn_read
KDEF k_attn_join
KDEF k_swiglu
KDEF k_vec_add_128
KDEF k_moe_router_topk_256
KDEF k_to_host
KDEF k_moe_gate_up_q4k
KDEF k_moe_down_q4k
KDEF k_moe_down_q6k
KDEF k_argmax_fast_p1
KDEF k_argmax_fast_p2
KDEF k_gemv_q4k_b2
KDEF k_gemv_q6k_b2
KDEF k_gemv_q40_bt
KDEF k_gemv_f16
KDEF k_copy_rows
KDEF k_block_conv
KDEF k_draft_qk
KDEF k_draft_attn
KDEF k_top16_p1
KDEF k_top16_p2

state_err:  db 'Unsupported model geometry or tensor',10,0
seq_err:    db 'Maximum sequence length exceeded',10,0
gpu_err:    db 'GPU memory, launch or wait failed',10,0
cpu_err:    db 'A mixture of experts needs a CPU with AVX2, FMA and F16C',10,0
emb_name:   db 'token_embd.weight',0
lm_name:    db 'output.weight',0
final_norm_name: db 'output_norm.weight',0
align 4
one:        dd 1.0

; The tensors of a layer
%assign layer_fields 0
%macro FIELD 2
%1 equ 8 * layer_fields
%assign layer_fields layer_fields + 1
    db %2, 0
%endmacro
field_names:
    FIELD AN,'attn_norm.weight'
    FIELD PN,'post_attention_norm.weight'
    FIELD QKV,'attn_qkv.weight'
    FIELD Z,'attn_gate.weight'
    FIELD ALPHA,'ssm_alpha.weight'
    FIELD BETA,'ssm_beta.weight'
    FIELD CONV,'ssm_conv1d.weight'
    FIELD ACOEF,'ssm_a'
    FIELD DTB,'ssm_dt.bias'
    FIELD SN,'ssm_norm.weight'
    FIELD SO,'ssm_out.weight'
    FIELD WQ,'attn_q.weight'
    FIELD WK,'attn_k.weight'
    FIELD WV,'attn_v.weight'
    FIELD WO,'attn_output.weight'
    FIELD QN,'attn_q_norm.weight'
    FIELD KN,'attn_k_norm.weight'
    FIELD DG,'ffn_gate.weight'
    FIELD DU,'ffn_up.weight'
    FIELD DDW,'ffn_down.weight'
    FIELD ROUTER,'ffn_gate_inp.weight'
    FIELD EG,'ffn_gate_exps.weight'
    FIELD EU,'ffn_up_exps.weight'
    FIELD ED,'ffn_down_exps.weight'
    FIELD SG,'ffn_gate_shexp.weight'
    FIELD SU,'ffn_up_shexp.weight'
    FIELD SD,'ffn_down_shexp.weight'
    FIELD SROUTER,'ffn_gate_inp_shexp.weight'
LAYER_FIELDS equ layer_fields
LAYER_BYTES  equ 8 * layer_fields

section .bss
alignb 8
nlayer: resq 1
nlinear: resq 1
interval: resq 1
dim: resq 1
nhead: resq 1
nkv: resq 1
gqa_shift: resq 1
hdim: resq 1
rope_dim: resq 1
theta: resq 1
epsilon: resq 1
hkey: resq 1
hvalue: resq 1
experts: resq 1
topk: resq 1
expert_scale: resq 1
qwidth: resq 1
kvwidth: resq 1
keywidth: resq 1
valuewidth: resq 1
convwidth: resq 1
vocab: resq 1
ffwidth: resq 1
sharedwidth: resq 1
ssm_bytes: resq 1
conv_bytes: resq 1
kv_bytes: resq 1
max_seq: resq 1
position: resq 1
batch: resq 1
temp: resq 1
embed: resq 1
lm_head: resq 1
final_norm: resq 1
weight_bytes: resq 1                    ; in video memory
layers: resb LAYER_BYTES * MAX_LAYERS
state_ptrs: resq 2 * MAX_LAYERS         ; conv history and S, or K and V
keybuf: resb 256

; video memory
code_va: resq 1
sx: resq 1
sx_norm: resq 1
sqkv: resq 1                            ; up to sv: swap_delta_buffers moves them together
sz: resq 1
sa: resq 1
sb: resq 1
sq: resq 1
sk: resq 1
sv: resq 1
sout: resq 1
snorm: resq 1
sgate: resq 1
sup: resq 1
sroute: resq 1
ssroute: resq 1
sids: resq 1
sprob: resq 1
logits: resq 1                          ; of the last token; logits_own or a row of spec_logits
logits_own: resq 1
head_in: resq 1
; written by the CPU through the bus
state_va: resq 1                        ; +4 start position
token_ids_va: resq 1
rope_va: resq 1
dec_pool: resq 1
run_pool: resq 1
attn_parts: resq 1                      ; from k_attn_read to k_attn_join
; system memory that the card sees
stage: resq 1
dec_pb: resq 1
run_pb: resq 1
run_batch: resq 1                       ; tokens of the list of forward now in run_pb, or 0
run_count: resd 1                       ; and its dwords
pick_sem: resq 1                        ; card -> CPU: layer + 1 whose picks are there
cpu_sem: resq 1                         ; CPU -> card: layer + 1 whose sum is there
done_sem: resq 1
out_id: resq 1
host_x: resq 1                          ; [CHUNK, dim]
host_ids: resq 1                        ; [CHUNK, topk]
host_prob: resq 1
host_sum: resq 1                        ; [CHUNK, dim], from the CPU

decode_ns: resq 1                       ; spent in decode_steps passes of one token
decode_steps: resq 1
pool_at: resq 1
pool_end: resq 1
pb_base: resq 1
pb_count: resd 1
dec_count: resd 1
attn_long: resd 1                       ; what the lists are for: 1 from ATTN_LONG on, 2 from ATTN_LONGER
pick_value: resd 1
held: resd 1                            ; 1 = the states stay as they are, 2 = only they change (draft.inc)
mtp_ready: resb 1                       ; always 0; the front ends read it
alignb 64
args: resb ARGS_BYTES
slot_tmp: resb SLOT_BYTES
rope_freq: resd ROPE_MAX / 2
rope_host: resd CHUNK * ROPE_MAX

section .text
bad_shape:
    lea rdi,[state_err]
    jmp fatal
fail_gpu:
    lea rdi,[gpu_err]
    jmp fatal

; ---------------------------------------------------------------- geometry
append_str:                             ; rsi to rdi, which ends at the zero
    lodsb
    stosb
    test al,al
    jnz append_str
    dec rdi
    ret

; parameter(rdi = name after the architecture) -> rax = the u32 or f32, 0 if absent
parameter:
    push rdi
    lea rdi,[key_arch]
    call gg_meta
    mov rcx,[rax+4]
    cmp rcx,64
    ja bad_shape
    lea rsi,[rax+12]
    lea rdi,[keybuf]
    rep movsb
    mov al,'.'
    stosb
    pop rsi
    call append_str
    lea rdi,[keybuf]
    call gg_meta
    test rax,rax
    jz .done
    mov ecx,[rax]
    cmp ecx,4
    je .load
    cmp ecx,6
    jne bad_shape
.load:
    mov eax,[rax+4]
.done:
    ret
%macro PARAM 2
section .rodata
%%key: db %2,0
section .text
    lea rdi,[%%key]
    call parameter
    mov [%1],rax
%endmacro
%macro RANGE 3-4 bad_shape              ; variable, least, most
    cmp qword [%1],%2
    jb %4
    cmp qword [%1],%3
    ja %4
%endmacro
%macro REQUIRED 2
    lea rdi,[%2]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [%1],rax
%endmacro
; SIZES k, n, experts, where to go if tensor rdi has others
%macro SIZES 4
    mov rax,%1
    cmp [rdi+tensor.k],eax
    jne %4
    mov rax,%2
    cmp [rdi+tensor.n],eax
    jne %4
    mov rax,%3
    cmp [rdi+tensor.experts],eax
    jne %4
%endmacro
; SHAPE tensor, k, n, experts, F or K: F32, or Q4_K / Q6_K
%macro SHAPE 5
    mov rdi,%1
    test rdi,rdi
    jz bad_shape
    SIZES %2,%3,%4,bad_shape
    mov eax,[rdi+tensor.type]
%ifidn %5,F
    test eax,eax
    jnz bad_shape
%else
    call check_kquant
%endif
%endmacro
check_kquant:
    cmp eax,T_Q4K
    je .ok
    cmp eax,T_Q6K
    jne bad_shape
.ok:
    ret

graph_init:
    push rbx
    push r12
    push r13
    push r14
    push r15
    cmp byte [is_qwen4],0
    jne bad_shape
    PARAM nlayer,'block_count'
    PARAM temp,'nextn_predict_layers'
    mov rax,[temp]
    sub [nlayer],rax                    ; the draft blocks come last and are not used
    PARAM interval,'full_attention_interval'
    cmp qword [interval],0
    jne .interval
    mov qword [interval],4
.interval:
    PARAM dim,'embedding_length'
    PARAM nhead,'attention.head_count'
    PARAM nkv,'attention.head_count_kv'
    PARAM hdim,'attention.key_length'
    PARAM rope_dim,'rope.dimension_count'
    PARAM theta,'rope.freq_base'
    PARAM epsilon,'attention.layer_norm_rms_epsilon'
    PARAM hkey,'ssm.group_count'
    PARAM hvalue,'ssm.time_step_rank'
    PARAM experts,'expert_count'
    PARAM topk,'expert_used_count'
    PARAM expert_scale,'expert_weights_scale'
    cmp dword [expert_scale],0
    jne .scale
    mov dword [expert_scale],0x3f800000
.scale:
    PARAM temp,'ssm.state_size'
    RANGE temp,128,128
    PARAM temp,'ssm.conv_kernel'
    RANGE temp,4,4
    RANGE nlayer,1,MAX_LAYERS
    RANGE dim,256,4096
    test byte [dim],255
    jnz bad_shape
    RANGE nhead,1,64
    RANGE nkv,1,64
    RANGE hdim,256,256
    RANGE rope_dim,2,256
    test byte [rope_dim],1
    jnz bad_shape
    RANGE hkey,1,32
    RANGE hvalue,1,64
    RANGE max_seq,1,65536
    cmp qword [experts],0
    jne .moe
    PARAM ffwidth,'feed_forward_length'
    mov qword [topk],0
    jmp .widths
.moe:
    PARAM ffwidth,'expert_feed_forward_length'
    PARAM sharedwidth,'expert_shared_feed_forward_length'
    RANGE ffwidth,256,MAX_HIDDEN
    RANGE experts,8,256
    RANGE topk,1,8
    RANGE sharedwidth,256,16384
.widths:
    RANGE ffwidth,256,16384
    mov rax,[hdim]
    imul rax,[nhead]
    mov [qwidth],rax
    mov rax,[hdim]
    imul rax,[nkv]
    mov [kvwidth],rax
    imul rax,[max_seq]
    add rax,rax
    mov [kv_bytes],rax
    mov rax,[hkey]
    lea rcx,[rax-1]
    test rax,rcx
    jnz bad_shape
    shl rax,7
    mov [keywidth],rax
    mov rcx,[hvalue]
    shl rcx,7
    mov [valuewidth],rcx
    lea rax,[rcx+rax*2]
    mov [convwidth],rax
    imul rax,12
    mov [conv_bytes],rax
    shl rcx,9
    mov [ssm_bytes],rcx
    mov rax,[nhead]
    xor edx,edx
    div qword [nkv]
    test rdx,rdx
    jnz bad_shape
    lea rcx,[rax-1]
    test rax,rcx
    jnz bad_shape
    bsf rax,rax
    mov [gqa_shift],rax
    REQUIRED embed,emb_name
    mov ecx,[rax+tensor.n]
    mov [vocab],rcx
    cmp ecx,262144
    ja bad_shape
    cmp dword [rax+tensor.type],T_Q4K
    jne bad_shape
    lea rdi,[lm_name]
    call gg_tensor
    test rax,rax
    cmovz rax,[embed]
    mov [lm_head],rax
    REQUIRED final_norm,final_norm_name
    SHAPE [embed],[dim],[vocab],1,K
    SHAPE [lm_head],[dim],[vocab],1,K
    SHAPE [final_norm],[dim],1,1,F
    mov qword [nlinear],0
    xor r12d,r12d
    lea r13,[layers]
.layer:
    lea rdi,[keybuf]
    mov dword [rdi],'blk.'
    add rdi,4
    mov eax,r12d
    cmp eax,10
    jb .digit
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    mov eax,edx
.digit:
    add al,'0'
    stosb
    mov al,'.'
    stosb
    mov r14,rdi
    lea r15,[field_names]
    xor ebx,ebx
.field:
    mov rdi,r14
    mov rsi,r15
    call append_str
    mov r15,rsi
    lea rdi,[keybuf]
    call gg_tensor
    mov [r13+rbx*8],rax
    inc ebx
    cmp ebx,LAYER_FIELDS
    jb .field
    SHAPE [r13+AN],[dim],1,1,F
    SHAPE [r13+PN],[dim],1,1,F
    lea rax,[r12+1]
    xor edx,edx
    div qword [interval]
    cmp qword [r13+QKV],0
    setne al
    test edx,edx
    setnz cl
    cmp al,cl
    jne bad_shape
    test al,al
    jz .attention
    inc qword [nlinear]
    SHAPE [r13+QKV],[dim],[convwidth],1,K
    SHAPE [r13+Z],[dim],[valuewidth],1,K
    SHAPE [r13+ALPHA],[dim],[hvalue],1,K
    SHAPE [r13+BETA],[dim],[hvalue],1,K
    SHAPE [r13+CONV],4,[convwidth],1,F
    SHAPE [r13+ACOEF],[hvalue],1,1,F
    SHAPE [r13+DTB],[hvalue],1,1,F
    SHAPE [r13+SN],128,1,1,F
    SHAPE [r13+SO],[valuewidth],[dim],1,K
    jmp .ffn
.attention:
    mov rcx,[qwidth]
    add rcx,rcx
    SHAPE [r13+WQ],[dim],rcx,1,K
    SHAPE [r13+WK],[dim],[kvwidth],1,K
    SHAPE [r13+WV],[dim],[kvwidth],1,K
    SHAPE [r13+WO],[qwidth],[dim],1,K
    SHAPE [r13+QN],[hdim],1,1,F
    SHAPE [r13+KN],[hdim],1,1,F
.ffn:
    cmp qword [experts],0
    je .dense
    SHAPE [r13+ROUTER],[dim],[experts],1,F
    SHAPE [r13+EG],[dim],[ffwidth],[experts],K
    cmp eax,T_Q4K
    jne bad_shape
    SHAPE [r13+EU],[dim],[ffwidth],[experts],K
    cmp eax,T_Q4K
    jne bad_shape
    SHAPE [r13+ED],[ffwidth],[dim],[experts],K
    SHAPE [r13+SG],[dim],[sharedwidth],1,K
    SHAPE [r13+SU],[dim],[sharedwidth],1,K
    SHAPE [r13+SD],[sharedwidth],[dim],1,K
    SHAPE [r13+SROUTER],[dim],1,1,F
    jmp .checked
.dense:
    SHAPE [r13+DG],[dim],[ffwidth],1,K
    SHAPE [r13+DU],[dim],[ffwidth],1,K
    SHAPE [r13+DDW],[ffwidth],[dim],1,K
.checked:
    add r13,LAYER_BYTES
    inc r12
    cmp r12,[nlayer]
    jb .layer
    cmp qword [draft_layers],0
    je .no_draft
    call draft_init
.no_draft:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------- memory and weights
alloc_checked:                          ; rdi bytes, esi flags -> rax
    call gpu_alloc
    test rax,rax
    jz fail_gpu
    ret

; Copy to memory of the card that the CPU sees; the store buffers join up to 64 bytes.
stream_to_gpu:                          ; rdi, rsi, rdx bytes
    mov rcx,rdx
    shr rcx,6
    jz .tail
.next:
    movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu xmm2,[rsi+32]
    movdqu xmm3,[rsi+48]
    movups [rdi],xmm0
    movups [rdi+16],xmm1
    movups [rdi+32],xmm2
    movups [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .next
.tail:
    mov rcx,rdx
    and ecx,63
    rep movsb
    sfence
    ret

; copy_in(rdi = video memory, rsi = anywhere, rdx = bytes), through [stage]
copy_in:
    lea rax,[.bytes]
; The same, and rax fills the stage: rdi = to, rsi = from, rcx = bytes, whole blocks of 144
copy_in_by:
    push rbx
    push r12
    push r13
    push r14
    mov r14,rax
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
.piece:
    test r13,r13
    jz .done
    mov ecx,STAGE_BYTES/144*144
    cmp rcx,r13
    cmova rcx,r13
    push rcx
    mov rdi,[stage]
    mov rsi,r12
    call r14
    mov rdi,rbx
    mov rsi,[stage]
    mov rdx,[rsp]
    call gpu_dma_copy
    test rax,rax
    js fail_gpu
    pop rcx
    add rbx,rcx
    add r12,rcx
    sub r13,rcx
    jmp .piece
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
copy_in.bytes:
    rep movsb
    ret

; For every tensor of the layers and the ends that is no expert: rdi = tensor, call rbp
each_weight:
    push r12
    push r13
    mov rdi,[embed]
    call rbp
    mov rdi,[lm_head]
    call rbp
    mov rdi,[final_norm]
    call rbp
    imul r13,[nlayer],LAYER_FIELDS
    xor r12d,r12d
.next:
    lea rdi,[layers]
    mov rdi,[rdi+r12*8]
    test rdi,rdi
    jz .skip
    cmp dword [rdi+tensor.experts],1
    jne .skip
    call rbp
.skip:
    inc r12
    cmp r12,r13
    jb .next
    pop r13
    pop r12
    ret
; tensor.imma holds the address for the card: first 1 + offset, then the address
.place:
    cmp qword [rdi+tensor.imma],0
    jne .placed
    mov rax,[weight_bytes]
    lea rcx,[rax+1]
    mov [rdi+tensor.imma],rcx
    add rax,[rdi+tensor.bytes]
    add rax,256 + 255                   ; Q6_K rows are read in words, a little past the end
    and rax,-256
    mov [weight_bytes],rax
.placed:
    ret
.load:
    test byte [rdi+tensor.imma],1
    jz .placed
    mov rax,[rdi+tensor.imma]
    lea rax,[rax+rbx-1]
    mov [rdi+tensor.imma],rax
    mov rsi,[rdi+tensor.offset]
    add rsi,[data_base]
    mov rdx,[rdi+tensor.bytes]
    mov rdi,rax
    jmp copy_in

; device_init(edi = card)
device_init:
    push rbx
    push rbp
    mov edi,edi
    call gpu_init
    test rax,rax
    js fail_gpu
    mov edi,code_end - code_begin
    mov esi,GPU_ALLOC_CPU | GPU_ALLOC_WC
    call alloc_checked
    mov [code_va],rax
    mov rdi,rax
    lea rsi,[code_begin]
    mov edx,code_end - code_begin
    call stream_to_gpu
    mov edi,STAGE_BYTES
    mov esi,GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call alloc_checked
    mov [stage],rax
    mov rbx,[embed]                     ; a pass reads a few rows of the embedding: leave it
    cmp rbx,[lm_head]                   ; in system memory, for more experts on the card
    je .on_card
    mov rdi,[rbx+tensor.bytes]
    mov esi,GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call gpu_alloc
    test rax,rax
    jz .on_card                         ; no block this large
    mov [rbx+tensor.imma],rax
    mov rdi,rax
    mov rsi,[rbx+tensor.offset]
    add rsi,[data_base]
    mov rcx,[rbx+tensor.bytes]
    rep movsb
.on_card:
    mov qword [weight_bytes],0
    lea rbp,[each_weight.place]
    call each_weight
    mov rdi,[weight_bytes]
    xor esi,esi
    call alloc_checked
    mov rbx,rax
    lea rbp,[each_weight.load]
    call each_weight
    pop rbp
    pop rbx
    ret

; Buffers of one kind come from one allocation: sizes first, then the addresses.
%macro BUFFER 2                         ; name, bytes in rax by the expression %2
    mov rax,%2
    add rax,255
    and rax,-256
    mov [%1],r12
    add r12,rax
%endmacro
%macro ACTIVATION 2-3 CHUNK             ; name, floats per token, tokens
    mov rax,%2
    shl rax,2
    imul rax,%3
    BUFFER %1,rax
%endmacro
%macro REBASE 1-*                       ; rax = the allocation
%rep %0
    add [%1],rax
%rotate 1
%endrep
%endmacro

graph_alloc:
    push rbx
    push r12
    push r13
    push r14
    xor r12d,r12d
    ACTIVATION sx,[dim]
    ACTIVATION sx_norm,[dim]
    mov rbx,[qwidth]
    add rbx,rbx
    cmp rbx,[convwidth]
    cmovb rbx,[convwidth]
    ACTIVATION sqkv,rbx
    ACTIVATION sz,[valuewidth]
    ACTIVATION sa,[hvalue]
    ACTIVATION sb,[hvalue]
    mov rbx,[qwidth]
    cmp rbx,[valuewidth]
    cmovb rbx,[valuewidth]
    ACTIVATION sq,rbx
    ACTIVATION sk,rbx
    ACTIVATION sv,rbx
    ACTIVATION snorm,rbx
    imul rax,[nhead],ATTN_PARTS
    BUFFER attn_parts,rax
    mov rcx,[topk]                      ; also the hidden values of the picked experts
    imul rcx,[ffwidth]
    cmp rbx,rcx
    cmovb rbx,rcx
    ACTIVATION sout,rbx
    mov rbx,[ffwidth]
    cmp rbx,[sharedwidth]
    cmovb rbx,[sharedwidth]
    ACTIVATION sgate,rbx
    ACTIVATION sup,rbx
    ACTIVATION sroute,[experts]
    ACTIVATION ssroute,1
    ACTIVATION sids,8
    ACTIVATION sprob,8
    mov rax,[vocab]
    shl rax,2
    BUFFER logits,rax
    mov rdi,r12
    xor esi,esi
    call alloc_checked
    REBASE sx,sx_norm,sqkv,sz,sa,sb,sq,sk,sv,sout,snorm,attn_parts,sgate,sup,sroute,ssroute,sids,sprob,logits
    mov rax,[logits]
    mov [logits_own],rax

    xor r12d,r12d
    BUFFER state_va,64
    BUFFER token_ids_va,CHUNK*4
    BUFFER rope_va,CHUNK*ROPE_MAX*4
    BUFFER dec_pool,MAX_LAUNCHES*SLOT_BYTES
    BUFFER run_pool,MAX_LAUNCHES*SLOT_BYTES
    mov rdi,r12
    mov esi,GPU_ALLOC_CPU | GPU_ALLOC_WC
    call alloc_checked
    REBASE state_va,token_ids_va,rope_va,dec_pool,run_pool

    xor r12d,r12d
    BUFFER pick_sem,64
    BUFFER cpu_sem,64
    BUFFER done_sem,64
    BUFFER out_id,64
    BUFFER dec_pb,PB_BYTES
    BUFFER run_pb,PB_BYTES
    mov rbx,[dim]
    ACTIVATION host_x,rbx
    ACTIVATION host_sum,rbx
    ACTIVATION host_ids,8
    ACTIVATION host_prob,8
    mov rdi,r12
    mov esi,GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call alloc_checked
    REBASE pick_sem,cpu_sem,done_sem,out_id,dec_pb,run_pb,host_x,host_sum,host_ids,host_prob
    mov rdi,[vocab]                     ; now, not at the first sample_logits: on bare
    shl rdi,2                           ; metal that runs where the driver must not
    mov esi,SAMPLE_SYS_FLAGS
    call gpu_alloc
    test rax,rax
    jz fail_gpu
    mov [sample_logit_sys],rax

    xor ebx,ebx                         ; states of the layers
    lea r13,[layers]
    lea r14,[state_ptrs]
.state:
    mov rdi,[conv_bytes]
    mov r12,[ssm_bytes]
    cmp qword [r13+QKV],0
    jne .linear
    mov rdi,[kv_bytes]
    mov r12,rdi
.linear:
    xor esi,esi
    call alloc_checked
    mov [r14],rax
    mov rdi,r12
    xor esi,esi
    call alloc_checked
    mov [r14+8],rax
    add r13,LAYER_BYTES
    add r14,16
    inc rbx
    cmp rbx,[nlayer]
    jb .state

    lea rdi,[rope_freq]
    lea rsi,[theta]
    mov rdx,[rope_dim]
    call rope_frequencies
    cmp qword [draft_layers],0
    je .no_draft
    call draft_alloc                    ; before the experts take what is left
.no_draft:
    call clear_state
    cmp qword [experts],0
    je .no_experts
    call experts_init
.no_experts:
    call write_lists
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; The lists for a conversation of [attn_long]: of one token, and those with the draft model
write_lists:
    mov qword [batch],1
    mov rdi,[dec_pool]
    mov rsi,[dec_pb]
    call begin_graph
    call emit_layers
    mov rdi,[sx]
    call emit_head
    mov rsi,[logits_own]
    mov edi,1
    call emit_argmax
    call end_graph
    mov [dec_count],eax
    cmp qword [draft_layers],0
    jne draft_lists
    ret

; Other attention kernels win once the conversation is longer: write the lists again when
; [position] gets there or is back at the start. Between passes only. Preserves rsi and [batch].
fit_lists:
    xor eax,eax
    cmp qword [position],ATTN_LONG
    cmc
    adc eax,0
    cmp qword [position],ATTN_LONGER
    cmc
    adc eax,0
    cmp eax,[attn_long]
    je .ret
    mov [attn_long],eax
    push rsi
    push qword [batch]
    mov rdi,[run_pool]                  ; a commit may still be under way: wait for an empty list
    mov rsi,[run_pb]
    call begin_graph
    call flush_graph
    mov qword [run_batch],0
    call write_lists
    pop qword [batch]
    pop rsi
.ret:
    ret

; theta^(-2i/dims) for i < dims/2: rdi = to, rsi = theta (f32), rdx = dims
rope_frequencies:
    xor ecx,ecx
.freq:
    lea eax,[rcx*2]
    cvtsi2ss xmm0,eax
    cvtsi2ss xmm1,rdx
    divss xmm0,xmm1
    movss [temp],xmm0
    fld dword [temp]
    fchs
    fld dword [rsi]
    fyl2x
    fld st0
    frndint
    fxch st1
    fsub st0,st1
    f2xm1
    fld1
    faddp
    fscale
    fstp st1
    fstp dword [rdi+rcx*4]
    inc ecx
    lea eax,[rcx*2]
    cmp rax,rdx
    jb .freq
    ret

clear_state:
    push r12
    push r13
    push r14
    mov qword [position],0
    mov qword [spec_used],0             ; and spec_count
    mov dword [taps_waiting],0
    mov rdi,[stage]
    mov rcx,[ssm_bytes]
    cmp rcx,[conv_bytes]
    cmovb rcx,[conv_bytes]
    shr rcx,3
    xor eax,eax
    rep stosq
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.layer:
    cmp qword [r13+QKV],0
    je .skip
    mov rdi,[r14]
    mov rsi,[stage]
    mov rdx,[conv_bytes]
    call gpu_dma_copy
    mov rdi,[r14+8]
    mov rsi,[stage]
    mov rdx,[ssm_bytes]
    call gpu_dma_copy
.skip:
    inc r12
    add r13,LAYER_BYTES
    add r14,16
    cmp r12,[nlayer]
    jb .layer
    pop r14
    pop r13
    pop r12
    ret

; ---------------------------------------------------------------- command lists
begin_graph:                            ; rdi = launch slots, rsi = pushbuffer
    mov [pool_at],rdi
    add rdi,MAX_LAUNCHES*SLOT_BYTES
    mov [pool_end],rdi
    mov [pb_base],rsi
    mov r8,rsi
    xor ecx,ecx
    PB NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1), NVC3C0_INV_ALL_CACHES_VAL
    PB NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1), 0
    mov [pb_count],ecx
    ret

end_graph:                              ; -> eax = dwords
    mov r8,[pb_base]
    mov ecx,[pb_count]
    mov r9,[done_sem]
    mov r10d,1
    PB_RELEASE_SEM
    sfence
    mov eax,ecx
    ret

run_graph:                              ; rdi = pushbuffer, esi = dwords: a pass over the layers
    call submit_graph
    cmp qword [experts],0
    je wait_graph
    call experts_serve
    jmp wait_graph

submit_graph:                           ; rdi = pushbuffer, esi = dwords
    mov rax,[pick_sem]
    mov dword [rax],0
    mov rax,[cpu_sem]
    mov dword [rax],0
    mov rax,[done_sem]
    mov dword [rax],0
    sfence
    jmp gpu_submit_compute

wait_graph:
    mov rdi,[done_sem]
    mov esi,1
    call gpu_wait_u64
    test rax,rax
    js fail_gpu
    ret

%macro ARGQ 2
    mov rax,%2
    mov [args+%1],rax
%endmacro
%macro ARGD 2
    mov eax,%2
    mov [args+%1],eax
%endmacro
; LAUNCH kernel, grid x, y, z, flags; the arguments are in [args], which is empty afterwards
%macro LAUNCH 5
    mov r8d,%2
    mov r9d,%3
    mov r10d,%4
    mov ecx,%5
    lea rsi,[i_%1]
    call launch
%endmacro
launch:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx,rsi
    mov r12d,r8d
    mov r13d,r9d
    mov r14d,r10d
    mov r15d,ecx
    mov rbp,[pool_at]
    cmp rbp,[pool_end]
    jae fail_gpu
    add qword [pool_at],SLOT_BYTES
    lea rdi,[slot_tmp]
    mov rsi,[code_va]
    add rsi,[rbx+kinfo.code]
    mov rdx,[rbx+kinfo.size]
    lea rcx,[rbp+SLOT_CBUF]
    mov r8d,[rbx+kinfo.regs]
    mov r9d,[rbx+kinfo.shared]
    call gpu_fill_qmd_base
    test rax,rax
    js fail_gpu
    lea rdi,[slot_tmp]
    mov [rdi+12*4],r12d                 ; grid
    mov [rdi+13*4],r13w
    mov [rdi+14*4],r14w
    mov eax,[rbx+kinfo.block]
    mov [rdi+18*4+2],ax
    mov ecx,[rbx+kinfo.c2size]
    test ecx,ecx
    jz .no_c2
    or dword [rdi+20*4],1 << 2          ; CONSTANT_BUFFER_VALID(2)
    mov rax,[code_va]
    add rax,[rbx+kinfo.c2]
    mov [rdi+36*4],eax
    shr rax,32
    add ecx,15
    shr ecx,4
    shl ecx,19
    or eax,ecx
    mov [rdi+37*4],eax
.no_c2:
    test r15d,L_HOST | L_PICK
    jz .local
    mov dword [rdi+11*4],QMD_DW11_SYSMEMBAR
.local:
    test r15d,L_PICK
    jz .no_pick
    or dword [rdi+4*4],QMD_DW4_REL0_EN
    mov rax,[pick_sem]
    mov [rdi+QMD_REL0_ADDR_LO_OFF],eax
    shr rax,32
    or eax,QMD_REL0_STRUCT_1W
    mov [rdi+QMD_REL0_ADDR_HI_OFF],eax
    mov eax,[pick_value]
    mov [rdi+QMD_REL0_PAYLOAD_OFF],eax
.no_pick:
    lea rsi,[args]
    lea rdi,[slot_tmp+SLOT_CBUF+SHADER_ARGS]
    mov ecx,ARGS_BYTES/8
    rep movsq
    mov rdi,rbp
    lea rsi,[slot_tmp]
    mov edx,SLOT_BYTES
    call stream_to_gpu
    lea rdi,[args]
    xor eax,eax
    mov ecx,ARGS_BYTES/8
    rep stosq
    mov r8,[pb_base]
    mov ecx,[pb_count]
    cmp ecx,PB_BYTES/4 - 64
    ja fail_gpu
    test r15d,L_WAIT
    jz .no_wait
    PB NVM_HDR(1, NVC3C0_WAIT_FOR_IDLE, 1), 0
.no_wait:
    mov rax,rbp
    shr rax,8
    PB NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1), eax
    PB NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1), NVC3C0_PCAS_INVALIDATE_SCHEDULE
    mov [pb_count],ecx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; emit_gemv(rdi = tensor, rsi = x, rdx = y, ecx = launch flags, r8d = 1 add to y | 2 times
;           sigmoid of r9 = scale per token)
emit_gemv:
    mov [args+8],rsi
    mov [args+0x10],rdx
    mov [args+0x24],r8d
    mov [args+0x30],r9
    ARGQ 0,[rdi+tensor.imma]
    ARGD 0x18,[rdi+tensor.n]
    ARGD 0x1c,[rdi+tensor.k]
    ARGD 0x20,[rdi+tensor.row]
    mov r9d,[batch]
    mov r8d,[rdi+tensor.n]
    mov r10d,1
    cmp dword [rdi+tensor.type],T_Q6K
    je .q6
    lea rax,[i_k_gemv_q40_bt]
    cmp dword [rdi+tensor.type],T_Q40
    je .batched
    lea rsi,[i_k_gemv_q4k_1w]
    lea rdx,[i_k_gemv_q4k_b2]
    lea rax,[i_k_gemv_q4k_bt]
    jmp .form
.q6:
    lea rsi,[i_k_gemv_q6k_1w]
    lea rdx,[i_k_gemv_q6k_b2]
    lea rax,[i_k_gemv_q6k_bt]
.form:
    cmp r9d,2
    ja .batched
    jb .one
    mov [args+0xf8],r9d
    mov rsi,rdx
    mov r9d,1
.one:
    add r8d,15
    shr r8d,4
    jmp launch
.batched:
    mov [args+0xf8],r9d
    mov rsi,rax
    add r8d,7
    shr r8d,3
    add r9d,3
    shr r9d,2
    jmp launch
; GEMV tensor, x, y, launch flags [, gemv flags [, scale]]
%macro GEMV 4-6 0,0
    mov rdi,%1
    mov rsi,%2
    mov rdx,%3
    mov ecx,%4
    mov r8d,%5
    mov r9,%6
    call emit_gemv
%endmacro
; WEIGHT argument offset, layer field
%macro WEIGHT 2
    mov rax,[r12+%2]
    mov rax,[rax+tensor.imma]
    mov [args+%1],rax
%endmacro

; rdi = x, rsi = tensor, rdx = y
emit_norm:
    mov [args],rdi
    mov rax,[rsi+tensor.imma]
    mov [args+8],rax
    mov [args+0x10],rdx
    mov eax,[dim]
    mov [args+0x18],eax
    cvtsi2ss xmm1,eax
    movss xmm0,[one]
    divss xmm0,xmm1
    movss [args+0x20],xmm0
    ARGD 0x1c,[epsilon]
    LAUNCH k_rmsnorm_256,[batch],1,1,L_WAIT
    ret

emit_embed:                             ; rdx = where the vectors of [batch] tokens go
    mov rdi,[embed]
    mov [args+0x10],rdx
    ARGQ 0,[rdi+tensor.imma]
    ARGQ 0x18,[token_ids_va]
    ARGQ 0x20,[dim]
    ARGQ 0x28,[rdi+tensor.row]
    LAUNCH k_embed_q4k,1,[batch],1,L_WAIT
    ret

; Embedding and all layers for [batch] tokens
emit_layers:
    push rbx
    push r12
    push r13
    push r14
    mov rdx,[sx]
    call emit_embed
    xor r13d,r13d
    lea r12,[layers]
    lea r14,[state_ptrs]
.layer:
    mov rdi,[sx]
    mov rsi,[r12+AN]
    mov rdx,[sx_norm]
    call emit_norm
    call emit_tap
    cmp qword [r12+QKV],0
    je .attention
    call emit_delta
    jmp .ffn
.attention:
    call emit_attention
.ffn:
    mov rdi,[sx]
    mov rsi,[r12+PN]
    mov rdx,[sx_norm]
    call emit_norm
    cmp qword [experts],0
    je .dense
    call emit_moe
    jmp .next
.dense:
    GEMV [r12+DG],[sx_norm],[sgate],L_WAIT
    GEMV [r12+DU],[sx_norm],[sup],0
    mov eax,[ffwidth]
    mov rsi,[sup]
    mov rdx,[sgate]
    call emit_swiglu
    GEMV [r12+DDW],[sup],[sx],L_WAIT,1
.next:
    add r12,LAYER_BYTES
    add r14,16
    inc r13d
    cmp r13,[nlayer]
    jb .layer
    cmp qword [draft_layers],0
    je .no_draft
    cmp qword [batch],1                 ; draft_inject does that later, for several passes at once
    je .no_draft
    call emit_inject
.no_draft:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

emit_swiglu:                            ; rsi[] *= silu(rdx[]), eax wide
    mov [args+0x18],eax
    mov [args+0x20],eax
    lea r8d,[rax+31]
    shr r8d,5
    mov [args],rsi
    mov [args+8],rdx
    mov [args+0x10],rsi
    LAUNCH k_swiglu,r8d,[batch],1,L_WAIT
    ret

emit_delta:                             ; r12 = layer, r13 = its number, r14 = its states
    cmp dword [held],0
    je .buffers
    call swap_delta_buffers
.buffers:
    GEMV [r12+QKV],[sx_norm],[sqkv],L_WAIT
    GEMV [r12+Z],[sx_norm],[sz],0
    GEMV [r12+ALPHA],[sx_norm],[sa],0
    GEMV [r12+BETA],[sx_norm],[sb],0
    mov ecx,L_WAIT
    call emit_conv
    mov ecx,L_WAIT
    call emit_state
    cmp dword [held],0
    je .own
    call swap_delta_buffers
.own:
    ARGQ 0,[sout]
    WEIGHT 8,SN
    ARGQ 0x10,[sz]
    ARGQ 0x18,[snorm]
    ARGD 0x20,[valuewidth]
    ARGD 0x24,[epsilon]
    LAUNCH k_rmsnorm_swiglu_heads,[hvalue],[batch],1,L_WAIT
    GEMV [r12+SO],[snorm],[sx],L_WAIT,1
    ret

emit_conv:                              ; ecx = launch flags
    ARGQ 0,[sqkv]
    WEIGHT 8,CONV
    ARGQ 0x10,[r14]
    ARGQ 0x18,[sq]
    ARGQ 0x20,[sk]
    ARGQ 0x28,[sv]
    ARGD 0x30,[convwidth]
    ARGD 0x34,[keywidth]
    ARGD 0x38,[valuewidth]
    ARGD 0x3c,[hkey]
    ARGD 0x40,[batch]
    ARGD 0x44,[epsilon]
    ARGD 0x48,[held]
    mov r8d,[convwidth]
    shr r8d,7
    LAUNCH k_conv4_l2_fused,r8d,1,1,ecx
    ret

emit_state:                             ; ecx = launch flags
    ARGQ 0,[sq]
    ARGQ 8,[sk]
    ARGQ 0x10,[sv]
    ARGQ 0x18,[sa]
    ARGQ 0x20,[sb]
    WEIGHT 0x28,ACOEF
    WEIGHT 0x30,DTB
    ARGQ 0x38,[r14+8]
    ARGQ 0x40,[sout]
    ARGD 0x48,[hkey]
    ARGD 0x4c,[hvalue]
    ARGD 0x50,[valuewidth]
    ARGD 0x54,[batch]
    ARGD 0x58,[held]
    mov r8d,[valuewidth]
    shr r8d,2
    LAUNCH k_delta128_fast,r8d,1,1,ecx
    ret

emit_attention:
    GEMV [r12+WQ],[sx_norm],[sqkv],L_WAIT
    GEMV [r12+WK],[sx_norm],[sk],0
    GEMV [r12+WV],[sx_norm],[sv],0
    ARGQ 0,[sqkv]
    ARGQ 8,[sk]
    ARGQ 0x10,[sv]
    ARGQ 0x18,[sq]
    ARGQ 0x20,[r14]
    ARGQ 0x28,[r14+8]
    WEIGHT 0x30,QN
    WEIGHT 0x38,KN
    ARGQ 0x40,[rope_va]
    ARGQ 0x48,[state_va]
    ARGD 0x50,[nhead]
    ARGD 0x54,[nkv]
    ARGD 0x58,[hdim]
    ARGD 0x5c,[rope_dim]
    ARGD 0x60,[epsilon]
    ARGD 0x64,__?float32?__(0.00390625) ; 1 / 256
    mov r8d,[nkv]
    add r8d,r8d
    add r8d,[nhead]
    LAUNCH k_qk_norm_rope_kv_half,r8d,[batch],1,L_WAIT
    call attention_slices
    test eax,eax
    jnz .in_two
    ARGQ 0,[sq]
    ARGQ 8,[r14]
    ARGQ 0x10,[r14+8]
    ARGQ 0x18,[sqkv]
    ARGQ 0x20,[snorm]
    ARGQ 0x28,[state_va]
    ARGD 0x30,[nhead]
    ARGD 0x34,[nkv]
    ARGD 0x38,[gqa_shift]
    ARGD 0x3c,__?float32?__(0.0625)     ; 1 / sqrt(256)
    LAUNCH k_attn_gate_256_half,[nhead],[batch],1,L_WAIT
    jmp .out
.in_two:
    push rax
    mov [args+0x38],eax                 ; slices
    mov r8d,eax
    ARGQ 0,[sq]
    ARGQ 8,[r14]
    ARGQ 0x10,[r14+8]
    ARGQ 0x18,[attn_parts]
    ARGQ 0x20,[state_va]
    ARGD 0x28,[nhead]
    ARGD 0x2c,[nkv]
    ARGD 0x30,__?float32?__(0.0625)
    ARGD 0x34,[batch]
    mov r10d,[batch]
    inc r10d
    shr r10d,1                          ; a block has two tokens
    LAUNCH k_attn_read,r8d,[nkv],r10d,L_WAIT
    pop rax
    mov [args+0x20],eax
    ARGQ 0,[attn_parts]
    ARGQ 8,[sqkv]
    ARGQ 0x10,[snorm]
    ARGD 0x18,[nhead]
    ARGD 0x1c,[batch]
    LAUNCH k_attn_join,[nhead],[batch],1,L_WAIT
.out:
    GEMV [r12+WO],[snorm],[sx],L_WAIT,1
    ret

; -> eax = blocks per kv head and two tokens for k_attn_read, or 0 where k_attn_gate_256_half is
; faster.
attention_slices:
    xor eax,eax
    cmp qword [gqa_shift],3
    jne .ret
    lea rcx,[slices_for-4]
.row:
    add rcx,4
    movzx eax,byte [rcx]
    cmp rax,[batch]
    jb .row
    mov eax,[attn_long]
    movzx eax,byte [rcx+rax+1]
.ret:
    ret

section .rodata
; Measured. SLICES up to this many tokens, slices when [attn_long] is 0, 1, 2
%macro SLICES 4
%if (%1+1)*%2 > ATTN_MOST || (%1+1)*%3 > ATTN_MOST || (%1+1)*%4 > ATTN_MOST
%error attn_parts is too small for this
%endif
    db %1,%2,%3,%4
%endmacro
slices_for:
    SLICES 1, 0,0,14
    SLICES 4, 0,7,14
    SLICES 8, 0,7,7
    SLICES 15, 0,4,4
    SLICES 31, 0,2,2
    SLICES CHUNK, 1,1,1
section .text

emit_moe:                               ; r12 = layer, r13 = its number
    WEIGHT 0,ROUTER
    ARGQ 8,[sx_norm]
    ARGQ 0x10,[sroute]
    ARGD 0x18,[experts]
    ARGD 0x1c,[dim]
    shl eax,2
    mov [args+0x20],eax
    WEIGHT 0x28,SROUTER
    ARGQ 0x30,[ssroute]
    mov r8d,[experts]
    inc r8d
    LAUNCH k_gemv_f32_4w,r8d,[batch],1,L_WAIT
    ARGQ 0,[sroute]
    ARGQ 8,[sids]
    ARGQ 0x10,[sprob]
    ARGD 0x18,[experts]
    ARGD 0x1c,[topk]
    ARGD 0x20,[expert_scale]
    LAUNCH k_moe_router_topk_256,[batch],1,1,L_WAIT
    ; To the CPU: x, ids and shares
    ARGQ 0,[sx_norm]
    ARGQ 8,[sids]
    ARGQ 0x10,[sprob]
    ARGQ 0x18,[host_x]
    ARGQ 0x20,[host_ids]
    ARGQ 0x28,[host_prob]
    mov eax,[dim]
    imul eax,[batch]
    mov [args+0x30],eax
    lea r8d,[rax+1023]
    shr r8d,10
    mov eax,[topk]
    imul eax,[batch]
    mov [args+0x34],eax
    lea eax,[r13+1]
    mov [pick_value],eax
    LAUNCH k_to_host,r8d,1,1,L_WAIT | L_PICK
    ; Meanwhile the experts in video memory and the shared one
    mov rbx,r13
    shl rbx,11
    add rbx,[expert_table_va]           ; 256 addresses per layer
    ARGQ 0,rbx
    ARGQ 8,[sx_norm]
    ARGQ 0x10,[sout]
    ARGQ 0x18,[sids]
    ARGD 0x20,[ffwidth]
    ARGD 0x24,[dim]
    mov rdi,[r12+EG]
    ARGD 0x28,[rdi+tensor.row]
    ARGD 0x2c,[topk]
    ARGD 0x30,[gate_bytes]              ; up comes after gate
    mov r8d,[ffwidth]
    add r8d,15
    shr r8d,4
    LAUNCH k_moe_gate_up_q4k,r8d,[topk],[batch],0
    GEMV [r12+SG],[sx_norm],[sgate],0
    GEMV [r12+SU],[sx_norm],[sup],0
    mov eax,[sharedwidth]
    mov rsi,[sup]
    mov rdx,[sgate]
    call emit_swiglu
    ARGQ 0,rbx
    ARGQ 8,[sout]
    ARGQ 0x10,[sx]
    ARGQ 0x18,[sids]
    ARGQ 0x20,[sprob]
    ARGD 0x28,[dim]
    ARGD 0x2c,[ffwidth]
    mov rdi,[r12+ED]
    ARGD 0x30,[rdi+tensor.row]
    ARGD 0x34,[topk]
    ARGD 0x38,1
    mov eax,[gate_bytes]                ; and down after up
    add eax,eax
    mov [args+0x3c],eax
    mov r8d,[dim]
    shr r8d,4
    mov r9d,[batch]
    mov r10d,1
    xor ecx,ecx
    lea rsi,[i_k_moe_down_q4k]
    lea rax,[i_k_moe_down_q6k]
    cmp dword [rdi+tensor.type],T_Q6K
    cmove rsi,rax
    call launch
    GEMV [r12+SD],[sup],[sx],L_WAIT,3,[ssroute]
    ; The CPU's sum
    mov r8,[pb_base]
    mov ecx,[pb_count]
    mov r9,[cpu_sem]
    lea r10d,[r13+1]
    PB_RELEASE_SEM SEM_ACQUIRE_GEQ
    mov [pb_count],ecx
    ARGQ 0,[sx]
    ARGQ 8,[host_sum]
    ARGQ 0x10,[sx]
    mov eax,[dim]
    imul eax,[batch]
    mov [args+0x18],eax
    lea r8d,[rax+511]
    shr r8d,9
    LAUNCH k_vec_add_128,r8d,1,1,L_WAIT
    ret

emit_head:                              ; rdi = one hidden vector -> [logits_own]
    push qword [batch]
    mov qword [batch],1
    mov rsi,[logits_own]
    call emit_logits
    pop qword [batch]
    ret

emit_logits:                            ; rdi = [batch] hidden vectors, rsi = their logits
    push rsi
    mov rsi,[final_norm]
    mov rdx,[snorm]
    call emit_norm
    pop rdx
    GEMV [lm_head],[snorm],rdx,L_WAIT
    ret

emit_argmax:                            ; rsi = logits after edi tokens -> [out_id], one each
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13d,edi
    xor ebx,ebx
    mov ecx,L_WAIT
.part:
    mov [args],r12
    mov eax,ebx
    shl eax,10
    add rax,[sgate]
    mov [args+8],rax
    ARGD 0x10,[vocab]
    LAUNCH k_argmax_fast_p1,128,1,1,ecx
    mov rax,[vocab]
    lea r12,[r12+rax*4]
    xor ecx,ecx
    inc ebx
    cmp ebx,r13d
    jb .part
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
    cmp ebx,r13d
    jb .best
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------- passes
; Ids at rsi and [batch] tokens from [position]: what the card reads
write_inputs:                           ; rsi = [batch] tokens. Every pass over the layers starts here
    call fit_lists
    mov rdi,[token_ids_va]
    mov ecx,[batch]
.id:
    lodsd
    cmp rax,[vocab]
    jae bad_vocab
    stosd
    dec ecx
    jnz .id
    mov rax,[position]
    mov rdi,[state_va]
    mov [rdi+4],eax
    add rax,[batch]
    cmp rax,[max_seq]
    ja .full
    cmp qword [draft_layers],0
    je .no_draft
    cmp qword [batch],1                 ; draft_inject writes its own
    je .no_draft
    lea rsi,[draft_freq]
    mov edx,128
    mov rdi,[draft_rope_va]
    call write_rope
.no_draft:
    lea rsi,[rope_freq]
    mov rdx,[rope_dim]
    mov rdi,[rope_va]
    jmp write_rope
.full:
    jmp decode_step_and_head.capacity

; The rotations of [batch] tokens from [position], cosines, then sines, per token:
; rsi = frequencies, rdx = dims, rdi = memory of the card
write_rope:
    push rdi
    mov r10,rsi
    xor r8d,r8d
    lea rdi,[rope_host]
    shr rdx,1
.token:
    mov rax,[position]
    add rax,r8
    cvtsi2ss xmm0,rax
    xor ecx,ecx
.angle:
    movss xmm1,[r10+rcx*4]
    mulss xmm1,xmm0
    movss [temp],xmm1
    fld dword [temp]
    fsincos
    fstp dword [rdi+rcx*4]
    lea r9,[rdi+rdx*4]
    fstp dword [r9+rcx*4]
    inc rcx
    cmp rcx,rdx
    jb .angle
    lea rdi,[rdi+rdx*8]
    inc r8
    cmp r8,[batch]
    jb .token
    lea rsi,[rope_host]
    mov rdx,rdi
    sub rdx,rsi
    pop rdi
    jmp stream_to_gpu

; decode_step_and_head(edi = token) -> eax = the most likely next one; [logits] has them all
decode_step_and_head:
    cmp qword [draft_layers],0
    jne draft_step
.plain:
    push rdi
    mov rsi,rsp
    mov qword [batch],1
    call write_inputs
    pop rdi
.run:                                   ; its inputs are there
    cmp qword [draft_layers],0
    je .no_draft
    call place_taps
.no_draft:
    call sys_clock_ns
    sub [decode_ns],rax
    mov rdi,[dec_pb]
    mov esi,[dec_count]
    call run_graph
    call sys_clock_ns
    add [decode_ns],rax
    inc qword [decode_steps]
    inc qword [position]
    mov rax,[sx]
    mov [head_in],rax
    mov rax,[logits_own]
    mov [logits],rax
    mov rax,[out_id]
    mov eax,[rax]
    ret
.capacity:
    lea rdi,[seq_err]
    jmp fatal

; forward(rsi = tokens, edx = how many, up to CHUNK)
forward:
    test edx,edx
    jz bad_shape
    cmp edx,CHUNK
    ja bad_shape
    cmp qword [draft_layers],0
    je .no_draft
    call draft_forward
    jc .ret                             ; the token was in the last pass already
.no_draft:
    mov [batch],rdx
    call write_inputs
    mov rdx,[batch]
    cmp rdx,[run_batch]                 ; the list depends on that and on [attn_long]
    je .same
    mov rdi,[run_pool]
    mov rsi,[run_pb]
    call begin_graph
    call emit_layers
    call end_graph
    mov [run_count],eax
    mov rdx,[batch]
    mov [run_batch],rdx
.same:
    mov rdi,[run_pb]
    mov esi,[run_count]
    call run_graph
    mov eax,1
    cmp rax,[batch]
    jne .no_taps
    mov [taps_waiting],eax
.no_taps:
    mov rax,[batch]
    add [position],rax
    dec rax
    imul rax,[dim]
    shl rax,2
    add rax,[sx]
    mov [head_in],rax
.ret:
    ret

; project_head: the logits after the last token of forward. flush_graph runs it.
project_head:
    mov qword [run_batch],0             ; this replaces the list of forward
    mov rdi,[run_pool]
    mov rsi,[run_pb]
    call begin_graph
    mov rax,[logits_own]
    mov [logits],rax
    mov rdi,[head_in]
    jmp emit_head
flush_graph:
    call end_graph
    mov rdi,[run_pb]
    mov esi,eax
    call submit_graph
    jmp wait_graph
greedy_head:                            ; -> eax = the most likely token
    call project_head
    mov rsi,[logits]
    mov edi,1
    call emit_argmax
    call flush_graph
    mov rax,[out_id]
    mov eax,[rax]
    ret

%include "cpu_rows.inc"
%include "experts.inc"
%include "draft.inc"

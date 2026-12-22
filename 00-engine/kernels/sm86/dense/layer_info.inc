; ----------------------------------------------------------------------------
; Internal helper: quant_class(edi = ggml_type) -> eax (0=Q8, 1=Q4K, 2=Q6K)
; ----------------------------------------------------------------------------
quant_class:
    xor     eax, eax
    cmp     edi, GGML_Q4_K
    je      .q4k
    cmp     edi, GGML_Q6_K
    je      .q6k
    ret
.q4k:
    mov     eax, QCLASS_Q4K
    ret
.q6k:
    mov     eax, QCLASS_Q6K
    ret

; ----------------------------------------------------------------------------
; Internal helper: load_layer_info(rdi = layer_idx)
; Populates li_* VRAM VAs, row strides, and quant classes for layer rdi.
; Preserves rbx, rbp, r12, r13, r14, r15.
; ----------------------------------------------------------------------------
load_layer_info:
    push    rbx
    push    rbp
    lea     rbx, [rel g_ctx]
    lea     rbp, [rel g_gmod]
    cmp     qword [rel gg_arch], 0
    je      .legacy

    imul    rsi, rdi, GG_LAYER_SLOTS * gt_size
    lea     rax, [rel gg_layer_tensors]
    add     rsi, rax
    mov     r8, [rbp + GMOD_VRAM_WEIGHTS]

%macro LI_LOAD_VEC 2
    mov     rax, [rsi + (%1)*gt_size + gt.dst]
    add     rax, r8
    mov     [rel %2], rax
%endmacro
%macro LI_LOAD_MAT 4
    mov     rax, [rsi + (%1)*gt_size + gt.dst]
    add     rax, r8
    mov     [rel %2], rax
    mov     eax, [rsi + (%1)*gt_size + gt.dst_stride]
    mov     [rel %3], eax
    mov     edi, [rsi + (%1)*gt_size + gt.type]
    call    quant_class
    mov     [rel %4], eax
%endmacro
    LI_LOAD_VEC GG_IN,   li_in_norm
    LI_LOAD_VEC GG_QN,   li_q_norm
    LI_LOAD_VEC GG_KN,   li_k_norm
    LI_LOAD_VEC GG_POST, li_post_norm
    LI_LOAD_MAT GG_Q,    li_w_q,    li_str_q,    li_qc_q
    LI_LOAD_MAT GG_K,    li_w_k,    li_str_k,    li_qc_k
    LI_LOAD_MAT GG_V,    li_w_v,    li_str_v,    li_qc_v
    LI_LOAD_MAT GG_O,    li_w_o,    li_str_o,    li_qc_o
    LI_LOAD_MAT GG_GATE, li_w_gate, li_str_gate, li_qc_gate
    LI_LOAD_MAT GG_UP,   li_w_up,   li_str_up,   li_qc_up
    LI_LOAD_MAT GG_DOWN, li_w_down, li_str_down, li_qc_down
    pop     rbp
    pop     rbx
    ret

.legacy:
    mov     rax, rdi
    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbp + GMOD_VRAM_LAYERS]

    mov     [rel li_in_norm], rax
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rel li_q_norm], rax
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rel li_k_norm], rax
    add     rax, rcx
    mov     [rel li_post_norm], rax
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; r8 = dim_stride = dim + (dim >> 4)
    mov     r8, [rbx + CTX_DIM]
    mov     rcx, r8
    shr     rcx, 4
    add     r8, rcx

    ALIGN64 rax
    mov     [rel li_w_q], rax
    mov     rcx, [rbx + CTX_Q_DIM]
    imul    rcx, r8
    add     rax, rcx
    ALIGN64 rax
    mov     [rel li_w_k], rax
    mov     rcx, [rbx + CTX_KV_DIM]
    imul    rcx, r8
    add     rax, rcx
    ALIGN64 rax
    mov     [rel li_w_v], rax
    add     rax, rcx

    ALIGN64 rax
    mov     [rel li_w_o], rax
    mov     r9, [rbx + CTX_Q_DIM]
    mov     rcx, r9
    shr     rcx, 4
    add     r9, rcx                     ; q_dim_stride
    mov     rcx, [rbx + CTX_DIM]
    imul    rcx, r9
    add     rax, rcx

    ALIGN64 rax
    mov     [rel li_w_gate], rax
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    imul    rcx, r8
    add     rax, rcx
    ALIGN64 rax
    mov     [rel li_w_up], rax
    add     rax, rcx

    ALIGN64 rax
    mov     [rel li_w_down], rax

    mov     [rel li_str_q], r8d
    mov     [rel li_str_k], r8d
    mov     [rel li_str_v], r8d
    mov     [rel li_str_o], r9d
    mov     [rel li_str_gate], r8d
    mov     [rel li_str_up], r8d
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    mov     rax, rcx
    shr     rax, 4
    add     rcx, rax
    mov     [rel li_str_down], ecx

    xor     eax, eax
    mov     [rel li_qc_q], eax
    mov     [rel li_qc_k], eax
    mov     [rel li_qc_v], eax
    mov     [rel li_qc_o], eax
    mov     [rel li_qc_gate], eax
    mov     [rel li_qc_up], eax
    mov     [rel li_qc_down], eax
    pop     rbp
    pop     rbx
    ret

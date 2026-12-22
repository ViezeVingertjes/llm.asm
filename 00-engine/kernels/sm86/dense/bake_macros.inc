; Parts of gpu_model_init that bake one launch each, shared by dense, sm70 and multi-arch

; RMSNorm with the weights at %1
%macro BAKE_LAYER_NORM 1
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm]
    mov     rdx, 1
    mov     rcx, 256
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_XB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x168], rax
    mov     rax, %1
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x17c], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x180], eax
    inc     qword [rsp + 168]
%endmacro

; Quantize %2 floats at %1 to Q8_1
%macro BAKE_QUANT_Q8_1 2
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_quant_q8_1_vec]
    mov     rdx, %2
    add     rdx, 255
    shr     rdx, 8
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x168], rax
    mov     rax, %1
    mov     [rdx + 0x170], rax
    mov     rax, %2
    mov     [rdx + 0x178], eax
    inc     qword [rsp + 168]
%endmacro

; The LM head (Q8_0 / Q4_K / Q6_K, tied or not) and the argmax: its first stage,
; and with %1 the second, baked by that function
%macro BAKE_HEAD_ARGMAX 0-1
    mov     eax, [rel out_stride]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     eax, [rel out_qc]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_LOGITS]
    mov     rdx, [rel output_va]
    mov     rcx, [rbp + GMOD_VA_XB]
    mov     r8d, [rbx + CTX_VOCAB_SIZE]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_decode_matvec
    inc     qword [rsp + 168]

    ; --- GPU Argmax Stage 1: k_argmax_p1 (64 blocks x 256 threads, LDG.E.128) ---
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_argmax_p1]
    mov     rdx, 64
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_LOGITS]
    mov     [rdx + 0x160], rax
    mov     rax,[argmax_scratch]
    mov     [rdx + 0x168], rax
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    mov     [rdx + 0x170], eax
    inc     qword [rsp + 168]
%if %0
    ; --- GPU Argmax Stage 2: k_argmax_p2 (1 warp, zero BAR.SYNC -> state[+8]) ---
    mov     rdi, [rsp + 168]
    call    %1
    inc     qword [rsp + 168]
%endif
%endmacro

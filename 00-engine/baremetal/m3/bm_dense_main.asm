; ============================================================================
; bm_dense_main.asm: the M3 engine blob's own code ([bm-engine]).
;
; The blob is the unmodified dense engine (kernels/sm86/dense with
; -DSASS_SM120 and shared/), linked position-independent with this file in
; place of main.asm:
;   - every raw `syscall` in the engine sources is a call to bm_linux_syscall
;     (m3/bm_syscall.mac), which serves the few Linux calls the engine makes
;     from the M3 image: open/fstat/mmap of the one model file (the GGUF
;     [bm-load] fetched into RAM), anonymous mmap/munmap (boot-services
;     pages), write (console/log, or the HTTP token stream), clock_gettime
;     (TSC) and exit_group (unwinds to the blob's caller);
;   - nvrm.o's GPU entry points are weakened at link time and defined here
;     on the image's GB20x engine HAL (m3_env.inc); nvrm's CPU-only QMD
;     builders (gpu_fill_qmd_base, gpu_qmd_to_v5) run verbatim.
;
; bm_dense_entry(rdi = m3 env) loads the model (gpu_model_init), then runs
; the q-bm/m3-ref.md self-test: prompt A (chat) and prompt B (raw), greedy,
; -n 32, printing the same "Prompt token IDs:" / "Gen token IDs:" lines as
; asm-llm-gpu --tokens. It stores bm_dense_generate (the net/http_openai.inc
; bm_http_generate contract) in the env. rax = 0, or the negative
; gpu_model_init error, or -1000 - code after an exit_group.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "nvrm_consts.inc"
%include "m3_env.inc"

%define SELFTEST_N 32
%define HTTP_PROMPT_CAP 16384
%define HTTP_DEFAULT_TOKENS 512

; net/http_openai.inc request / stats layouts
%define HREQ_MSGS_PTR 0
%define HREQ_MSG_COUNT 8
%define HREQ_MAX_TOKENS 16
%define HREQ_STREAM_CB 24
%define HREQ_CB_CTX 32
%define HTTP_MSG_ENTRY_SZ 24
%define HSTAT_PROMPT_TOKS 0
%define HSTAT_COMP_TOKS 8
%define HSTAT_TPS10 16
%define HSTAT_FINISH 24

extern g_ctx, g_gpu
extern gpu_model_init, gpu_forward, gpu_prefill_batch
extern gg_encode_prompt, gg_im_end, gg_arch
extern tok_write_stdout
extern sys_clock_ns
extern write_cstr, write_u64

global bm_dense_entry
global bm_linux_syscall
global gpu_init, gpu_alloc, gpu_submit_compute, gpu_submit_copy, gpu_wait_u64, gpu_dma_copy

section .rodata
k_model:    db "model.gguf",0
k_banner:   db "M3 blob: dense engine (SASS_SM120) on the GB20x engine HAL",10,0
k_load_ok:  db "M3 model loaded, ms ",0
k_load_err: db "M3 FAIL gpu_model_init err=",0
k_prompt_a: db "What is the capital of France?",0
k_prompt_b: db "The capital of France is",0
k_sel_a:    db "=== A chat",10,0
k_sel_b:    db "=== B raw",10,0
k_in_ids:   db "Prompt token IDs: ",0
k_out:      db "--- Output ---",10,0
k_gen_ids:  db 10,"Gen token IDs: ",0
k_dec:      db "decode tokens ",0
k_ms:       db " ms ",0
k_sp:       db " ",0
k_nl:       db 10,0
k_tok_err:  db "M3 FAIL tokenize",10,0
k_sys_bad:  db "M3 unhandled syscall ",0

section .data
align 8
env:        dq 0
exit_rsp:   dq 0
sink_cb:    dq 0
sink_ctx:   dq 0
sink_stop:  dq 0

section .bss
alignb 16
http_prompt: resb HTTP_PROMPT_CAP

section .text

; ---------------------------------------------------------------------------
; Entry points share one frame shape (six pushes), so exit_group can unwind
; to whichever is running.
%macro enter_blob 0
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [rel exit_rsp],rsp
%endmacro

bm_dense_entry:
    enter_blob
    mov [rel env],rdi
    lea rax,[rel bm_dense_generate]
    mov [rdi+M3E_GENERATE],rax
    mov edi,2
    lea rsi,[rel k_banner]
    call write_cstr

    call sys_clock_ns
    mov r14,rax
    lea rdi,[rel k_model]
    mov esi,2048                        ; asm-llm-gpu default --max-seq
    xor edx,edx
    call gpu_model_init
    test rax,rax
    js .load_fail
    call sys_clock_ns
    sub rax,r14
    xor edx,edx
    mov ecx,1000000
    div rcx
    mov rbx,rax
    mov edi,2
    lea rsi,[rel k_load_ok]
    call write_cstr
    mov edi,2
    mov rsi,rbx
    call write_u64
    mov edi,2
    lea rsi,[rel k_nl]
    call write_cstr

    mov edi,2
    lea rsi,[rel k_sel_a]
    call write_cstr
    lea rdi,[rel k_prompt_a]
    xor esi,esi
    call selftest
    test eax,eax
    jnz blob_out
    mov edi,2
    lea rsi,[rel k_sel_b]
    call write_cstr
    lea rdi,[rel k_prompt_b]
    mov esi,1
    call selftest
    jmp blob_out
.load_fail:
    mov rbx,rax
    mov edi,2
    lea rsi,[rel k_load_err]
    call write_cstr
    mov rsi,rbx
    neg rsi
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel k_nl]
    call write_cstr
    mov rax,rbx
blob_out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; selftest(rdi = prompt, esi = raw): main.asm's one-prompt path with -n 32
; --tokens, greedy, from KV position 0. eax = 0, or 1 when tokenizing failed.
selftest:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    lea rbx,[rel g_ctx]
    mov ecx,esi
    mov rsi,[rbx+CTX_BUF_PROMPT]
    mov rdx,[rbx+CTX_MAX_SEQ]
    xor r8d,r8d
    mov r9d,1                           ; kv_pos == 0
    call gg_encode_prompt
    test rax,rax
    jle .tok_fail
    mov r12,rax
    mov edi,2
    lea rsi,[rel k_in_ids]
    call write_cstr
    xor ebp,ebp
.in_ids:
    mov rax,[rbx+CTX_BUF_PROMPT]
    mov esi,[rax+rbp*4]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel k_sp]
    call write_cstr
    inc rbp
    cmp rbp,r12
    jb .in_ids
    mov edi,2
    lea rsi,[rel k_nl]
    call write_cstr
    mov edi,2
    lea rsi,[rel k_out]
    call write_cstr
    mov rdi,[rbx+CTX_BUF_PROMPT]
    mov rsi,r12
    call prefill
    mov r15d,eax
    mov r13,r12
    call sys_clock_ns
    mov r14,rax
    xor ebp,ebp
.dec:
    cmp rbp,SELFTEST_N
    jae .done
    cmp r13,[rbx+CTX_MAX_SEQ]
    jae .done
    call is_eos
    jnz .done
    mov rax,[rbx+CTX_BUF_GEN]
    mov [rax+rbp*4],r15d
    inc rbp
    mov edi,r15d
    call tok_write_stdout
    cmp rbp,SELFTEST_N
    jae .done
    cmp r13,[rbx+CTX_MAX_SEQ]
    jae .done
    mov edi,r15d
    mov rsi,r13
    mov edx,1
    call gpu_forward
    mov r15d,eax
    inc r13
    jmp .dec
.done:
    call sys_clock_ns
    sub r14,rax
    neg r14
    mov edi,2
    lea rsi,[rel k_gen_ids]
    call write_cstr
    xor r12d,r12d
.gen_ids:
    cmp r12,rbp
    jae .gen_done
    mov rax,[rbx+CTX_BUF_GEN]
    mov esi,[rax+r12*4]
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel k_sp]
    call write_cstr
    inc r12
    jmp .gen_ids
.gen_done:
    mov edi,2
    lea rsi,[rel k_nl]
    call write_cstr
    mov edi,2
    lea rsi,[rel k_dec]
    call write_cstr
    mov edi,2
    mov rsi,rbp
    call write_u64
    mov edi,2
    lea rsi,[rel k_ms]
    call write_cstr
    mov rax,r14
    xor edx,edx
    mov ecx,1000000
    div rcx
    mov rsi,rax
    mov edi,2
    call write_u64
    mov edi,2
    lea rsi,[rel k_nl]
    call write_cstr
    xor eax,eax
    jmp .out
.tok_fail:
    mov edi,2
    lea rsi,[rel k_tok_err]
    call write_cstr
    mov eax,1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; prefill(rdi = ids, rsi = n) -> eax = first generated token, as main.asm:
; batched (IMMA) from 2 tokens, else one forward with logits.
prefill:
    cmp rsi,2
    jb .one
    xor edx,edx
    mov ecx,1
    jmp gpu_prefill_batch
.one:
    mov edi,[rdi]
    xor esi,esi
    mov edx,1
    jmp gpu_forward

; is_eos(r15d = token, rbx = g_ctx): ZF clear when it ends the turn
; (main.asm DECODE_LOOP's checks, in its order).
is_eos:
    cmp qword [rel gg_arch],0
    je .model
    cmp r15d,[rel gg_im_end]
    je .yes
.model:
    cmp r15,[rbx+CTX_EOS_1]
    je .yes
    cmp r15,[rbx+CTX_EOS_2]
    je .yes
    xor eax,eax                         ; ZF set: not EOS
    ret
.yes:
    or eax,1                            ; ZF clear
    ret

; ---------------------------------------------------------------------------
; bm_dense_generate(rdi = request, rsi = stats): net/http_openai.inc's
; bm_http_generate. One stateless turn: the last user message through the
; chat template (no think), greedy from KV position 0, each token's bytes
; streamed through the request callback.
bm_dense_generate:
    enter_blob
    mov r12,rdi                         ; request
    mov r14,rsi                         ; stats
    xor eax,eax
    mov [r14+HSTAT_PROMPT_TOKS],rax
    mov [r14+HSTAT_COMP_TOKS],rax
    mov [r14+HSTAT_TPS10],rax
    mov [r14+HSTAT_FINISH],rax
    ; last user message -> http_prompt (NUL-terminated)
    xor esi,esi
    xor edx,edx
    mov rcx,[r12+HREQ_MSG_COUNT]
    mov rax,[r12+HREQ_MSGS_PTR]
.msg:
    test rcx,rcx
    jz .found
    cmp qword [rax],1
    jne .msg_next
    mov rsi,[rax+8]
    mov rdx,[rax+16]
.msg_next:
    add rax,HTTP_MSG_ENTRY_SZ
    dec rcx
    jmp .msg
.found:
    cmp rdx,HTTP_PROMPT_CAP - 1
    jbe .fits
    mov edx,HTTP_PROMPT_CAP - 1
.fits:
    lea rdi,[rel http_prompt]
    mov rcx,rdx
    rep movsb
    mov byte [rdi],0
    lea rbx,[rel g_ctx]
    lea rdi,[rel http_prompt]
    mov rsi,[rbx+CTX_BUF_PROMPT]
    mov rdx,[rbx+CTX_MAX_SEQ]
    xor ecx,ecx
    xor r8d,r8d
    mov r9d,1
    call gg_encode_prompt
    test rax,rax
    jle blob_out
    mov [r14+HSTAT_PROMPT_TOKS],rax
    mov r13,rax                         ; position
    mov rdi,[rbx+CTX_BUF_PROMPT]
    mov rsi,rax
    call prefill
    mov r15d,eax
    mov rbp,[r12+HREQ_MAX_TOKENS]
    test rbp,rbp
    jz .dflt
    cmp rbp,HTTP_DEFAULT_TOKENS * 4
    jbe .limit
.dflt:
    mov ebp,HTTP_DEFAULT_TOKENS
.limit:
    mov rax,[r12+HREQ_STREAM_CB]
    mov [rel sink_cb],rax
    mov rax,[r12+HREQ_CB_CTX]
    mov [rel sink_ctx],rax
    mov qword [rel sink_stop],0
    call sys_clock_ns
    push rax
    push rax
.tok:
    call is_eos
    jnz .stop
    cmp r13,[rbx+CTX_MAX_SEQ]
    jae .length
    mov edi,r15d
    call tok_write_stdout
    cmp qword [rel sink_stop],0
    je .tok_cnt
    cmp qword [rel sink_stop],2         ; stop sequence matched: count token and stop
    jne .abort
    inc qword [r14+HSTAT_COMP_TOKS]
    jmp .stop
.tok_cnt:
    inc qword [r14+HSTAT_COMP_TOKS]
    cmp [r14+HSTAT_COMP_TOKS],rbp
    jae .length
    mov edi,r15d
    mov rsi,r13
    mov edx,1
    call gpu_forward
    mov r15d,eax
    inc r13
    jmp .tok
.abort:
    mov qword [r14+HSTAT_FINISH],2
    jmp .rate
.length:
    mov qword [r14+HSTAT_FINISH],1
    jmp .rate
.stop:
    mov qword [r14+HSTAT_FINISH],0
.rate:
    xor eax,eax
    mov [rel sink_cb],rax
    call sys_clock_ns
    pop rcx
    pop rcx
    sub rax,rcx
    jz .done
    mov rcx,rax
    mov rax,[r14+HSTAT_COMP_TOKS]
    mov rdx,10000000000                 ; tokens * 10 * 1e9 / ns
    mul rdx
    div rcx
    mov [r14+HSTAT_TPS10],rax
.done:
    xor eax,eax
    jmp blob_out

%include "bm_host.inc"

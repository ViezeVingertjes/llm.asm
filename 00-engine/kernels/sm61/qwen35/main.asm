; Qwen3.5 / Qwen3.5-MoE on a GTX 1080 Ti, under Linux with NVIDIA's driver.
bits 64
default rel
%include "nvrm_consts.inc"
%include "nvrm_consts_sm61.inc"
%include "nvrm_defs.inc"
%include "pb_sm61.inc"
extern gpu_init,gpu_alloc,gpu_fill_qmd_base,gpu_submit_compute,gpu_submit_copy,gpu_wait_u64,gpu_dma_copy,g_gpu,rm_control
extern sys_openat_ro,sys_close,sys_fstat,sys_mmap_file,sys_mmap_anon,sys_write_all
extern write_f64_2dp,parse_f32,exp_f64
extern sys_write_str,sys_print_u64,str_eq,str_len,parse_u64,sys_clock_ns

; What a worker does when there has been nothing to do for a while: sleep 50 us
%macro SPIN_IDLE 2
    mov eax,35
    lea rdi,[idle_time]
    xor esi,esi
    syscall
%endmacro

%include "gguf_qwen35.asm"
%include "graph.asm"
%include "host_tokenizer.asm"
%include "host_chat.asm"
%include "host_sampling.asm"

section .rodata
align 8
idle_time: dq 0,50000
usage: db 'qwen35 -m MODEL [--gpu N] [-p TEXT | --chat | --token ID | --input-ids FILE] [-n COUNT]',10
    db '  [--raw] [--no-think] [--tokens] [--max-seq N] [--prefill-chunk N] [--threads N]',10
    db '  [--expert-places N] [--draft FILE] [--temp T] [--top-k K] [--top-p P] [--seed N] [--repeat-penalty R]',10
    db '  [--inspect | --tokenize | --detokenize | --dump-logits | --bench] [--stats]',10,0
temp_opt: db '--temp',0
topk_opt: db '--top-k',0
topp_opt: db '--top-p',0
seed_opt: db '--seed',0
repeat_opt: db '--repeat-penalty',0
m_opt: db '-m',0
model_opt: db '--model',0
gpu_opt: db '--gpu',0
inspect_opt: db '--inspect',0
token_opt: db '--token',0
chunk_opt: db '--prefill-chunk',0
threads_opt: db '--threads',0
places_opt: db '--expert-places',0
draft_opt: db '--draft',0
max_opt: db '--max-seq',0
count_opt: db '-n',0
chat_opt: db '--chat',0
raw_opt: db '--raw',0
prompt_opt: db '-p',0
nothink_opt: db '--no-think',0
detok_opt: db '--detokenize',0
tokenize_opt: db '--tokenize',0
input_ids_opt: db '--input-ids',0
dump_opt: db '--dump-logits',0
bench_opt: db '--bench',0
ids_opt: db '--tokens',0
stats_opt: db '--stats',0
tensor_msg: db 'tensor count = ',0
places_msg: db 'experts per layer in video memory = ',0
picks_msg: db ', picks = ',0
misses_msg: db ', computed by the CPU = ',0
uploads_msg: db ', replaced = ',0
decode_msg: db ', decode = ',0
steps_msg: db ' ns for tokens: ',0
drafts_msg: db ', drafts = ',0
checks_msg: db ', passes with guesses = ',0
%ifdef ENGINE_TIMES
times_msg: db ' cycles',0
%endif
thread_err: db 'Cannot start a thread',10,0
newline: db 10,0
section .bss
alignb 8
model_path: resq 1
draft_path: resq 1
gen_count: resq 1
first_id: resd 1
device: resd 1
inspect: resb 1
token_mode: resb 1
show_stats: resb 1
alignb 8
mtp_draft_acc: resq 1                   ; host_chat.asm prints them when mtp_ready is set
mtp_draft_rounds: resq 1

section .text
global _start
_start:
    mov qword [max_seq],4096
    mov qword [gen_count],32
    mov qword [prefill_limit],CHUNK
    mov qword [worker_count],10
    mov qword [prompt_text],prompt_default
    pop r15
    dec r15
    lea r14,[rsp+8]
.options:
    test r15,r15
    jz .run
    mov r13,[r14]
    add r14,8
    dec r15
%macro OPTION 2
    mov rdi,r13
    lea rsi,[%1]
    call str_eq
    test eax,eax
    jnz %2
%endmacro
    OPTION temp_opt,.temp
    OPTION topk_opt,.topk
    OPTION topp_opt,.topp
    OPTION seed_opt,.seed
    OPTION repeat_opt,.penalty
    OPTION m_opt,.model
    OPTION model_opt,.model
    OPTION gpu_opt,.gpu
    OPTION inspect_opt,.inspect
    OPTION token_opt,.token
    OPTION max_opt,.max
    OPTION chunk_opt,.chunk
    OPTION threads_opt,.threads
    OPTION places_opt,.places
    OPTION draft_opt,.draft
    OPTION count_opt,.count
    OPTION prompt_opt,.prompt
    OPTION chat_opt,.chat
    OPTION raw_opt,.raw
    OPTION nothink_opt,.nothink
    OPTION tokenize_opt,.tokenize
    OPTION detok_opt,.detokenize
    OPTION ids_opt,.ids
    OPTION stats_opt,.stats
    OPTION bench_opt,.bench
    OPTION dump_opt,.dump
    OPTION input_ids_opt,.input_ids
    jmp usage_error
.temp:
    call sampling_decimal
    movss [temperature],xmm0
    jmp .options
.topk:
    call next_option
    call number
    mov [sample_k],eax
    jmp .options
.topp:
    call sampling_decimal
    ucomiss xmm0,[one]
    ja usage_error
    movss [sample_p],xmm0
    jmp .options
.penalty:
    call sampling_decimal
    movd eax,xmm0
    test eax,eax
    jz usage_error
    movss [repeat_penalty],xmm0
    jmp .options
.seed:
    call next_option
    mov r8d,0xffffffff
    call number_limited
    inc rax
    mov [rng_state],rax
    jmp .options
.input_ids:
    call next_option
    mov [ids_file],rdi
    jmp .options
.dump:
    mov byte [dump_mode],1
    jmp .options
.bench:
    mov byte [bench_mode],1
    jmp .options
.stats:
    mov byte [show_stats],1
    jmp .options
.prompt:
    call next_option
    mov [prompt_text],rdi
    jmp .options
.chat:
    mov byte [chat_mode],1
    jmp .options
.raw:
    mov byte [raw_mode],1
    jmp .options
.nothink:
    mov byte [no_think],1
    jmp .options
.detokenize:
    mov byte [encode_mode],2
    jmp .options
.tokenize:
    mov byte [encode_mode],1
    jmp .options
.ids:
    mov byte [show_ids],1
    jmp .options
.token:
    call next_option
    call number
    mov [first_id],eax
    mov byte [token_mode],1
    jmp .options
.chunk:
    call next_option
    call number
    test eax,eax
    jz usage_error
    cmp eax,CHUNK
    ja usage_error
    mov [prefill_limit],rax
    jmp .options
.threads:                               ; that compute, the main one included
    call next_option
    call number
    dec eax
    js usage_error
    cmp eax,MAX_WORKERS
    ja usage_error
    mov [worker_count],rax
    jmp .options
.places:
    call next_option
    call number
    mov [place_limit],rax
    jmp .options
.draft:
    call next_option
    mov [draft_path],rdi
    jmp .options
.max:
    call next_option
    call number
    mov [max_seq],rax
    jmp .options
.count:
    call next_option
    call number
    mov [gen_count],rax
    jmp .options
.model:
    call next_option
    mov [model_path],rdi
    jmp .options
.gpu:
    call next_option
    call number
    mov [device],eax
    jmp .options
.inspect:
    mov byte [inspect],1
    jmp .options
.run:
    mov rdi,[model_path]
    test rdi,rdi
    jz usage_error
    mov rdi,[draft_path]
    test rdi,rdi
    jz .no_draft
    call draft_open
.no_draft:
    mov rdi,[model_path]
    call gg_open
    cmp byte [inspect],1
    jne .configure
    call graph_init
    lea rdi,[tensor_msg]
    call sys_write_str
    mov rdi,[tensor_count]
    call sys_print_u64
    lea rdi,[newline]
    call sys_write_str
    jmp success
.configure:
    cmp byte [encode_mode],0
    je .inference
    call tokenizer_init
    cmp byte [encode_mode],2
    je detokenize_only
    jmp tokenize_only
.inference:
    call graph_init
    call tokenizer_init
    mov edi,[device]
    call device_init
    call init_sampling
    call graph_alloc
    cmp byte [dump_mode],1
    je dump_logits
    cmp byte [bench_mode],1
    je benchmark
    cmp byte [chat_mode],1
    je chat_loop
    cmp byte [token_mode],1
    je .numbers
    call run_turn
    jmp success
.numbers:
    cmp dword [temperature],0
    jne sample_numbers
    mov r15,[gen_count]
.generate:
    test r15,r15
    jz success
    mov edi,[first_id]
    call decode_step_and_head
    mov [first_id],eax
    mov edi,eax
    call sys_print_u64
    lea rdi,[newline]
    call sys_write_str
    dec r15
    jmp .generate
success:
    cmp byte [show_stats],0
    je .quit
%macro STAT 2
    lea rdi,[%1]
    call sys_write_str
    mov rdi,[%2]
    call sys_print_u64
%endmacro
    STAT places_msg,expert_places
    STAT picks_msg,stat_picks
    STAT misses_msg,stat_misses
    STAT uploads_msg,stat_uploads
    STAT decode_msg,decode_ns
    STAT steps_msg,decode_steps
    STAT drafts_msg,stat_drafts
    STAT checks_msg,stat_checks
%ifdef ENGINE_TIMES
    STAT times_msg,time_picks
    STAT times_msg,time_prepare
    STAT times_msg,time_compute
    STAT times_msg,time_tend
%endif
    lea rdi,[newline]
    call sys_write_str
.quit:
    xor edi,edi
    mov eax,231
    syscall
next_option:
    test r15,r15
    jz usage_error
    mov rdi,[r14]
    add r14,8
    dec r15
    ret
number:
    mov r8d,0x7fffffff
number_limited:
    xor eax,eax
    cmp byte [rdi],0
    je usage_error
.digit:
    movzx ecx,byte [rdi]
    test ecx,ecx
    jz .done
    sub ecx,'0'
    cmp ecx,9
    ja usage_error
    imul rax,rax,10
    add rax,rcx
    cmp rax,r8
    ja usage_error
    inc rdi
    jmp .digit
.done:
    ret
usage_error:
    lea rdi,[usage]
fatal:
    call sys_write_str
    mov edi,1
    mov eax,231
    syscall

; workers_start(rdi = function, esi = n): threads that call function(edi = 0 .. n-1)
workers_start:
    push rbx
    push rbp
    push r12
    mov rbx,rdi
    mov ebp,esi
.next:
    dec ebp
    js .done
    mov edi,0x10000                     ; its stack
    call sys_mmap_anon
    cmp rax,-4096
    ja .failed
    lea rsi,[rax+0x10000-16]
    mov [rsi],rbp
    mov edi,CLONE_THREAD_FLAGS
    xor edx,edx
    xor r10d,r10d
    xor r8d,r8d
    mov eax,SYS_clone
    syscall
    test rax,rax
    js .failed
    jnz .next
    mov rdi,[rsp]
    call rbx
    ud2
.done:
    pop r12
    pop rbp
    pop rbx
    ret
.failed:
    lea rdi,[thread_err]
    jmp fatal


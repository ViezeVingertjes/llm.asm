; Host test for the sampler's gate (kernels/sm86/qwen35-moe/host_sampling.asm,
; sample_gate): the hook JSON mode uses to rule tokens out. Runs the real
; sample_logits on 8 made-up logits. Exit code 0 = pass, else the failing case.
bits 64
default rel
global _start
extern exp_f64

section .text
%include "host_sampling.asm"

; What host_sampling.asm expects from the engine around it
gpu_dma_copy:
    ret
gpu_alloc:                              ; no system memory buffer: sample_logits falls back to [stage]
    xor eax,eax
    ret
next_option:
parse_f32:
usage_error:
sys_print_u64:
sys_write_str:
success:
decode_step_and_head:
.capacity:
    mov edi,99
    jmp exit

; The gate under test: refuse the token ids set in gate_mask. Like the real one it
; keeps every register but rax.
test_gate:
    bt dword [gate_mask],eax
    setnc al
    movzx eax,al
    ret

test_gate_all:
    mov eax,1
    ret

%macro CASE 4-5 0                       ; number, top-k, refused ids (bit mask), expected id
    mov dword [sample_k],%2
    mov dword [gate_mask],%3
    lea rax,[test_gate]
%if %5
    xor eax,eax                         ; no gate installed
%endif
    mov [sample_gate],rax
    call sample_logits
    mov edi,%1
    cmp eax,%4
    jne exit
%endmacro

%macro DRAWS 4                          ; number, top-k, refused ids, the ids expected (bit mask)
    mov dword [sample_k],%2
    mov dword [gate_mask],%3
    xor ebx,ebx                         ; ids seen
    mov ebp,400
%%draw:
    call sample_logits
    bts ebx,eax
    dec ebp
    jnz %%draw
    mov edi,%1
    cmp ebx,%4
    jne exit
%endmacro

_start:
    mov qword [rng_state],0x1234567
    mov dword [temperature],__?float32?__(1.0)
    mov dword [sample_p],__?float32?__(1.0)
    lea rax,[test_logits]
    mov [stage],rax
    mov qword [vocab],8
    ; by likelihood: 3, 5, 1, 7, 2, 4, 0, 6
    CASE 1,1,0,3,1                      ; no gate: the most likely
    CASE 2,1,0,3                        ; a gate that refuses nothing
    CASE 3,1,1<<3,5                     ; the most likely refused: the next
    CASE 4,1,(1<<3)|(1<<5)|(1<<1),7
    CASE 5,4,0xff ^ (1<<6),6            ; fewer than k pass: the one that does
    CASE 6,4,0xff,6                     ; none pass: the last one asked about, no crash
    CASE 7,8,0xff ^ (1<<4),4            ; k = the whole vocabulary
    ; Equal logits (ties go to the lower id): every allowed token in the top k turns up,
    ; and nothing else does.
    lea rax,[flat_logits]
    mov [stage],rax
    DRAWS 8,3,0,0b00000111
    DRAWS 9,3,1<<1,0b00001101
    DRAWS 10,3,0b00111111,0b11000000    ; only two pass
    mov qword [sample_gate],0
    DRAWS 11,3,0xff,0b00000111          ; gate removed: the mask means nothing
    ; Without a gate a small top-k takes another way: same tokens as with one that
    ; refuses nothing. The logits are few different values, so many are equal.
    lea rax,[many_logits]
    mov [stage],rax
    mov qword [vocab],MANY
    mov dword [gate_mask],0
    mov r15,0x9e3779b97f4a7c15
    mov ebp,10000
.same:
    imul r15,[lcg]
    inc r15
    mov rdx,r15
    shr rdx,58
    cvtsi2ss xmm0,edx
    xor eax,eax
    cmp ebp,8000                        ; later on, few logits are above 0
    setb al
    lea rcx,[many_offset]
    subss xmm0,[rcx+rax*4]
    mulss xmm0,[many_scale]             ; below 1 the order of negative bits matters
    mov rax,r15
    shr rax,40
    and eax,MANY-1
    lea rcx,[many_logits]
    movss [rcx+rax*4],xmm0
    mov rax,r15
    shr rax,33
    and eax,63
    inc eax
    mov [sample_k],eax
    mov r14,[rng_state]
    mov qword [sample_gate],0
    call sample_logits
    mov ebx,eax
    mov [rng_state],r14
    lea rax,[test_gate_all]
    mov [sample_gate],rax
    call sample_logits
    mov edi,12
    cmp eax,ebx
    jne exit
    dec ebp
    jnz .same
    xor edi,edi
exit:
    mov eax,60
    syscall

section .data
align 64
test_logits: dd 1.0, 5.0, 3.0, 9.0, 2.0, 8.0, 0.0, 4.0
             times 8 dd 0
flat_logits: times 16 dd 0
MANY         equ 1024
align 64
many_logits: times MANY dd 0
lcg:         dq 6364136223846793005
many_offset: dd 32.0, 62.0
many_scale:  dd 0.015625
gate_mask:   dd 0
newline:     db 10,0

section .bss
stage:     resq 1
logits:    resq 1
vocab:     resq 1
position:  resq 1
max_seq:   resq 1
gen_count: resq 1
first_id:  resd 1

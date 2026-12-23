; Frame of the stage programs: start, texts, and one last line PASS or FAIL. No libc.
; A program defines STAGE and the label stage (edi = card number), and ends with jmp pass or a jump to a fail_ label.

bits 64
default rel

%include "nvrm_consts.inc"
%include "nvrm_consts_sm61.inc"
%include "nvrm_defs.inc"
%include "pb_sm61.inc"

extern g_gpu, g_last_call, g_last_args, g_last_errno, g_gpu_rc, g_ce_caps
extern gpu_open, gpu_open_compute, gpu_start_compute, gpu_open_copy
extern gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_fill_qmd_base, gpu_dma_copy
extern rm_control
extern sys_write_str, sys_print_u64

%macro SAY 1+
    [section .rodata]
%%text: db %1, 0
    __SECT__
    lea     rdi, [rel %%text]
    call    sys_write_str
%endmacro

; A driver call that returns a negative value on failure
%macro MUST 1
    call    %1
    test    rax, rax
    js      fail_call
%endmacro

; NAMED number, text: one row of a table of names
%macro NAMED 2+
    dd      %1
    [section .rodata.names]
%%text: db %2, 0
    __SECT__
    dd      %%text - names_base
%endmacro

section .rodata.names
names_base:

section .rodata
ioctl_names:
    NAMED IOCTL_NV_CARD_INFO, "CARD_INFO"
    NAMED IOCTL_NV_REGISTER_FD, "REGISTER_FD"
    NAMED IOCTL_NV_RM_CONTROL, "RM_CONTROL"
    NAMED IOCTL_NV_RM_ALLOC, "RM_ALLOC"
    NAMED IOCTL_NV_RM_MAP_MEMORY, "RM_MAP_MEMORY (into this program)"
    NAMED IOCTL_NV_RM_MAP_MEMORY_DMA, "RM_MAP_MEMORY_DMA (into the card's address space)"
    dq 0
code_names:
    NAMED NV01_ROOT_CLIENT, "NV01_ROOT_CLIENT"
    NAMED NV01_DEVICE_0, "NV01_DEVICE_0"
    NAMED NV20_SUBDEVICE_0, "NV20_SUBDEVICE_0"
    NAMED NV01_MEMORY_VIRTUAL, "NV01_MEMORY_VIRTUAL"
    NAMED NV01_MEMORY_LOCAL_USER, "NV01_MEMORY_LOCAL_USER"
    NAMED NV01_MEMORY_SYSTEM, "NV01_MEMORY_SYSTEM"
    NAMED PASCAL_CHANNEL_GPFIFO_A, "PASCAL_CHANNEL_GPFIFO_A"
    NAMED PASCAL_COMPUTE_B, "PASCAL_COMPUTE_B"
    NAMED PASCAL_DMA_COPY_B, "PASCAL_DMA_COPY_B"
    NAMED NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, "GPU_GET_ID_INFO_V2"
    NAMED NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2, "GPU_GET_CLASSLIST_V2"
    NAMED NV2080_CTRL_CMD_GPU_GET_NAME_STRING, "GPU_GET_NAME_STRING"
    NAMED NV2080_CTRL_CMD_FB_GET_INFO_V2, "FB_GET_INFO_V2"
    NAMED NV2080_CTRL_CMD_CE_GET_CAPS_V2, "CE_GET_CAPS_V2"
    NAMED NV2080_CTRL_CMD_PERF_BOOST, "PERF_BOOST"
    NAMED NVA06F_CTRL_CMD_BIND, "BIND (channel to engine)"
    NAMED NVA06F_CTRL_CMD_GPFIFO_SCHEDULE, "GPFIFO_SCHEDULE"
    dq 0

section .text
global _start
_start:
    xor     edi, edi
    cmp     qword [rsp], 2
    jb      stage
    mov     rsi, [rsp + 16]
    movzx   edi, byte [rsi]
    sub     edi, '0'
    cmp     edi, 9
    ja      .usage
    cmp     byte [rsi + 1], 0
    je      stage
.usage:
    SAY     "usage: the number of the card, 0 to 9, in PCI order", 10
    mov     edi, 2
    jmp     exit

pass:
    SAY     "PASS ", STAGE, 10
    xor     edi, edi
exit:
    mov     eax, SYS_exit_group
    syscall

; A driver call failed: rax = its negative result
fail_call:
    mov     rbx, rax
    SAY     "FAIL ", STAGE, ": "
    cmp     rbx, GPU_ERR_CHANNEL
    je      .channel
    cmp     rbx, GPU_ERR_TIMEOUT
    je      .timeout
    cmp     rbx, GPU_ERR_QMD
    je      .qmd
    cmp     rbx, -7
    je      .no_card
    cmp     rbx, -25
    je      .no_copy_engine
.call:
    mov     ebx, [rel g_last_call]
    cmp     ebx, CALL_open
    je      .open
    cmp     ebx, CALL_mmap
    je      .mmap
    SAY     "ioctl "
    mov     edi, ebx
    lea     rsi, [rel ioctl_names]
    call    say_name
    cmp     ebx, IOCTL_NV_RM_ALLOC
    je      .class
    cmp     ebx, IOCTL_NV_RM_CONTROL
    jne     .codes
    SAY     " command "
    mov     edi, [rel g_last_args]
    jmp     .code
.class:
    SAY     " class "
    mov     edi, [rel g_last_args + 4]
.code:
    call    say_code
.codes:
    SAY     ": status "
    mov     edi, [rel g_gpu + GPU_LAST_ERR]
    call    say_hex
    jmp     .errno
.open:
    SAY     "open "
    mov     rdi, [rel g_last_args]
    call    sys_write_str
    jmp     .errno_colon
.mmap:
    SAY     "mmap of the card's memory"
.errno_colon:
    SAY     ":"
.errno:
    SAY     " errno "
    mov     edi, [rel g_last_errno]
    neg     edi
    call    sys_print_u64
    jmp     end_fail
.channel:
    SAY     "the driver stopped the channel, reason "
    mov     edi, [rel g_gpu_rc]
    call    sys_print_u64
    SAY     " (13 shader or method exception, 31 bad address, 32 bad pushbuffer, 69 bad class; nverror.h)"
    jmp     end_fail
.timeout:
    SAY     "no answer from the card in 8 seconds, and no error from the driver"
    jmp     end_fail
.qmd:
    SAY     "the driver refused the shader's address or shared memory size"
    jmp     end_fail
.no_copy_engine:
    xor     ebx, ebx
    xor     r12d, r12d                  ; engines that answered
.engine:
    lea     rax, [rel g_ce_caps]
    movzx   r13d, word [rax + rbx*2]
    test    r13d, r13d
    jz      .next_engine
    test    r12d, r12d
    jnz     .listed
    SAY     "every copy engine shares the graphics runlist; first capability byte (bit 0: shared):"
.listed:
    inc     r12d
    SAY     " COPY"
    mov     edi, ebx
    call    sys_print_u64
    SAY     "="
    movzx   edi, r13b
    call    say_hex
.next_engine:
    inc     ebx
    cmp     ebx, COPY_ENGINES
    jb      .engine
    test    r12d, r12d
    jnz     end_fail
    jmp     .call                       ; none answered: the last query says why
.no_card:
    SAY     "no NVIDIA card with this number"
end_fail:
    SAY     10
    mov     edi, 1
    jmp     exit

; fail_text "why": the calls worked, the result is wrong
%macro FAIL_TEXT 1+
    SAY     "FAIL ", STAGE, ": ", %1
    jmp     end_fail
%endmacro

; say_hex(edi)
say_hex:
    sub     rsp, 24
    lea     rsi, [rsp + 23]
    mov     byte [rsi], 0
.digit:
    mov     eax, edi
    and     eax, 15
    cmp     eax, 10
    sbb     ecx, ecx
    and     ecx, '0' - 'a' + 10
    lea     eax, [rax + rcx + 'a' - 10]
    dec     rsi
    mov     [rsi], al
    shr     edi, 4
    jnz     .digit
    sub     rsi, 2
    mov     word [rsi], '0x'
    mov     rdi, rsi
    call    sys_write_str
    add     rsp, 24
    ret

; say_name(edi = number, rsi = table): the name; carry set if the number is not in it, then nothing is written
say_name:
    mov     eax, [rsi]
    cmp     eax, edi
    je      .found
    add     rsi, 8
    test    eax, eax
    jnz     say_name
    stc
    ret
.found:
    mov     eax, [rsi + 4]
    lea     rdi, [rel names_base]
    add     rdi, rax
    call    sys_write_str
    clc
    ret

; say_code(edi): number and name of a class or a control command
say_code:
    push    rdi
    call    say_hex
    SAY     " "
    pop     rdi
    lea     rsi, [rel code_names]
    jmp     say_name

; control(edi = object, esi = command, rdx = parameters, ecx = size); fails the stage itself
control:
    call    rm_control
    test    eax, eax
    jnz     .fail
    ret
.fail:
    mov     rax, -1
    jmp     fail_call

; must_alloc(rdi = size, rsi = flags) -> rax = address
must_alloc:
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    ret
.fail:
    dec     rax
    jmp     fail_call

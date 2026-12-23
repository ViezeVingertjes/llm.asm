; Stage 1: client, device and subdevice; name and memory of the card; the three Pascal classes
%define STAGE "1 card"
%include "stage.inc"

section .bss
alignb 8
params: resb 2048

section .rodata
wanted: dd PASCAL_CHANNEL_GPFIFO_A, PASCAL_COMPUTE_B, PASCAL_DMA_COPY_B, 0

section .text
stage:
    MUST    gpu_open

    mov     edi, [rel g_gpu + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_GPU_GET_NAME_STRING
    lea     rdx, [rel params]
    mov     ecx, CTRL_NAME_SIZE
    call    control
    SAY     "  card: "
    lea     rdi, [rel params + CTRL_NAME_TEXT]
    call    sys_write_str

    mov     dword [rel params + CTRL_FBINFO_COUNT], 2
    mov     dword [rel params + CTRL_FBINFO_LIST], FBINFO_TOTAL_RAM
    mov     dword [rel params + CTRL_FBINFO_LIST + 8], FBINFO_HEAP_FREE
    mov     edi, [rel g_gpu + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_FB_GET_INFO_V2
    lea     rdx, [rel params]
    mov     ecx, CTRL_FBINFO_SIZE
    call    control
    SAY     ", memory: "
    mov     edi, [rel params + CTRL_FBINFO_LIST + 4]
    shr     edi, 10
    call    sys_print_u64
    SAY     " MiB, free: "
    mov     edi, [rel params + CTRL_FBINFO_LIST + 12]
    shr     edi, 10
    call    sys_print_u64
    SAY     " MiB", 10

    mov     edi, [rel g_gpu + GPU_HDEVICE]
    mov     esi, NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2
    lea     rdx, [rel params]
    mov     ecx, CTRL_CLASSLIST_SIZE
    call    control
    lea     rbx, [rel wanted]
.class:
    mov     eax, [rbx]
    test    eax, eax
    jz      pass
    lea     rdi, [rel params + CTRL_CLASSLIST_LIST]
    mov     ecx, [rel params + CTRL_CLASSLIST_COUNT]
    add     rbx, 4
    jecxz   .missing
    repne   scasd
    je      .class
.missing:
    SAY     "FAIL ", STAGE, ": this card has no class "
    mov     edi, [rbx - 4]
    call    say_code
    jmp     end_fail

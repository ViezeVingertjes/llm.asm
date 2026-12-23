; ============================================================================
; nv_data.inc - Texts and tables of nv_host.inc, and NVIDIA's core
; ============================================================================
NV_TEXT         equ 1024
NV_KEPT         equ 4096                ; a power of 2
k_nv_null:      db '(null)',0
k_nv_process:   db 'llm.asm',0
k_nv_newline:   db 10,0
; For nv_say
k_nv_xid:       db `NVIDIA: error of the GPU, Xid %u: `,0
k_nv_bug:       db `NVIDIA: bug check %#x %s\n`,0
k_nv_stub:      db `NVIDIA: stub %s\n`,0
k_nv_no_memory: db `NVIDIA: out of memory\n`,0
k_nv_again:     db `The engine can start only once: type reboot\r\n`,0
k_nv_name:      db `%s\n`,0
k_nv_no_bar:    db `NVIDIA: the firmware gave BAR %u no address\n`,0
k_nv_no_length: db `NVIDIA: the firmware does not tell the length of BAR %u, it has %u MiB\n`,0
k_nv_screen:    db `NVIDIA: the screen waits until the card is shut down: its memory is at an unknown place\n`,0
k_nv_listed:    db `NVIDIA: in the list=%u\n`,0
k_nv_supported: db `NVIDIA: rm_is_supported_device=%#x\n`,0
k_nv_vector:    db `NVIDIA: vector=%#x\n`,0
k_nv_private:   db `NVIDIA: rm_init_private_state=%u\n`,0
k_nv_locks:     db `NVIDIA: rm_init_event_locks=%u\n`,0
k_nv_starting:  db `NVIDIA: starting the card. If nothing follows within a minute, it hangs\n`,0
k_nv_adapter:   db `NVIDIA: rm_init_adapter=%u\n`,0
k_nv_passed:    db `NVIDIA: programs passed=%u of %u\n`,0
k_nv_stopping:  db `NVIDIA: stopping the card. If nothing follows within a minute, it hangs\n`,0
k_nv_closed:    db `NVIDIA: the card is shut down\n`,0

k_nv_no_place:  db `NVIDIA: cannot map the driver\r\n`,0
k_nv_no_threads: db `NVIDIA: another CPU runs threads, or one crashed\r\n`,0
k_nv_altstack:  db 'NVIDIA: altstack=',0
k_nv_init:      db ' init=',0
k_nv_blocks:    db ' blocks=',0
k_nv_pages:     db ' pages=',0
k_nv_found:     db 'GPU: ', GPU_CARD, ' (', GPU_CHIP, ') at ',0
k_nv_hint:      db `GPU: the command nvidia starts it\r\n`,0

align 8,db 0
nv_bars:                                ; dd number of a BAR, its length in MiB:
    dd 0,16                             ; registers,
    dd 1,256                            ; video memory,
    dd 3,32                             ; and another window to that
nv_bars_end:

nv_imports:                             ; dd offsets of our functions
%macro import 1
    dd %1-image
%endmacro
%macro answer 2
%endmacro
%macro stub 2
%endmacro
%include "drivers/nvidia_gp102/nv_imports.inc"
nv_imports_end:

; Requests to /dev/nvidiactl that the core takes as they are: number, op, bytes
nv_requests:
    dd IOCTL_NV_RM_FREE,NV_OP_FREE,16
    dd IOCTL_NV_RM_CONTROL,NV_OP_CONTROL,NVOS54_SIZE
    dd IOCTL_NV_RM_MAP_MEMORY,NV_OP_MAP,NVOS33_FD   ; without the file
    dd IOCTL_NV_RM_MAP_MEMORY_DMA,NV_OP_MAP_DMA,NVOS46_SIZE
nv_requests_end:

; dd offset of a program, its bytes; and the programs. NV_PROGS comes from the Makefile.
%include "build/nv_prog/list.inc"
%macro nv_programs 1-*
nv_progs:
%rep %0
    dd nv_%1-image,nv_%1_end-nv_%1
%rotate 1
%endrep
nv_progs_end:
%rep %0
align 8,db 0
nv_%1: incbin %strcat("build/nv_prog/",%str(%1),".bin")
nv_%1_end:
%rotate 1
%endrep
%endmacro
    nv_programs NV_PROGS

align 4096,db 0
nv_core:
    incbin "build/nv_core.bin"
align 4096,db 0
nv_core_end:
%if nv_core_end-nv_core != NV_BSS-NV_BASE
%error "build/nv_core.bin and build/nv_core.inc do not match"
%endif

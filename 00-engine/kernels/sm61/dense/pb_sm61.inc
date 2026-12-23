%include "pb.inc"

; Release the semaphore r9 with value r10d, by default after the engine is idle. Clobbers rax.
%macro PB_RELEASE_SEM 0-1 NVC06F_SEM_RELEASE_WFI_4B
    mov     rax, r9
    shr     rax, 32
    PB      NVM_HDR(0, NVC06F_SEMAPHOREA, 4), eax, r9d, r10d, %1
%endmacro

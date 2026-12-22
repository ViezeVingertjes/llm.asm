; Release the 64-bit semaphore r9 with value r10, in the pushbuffer at r8 + rcx*4.
; Clobbers rax. sm70 passes the names of its channel class.
%macro PB_SEM_REL64 0-2 NVC56F_SEM_ADDR_LO, NVC56F_SEM_EXEC_REL64
    mov     dword [r8 + rcx*4], NVM_HDR(0, %1, 5)
    inc     ecx
    mov     [r8 + rcx*4], r9d           ; sem_lo
    inc     ecx
    mov     rax, r9
    shr     rax, 32
    mov     [r8 + rcx*4], eax           ; sem_hi
    inc     ecx
    mov     [r8 + rcx*4], r10d          ; payload_lo
    inc     ecx
    mov     rax, r10
    shr     rax, 32
    mov     [r8 + rcx*4], eax           ; payload_hi
    inc     ecx
    mov     dword [r8 + rcx*4], %2
    inc     ecx
%endmacro

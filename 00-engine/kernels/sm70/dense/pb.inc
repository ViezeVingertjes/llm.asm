; Append dwords to the pushbuffer at r8 + rcx*4
%macro PB 1-*
%rep %0
    mov     dword [r8 + rcx*4], %1
    inc     ecx
%rotate 1
%endrep
%endmacro

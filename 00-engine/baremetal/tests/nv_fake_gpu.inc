; ============================================================================
; tests/nv_fake_gpu.inc - A GTX 1080 Ti that only has its IDs (-DNV_FAKE_GPU)
;
; Its configuration space and registers are memory. The core recognizes it, but
; cannot start it, so this tests the way there and back. Needs no device in QEMU.
; ============================================================================
FAKE_ID         equ 0x1b0610de
FAKE_BDF        equ 0x7f00              ; bus 127
FAKE_BARS       equ 0x2000000000        ; nothing is there: reads give all ones
FAKE_MSI        equ 0x68

; Add it to pci_list the first time. After that it changes: the second time its BARs
; have no lengths, the third time one has no address, and the fourth time it has our
; screen at an odd place.
nv_fake_gpu:
    push rbx
    inc dword [.times]
    mov rbx,[gpu_pci_record]
    test rbx,rbx
    jnz .again
    mov ebx,[pci_count]
    inc dword [pci_count]
    shl ebx,6
    lea rax,[pci_list]
    add rbx,rax
    mov [gpu_pci_record],rbx
    mov edi,0x1000000                   ; the registers
    call mem_alloc
    mov dword [rax],0x132000a1          ; the chip and its revision
    mov dword [rax+0xa00],0x132a1000    ; the same, newer format
    mov [rbx+8],rax
    mov edi,4096
    call mem_alloc
    mov [rbx+PCI_ECAM],rax
    mov dword [rbx],FAKE_BDF
    mov dword [rbx+4],FAKE_ID
    mov dword [rax],FAKE_ID
    mov dword [rax+PCI_COMMAND],1<<20   ; status: has capabilities
    mov dword [rax+8],0x030000a1        ; class: display
    mov ecx,[rbx+8]
    mov [rax+0x10],ecx
    mov rcx,FAKE_BARS
    mov [rbx+8+8],rcx
    or ecx,12                           ; 64 bits, prefetchable
    mov [rax+0x14],rcx
    mov rcx,FAKE_BARS+0x10000000
    mov [rbx+8+24],rcx
    or ecx,12
    mov [rax+0x1c],rcx
    mov dword [rax+0x2c],0x85ea1043     ; subsystem
    mov byte [rax+PCI_CAPS],FAKE_MSI
    mov dword [rax+FAKE_MSI],MSI_64<<16|CAP_MSI
    lea rax,[rbx+bar_lengths-pci_list]
    mov qword [rax+8],0x1000000
    mov qword [rax+8+8],0x10000000
    mov qword [rax+8+24],0x2000000
.again:
    lea rax,[rbx+bar_lengths-pci_list]
    cmp dword [.times],2
    jne .no_address
    mov qword [rax+8],0
    mov qword [rax+8+8],0
    mov qword [rax+8+24],0
.no_address:
    cmp dword [.times],3
    jne .screen
    mov qword [rbx+8+24],0
.screen:
    cmp dword [.times],4
    jne .ret
    mov rcx,FAKE_BARS+0x10000000
    mov [rbx+8+24],rcx
    mov rcx,[fb]
    sub rcx,0x100000
    mov [rbx+8+8],rcx
.ret:
    pop rbx
    ret
.times: dd 0

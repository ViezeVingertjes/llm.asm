; ============================================================================
; nv_near.asm - What NVIDIA's core needs within 2 GiB of itself
;
; Linked with nv-kernel.o (nv_core.ld). The core calls and reads its imports with
; 32-bit offsets, but our image is too far away: each function gets a jump through a
; pointer that nv_load fills in, and the variables are here.
; ============================================================================
bits 64
default rel
global NV_STUB, NV_IMPORTS, NV_PARMS, nv_parms, NV_BLIND, NV_SOURCE

section .near progbits alloc exec write align=4096
NV_STUB: dq 0                           ; nv_stub
%assign imports 0
%macro import 1
    global %1
%1: jmp [NV_IMPORTS+imports*8]
%assign imports imports+1
%endmacro
%macro answer 2
    global %1
%1: mov eax,%2
    ret
%endmacro
%macro stub 2
    global %1
%1: lea rax,[%%this]
    jmp [NV_STUB]
%defstr name %1
%%this: dd %2,0                         ; value, the last run that reported it
    db name,0
%endmacro
%include "drivers/nvidia_gp102/nv_imports.inc"

%macro thunk 1-*
%rep %0
    global __x86_indirect_thunk_%1
__x86_indirect_thunk_%1: jmp %1
%rotate 1
%endrep
%endmacro
    thunk rax,rbx,rcx,rdx,rsi,r8,r9,r10,r11,r12,r13,r14,r15

; nv_sensors.inc can put a call to this in the place of `mov rax,[r12+0x30]`, where the
; core makes its object for a clock source: r12 = what the ROM of the card says of it.
; The low byte is which voltage sensors it looks at: 1 = the lowest of both, 3 = only
; the shared one. Changes rax and the flags only.
NV_BLIND: dd 0                          ; ids of the sources to change, a bit for each
NV_SOURCE:
    mov rax,[r12+0x30]
    push rcx
    movzx ecx,byte [r12+0x20]           ; id
    cmp ecx,31
    ja .ret
    bt [NV_BLIND],ecx
    jnc .ret
    cmp al,1
    jne .ret
    mov al,3
.ret:
    pop rcx
    ret

align 8,db 0
NV_IMPORTS: times imports dq 0          ; in the order of nv_imports.inc

%macro variable 3
    global %1
%1: %2 %3
%endmacro
    variable nvidia_caps_root,dq,0
    variable os_page_size,dq,4096
    variable os_max_page_size,dq,4096
    variable os_page_mask,dq,-4096
    variable os_page_shift,db,12
    variable nv_is_rm_firmware_supported_os,db,1
    variable os_cc_enabled,db,0
    variable os_cc_sev_snp_enabled,db,0
    variable os_cc_snp_vtom_enabled,db,0
    variable os_cc_tdx_enabled,db,0
    variable os_cc_sme_enabled,db,0
    variable os_dma_buf_enabled,db,0
    variable os_imex_channel_is_supported,db,0

; Settings for the core, by os_registry_init. Those of the FreeBSD adapter that this
; core knows, with its values, but for the two marked ones.
%macro parm 2
%%name: db %1,0
align 4,db 0
%%value: dd %2
[section .parms progbits alloc write align=8]
    dq %%name,%%value
__?SECT?__
%endmacro
[section .parms progbits alloc write align=8]
NV_PARMS:
nv_parms:
__?SECT?__
    parm 'ResmanDebugLevel',-1
    parm 'RmLogonRC',1
    parm 'InitializeSystemMemoryAllocations',1
    parm 'EnablePCIeGen3',0
    parm 'EnableStreamMemOPs',0
    parm 'EnableUserNUMAManagement',1
    parm 'NvLinkDisable',0
    parm 'RmProfilingAdminOnly',1
    parm 'PreserveVideoMemoryAllocations',0
    parm 'EnableS0ixPowerManagement',0
    parm 'S0ixPowerManagementVideoMemoryThreshold',256
    parm 'DynamicPowerManagement',0     ; there: 3
    parm 'DynamicPowerManagementVideoMemoryThreshold',200
    parm 'EnablePCIERelaxedOrderingMode',0
    parm 'EnableGpuFirmware',0          ; there: 0x12. This card has no GSP
    parm 'EnableGpuFirmwareLogs',2
    parm 'RmNvlinkBandwidthLinkCount',0
[section .parms progbits alloc write align=8]
    dq 0,0

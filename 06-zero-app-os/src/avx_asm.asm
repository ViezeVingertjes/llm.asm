; ============================================================================
; src/avx_asm.asm — AVX2/OSXSAVE Enable, RDTSC & CPUID Helpers
; ============================================================================
bits 64
default rel

section .text

extern idt64_ptr
extern g_apic_base

global enable_avx2_cpu
global zapp_load_idt
global isr_ipi_wake

; void enable_avx2_cpu(void)
; Safely enables SSE + OSXSAVE + AVX/AVX2 (XCR0 |= 7) if supported by CPUID.
enable_avx2_cpu:
    push rbx

    mov rax, cr0
    and rax, ~((1 << 2) | (1 << 3))     ; clear EM, TS
    or  rax, (1 << 1)                   ; set MP
    mov cr0, rax

    mov rax, cr4
    or  rax, (1 << 9) | (1 << 10)       ; OSFXSR | OSXMMEXCPT
    mov cr4, rax

    ; Check CPUID.1:ECX.XSAVE (bit 26) and AVX (bit 28)
    mov eax, 1
    xor ecx, ecx
    cpuid
    test ecx, (1 << 26)
    jz .done
    test ecx, (1 << 28)
    jz .done

    mov rax, cr4
    or  rax, (1 << 18)                  ; OSXSAVE
    mov cr4, rax

    xor ecx, ecx
    xgetbv
    or  eax, 7                          ; x87 (1) | SSE (2) | AVX (4)
    xor edx, edx
    xsetbv

.done:
    pop rbx
    ret

; void zapp_load_idt(void) — loads BSP 64-bit IDT onto an AP before sti;hlt
zapp_load_idt:
    lidt [rel idt64_ptr]
    ret

; Lightweight LAPIC Fixed IPI wake handler (vector 0x30) — preserves all regs
isr_ipi_wake:
    push rax
    mov rax, [rel g_apic_base]
    test rax, rax
    jnz .have_apic
    mov rax, 0xFEE00000
.have_apic:
    mov dword [rax + 0xB0], 0           ; LAPIC EOI
    pop rax
    iretq

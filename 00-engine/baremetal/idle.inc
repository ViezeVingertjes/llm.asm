; ============================================================================
; idle.inc - Local APIC timer and CPU sleep for the polled prompt loops
;
; The runtime stays polled: interrupts are masked everywhere except across the
; one HLT in cpu_halt and for a moment in threads_run, so the engine and drivers
; never see an interrupt. The sources are a one-shot local APIC timer that ends the
; HLT in cpu_idle_ms, after 1 ms at the prompt, other CPUs (VEC_WAKE), and devices
; that a driver has set up (irq.inc).
; Firmware may leave other sources armed (I/O APIC lines, HPET, MSIs), so the
; timer has the top priority class and the TPR holds back every class below it.
; When the timer is missing, does not fire or may stop in HLT, cpu_idle spins.
; ============================================================================

VEC_TIMER       equ 0xf0                ; priority class 15
TPR_TIMER_ONLY  equ 0xe0                ; hold back classes 0-14
VEC_IRQ_FIRST   equ 0xf2                ; for devices; VEC_WAKE is 0xf1
VEC_IRQ_LAST    equ 0xfe
VEC_SPURIOUS    equ 0xff
LAPIC_TPR       equ 0x080
LAPIC_EOI       equ 0x0b0
LAPIC_SVR       equ 0x0f0
LAPIC_LVT_TIMER equ 0x320
LAPIC_LVT_LINT0 equ 0x350
LAPIC_TMR_INIT  equ 0x380
LAPIC_TMR_CUR   equ 0x390
LAPIC_TMR_DIV   equ 0x3e0
LAPIC_MASKED    equ 1<<16
MSR_APIC_BASE   equ 0x1b
IDLE_MAX_MS     equ 1000                ; the timer counts in 32 bits
NET_HOLD_MS     equ 50                  ; keep polling this long after a burst
NET_BURST       equ 4                   ; frames in one poll that make a burst

; lapic_set offset, value: clobbers eax, ecx
%macro lapic_set 2
    mov ecx,%1
    mov eax,%2
    call lapic_write
%endmacro

; ecx = register offset, eax = value. xAPIC MMIO or x2APIC MSR (0x800 + off/16).
lapic_write:
    push rcx
    push rdx
    cmp byte [lapic_x2],0
    jne .msr
    mov rdx,[lapic_base]
    mov [rdx+rcx],eax
    pop rdx
    pop rcx
    ret
.msr:
    shr ecx,4
    add ecx,0x800
    xor edx,edx
    wrmsr
    pop rdx
    pop rcx
    ret

; ecx = register offset -> eax
lapic_read:
    push rcx
    push rdx
    cmp byte [lapic_x2],0
    jne .msr
    mov rdx,[lapic_base]
    mov eax,[rdx+rcx]
    pop rdx
    pop rcx
    ret
.msr:
    shr ecx,4
    add ecx,0x800
    rdmsr
    pop rdx
    pop rcx
    ret

; Find the local APIC in the mode the firmware left it. Leaves lapic_base = 0
; and lapic_x2 = 0 when there is none. Runs before build_tables, which maps it.
lapic_detect:
    push rbx
    mov eax,1
    cpuid
    bt edx,9
    jnc .none
    mov ecx,MSR_APIC_BASE
    rdmsr
    bt eax,11                           ; globally enabled
    jnc .none
    bt eax,10
    setc [lapic_x2]
    and eax,0xfffff000
    and edx,0x000fffff
    shl rdx,32
    or rax,rdx
    mov [lapic_base],rax
.none:
    pop rbx
    ret

; Vectors 32-255 enter here from the stubs in runtime.inc: [rsp] = vector.
interrupt:
    push rax
    push rcx
    cmp dword [rsp+16],VEC_SPURIOUS
    je .done                            ; never acknowledged
    lapic_set LAPIC_EOI,0               ; first: after a crash sem_up may not return
    mov eax,[rsp+16]
    cmp eax,VEC_WAKE
    je .done                            ; ending the HLT was all it had to do
    cmp eax,VEC_TIMER
    jne .device
    inc qword [idle_ticks]
    jmp .done
.device:
    sub eax,VEC_IRQ_FIRST
    jb .stray
    lea rcx,[irq_sems]
    mov rcx,[rcx+rax*8]
    test rcx,rcx
    jz .stray
    push rdx
    push rdi
    mov rdi,rcx
    call sem_up
    pop rdi
    pop rdx
    jmp .done
.stray:
    inc qword [idle_stray]
.done:
    pop rcx
    pop rax
    add rsp,16
    iretq

; ZF = 1 on AMD family 0Fh/10h: HLT can enter C1E there, which stops the local
; APIC timer (erratum 400), so nothing would end the HLT.
timer_stops_in_hlt:
    push rbx
    xor eax,eax
    cpuid
    cmp ecx,'cAMD'                      ; "AuthenticAMD"
    jne .ret
    mov eax,1
    cpuid
    mov ecx,eax
    shr eax,8
    and eax,15
    shr ecx,20
    and ecx,255
    add eax,ecx                         ; base family is 15 on both
    cmp eax,0x0f
    je .ret
    cmp eax,0x10
.ret:
    pop rbx
    ret

; Prepare the interrupt hardware and the clock that idle_init and smp_init use.
lapic_init:
    mov al,0xff                         ; nothing here uses the 8259s: mask them,
    out 0xa1,al                         ; firmware may have left the PIT running
    out 0x21,al
    cmp qword [lapic_base],0
    je lapic_enable.ret
    call net_calibrate_tsc
; Enable this CPU's local APIC for the runtime's own vectors only, with its
; timer stopped until cpu_idle arms it.
lapic_enable:
    lapic_set LAPIC_LVT_LINT0,LAPIC_MASKED
    lapic_set LAPIC_TPR,TPR_TIMER_ONLY
    lapic_set LAPIC_SVR,0x100|VEC_SPURIOUS
    lapic_set LAPIC_TMR_DIV,3           ; bus clock / 16
    lapic_set LAPIC_LVT_TIMER,VEC_TIMER ; one-shot
.ret:
    ret

; Calibrate the timer against the TSC clock and prove that it fires.
idle_init:
    push rbx
    push r12
    cmp qword [lapic_base],0
    je .off
    call timer_stops_in_hlt
    je .off
    ; Count down for 10 ms, starting on a millisecond edge. A stolen CPU (host
    ; preemption, SMI) stretches the window and skews the count: try again.
    mov r12d,10
.calibrate:
    call net_now_ms
    mov rbx,rax
.edge:
    call net_now_ms
    cmp rax,rbx
    je .edge
    mov rbx,rax
    lapic_set LAPIC_TMR_INIT,0xffffffff
.count:
    pause
    call net_now_ms
    sub rax,rbx
    cmp rax,10
    jb .count
    mov ecx,LAPIC_TMR_CUR
    call lapic_read
    not eax                             ; 0xffffffff - current
    mov ecx,eax
    call net_now_ms
    sub rax,rbx                         ; ms that really passed
    cmp rax,11
    jbe .counted
    dec r12d
    jnz .calibrate
.counted:
    xchg eax,ecx
    xor edx,edx
    div ecx
    test eax,eax
    jz .off
    mov [lapic_ticks_ms],eax
    ; Three ticks, each after its own start, must arrive before any HLT relies
    ; on them: one alone could be an interrupt that was already pending.
    sti
.prove:
    mov r12,[idle_ticks]
    lapic_set LAPIC_TMR_INIT,[lapic_ticks_ms]
    call net_now_ms
    lea rbx,[rax+20]
.tick:
    pause
    call net_now_ms                     ; before the check: a stall between the
    cmp [idle_ticks],r12                ; two must not hide a tick that arrived
    jne .ticked
    cmp rax,rbx
    jb .tick
    cli
.off:
    say k_idle_off
    jmp .ret
.ticked:
    cmp r12,2
    jb .prove
    cli
    mov byte [idle_ready],1
    say k_idle_on
.ret:
    pop r12
    pop rbx
    ret

; Sleep for up to 1 ms, or spin briefly without a timer. Clobbers rdi.
cpu_idle:
    mov edi,1
; The same for up to rdi ms, at least 1
cpu_idle_ms:
    cmp byte [idle_ready],0
    je cpu_spin
    push rax
    push rcx
    mov eax,IDLE_MAX_MS
    cmp rdi,rax
    cmova rdi,rax
    imul edi,[lapic_ticks_ms]
    lapic_set LAPIC_TMR_INIT,edi
    inc qword [idle_sleeps]
    call cpu_halt
    pop rcx
    pop rax
    ret

; Sleep until an interrupt. One that arrived since interrupts were masked counts:
; STI takes effect after HLT has started, so none is missed.
cpu_halt:
    sti
.hlt:                                   ; see nmi in maps.inc
    hlt
    cli
    ret

cpu_spin:
    push rcx
    mov ecx,500
.pause:
    pause
    dec ecx
    jnz .pause
    pop rcx
    ret

; Serve the network for about 4 ms between two looks at the keyboard and COM1.
; Sleeps between polls, except after a burst: at line rate a 1 ms nap costs most
; of the receive ring. Single frames (LAN broadcasts) wait for the next poll.
net_idle_4ms:
    cmp byte [net_up],0
    jne .serve
    cmp byte [idle_ready],0
    je .serve
    mov edi,4                           ; no network: one sleep will do
    jmp cpu_idle_ms
.serve:
    push rbx
    push r12
    call net_now_ms
    mov r12,rax
.poll:
    mov rbx,[net_rx_pkts]
    call net_poll
    mov rcx,[net_rx_pkts]
    sub rcx,rbx
    call net_now_ms
    cmp rcx,NET_BURST
    jb .quiet
    lea rcx,[rax+NET_HOLD_MS]
    mov [net_hold_until],rcx
.quiet:
    cmp rax,[net_hold_until]
    jb .spin
    call cpu_idle
    jmp .next
.spin:
    call cpu_spin
.next:
    call net_now_ms
    sub rax,r12
    cmp rax,4
    jb .poll
    pop r12
    pop rbx
    ret

idle_status:
    field k_idle_sleeps,[idle_sleeps]
    field k_idle_ticks,[idle_ticks]
    field k_idle_stray,[idle_stray]
    field k_idle_x2,[lapic_x2]
    jmp nl

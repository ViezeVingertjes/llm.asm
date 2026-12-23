; ============================================================================
; smp.inc - Start every CPU and hand jobs to them
;
; smp_prepare (before ExitBootServices) lists the other CPUs from the ACPI MADT
; and allocates one CPU_AREA each. smp_init starts them all at once; each finds
; its area by its own APIC ID, so a CPU that starts late cannot take another
; one's stack. CPUs without a job sleep in HLT until an IPI.
;
; cpu_run gives one CPU a function; cpu_wait returns its result. Only the boot
; CPU may call them. A job runs with interrupts masked, like all code here. A
; job that crashes stops its CPU only: see cpu_dead.
; ============================================================================

VEC_WAKE        equ 0xf1                ; must beat TPR_TIMER_ONLY
LAPIC_ID        equ 0x020
LAPIC_ICR_LO    equ 0x300
LAPIC_ICR_HI    equ 0x310
ICR_PENDING     equ 1<<12
ICR_INIT        equ 0x4500
ICR_STARTUP     equ 0x4600
ICR_FIXED       equ 0x4000
ICR_NMI         equ 0x4400
MSR_EFER        equ 0xc0000080
MSR_X2APIC_ID   equ 0x802
MSR_X2APIC_ICR  equ 0x830

; One 64 KiB area per started CPU: this header, the exception stack up to
; CPU_IST_TOP, then the stack growing down from the end.
CPU_AREA        equ 0x10000
CPU_IST_TOP     equ 0x2000
CPU_MAX         equ 255
CPU_GDT         equ 0                   ; private: LTR marks the TSS busy, and
                                        ; cpu_offset finds the area by it
CPU_TSS         equ 64
CPU_ID          equ 192                 ; dd APIC ID
CPU_STATE       equ 196                 ; dd CPU_*
CPU_JOB         equ 200                 ; dq function
CPU_ARG         equ 208                 ; dq argument, then result
CPU_FLUSH       equ 216                 ; dd 1 until it has flushed its TLB
CPU_OFFLINE     equ 0
CPU_STARTING    equ 1
CPU_READY       equ 2
CPU_BUSY        equ 3
CPU_DEAD        equ 4                   ; did not start in time, or crashed

; A lock: dd 1 if taken, dw 0, then what SGDT stores: its owner's GDT, which on a
; started CPU is at the start of its CPU_AREA.
LOCK_OWNER      equ 8
LOCK_SIZE       equ 16

; Take the lock %1. Gives up, without it, once the flag %2 is set. The owner is
; known before anything here can crash, and no register changes.
%macro spin_acquire 1-2
%%try:
    lock bts dword [%1],0
    jnc %%taken
%%wait:
    pause
%if %0 > 1
    cmp dword %2,0
    jne %%done
%endif
    cmp dword [%1],0
    jne %%wait
    jmp %%try
%%taken:
    sgdt [%1+LOCK_OWNER-2]
%%done:
%endmacro

%macro spin_release 1
    mov qword [%1+LOCK_OWNER],0
    mov dword [%1],0
%endmacro

; -> eax = APIC ID of this CPU, in the mode of the boot CPU. Uses no stack.
%macro this_apic_id 0
    cmp byte [lapic_x2],0
    jne %%x2
    mov rax,[lapic_base]
    mov eax,[rax+LAPIC_ID]
    shr eax,24
    jmp %%done
%%x2:
    mov ecx,MSR_X2APIC_ID
    rdmsr
%%done:
%endmacro

; eax = APIC ID -> r8 = its area, or 0. Uses no stack.
%macro find_cpu 0
    mov r8,[cpu_areas]
    mov ecx,[cpu_count]
%%next:
    sub ecx,1
    jb %%none
    cmp [r8+CPU_ID],eax
    je %%done
    add r8,CPU_AREA
    jmp %%next
%%none:
    xor r8d,r8d
%%done:
%endmacro

; -> CF = 1 on a started CPU, 0 on the boot CPU. Preserves all registers.
on_started_cpu:
    push rax
    push rcx
    call cpu_offset
    pop rcx
    pop rax
    ret

; -> rax = this CPU's CPU_AREA as an offset into cpu_areas and CF = 1, or CF = 0
; on the boot CPU. Works on any stack: each area holds its CPU's GDT. Clobbers rcx.
cpu_offset:
    sub rsp,16
    sgdt [rsp+6]
    mov rax,[rsp+8]                     ; its base
    add rsp,16
    sub rax,[cpu_areas]
    imul ecx,[cpu_count],CPU_AREA
    cmp rax,rcx
    ret

; Mark this CPU dead if it is a started one, so nobody waits for it. Called on
; the way to a final halt: clobbers registers.
cpu_dead:
    call cpu_offset
    jnc .ret
    add rax,[cpu_areas]
    call memory_cpu_dead
    call maps_cpu_dead
    mov dword [rax+CPU_STATE],CPU_DEAD
    jmp threads_cpu_dead
.ret:
    ret

; List the other CPUs. Best effort: on any failure the boot CPU runs alone.
smp_prepare:
    push rbx
    push r12
    cmp qword [lapic_base],0
    je .ret
    mov rdi,[madt]
    test rdi,rdi
    jz .ret
    mov ecx,[rdi+4]
    cmp ecx,44
    jbe .ret
    cmp ecx,0x100000
    ja .ret
    call sum8
    test al,al                          ; bad checksum
    jnz .ret
    mov qword [ap_boot_page],0x9ffff
    mov edi,1                           ; AllocateMaxAddress: SIPI needs < 1 MiB
    mov esi,2                           ; EfiLoaderData
    mov edx,2                           ; start-up code, copy of the top page table
    lea rcx,[ap_boot_page]
    boot_call 40
    test rax,rax
    js .ret
    ; An entry is at least 8 bytes, so the table length bounds the CPU count
    mov rax,[madt]
    mov edx,[rax+4]
    sub edx,44
    shr edx,3
    mov eax,CPU_MAX
    cmp edx,eax
    cmova edx,eax
    imul edx,edx,CPU_AREA/4096
    lea rdi,[cpu_areas]
    call boot_pages
    test rax,rax
    js .ret
    mov rbx,[madt]
    mov r12d,[rbx+4]
    add r12,rbx                         ; end of the table
    add rbx,44
    this_apic_id
    mov [boot_cpu_id],eax
    mov r9d,eax
.entry:
    lea rax,[rbx+8]
    cmp rax,r12
    ja .ret
    movzx edx,byte [rbx+1]
    cmp edx,2                           ; a zero length would loop forever
    jb .ret
    cmp byte [rbx],0                    ; processor local APIC
    jne .x2apic
    movzx eax,byte [rbx+3]
    mov ecx,[rbx+4]
    jmp .cpu
.x2apic:
    cmp byte [rbx],9                    ; processor local x2APIC
    jne .advance
    cmp edx,16
    jb .advance
    mov eax,[rbx+4]
    mov ecx,[rbx+8]
    cmp byte [lapic_x2],0
    jne .cpu
    cmp eax,255                         ; not addressable in xAPIC mode
    jae .advance
.cpu:
    test cl,1                           ; enabled
    jz .advance
    cmp eax,r9d
    je .advance
    find_cpu
    test r8,r8
    jnz .advance                        ; listed twice
    mov ecx,[cpu_count]
    cmp ecx,CPU_MAX
    jae .ret
    imul r8,rcx,CPU_AREA
    add r8,[cpu_areas]
    mov [r8+CPU_ID],eax
    mov dword [r8+CPU_STATE],CPU_OFFLINE
    mov dword [r8+CPU_FLUSH],0
    inc dword [cpu_count]
.advance:
    add rbx,rdx
    jmp .entry
.ret:
    pop r12
    pop rbx
    ret

; edx = APIC ID of a CPU: end its HLT
wake_cpu:
    mov eax,ICR_FIXED|VEC_WAKE
; eax = ICR low half, edx = destination APIC ID
send_ipi:
    push rcx
    mfence                              ; publish memory first: an x2APIC write is
    lfence                              ; not serializing and could overtake it
    cmp byte [lapic_x2],0
    jne .msr
    mov rcx,[lapic_base]
    shl edx,24
    mov [rcx+LAPIC_ICR_HI],edx
    mov [rcx+LAPIC_ICR_LO],eax
.sent:
    pause
    test dword [rcx+LAPIC_ICR_LO],ICR_PENDING
    jnz .sent
    pop rcx
    ret
.msr:
    mov ecx,MSR_X2APIC_ICR
    wrmsr
    pop rcx
    ret

; Send ICR low half r12d to every CPU that has not started
ipi_offline:
    mov r8,[cpu_areas]
    mov r9d,[cpu_count]
.next:
    cmp dword [r8+CPU_STATE],CPU_OFFLINE
    jne .skip
    mov eax,r12d
    mov edx,[r8+CPU_ID]
    call send_ipi
.skip:
    add r8,CPU_AREA
    dec r9d
    jnz .next
    ret

; Wait up to edi ms. Returns early, with ZF = 1, once every CPU is ready.
wait_cpus:
    push rbx
    call net_now_ms
    lea rbx,[rax+rdi]
.again:
    mov r8,[cpu_areas]
    mov r9d,[cpu_count]
.next:
    cmp dword [r8+CPU_STATE],CPU_READY
    jne .waiting
    add r8,CPU_AREA
    dec r9d
    jnz .next
    pop rbx
    ret
.waiting:
    pause
    call net_now_ms
    cmp rax,rbx
    jb .again
    or eax,1                            ; ZF = 0
    pop rbx
    ret

; Start all listed CPUs. Needs the final page tables, IDT and TSC clock.
smp_init:
    push rbx
    push r12
    cmp dword [cpu_count],0
    je .ret
    ; Page 0: start-up code and the values it needs. Page 1: the top page table,
    ; because CR3 only takes a 32-bit address until long mode is on.
    mov rdi,[ap_boot_page]
    mov rbx,rdi
    lea rsi,[ap_boot]
    mov ecx,ap_boot_end-ap_boot
    rep movsb
    lea rdi,[rbx+4096]
    mov [rbx+ap_boot_cr3-ap_boot],edi
    mov rsi,[pt_base]
    mov ecx,512
    rep movsq
    lea rax,[rbx+ap_boot_gdt-ap_boot]
    mov [rbx+ap_boot_gdtr-ap_boot+2],eax
    lea rax,[rbx+ap_boot_long-ap_boot]
    mov [rbx+ap_boot_far-ap_boot],eax
    lea rax,[ap_start]
    mov [rbx+ap_boot_entry-ap_boot],rax
    mov ecx,MSR_EFER
    rdmsr
    and eax,~(1<<10)                    ; LMA is read-only
    mov [rbx+ap_boot_efer-ap_boot],eax
    mov rax,cr0
    mov [rbx+ap_boot_cr0-ap_boot],eax

    mov r12d,ICR_INIT
    call ipi_offline
    mov edi,11
    call wait_cpus                      ; none can be ready: a 10 ms delay
    mov r12d,[ap_boot_page]
    shr r12d,12
    or r12d,ICR_STARTUP
    call ipi_offline
    mov edi,2
    call wait_cpus
    je .report
    call ipi_offline                    ; the architecture allows for one lost SIPI
    mov edi,200
    call wait_cpus
    je .report
    ; Give up on CPUs that never claimed their area; let claimed ones finish
    mov r8,[cpu_areas]
    mov r9d,[cpu_count]
.give_up:
    xor eax,eax                         ; CPU_OFFLINE
    mov ecx,CPU_DEAD
    lock cmpxchg [r8+CPU_STATE],ecx
    add r8,CPU_AREA
    dec r9d
    jnz .give_up
.report:
    call cpus_ready
    mov ebx,eax
    field k_smp_online,rbx
    call nl
.ret:
    pop r12
    pop rbx
    ret

; -> eax = CPUs that can run code, the boot CPU included
cpus_ready:
    mov eax,1
    mov r8,[cpu_areas]
    mov ecx,[cpu_count]
.next:
    sub ecx,1
    jb .ret
    cmp dword [r8+CPU_STATE],CPU_READY
    jne .skip
    inc eax
.skip:
    add r8,CPU_AREA
    jmp .next
.ret:
    ret

; -> rax = area of the first CPU that waits for a job, or 0
first_ready_cpu:
    mov rax,[cpu_areas]
    mov ecx,[cpu_count]
.next:
    sub ecx,1
    jb .none
    cmp dword [rax+CPU_STATE],CPU_READY
    je .ret
    add rax,CPU_AREA
    jmp .next
.none:
    xor eax,eax
.ret:
    ret

; rdi = area of a ready CPU, rsi = function, rdx = its argument (in rdi there)
cpu_run:
    mov [rdi+CPU_JOB],rsi
    mov [rdi+CPU_ARG],rdx
    mov dword [rdi+CPU_STATE],CPU_BUSY
    mov edx,[rdi+CPU_ID]
    jmp wake_cpu

; rdi = area given to cpu_run -> rax = the function's result, or CF = 1 if it
; crashed
cpu_wait:
    mov ecx,[rdi+CPU_STATE]
    cmp ecx,CPU_BUSY
    jne .done
    pause
    jmp cpu_wait
.done:
    mov rax,[rdi+CPU_ARG]
    cmp ecx,CPU_DEAD
    jne .ok
    stc
    ret
.ok:
    clc
    ret

; Copied to ap_boot_page: a started CPU arrives here in real mode at offset 0.
align 16, db 0
ap_boot:
bits 16
    cli
    cld
    mov ax,cs
    mov ds,ax
    o32 lgdt [ap_boot_gdtr-ap_boot]
    mov eax,cr4
    or eax,1<<5                         ; PAE
    mov cr4,eax
    mov ecx,MSR_PAT                     ; before paging: nothing is cached under
    mov eax,PAT_LOW                     ; the old types, so no flush is needed
    mov edx,PAT_HIGH
    wrmsr
    mov eax,[ap_boot_cr3-ap_boot]
    mov cr3,eax
    mov ecx,MSR_EFER
    mov eax,[ap_boot_efer-ap_boot]
    xor edx,edx
    wrmsr
    mov eax,[ap_boot_cr0-ap_boot]       ; protection, paging and caches on
    mov cr0,eax
    jmp far dword [ap_boot_far-ap_boot]
bits 64
ap_boot_long:
    mov rax,[rel ap_boot_entry]
    jmp rax
align 8, db 0
ap_boot_gdt:   dq 0,0x00af9a000000ffff,0x00cf92000000ffff
ap_boot_entry: dq 0
ap_boot_cr3:   dd 0
ap_boot_efer:  dd 0
ap_boot_cr0:   dd 0
ap_boot_gdtr:  dw 23
    dd 0
ap_boot_far:   dd 0
    dw 8
ap_boot_end:

; 64-bit entry of a started CPU: no stack until it has claimed its area.
ap_start:
    mov rax,[pt_base]
    mov cr3,rax
    mov eax,16
    mov ds,ax
    mov es,ax
    mov ss,ax
    cmp byte [lapic_x2],0
    je .mode_ok
    mov ecx,MSR_APIC_BASE
    rdmsr
    bts eax,10                          ; follow the boot CPU into x2APIC mode
    jc .mode_ok
    wrmsr
.mode_ok:
    this_apic_id
    find_cpu
    test r8,r8
    jz halt.stop                        ; no stack yet
    xor eax,eax                         ; CPU_OFFLINE
    mov ecx,CPU_STARTING
    lock cmpxchg [r8+CPU_STATE],ecx
    jne halt.stop                       ; too late, or started twice
    mov r12,r8                          ; setup_cpu clobbers rbx
    lea rsp,[r12+CPU_AREA]
    lea rdi,[r12+CPU_GDT]
    lea rsi,[gdt]
    mov ecx,5
    rep movsq
    lea rdi,[r12+CPU_TSS]
    xor eax,eax
    mov ecx,104/8
    rep stosq
    lea rdi,[r12+CPU_GDT]
    lea rsi,[r12+CPU_TSS]
    lea rdx,[r12+CPU_IST_TOP]
    call load_descriptors
    call setup_cpu
    call lapic_enable
    mov dword [r12+CPU_STATE],CPU_READY
    mfence
    mov rax,cr3                         ; tlb_flush has passed this CPU by until now
    mov cr3,rax
.idle:
    cmp dword [r12+CPU_STATE],CPU_BUSY
    je .job
    call cpu_halt
    jmp .idle
.job:
    mov rdi,[r12+CPU_ARG]
    call [r12+CPU_JOB]
    mov [r12+CPU_ARG],rax
    mov dword [r12+CPU_STATE],CPU_READY
    mov edx,[boot_cpu_id]
    call wake_cpu                       ; it may sleep until this job is done
    jmp .idle

; The `cpus` command: every CPU at once computes a sum that depends on its own
; APIC ID, on its own stack. Prints CPUs found, ready, and correct.
smp_status:
    push rbx
    push r12
    push r13
    mov r13d,1
    mov rbx,[cpu_areas]
    mov r12d,[cpu_count]
.start:
    sub r12d,1
    jb .started
    cmp dword [rbx+CPU_STATE],CPU_READY
    jne .skip
    mov rdi,rbx
    lea rsi,[smp_test_job]
    mov edx,1000
    call cpu_run
.skip:
    add rbx,CPU_AREA
    jmp .start
.started:
    mov rbx,[cpu_areas]
    mov r12d,[cpu_count]
.collect:
    sub r12d,1
    jb .print
    mov rdi,rbx
    call cpu_wait
    jc .next
    mov ecx,[rbx+CPU_ID]
    add rcx,500500                      ; 1 + 2 + ... + 1000
    cmp rax,rcx
    jne .next
    inc r13d
.next:
    add rbx,CPU_AREA
    jmp .collect
.print:
    mov ebx,[cpu_count]
    inc ebx
    field k_smp_cpus,rbx
    call cpus_ready
    mov ebx,eax
    field k_smp_ready,rbx
    field k_passed,r13
    pop r13
    pop r12
    pop rbx
    jmp nl

; rdi = n -> rax = 1 + ... + n + APIC ID of the CPU that runs it
smp_test_job:
%if CPU_FAULT_TEST
    mov rax,rsp                         ; crash on the first started CPU only
    sub rax,[cpu_areas]
    cmp rax,CPU_AREA
    ja .healthy
    ud2
.healthy:
%endif
    this_apic_id
.add:
    push rdi                            ; through the stack, to prove it works
    add rax,[rsp]
    pop rdi
    dec rdi
    jnz .add
    ret

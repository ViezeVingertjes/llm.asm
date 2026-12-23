; ============================================================================
; maps.inc - Change mappings while running
;
; All memory, and that of devices, is mapped at its physical address. A page may
; not be mapped with two cache types, so memory_type changes the type there
; instead of making a second mapping. pages_view shows scattered pages as one
; block, in a window of addresses of its own.
;
; Any CPU may call these. The others then drop what they remember of the old
; mappings before the call returns: an NMI makes them, as they run with interrupts
; masked.
; ============================================================================

VIEWS_VA        equ 0x0000444400000000
VIEWS_PAGES     equ 65536               ; 256 MiB, all of it in views_table

; Take and release the lock for changes to the page tables. Both preserve all
; registers.
tables_acquire:
    spin_acquire tables_lock
    ret

tables_release:
    ; A CPU that looks in the tables does not see its own stores that are still on their
    ; way, and Haswell then reports a page that is not mapped
    mfence
    spin_release tables_lock
.ret:
    ret

; Needs the lock. -> CF = 1 if fewer than rax page tables are left. Clobbers rax.
tables_short:
    shl rax,12
    neg rax
    add rax,[pt_limit]                  ; the last address to start at
    cmp rax,[pt_next]
    ret

; Allocate the page tables of the window, one after the other, so that together
; they are one table. Runs before the page tables are in use.
views_init:
    mov rdi,VIEWS_VA
    mov r11d,12
    call pte_slot
    mov [views_table],rax
    mov r8d,VIEWS_PAGES/512-1
.next:
    add rdi,0x200000
    call pte_slot
    dec r8d
    jnz .next
    ret

; rdi = physical address, rsi = bytes, edx = 0 (cached), UC_BITS or WC_BITS: give
; the pages there this type, and map those that were not
; -> rax = the address, or 0: not possible, and nothing has changed
; Give pages of pages_alloc type 0 again before pages_free. Other mappings of the
; same pages, from pages_view or pages_map, keep their type: make them afterwards.
memory_type:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rdi
    mov r14d,edx
    mov r12,rdi
    and r12,-4096
    test rsi,rsi
    jz .refuse
    lea r13,[rsi-1]
    add r13,rdi
    jc .refuse
    mov eax,0x80000008
    cpuid
    movzx ecx,al                        ; bits of a physical address
    mov eax,47                          ; map_pages can do no more
    cmp ecx,eax
    cmova ecx,eax
    mov rax,r13
    shr rax,cl
    jnz .refuse
    or r13,4095
    inc r13                             ; the end
    call tables_acquire
    xor ebp,ebp                         ; 1: caches may hold some of it, 2: some was
                                        ; not mapped, 4: some had another type
    xor ebx,ebx                         ; page tables needed
    mov r15,r12
.check:
    mov rdi,r15
    call translate_cpu
    test edx,edx
    jz .hole
    cmp rax,r15                         ; the engine arena hides what is there
    jne .locked
    call leaf_type
    cmp eax,r14d
    je .checked
    or ebp,4
    test eax,eax
    jnz .checked
    or ebp,1
    jmp .checked
.hole:
    or ebp,2
.checked:
    mov eax,1                           ; on to the end of this page, or of the hole
    shl rax,cl
    neg rax
    and r15,rax
    mov rdx,r15
    sub rdx,rax
    cmp ecx,21
    jne .whole
    cmp r15,r12
    jb .part
    cmp rdx,r13
    jbe .whole
.part:
    inc ebx                             ; a large page to split
.whole:
    mov r15,rdx
    cmp r15,r13
    jb .check
    test ebp,ebp
    jz .release
    test ebp,2
    jz .count
    mov rbx,r13                         ; at most: those with 2 MiB pages, and at
    sub rbx,r12                         ; both ends
    shr rbx,30
    add rbx,8
.count:
    mov rax,rbx
    call tables_short
    jc .locked
    mov rdi,r12
    mov rsi,r12
    mov r8,r13
    sub r8,r12
    shr r8,12
    mov r9d,r14d
    call map_pages
    test ebp,4
    jz .release                         ; no CPU remembers that there was nothing
    call tlb_flush
.release:
    call tables_release
    test ebp,1
    jz .done
    mfence
.flush:
    clflush [r12]
    add r12,64
    cmp r12,r13
    jb .flush
    mfence
.done:
    pop rax
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.locked:
    call tables_release
.refuse:
    pop rax
    xor eax,eax
    jmp .ret

; rdi = array of page addresses, rsi = their number -> rax = address where they
; follow each other, or 0. The page before and the one after are not mapped.
; They have the type of memory_type now.
pages_view:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    xor r15d,r15d
    lea rax,[rsi-1]
    cmp rax,VIEWS_PAGES-2
    jae .ret
    call tables_acquire
    mov rdi,[views_table]
    lea r8,[rdi+VIEWS_PAGES*8]
.find:                                  ; a run of r13+2 free entries
    mov rcx,r8
    sub rcx,rdi
    shr rcx,3
    xor eax,eax
    repne scasq                         ; the next free one, or the end
    sub rdi,8
    mov rbx,rdi
    lea rcx,[r13+2]
    lea rax,[rdi+rcx*8]
    cmp rax,r8
    ja .release
    xor eax,eax
    repe scasq
    jne .find
    add rbx,8
    xor r14d,r14d
.page:
    mov rdi,[r12+r14*8]
    call translate_cpu
    test edx,edx
    jz .undo
    cmp rax,[r12+r14*8]
    jne .undo
    test eax,4095
    jnz .undo
    mov r8,rax
    call leaf_type
    or rax,r8
    or al,3
    mov [rbx+r14*8],rax
    inc r14
    cmp r14,r13
    jb .page
    mov r15,rbx
    sub r15,[views_table]
    shl r15,9
    mov rax,VIEWS_VA
    add r15,rax
    jmp .release
.undo:                                  ; nobody has used these yet
    mov rdi,rbx
    mov rcx,r14
    xor eax,eax
    rep stosq
.release:
    call tables_release
.ret:
    mov rax,r15
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rdi = address from pages_view. Any other one stops the CPU.
view_free:
    mov rax,VIEWS_VA+4096
    sub rdi,rax
    test edi,4095
    jnz .bad
    shr rdi,12
    cmp rdi,VIEWS_PAGES-2
    jae .bad
    shl rdi,3
    add rdi,[views_table]
    call tables_acquire
    cmp qword [rdi],0
    jne .bad_locked
    add rdi,8
    cmp qword [rdi],0
    je .bad_locked
    xor eax,eax
.next:
    stosq
    cmp [rdi],rax
    jne .next
    call tlb_flush
    jmp tables_release
.bad_locked:
    call tables_release
.bad:
    ud2

; rdi = address in the last 2 GiB, rsi = physical address, both of a page, rdx =
; pages, ecx = type as for memory_type: map them there -> rax = the address, or 0:
; not possible, or something is there already
; The type must be the one they have at their physical address.
LAST_VA         equ 0xffffffff80000000
pages_map:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov rbx,rsi
    mov r13,rdx
    mov r14d,ecx
    mov rax,rdi
    or rax,rsi
    test eax,4095
    jnz .refuse
    call last_range
    jc .refuse
    mov rax,rbx
    shr rax,47
    jnz .refuse
    call tables_acquire
    mov rdi,r12
    mov rdx,r13
    call range_open
    jc .locked
    or rbx,r14
    or rbx,3
    mov r11d,12                         ; small pages, so that pages_unmap never has
.map:                                   ; to split one
    call pte_slot
    mov [rax],rbx
    add rdi,4096
    add rbx,4096
    dec r13
    jnz .map
    call tables_release
    mov rax,r12
.ret:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.locked:
    call tables_release
.refuse:
    xor eax,eax
    jmp .ret

; Needs the lock. rdi = address, rdx = pages -> CF = 1 if something is mapped there, or
; there are not enough page tables for them. Preserves rdi.
range_open:
    mov r8,rdx
    mov rax,rdx                         ; at most
    shr rax,9
    add rax,4
    call tables_short
    jc .ret
    push rdi
.check:
    call translate_cpu
    cmp edx,1
    cmc
    jc .taken
    add rdi,4096
    dec r8
    jnz .check
    clc
.taken:
    pop rdi
.ret:
    ret

; rdi = address in the lower half, rsi = address of mapped pages, rdx = their number:
; map them at rdi too, with the type they have now -> rax = rdi, or 0: not possible, or
; something is there already
pages_also:
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    xor r14d,r14d
    call tables_acquire
    call range_open
    jc .release
    mov r14,rbx
.map:
    mov rdi,r12
    call translate_cpu
    mov r8,rax
    call leaf_type
    or r8,rax
    or r8,3
    mov rdi,rbx
    mov r11d,12
    call pte_slot
    mov [rax],r8
    add rbx,4096
    add r12,4096
    dec r13
    jnz .map
.release:
    call tables_release
    mov rax,r14
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rdi = start, rsi = end: undo all of pages_also there
also_unmap:
    push rbx
    mov rbx,rsi
    call tables_acquire
.next:
    cmp rdi,rbx
    jae .done
    call translate_cpu
    test edx,edx
    jz .skip
    mov r11d,12
    call pte_slot
    mov qword [rax],0
.skip:
    add rdi,4096
    jmp .next
.done:
    call tlb_flush
    call tables_release
    pop rbx
    ret

; rdi = address from pages_map, rdx = its pages. Anything else stops the CPU.
pages_unmap:
    test edi,4095
    jnz .bad
    call last_range
    jc .bad
    mov r8,rdx
    mov r9,rdi
    mov r10,rdx
    call tables_acquire
.check:                                 ; all of them, before any is gone
    call translate_cpu
    test edx,edx
    jz .bad_locked
    add rdi,4096
    dec r8
    jnz .check
    mov rdi,r9
    mov r11d,12
.next:
    call pte_slot
    mov qword [rax],0
    add rdi,4096
    dec r10
    jnz .next
    call tlb_flush
    jmp tables_release
.bad_locked:
    call tables_release
.bad:
    ud2

; -> CF = 1 unless the rdx pages at rdi are in the last 2 GiB. Clobbers rax, rcx.
last_range:
    mov rax,LAST_VA
    mov rcx,rdi
    sub rcx,rax
    jc .ret
    shr rcx,12                          ; pages before them
    lea rax,[rdx-1]
    cmp rax,0x80000
    cmc
    jc .ret
    add rax,rcx
    cmp rax,0x80000
    cmc
.ret:
    ret

; Make every CPU forget the mappings it remembers; none of them are global. Needs
; the lock.
tlb_flush:
    push rbx
    push r12
    mov rax,cr3
    mov cr3,rax
    call cpu_offset
    mov r12,[cpu_areas]
    lea rbx,[r12+rax]                   ; this CPU's area; no area for the boot CPU
    jnc .areas
    mov dword [boot_flush],1
    mov edx,[boot_cpu_id]
    mov eax,ICR_NMI
    call send_ipi
.areas:
    mov r8d,[cpu_count]
.send:
    sub r8d,1
    jb .sent
    cmp r12,rbx
    je .skip
    mov eax,[r12+CPU_STATE]
    sub eax,CPU_READY
    cmp eax,CPU_BUSY-CPU_READY
    ja .skip                            ; not running
    mov dword [r12+CPU_FLUSH],1
    mov edx,[r12+CPU_ID]
    mov eax,ICR_NMI
    call send_ipi
.skip:
    add r12,CPU_AREA
    jmp .send
.sent:
    pause
    cmp dword [boot_flush],0
    jne .sent
    mov r12,[cpu_areas]
    mov r8d,[cpu_count]
.wait:
    sub r8d,1
    jb .ret
.again:
    cmp dword [r12+CPU_FLUSH],0
    je .next
    pause
    cmp dword [r12+CPU_STATE],CPU_DEAD
    jne .again
.next:
    add r12,CPU_AREA
    jmp .wait
.ret:
    pop r12
    pop rbx
    ret

; Vector 2, on a stack of its own
nmi:
    push rax
    push rcx
    call cpu_offset
    lea rcx,[boot_flush]
    jnc .flag
    add rax,[cpu_areas]
    lea rcx,[rax+CPU_FLUSH]
.flag:
    cmp dword [rcx],0
    je .other
    mov rax,cr3
    mov cr3,rax
    mov dword [rcx],0
    lea rax,[cpu_halt.hlt]
    cmp [rsp+32],rax                    ; the RIP
    jne .return
    inc qword [rsp+32]                  ; an interrupt that ends this HLT may come
.return:                                ; before it now: look again instead
    pop rcx
    pop rax
    add rsp,16
    iretq
.other:                                 ; from the hardware: report it
    pop rcx
    pop rax
    jmp exception

; rax = CPU_AREA of a CPU that crashed. Tables are complete at any time, so the
; others can go on. Preserves rax.
maps_cpu_dead:
    cmp [tables_lock+LOCK_OWNER],rax
    je tables_release
    ret

; The `maps` command: the parts of the test passed as bits, on this CPU while
; another one looks on, and the other way around.
maps_status:
    push rbx
    push r12
    call first_ready_cpu
    mov rbx,rax
%if CPU_FAULT_TEST
    mov rdi,rbx                         ; crashes with the lock, reading past a view
    lea rsi,[.read_past]
    call cpu_run
    mov rdi,rbx
    call cpu_wait
    call first_ready_cpu
    mov rbx,rax
%endif
    mov rdi,rbx
    test rbx,rbx
    jz .here
    lea rsi,[maps_watch]
    xor edx,edx
    call cpu_run
.here:
    mov rdi,rbx
    call maps_test
    mov r12,rax
    field k_threads_here,r12
    xor r12d,r12d
    test rbx,rbx
    jz .print
    mov rdi,rbx
    call cpu_wait
    jc .print                           ; it crashed
    mov rdi,rbx
    lea rsi,[maps_test]
    mov edx,1
    call cpu_run
    mov rdi,rbx
    call maps_watch
    mov rdi,rbx
    call cpu_wait
    jc .print
    mov r12,rax
.print:
    field k_threads_other,r12
    pop r12
    pop rbx
    jmp nl
%if CPU_FAULT_TEST
.read_past:
    call page_alloc
    push rax
    mov rdi,rsp
    mov esi,1
    call pages_view
    pop rcx
    call tables_acquire
    mov eax,[rax+4096]
    ud2                                 ; not reached
%endif

; Read what watch_at points to over and over, into watch_seen. 0: read nothing,
; -1: stop. rdi = CPU_AREA to stop for if that CPU crashes, or 0
maps_watch:
    pause
    test rdi,rdi
    jz .look
    cmp dword [rdi+CPU_STATE],CPU_DEAD
    je .ret
.look:
    mov rax,[watch_at]
    test rax,rax
    jz .seen
    cmp rax,-1
    je .ret
    mov eax,[rax]
.seen:
    mov [watch_seen],eax
    jmp maps_watch
.ret:
    mov qword [watch_at],0              ; for the next time
    ret

MAPS_TEST_PAGES equ 2048                ; 8 MiB: three large pages wherever it is

; rdi = 1 if another CPU runs maps_watch -> rax = parts passed
maps_test:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r14,rdi
    xor ebp,ebp
    mov edi,MAPS_TEST_PAGES
    mov rsi,-1
    call pages_alloc
    mov r12,rax
    test rax,rax
    jz .ret
    ; 1: the type changes for these pages only, from inside a large page to
    ; inside another, and what they hold does not
    lea rbx,[rax+0x1fffff]
    and rbx,-0x200000
    xor ecx,ecx
.fill:
    lea rax,[rbx+rcx]
    mov [rax],rax
    add ecx,4096
    cmp ecx,0x600000
    jb .fill
    mov edx,WC_BITS
    call .change
    jne .typed
    mov edx,UC_BITS
    call .change
    jne .typed
    xor edx,edx
    call .change
    jne .typed
    mov rdi,rbx
    xor esi,esi
    mov edx,UC_BITS
    call memory_type                    ; nothing
    mov r13,rax
    mov rdi,-4096
    mov esi,8192
    mov edx,UC_BITS
    call memory_type                    ; past the end
    or r13,rax
    mov rdi,1<<62
    mov esi,1
    mov edx,UC_BITS
    call memory_type                    ; there is no such address
    or r13,rax
    jnz .typed
    mov edi,0xfed40123                  ; not mapped so far, and not read
    mov esi,16
    mov edx,UC_BITS
    call memory_type
    cmp eax,0xfed40123
    jne .typed
    mov edi,0xfed40000
    call translate_cpu
    call leaf_type
    cmp eax,UC_BITS
    jne .typed
    or ebp,1
.typed:
    ; 2: pages in any order, with their type; a full window, and none left behind
    mov dword [rbx],1
    mov dword [rbx+0x3000],2
    mov rdi,rbx
    mov esi,4096
    mov edx,WC_BITS
    call memory_type
    lea rax,[rbx+0x3000]
    push rbx
    push rax
    mov rdi,rsp
    mov esi,2
    call pages_view
    mov r13,rax
    pop rax
    pop rcx
    test r13,r13
    jz .viewed
    cmp dword [r13],2
    jne .viewed
    cmp dword [r13+4096],1
    jne .viewed
    lea rdi,[r13+4096]
    call translate_cpu
    call leaf_type
    cmp eax,WC_BITS
    jne .viewed
    lea rdi,[r13-4096]
    call translate_cpu
    mov r8d,edx
    lea rdi,[r13+8192]
    call translate_cpu
    or r8d,edx
    jnz .viewed
    mov rdi,r12
    mov esi,VIEWS_PAGES-1
    call pages_view                     ; too many
    test rax,rax
    jnz .viewed
    push 0x123                          ; not a page
    push rbx
    mov rdi,rsp
    mov esi,2
    call pages_view
    pop rcx
    pop rcx
    test rax,rax
    jnz .viewed
    mov rdi,r13
    call view_free
    mov rdi,r13
    call translate_cpu
    test edx,edx
    jnz .viewed
    or ebp,2
.viewed:
    mov rdi,rbx
    mov esi,4096
    xor edx,edx
    call memory_type
    ; 4: this CPU, and the one that looks on, see the second page at the address of
    ; the first
    mov rdi,rbx
    mov esi,1
    call .show
    jne .unseen
    mov r13,rdx
    lea rdi,[rbx+0x3000]
    mov esi,2
    call .show
    jne .unseen
    cmp rdx,r13
    jne .unseen
    or ebp,4
.unseen:
    ; 8: the last 2 GiB can be mapped too, to the last page, once at a time
    mov rdi,-0x2000
    lea rsi,[rbx+0x2000]
    mov edx,2
    xor ecx,ecx
    call pages_map
    cmp rax,-0x2000
    jne .free
    mov r13,rax
    cmp dword [rax+0x1000],2
    jne .free
    mov rdi,-0x1000
    mov rsi,rbx
    mov edx,1
    xor ecx,ecx
    call pages_map                      ; taken
    mov r14,rax
    mov rdi,-0x1000
    mov rsi,rbx
    mov edx,2
    xor ecx,ecx
    call pages_map                      ; past the end
    or r14,rax
    mov rdi,r13
    mov edx,2
    call pages_unmap
    mov rdi,-0x1000
    call translate_cpu
    or edx,r14d
    jnz .free
    mov rdi,LAST_VA                     ; more than one page table, in two parts
    mov rsi,rbx
    mov edx,600
    xor ecx,ecx
    call pages_map
    test rax,rax
    jz .free
    mov rdi,LAST_VA
    mov edx,3
    call pages_unmap
    mov rax,LAST_VA+0x3000
    mov r13d,[rax]
    lea rdi,[rax]
    mov edx,597
    call pages_unmap
    cmp r13d,2
    jne .free
    or ebp,8
.free:
    mov rdi,r12
    mov esi,MAPS_TEST_PAGES
    call pages_free
.ret:
    mov qword [watch_at],-1
    mov eax,ebp
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Give some pages from rbx on the type edx -> ZF = 1 if that is what happened
.change:
    push r13
    mov r13d,edx
    lea rdi,[rbx+0x1fd005]
    mov esi,0x204000                    ; the last byte is in one page more
    call memory_type
    lea rdi,[rbx+0x1fd005]
    cmp rax,rdi
    jne .changed
    xor r8d,r8d
.page:
    lea rdi,[rbx+r8]
    call translate_cpu
    cmp rax,rdi
    jne .changed
    cmp [rdi],rdi
    jne .changed
    call leaf_type
    mov ecx,r13d
    lea edx,[r8-0x1fd000]
    cmp edx,0x205000
    jb .expect
    xor ecx,ecx
.expect:
    cmp eax,ecx
    jne .changed
    add r8d,4096
    cmp r8d,0x600000
    jb .page
.changed:
    pop r13
    ret

; Show page rdi, which holds esi, to this CPU and, if r14 is not 0, the other one
; -> ZF = 1 if they saw that, rdx = where. The view is gone again.
.show:
    push r12
    push r13
    mov r13d,esi
    push rdi
    mov rdi,rsp
    mov esi,1
    call pages_view
    pop rcx
    mov r12,rax
    test rax,rax
    jz .hidden
    mov [watch_at],rax
    call .await
    cmp [r12],r13d
    je .shown
    xor eax,eax
.shown:
    push rax
    mov qword [watch_at],0
    xor r13d,r13d
    call .await                         ; it no longer reads there
    mov rdi,r12
    call view_free
    pop rax
    mov rdx,r12
.hidden:
    cmp eax,1
    pop r13
    pop r12
    ret

; Wait up to a second -> eax = 1 once the other CPU has seen r13d
.await:
    test r14,r14
    jz .saw
    call net_now_ms
    lea rcx,[rax+1000]
.look:
    pause
    cmp [watch_seen],r13d
    je .saw
    call net_now_ms
    cmp rax,rcx
    jb .look
    xor eax,eax
    ret
.saw:
    mov eax,1
    ret

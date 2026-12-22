; ============================================================================
; memory.inc - Allocate and free memory while running
;
; pages_alloc hands out contiguous pages, optionally below an address that a
; device can reach. page_map has a byte PAGE_* for each page, so that a freed
; block finds free neighbours to merge with at once. A free block is on one
; list, and is described in its first page and at B_START in its last.
;
; mem_alloc is for any size, zeroed. Up to HEAP_SMALL it rounds up to a power of
; two, and aligns to that; it cuts pages into such blocks, which stay with that
; size. Larger ones get pages of their own.
;
; Any CPU may call these. Freeing what is not allocated stops the CPU (ud2). If a
; CPU crashes in here, the memory that was free is lost, and the others go on.
; All memory is mapped at its physical address.
; ============================================================================

B_NEXT          equ 0                   ; dq
B_PREV          equ 8                   ; dq
B_PAGES         equ 16                  ; dq
B_START         equ 24                  ; dq the block's address

PAGE_NONE       equ 0                   ; never ours
PAGE_USED       equ 1                   ; by pages_alloc
PAGE_FREE       equ 2
PAGE_LARGE      equ 3                   ; first page of a large block of mem_alloc
PAGE_MORE       equ 4                   ; and its other pages
PAGE_SMALL      equ 5                   ; + class: cut into small blocks

H_NEXT          equ 0                   ; dq next free small block
H_FREE          equ 8                   ; dq HEAP_FREE xor the address, if free
HEAP_FREE       equ 0x6565726670616568
HEAP_MIN_SHIFT  equ 4                   ; class 0: 16 bytes
HEAP_SMALL      equ 1<<(HEAP_MIN_SHIFT+HEAP_CLASSES-1)

; %1 = address in one of our pages -> its byte in page_map
%macro page_entry 1
    shr %1,12
    add %1,[page_map]
%endmacro

; Free all ordinary memory in the firmware's map. Needs the final page tables.
memory_init:
    push rbx
    lea rbx,[.highest]
    call each_region
    lea rbx,[.place]
    call each_region
    cmp qword [page_map],0
    je fail
    call pages_reset
    lea rbx,[.free]
    call each_region
    pop rbx
    ret
.highest:
    shr rsi,12
    cmp rsi,[page_count]
    jbe .ret
    mov [page_count],rsi
.ret:
    ret
.place:                                 ; page_map is at the start of a region
    cmp qword [page_map],0
    jne .ret
    mov rcx,[page_count]
    inc rcx                             ; what ends a large block, always
    sub rsi,rdi
    cmp rsi,rcx
    jb .ret
    mov [page_map],rdi
    mov al,PAGE_NONE
    rep stosb
    ret
.free:
    cmp rdi,[page_map]
    jne .whole
    add rdi,[page_count]
    add rdi,4096                        ; + 1 byte, rounded up
    and rdi,-4096
.whole:
    sub rsi,rdi
    jbe .ret
    shr rsi,12
    mov r10,rdi
    mov r8,rdi
    shr r8,12
    mov r9,[page_map]
    add r9,r8
    call memory_acquire
    jmp pages_free.mark                 ; the map is new: nothing to check

; No free blocks. Clobbers rax.
pages_reset:
    lea rax,[pages_list]
    mov [rax+B_NEXT],rax
    mov [rax+B_PREV],rax
    mov qword [pages_left],0
    ret

; Call rbx for each region of memory we may use, from rdi up to rsi
each_region:
    push r12
    push r13
    mov r12,[map_ptr]
    mov r13,[map_len]
    add r13,r12
.next:
    cmp dword [r12],7                   ; EfiConventionalMemory
    jne .skip
    test byte [r12+32],8                ; can be cached (WB)
    jz .skip
    mov rdi,[r12+8]
    mov rsi,[r12+24]
    shl rsi,12
    add rsi,rdi
    mov eax,0x100000                    ; some firmware writes below 1 MiB
    cmp rdi,rax
    cmovb rdi,rax
%ifdef QWEN35_ENGINE
    push rdi                            ; the arena hides what is at its address
    push rsi
    mov eax,Q35_ARENA_VA
    cmp rsi,rax
    cmova rsi,rax
    call .piece
    pop rsi
    pop rdi
    mov eax,Q35_ARENA_END
    cmp rdi,rax
    cmovb rdi,rax
%endif
    call .piece
.skip:
    add r12,[desc_size]
    cmp r12,r13
    jb .next
    pop r13
    pop r12
    ret
.piece:
    cmp rdi,rsi
    jae .none
    jmp rbx
.none:
    ret

; Take and release the lock. Both preserve all registers.
memory_acquire:
    spin_acquire memory_lock
    ret

memory_release:
    spin_release memory_lock
.ret:
    ret

; rax = CPU_AREA of a CPU that crashed. If it held the lock, the lists may be
; broken: drop them, and let the others go on without that memory. Preserves rax.
memory_cpu_dead:
    cmp [memory_lock+LOCK_OWNER],rax
    jne .ret
    push rax
    call pages_reset
    xor eax,eax
    lea rdi,[heap_free]
    mov ecx,HEAP_CLASSES
    rep stosq
    mov rdi,[page_map]
    mov rcx,[page_count]
.page:
    cmp byte [rdi],PAGE_FREE
    jne .keep
    mov byte [rdi],PAGE_USED
.keep:
    inc rdi
    dec rcx
    jnz .page
    pop rax
    jmp memory_release
.ret:
    ret

; Put the free block rdi of rsi pages on the list. Clobbers rax and rcx.
block_push:
    lea rax,[pages_list]
    mov rcx,[rax+B_NEXT]
    mov [rdi+B_NEXT],rcx
    mov [rdi+B_PREV],rax
    mov [rcx+B_PREV],rdi
    mov [rax+B_NEXT],rdi
    mov [rdi+B_PAGES],rsi
    mov rax,rsi
    shl rax,12
    mov [rdi+rax-4096+B_START],rdi
    ret

; Take the free block rax off the list. Clobbers rcx and rdx.
block_unlink:
    mov rcx,[rax+B_NEXT]
    mov rdx,[rax+B_PREV]
    mov [rdx+B_NEXT],rcx
    mov [rcx+B_PREV],rdx
    ret

; -> rax = one page, or 0
page_alloc:
    mov edi,1
    mov rsi,-1
; rdi = pages, rsi = physical address they must end at or below (-1: anywhere)
; -> rax = their address, not zeroed, or 0
pages_alloc:
    xor eax,eax
    test rdi,rdi
    jz .ret
    call memory_acquire
    lea r9,[pages_list]
    mov rax,r9
.next:
    mov rax,[rax+B_NEXT]
    cmp rax,r9
    je .none
    mov r10,[rax+B_PAGES]
    sub r10,rdi                         ; what remains
    jb .next
    mov r8,rdi
    shl r8,12
    add r8,rax                          ; the end of what is taken
    cmp r8,rsi
    ja .next
    call block_unlink
    sub [pages_left],rdi
    mov r9,rax
    mov rcx,rdi
    mov rdi,rax
    page_entry rdi
    mov al,PAGE_USED
    rep stosb
    mov rdi,r8
    mov rsi,r10
    test rsi,rsi
    jz .taken
    call block_push
.taken:
    mov rax,r9
    jmp memory_release
.none:
    xor eax,eax
    call memory_release
.ret:
    ret

; rdi = address from pages_alloc, rsi = its pages. A part of them is fine too.
pages_free:
    test rsi,rsi
    jz memory_release.ret
    call memory_acquire
    test edi,4095
    jnz .bad
    mov rdx,[page_count]
    mov r8,rdi
    shr r8,12                           ; number of the first page
    cmp r8,rdx
    jae .bad
    sub rdx,r8
    cmp rsi,rdx
    ja .bad
    mov r9,[page_map]
    add r9,r8
    mov r10,rdi
    mov rdi,r9
    mov rcx,rsi
    mov al,PAGE_USED
    repe scasb
    jne .bad
.mark:
    mov rdi,r9
    mov rcx,rsi
    mov al,PAGE_FREE
    rep stosb
    add [pages_left],rsi
    cmp byte [rdi],PAGE_FREE            ; the page after: page_map has one more
    jne .no_next
    mov rax,rsi
    shl rax,12
    add rax,r10
    call block_unlink
    add rsi,[rax+B_PAGES]
.no_next:
    mov rdi,r10
    test r8,r8
    jz .no_previous
    cmp byte [r9-1],PAGE_FREE
    jne .no_previous
    mov rax,[rdi-4096+B_START]
    call block_unlink
    add rsi,[rax+B_PAGES]
    mov rdi,rax
.no_previous:
    call block_push
    jmp memory_release
.bad:
    call memory_release
    ud2

; rdi = bytes -> rax = zeroed memory, or 0
mem_alloc:
    push rbx
    push r12
    cmp rdi,HEAP_SMALL
    ja .large
    cmp rdi,1
    adc rdi,-1                          ; bytes - 1, or 0
    or edi,(1<<HEAP_MIN_SHIFT)-1
    bsr ecx,edi
    lea ebx,[rcx+1-HEAP_MIN_SHIFT]      ; class
    mov r12d,2
    shl r12d,cl                         ; bytes
    call memory_acquire
.take:
    lea rdx,[heap_free]
    mov rax,[rdx+rbx*8]
    test rax,rax
    jz .refill
    mov rcx,[rax+H_NEXT]
    mov [rdx+rbx*8],rcx
    call memory_release
    mov ecx,r12d
    shr ecx,3
    jmp .zero
.refill:
    call memory_release
    call page_alloc
    test rax,rax
    jz .ret
    mov rcx,rax
    page_entry rcx
    lea edx,[rbx+PAGE_SMALL]
    mov [rcx],dl
    mov r8,HEAP_FREE
    lea r9,[rax+4096]
    mov rcx,rax
.cut:
    mov rdx,rcx
    xor rdx,r8
    mov [rcx+H_FREE],rdx
    mov r10,rcx                         ; the last one, in the end
    add rcx,r12
    mov [r10+H_NEXT],rcx
    cmp rcx,r9
    jb .cut
    lea rdx,[heap_free]
    call memory_acquire
    inc qword [heap_pages]
    mov rcx,[rdx+rbx*8]
    mov [r10+H_NEXT],rcx
    mov [rdx+rbx*8],rax
    jmp .take
.large:
    xor eax,eax
    add rdi,4095
    jc .ret
    shr rdi,12
    mov rbx,rdi
    mov rsi,-1
    call pages_alloc
    test rax,rax
    jz .ret
    mov r8,rax
    mov rdi,rax
    page_entry rdi
    mov byte [rdi],PAGE_LARGE
    inc rdi
    lea rcx,[rbx-1]
    mov al,PAGE_MORE
    rep stosb
    mov rax,r8
    mov rcx,rbx
    shl rcx,9
.zero:
    mov r8,rax
    mov rdi,rax
    xor eax,eax
    rep stosq
    mov rax,r8
.ret:
    pop r12
    pop rbx
    ret

; rdi = address from mem_alloc, or 0
mem_free:
    test rdi,rdi
    jz .ret
    mov rax,rdi
    shr rax,12
    cmp rax,[page_count]
    jae .bad
    add rax,[page_map]
    movzx ecx,byte [rax]
    sub ecx,PAGE_SMALL
    jb .large
    mov edx,1<<HEAP_MIN_SHIFT
    shl edx,cl
    dec edx
    test edi,edx
    jnz .bad                            ; not the start of a block
    lea rdx,[heap_free]
    mov r8,HEAP_FREE
    xor r8,rdi
    call memory_acquire
    cmp [rdi+H_FREE],r8
    je pages_free.bad
    mov [rdi+H_FREE],r8
    mov r8,[rdx+rcx*8]
    mov [rdi+H_NEXT],r8
    mov [rdx+rcx*8],rdi
    call memory_release
.ret:
    ret
.large:
    test edi,4095
    jnz .bad
    mov rdx,rax
    mov cl,PAGE_USED
    mov al,PAGE_LARGE
    lock cmpxchg [rdx],cl
    jne .bad
    xor esi,esi
.more:
    inc rsi
    cmp byte [rdx+rsi],PAGE_MORE
    jne pages_free
    mov [rdx+rsi],cl
    jmp .more
.bad:
    ud2

; The `memory` command: free pages, pages cut into small blocks, and the parts
; of the test passed as bits, on this CPU while another one runs it too.
memory_status:
    push rbx
    push r12
    push r13
    field k_memory_free,[pages_left]
    field k_memory_heap,[heap_pages]
    call pages_test
    mov r12d,eax
    mov r13,[pages_left]
    add r13,[heap_pages]
    call first_ready_cpu
    mov rbx,rax
    test rax,rax
    jz .here
    mov rdi,rax
%ifdef CPU_FAULT_TEST
    lea rsi,[.free_twice]
    inc qword [memory_faults]
    cmp qword [memory_faults],2
    jb .run
    lea rsi,[.free_inside]
    je .run
    cmp qword [memory_faults],4
    lea rsi,[.free_foreign]
    jb .run
    lea rsi,[.crash_locked]
.run:
%else
    lea rsi,[heap_test]
%endif
    mov edx,1
    call cpu_run
%ifdef CPU_FAULT_TEST
    mov rdi,rbx                         ; or heap_test could get the page it frees
    call cpu_wait
    xor edi,edi
    xchg rdi,[memory_kept]
    call mem_free
%endif
.here:
    mov edi,2
    call heap_test
    lea r12d,[r12+rax*2]
    mov eax,1                           ; no other CPU: nothing to fail there
    test rbx,rbx
    jz .other
    mov rdi,rbx
    call cpu_wait
    jnc .other
    xor eax,eax
.other:
    lea r12d,[r12+rax*4]
    mov rax,[pages_left]                ; nothing lost, nothing free twice
    add rax,[heap_pages]
    cmp rax,r13
    jne .print
    or r12d,8
.print:
    field k_passed,r12
    pop r13
    pop r12
    pop rbx
    jmp nl
%ifdef CPU_FAULT_TEST
.free_twice:
    mov edi,2
    mov rsi,-1
    call pages_alloc
    mov rbx,rax
    mov rdi,rax
    mov esi,2
    call pages_free
    lea rdi,[rbx+4096]
    mov esi,1
    jmp pages_free
.free_inside:
    mov edi,4*4096
    call mem_alloc
    mov [memory_kept],rax
    lea rdi,[rax+4096]
    jmp mem_free
.free_foreign:
    lea rdi,[guest_workspace]
    mov esi,1
    jmp pages_free
.crash_locked:
    call memory_acquire
    ud2
%endif

; -> eax = 1 if blocks obey the limit, and merge again whatever the order
pages_test:
    push rbx
    push r12
    push r13
    call .digest
    mov r12,rax
    mov r13d,0xf0231                    ; merge with none, maybe the next, both, the next
    call .take_and_free
    jz .bad
    mov r13d,0xf3210                    ; merge with the one before
    call .take_and_free
    jz .bad
    mov edi,4
    lea rsi,[rbx+4*4096]                ; where the last ones ended
    call pages_alloc
    test rax,rax
    jz .bad
    cmp rax,rbx
    ja .bad
    mov rdi,rax
    mov esi,4
    call pages_free
    mov rdi,rbx
    xor esi,esi
    call pages_free                     ; nothing
    mov edi,1
    mov esi,0x100000                    ; no memory of ours ends there
    call pages_alloc
    test rax,rax
    jnz .bad
    mov rdi,-1
    mov rsi,-1
    call pages_alloc                    ; more than there is
    test rax,rax
    jnz .bad
    call .digest
    cmp rax,r12
    sete al
    movzx eax,al
    jmp .ret
.bad:
    xor eax,eax
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; Take four pages, and free them one by one in the order of the digits of r13d
; -> rbx = their address, ZF = 1 if there are none
.take_and_free:
    mov edi,4
    mov rsi,-1
    call pages_alloc
    mov rbx,rax
    test rax,rax
    jz .taken
.part:
    mov edi,r13d
    and edi,15
    shl edi,12
    add rdi,rbx
    mov esi,1
    call pages_free
    shr r13d,4
    cmp r13d,15                         ; the mark after the last digit
    jne .part
    or eax,1
.taken:
    ret

; -> rax = a value that depends on every free block, but not on their order
.digest:
    mov rax,[pages_left]
    lea rdx,[pages_list]
    mov rcx,rdx
.block:
    mov rcx,[rcx+B_NEXT]
    cmp rcx,rdx
    je .digested
    imul r8,rcx,31
    add r8,[rcx+B_PAGES]
    imul r8,r8
    add rax,r8
    jmp .block
.digested:
    ret

HEAP_SLOTS      equ 64
HEAP_ROUNDS     equ 10000

; rdi = seed -> rax = 1 if blocks of random sizes, allocated and freed in random
; order, are zeroed, aligned, and keep what is written to them
heap_test:
    push rbx
    push r12
    push r13
    push r14
    mov r13,rdi
    mov edi,HEAP_SLOTS*16               ; dq address, qwords
    call mem_alloc
    test rax,rax
    jz .ret
    mov r12,rax
    mov r14d,HEAP_ROUNDS
.round:
    mov rax,r13                         ; xorshift64
    shl rax,13
    xor r13,rax
    mov rax,r13
    shr rax,7
    xor r13,rax
    mov rax,r13
    shl rax,17
    xor r13,rax
    mov ebx,r13d
    and ebx,HEAP_SLOTS-1
    shl ebx,4
    add rbx,r12
    cmp qword [rbx],0
    jne .full
    mov edi,r13d
    shr edi,16                          ; half of them below 64 KiB
    test r13d,HEAP_SLOTS
    jz .size
    and edi,2047                        ; and half small
.size:
    shr edi,3
    inc edi
    mov [rbx+8],rdi
    shl edi,3
    call mem_alloc
    test rax,rax
    jz .bad
    test al,15
    jnz .bad
    mov [rbx],rax
    mov rdi,rax
    mov rcx,[rbx+8]
    xor eax,eax
    repe scasq
    jne .bad
    mov rdi,[rbx]
    mov rcx,[rbx+8]
    mov rax,rbx                         ; differs per slot
    rep stosq
    jmp .next
.full:
    call .check
    jne .bad
.next:
    dec r14d
    jnz .round
    mov r14d,HEAP_SLOTS
    mov rbx,r12
.empty:
    cmp qword [rbx],0
    je .emptied
    call .check
    jne .bad
.emptied:
    add rbx,16
    dec r14d
    jnz .empty
    mov rdi,r12
    call mem_free
    mov eax,1
    jmp .ret
.bad:
    xor eax,eax
.ret:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Free the slot rbx -> ZF = 1 if it still held what was written
.check:
    mov rdi,[rbx]
    mov rcx,[rbx+8]
    mov rax,rbx
    repe scasq
    jne .differs
    mov rdi,[rbx]
    mov qword [rbx],0
    call mem_free
    cmp eax,eax
.differs:
    ret

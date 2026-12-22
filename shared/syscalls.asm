; ============================================================================
; syscalls.asm — Raw Linux x86-64 syscall wrappers & tiny formatting helpers
; Zero libc, zero external libraries.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%ifndef SSE2
%define SSE2 0
%endif
%if SSE2
%include "sse2_compat.inc"
%endif

section .text

global sys_openat_ro
global sys_openat_wr
global sys_close
global sys_fstat
global sys_mmap_file
global sys_mmap_anon
global sys_munmap
global sys_write_all
global sys_clock_ns
global sys_exit_group
%ifndef BARE_METAL
global sys_detect_cpus
%endif
global str_len
global str_eq
global parse_u64
global parse_f32
global write_cstr
global write_u64
global write_f64_2dp

; ----------------------------------------------------------------------------
; int64 sys_openat_ro(const char *path)
; rdi = path -> rax = fd (or negative errno)
; ----------------------------------------------------------------------------
sys_openat_ro:
    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    xor     edx, edx            ; O_RDONLY
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    ret

; ----------------------------------------------------------------------------
; int64 sys_openat_wr(const char *path)
; rdi = path -> rax = fd (or negative errno)
; ----------------------------------------------------------------------------
sys_openat_wr:
    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    mov     edx, O_WRONLY_CREAT_TR
    mov     r10d, MODE_0644
    mov     eax, SYS_openat
    syscall
    ret

; ----------------------------------------------------------------------------
; int64 sys_close(int fd)
; ----------------------------------------------------------------------------
sys_close:
    mov     eax, SYS_close
    syscall
    ret

; ----------------------------------------------------------------------------
; int64 sys_fstat(int fd, void *statbuf)
; ----------------------------------------------------------------------------
sys_fstat:
    mov     eax, SYS_fstat
    syscall
    ret

; ----------------------------------------------------------------------------
; void *sys_mmap_file(uint64 size, int fd)
; rdi = size, rsi = fd -> rax = mapped addr (or negative errno)
; ----------------------------------------------------------------------------
sys_mmap_file:
    mov     r8, rsi             ; fd
    mov     rsi, rdi            ; length
    xor     edi, edi            ; addr = NULL
    mov     edx, PROT_READ
    mov     r10d, MAP_PRIVATE
    xor     r9d, r9d            ; offset = 0
    mov     eax, SYS_mmap
    syscall
    ret

; ----------------------------------------------------------------------------
; void *sys_mmap_anon(uint64 size)
; rdi = size -> rax = mapped addr (zeroed, page-aligned)
; ----------------------------------------------------------------------------
sys_mmap_anon:
    mov     rsi, rdi            ; length
    xor     edi, edi            ; addr = NULL
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIV_ANON
    mov     r8, -1              ; fd = -1
    xor     r9d, r9d            ; offset = 0
    mov     eax, SYS_mmap
    syscall
    ret

; ----------------------------------------------------------------------------
; int64 sys_munmap(void *addr, uint64 size)
; ----------------------------------------------------------------------------
sys_munmap:
    mov     eax, SYS_munmap
    syscall
    ret

; ----------------------------------------------------------------------------
; int64 sys_write_all(int fd, const void *buf, uint64 len)
; Handles partial writes reliably. Returns 0 on success, <0 on error.
; ----------------------------------------------------------------------------
sys_write_all:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi            ; fd
    mov     r12, rsi            ; buf
    mov     r13, rdx            ; remaining
.loop:
    test    r13, r13
    jz      .done
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    mov     eax, SYS_write
    syscall
    cmp     rax, -4             ; EINTR
    je      .loop
    test    rax, rax
    jle     .err
    add     r12, rax
    sub     r13, rax
    jmp     .loop
.done:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret
.err:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 sys_clock_ns(void)
; Returns CLOCK_MONOTONIC time in nanoseconds.
; ----------------------------------------------------------------------------
sys_clock_ns:
    sub     rsp, 24             ; struct timespec { int64 tv_sec; int64 tv_nsec; }
    mov     edi, CLOCK_MONOTONIC
    mov     rsi, rsp
    mov     eax, SYS_clock_gettime
    syscall
    mov     rax, [rsp]          ; tv_sec
    imul    rax, rax, 1000000000
    add     rax, [rsp + 8]      ; + tv_nsec
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; void sys_exit_group(int code)
; ----------------------------------------------------------------------------
sys_exit_group:
    mov     eax, SYS_exit_group
    syscall
    hlt

%ifndef BARE_METAL
; ----------------------------------------------------------------------------
; uint64 sys_detect_cpus(void)
; Queries Linux sched_getaffinity(0, 128, buf) and counts allowed CPUs.
; Returns >= 1 in rax (falls back to 1 on error).
; ----------------------------------------------------------------------------
sys_detect_cpus:
    sub     rsp, 136                    ; 128B cpumask + 8B align (16B aligned)
    xor     edi, edi                    ; pid = 0 (calling thread)
    mov     esi, 128                    ; cpusetsize = 128 bytes
    mov     rdx, rsp
    mov     eax, SYS_sched_getaffinity
    syscall
    test    rax, rax
    jle     .fallback

    cmp     rax, 128
    jle     .len_ok
    mov     eax, 128
.len_ok:
    xor     ecx, ecx                    ; cpu count
    xor     r8d, r8d                    ; byte index
.byte_lp:
    cmp     r8, rax
    jae     .cnt_done
    movzx   edx, byte [rsp + r8]
.bit_lp:
    test    edx, edx
    jz      .bit_next
    lea     r9d, [edx - 1]
    and     edx, r9d
    inc     ecx
    jmp     .bit_lp
.bit_next:
    inc     r8
    jmp     .byte_lp

.cnt_done:
    test    ecx, ecx
    jz      .fallback
    mov     eax, ecx
    add     rsp, 136
    ret

.fallback:
    mov     eax, 1
    add     rsp, 136
    ret
%endif

%include "strfmt.inc"

section .rodata
align 16
d_ten:      dq 10.0
d_tenth:    dq 0.1
d_100:      dq 100.0
d_half:     dq 0.5
d_signbit:  dq 0x8000000000000000, 0

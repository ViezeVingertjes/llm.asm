; Rows of an expert times a vector on the CPU, in floats: AVX2, FMA and F16C.
; The blocks are read as they are in the GGUF file. x is not quantized.
;
; System V calls; rbx, rbp, r12-r15 are kept, all vector registers are not.
;   cpu_sums_32(rdi = x, rsi = out, edx = n)     sums of 32 floats, for Q4_K
;   cpu_sums_16(rdi = x, rsi = out, edx = n)     32 times the sums of 16 floats, for Q6_K
;   cpu_rows_q4k / cpu_rows_q6k(rdi = first row, rsi = x, rdx = its sums, ecx = rows,
;                               r8 = out, r9d = blocks per row)
;   cpu_silu_mul(rdi = g, rsi = u, rdx = out, ecx = n, xmm0 = factor)    out = silu(g) * u * factor

section .rodata
align 32
cpu_c_15:       times 8 dd 15
cpu_c_3:        times 8 dd 3
cpu_c_12:       times 8 dd 12
cpu_c_48:       times 8 dd 48
cpu_c_32f:      times 8 dd 32.0
cpu_c_one:      times 8 dd 1.0
cpu_c_sign:     times 8 dd 0x80000000
cpu_c_max:      times 8 dd 87.0
cpu_c_log2e:    times 8 dd 1.44269504088896341
cpu_c_ln2_hi:   times 8 dd 0.693359375
cpu_c_ln2_lo:   times 8 dd -2.12194440e-4
cpu_c_p5:       times 8 dd 1.9875691500e-4
cpu_c_p4:       times 8 dd 1.3981999507e-3
cpu_c_p3:       times 8 dd 8.3334519073e-3
cpu_c_p2:       times 8 dd 4.1665795894e-2
cpu_c_p1:       times 8 dd 1.6666665459e-1
cpu_c_p0:       times 8 dd 5.0000001201e-1

section .text
; ymm%1 = sum of its floats, in the low lane; clobbers xmm%2
%macro HSUM 2
    vextractf128 xmm%2, ymm%1, 1
    vaddps  xmm%1, xmm%1, xmm%2
    vmovhlps xmm%2, xmm%1, xmm%1
    vaddps  xmm%1, xmm%1, xmm%2
    vmovshdup xmm%2, xmm%1
    vaddss  xmm%1, xmm%1, xmm%2
%endmacro

cpu_sums_32:
    vmovups ymm0, [rdi]
    vaddps  ymm0, ymm0, [rdi + 32]
    vaddps  ymm0, ymm0, [rdi + 64]
    vaddps  ymm0, ymm0, [rdi + 96]
    HSUM    0, 1
    vmovss  [rsi], xmm0
    add     rdi, 128
    add     rsi, 4
    sub     edx, 32
    ja      cpu_sums_32
    ret

cpu_sums_16:
    vmovups ymm0, [rdi]
    vaddps  ymm0, ymm0, [rdi + 32]
    HSUM    0, 1
    vmulss  xmm0, xmm0, [rel cpu_c_32f]
    vmovss  [rsi], xmm0
    add     rdi, 64
    add     rsi, 4
    sub     edx, 16
    ja      cpu_sums_16
    ret

; 8 bytes hold 16 weights: the low nibbles belong to run %1, the high ones to run %1 + 1.
; %2 counts the four steps of a run; ymm2 and ymm3 collect the two runs.
%macro Q4K_STEP 2
    vpmovzxbd ymm4, [rdi + 16 + 16*%1 + 8*%2]
    vpand   ymm5, ymm4, ymm15
    vpsrld  ymm4, ymm4, 4
    vcvtdq2ps ymm5, ymm5
    vcvtdq2ps ymm4, ymm4
%if %2 = 0
    vmulps  ymm2, ymm5, [rax + 128*%1]
    vmulps  ymm3, ymm4, [rax + 128*%1 + 128]
%else
    vfmadd231ps ymm2, ymm5, [rax + 128*%1 + 32*%2]
    vfmadd231ps ymm3, ymm4, [rax + 128*%1 + 128 + 32*%2]
%endif
%endmacro

cpu_rows_q4k:
    push    rbx
    push    rbp
    push    r12
    push    r13
    mov     rbp, rsp
    sub     rsp, 32
    and     rsp, -32
    vmovdqa ymm15, [rel cpu_c_15]
.row:
    mov     rax, rsi                    ; x and its sums, from the first block
    mov     rbx, rdx
    mov     r10d, r9d
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
.block:
    prefetcht0 [rdi + 1024]
    prefetcht0 [rdi + 1024 + 64]
    prefetcht0 [rdi + 1024 + 128]
    ; Scales and minima 0-3: the low 6 bits of s[0-3] and s[4-7]. 4-7: 4 bits in s[8-11],
    ; the high 2 on top of the first ones.
    mov     r11d, [rdi + 4]
    mov     r12d, [rdi + 12]
    mov     r13d, r11d
    and     r11d, 0x3f3f3f3f
    vmovd   xmm6, r11d
    shr     r13d, 2
    and     r13d, 0x30303030
    mov     r11d, r12d
    and     r11d, 0x0f0f0f0f
    or      r13d, r11d
    vpinsrd xmm6, xmm6, r13d, 1         ; scales
    mov     r11d, [rdi + 8]
    mov     r13d, r11d
    and     r11d, 0x3f3f3f3f
    vmovd   xmm7, r11d
    shr     r13d, 2
    and     r13d, 0x30303030
    shr     r12d, 4
    and     r12d, 0x0f0f0f0f
    or      r13d, r12d
    vpinsrd xmm7, xmm7, r13d, 1         ; minima
    vpmovzxbd ymm6, xmm6
    vpmovzxbd ymm7, xmm7
    vcvtdq2ps ymm6, ymm6
    vcvtdq2ps ymm7, ymm7
    vmovd   xmm8, [rdi]
    vcvtph2ps xmm8, xmm8
    vmovshdup xmm9, xmm8
    vbroadcastss ymm8, xmm8
    vbroadcastss ymm9, xmm9
    vmulps  ymm6, ymm6, ymm8
    vmovaps [rsp], ymm6
    vmulps  ymm7, ymm7, [rbx]
    vfnmadd231ps ymm0, ymm7, ymm9
%assign q4_run 0
%rep 4
    Q4K_STEP q4_run, 0
    Q4K_STEP q4_run, 1
    Q4K_STEP q4_run, 2
    Q4K_STEP q4_run, 3
    vbroadcastss ymm10, [rsp + 4*q4_run]
    vbroadcastss ymm11, [rsp + 4*q4_run + 4]
    vfmadd231ps ymm0, ymm2, ymm10
    vfmadd231ps ymm1, ymm3, ymm11
%assign q4_run q4_run + 2
%endrep
    add     rdi, 144
    add     rax, 1024
    add     rbx, 32
    dec     r10d
    jnz     .block
    vaddps  ymm0, ymm0, ymm1
    HSUM    0, 1
    vmovss  [r8], xmm0
    add     r8, 4
    dec     ecx
    jnz     .row
    mov     rsp, rbp
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; 8 bytes of each of the two rows of low bits and of the high bits: 32 weights, 8 of each quarter.
; %1 half, %2 step. ymm2-ymm5 collect the quarters over two steps.
%macro Q6K_STEP 2
    vpmovzxbd ymm6, [rdi + 64*%1 + 8*%2]
    vpmovzxbd ymm7, [rdi + 64*%1 + 32 + 8*%2]
    vpmovzxbd ymm8, [rdi + 128 + 32*%1 + 8*%2]
    vpand   ymm9, ymm8, ymm14
    vpslld  ymm9, ymm9, 4
    vpand   ymm10, ymm6, ymm15
    vpor    ymm9, ymm9, ymm10           ; quarter 0
    vpand   ymm10, ymm8, ymm13
    vpslld  ymm10, ymm10, 2
    vpand   ymm11, ymm7, ymm15
    vpor    ymm10, ymm10, ymm11         ; 1
    vpand   ymm11, ymm8, ymm12
    vpsrld  ymm6, ymm6, 4
    vpor    ymm11, ymm11, ymm6          ; 2
    vpsrld  ymm8, ymm8, 2
    vpand   ymm8, ymm8, ymm12
    vpsrld  ymm7, ymm7, 4
    vpor    ymm8, ymm8, ymm7            ; 3
    vcvtdq2ps ymm9, ymm9
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm8, ymm8
%if %2 & 1
    vfmadd231ps ymm2, ymm9, [rax + 512*%1 + 32*%2]
    vfmadd231ps ymm3, ymm10, [rax + 512*%1 + 128 + 32*%2]
    vfmadd231ps ymm4, ymm11, [rax + 512*%1 + 256 + 32*%2]
    vfmadd231ps ymm5, ymm8, [rax + 512*%1 + 384 + 32*%2]
%else
    vmulps  ymm2, ymm9, [rax + 512*%1 + 32*%2]
    vmulps  ymm3, ymm10, [rax + 512*%1 + 128 + 32*%2]
    vmulps  ymm4, ymm11, [rax + 512*%1 + 256 + 32*%2]
    vmulps  ymm5, ymm8, [rax + 512*%1 + 384 + 32*%2]
%endif
%endmacro
; Add the quarters times their scales: %1 half, %2 = 0 or 1 for the first or second 16 weights
%macro Q6K_SCALE 2
    vbroadcastss ymm6, [rsp + 32*%1 + 4*%2]
    vbroadcastss ymm7, [rsp + 32*%1 + 4*%2 + 8]
    vfmadd231ps ymm0, ymm6, ymm2
    vfmadd231ps ymm1, ymm7, ymm3
    vbroadcastss ymm6, [rsp + 32*%1 + 4*%2 + 16]
    vbroadcastss ymm7, [rsp + 32*%1 + 4*%2 + 24]
    vfmadd231ps ymm0, ymm6, ymm4
    vfmadd231ps ymm1, ymm7, ymm5
%endmacro

cpu_rows_q6k:
    push    rbx
    push    rbp
    mov     rbp, rsp
    sub     rsp, 64
    and     rsp, -32
    vmovdqa ymm15, [rel cpu_c_15]
    vmovdqa ymm14, [rel cpu_c_3]
    vmovdqa ymm13, [rel cpu_c_12]
    vmovdqa ymm12, [rel cpu_c_48]
.row:
    mov     rax, rsi
    mov     rbx, rdx
    mov     r10d, r9d
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
.block:
    prefetcht0 [rdi + 1024]
    prefetcht0 [rdi + 1024 + 64]
    prefetcht0 [rdi + 1024 + 128]
    prefetcht0 [rdi + 1024 + 192]
    movzx   r11d, word [rdi + 208]
    vmovd   xmm8, r11d
    vcvtph2ps xmm8, xmm8
    vbroadcastss ymm8, xmm8
    vpmovsxbd ymm6, [rdi + 192]
    vpmovsxbd ymm7, [rdi + 200]
    vcvtdq2ps ymm6, ymm6
    vcvtdq2ps ymm7, ymm7
    vmulps  ymm6, ymm6, ymm8
    vmulps  ymm7, ymm7, ymm8
    vmovaps [rsp], ymm6
    vmovaps [rsp + 32], ymm7
    vfnmadd231ps ymm0, ymm6, [rbx]      ; weights are q - 32
    vfnmadd231ps ymm1, ymm7, [rbx + 32]
%assign q6_half 0
%rep 2
    Q6K_STEP q6_half, 0
    Q6K_STEP q6_half, 1
    Q6K_SCALE q6_half, 0
    Q6K_STEP q6_half, 2
    Q6K_STEP q6_half, 3
    Q6K_SCALE q6_half, 1
%assign q6_half q6_half + 1
%endrep
    add     rdi, 210
    add     rax, 1024
    add     rbx, 64
    dec     r10d
    jnz     .block
    vaddps  ymm0, ymm0, ymm1
    HSUM    0, 1
    vmovss  [r8], xmm0
    add     r8, 4
    dec     ecx
    jnz     .row
    mov     rsp, rbp
    pop     rbp
    pop     rbx
    ret

; exp(-g) as 2^n * e^r with |r| <= ln(2)/2 and Cephes' polynomial
cpu_silu_mul:
    vbroadcastss ymm15, xmm0
.next:
    vmovups ymm7, [rdi]
    vxorps  ymm1, ymm7, [rel cpu_c_sign]
    vminps  ymm1, ymm1, [rel cpu_c_max]
    vxorps  ymm2, ymm2, ymm2
    vsubps  ymm2, ymm2, [rel cpu_c_max]
    vmaxps  ymm1, ymm1, ymm2
    vmulps  ymm2, ymm1, [rel cpu_c_log2e]
    vroundps ymm2, ymm2, 0
    vfnmadd231ps ymm1, ymm2, [rel cpu_c_ln2_hi]
    vfnmadd231ps ymm1, ymm2, [rel cpu_c_ln2_lo]
    vmovaps ymm3, [rel cpu_c_p5]
    vfmadd213ps ymm3, ymm1, [rel cpu_c_p4]
    vfmadd213ps ymm3, ymm1, [rel cpu_c_p3]
    vfmadd213ps ymm3, ymm1, [rel cpu_c_p2]
    vfmadd213ps ymm3, ymm1, [rel cpu_c_p1]
    vfmadd213ps ymm3, ymm1, [rel cpu_c_p0]
    vmulps  ymm4, ymm1, ymm1
    vfmadd213ps ymm3, ymm4, ymm1
    vaddps  ymm3, ymm3, [rel cpu_c_one]
    vcvtps2dq ymm2, ymm2
    vpslld  ymm2, ymm2, 23
    vpaddd  ymm3, ymm3, ymm2
    vaddps  ymm3, ymm3, [rel cpu_c_one]
    vdivps  ymm3, ymm7, ymm3
    vmulps  ymm3, ymm3, [rsi]
    vmulps  ymm3, ymm3, ymm15
    vmovups [rdx], ymm3
    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    sub     ecx, 8
    ja      .next
    ret

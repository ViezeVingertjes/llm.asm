# SM61 (Pascal, GTX 1080 Ti) instruction macros

`sass_sm61.inc` encodes Maxwell/Pascal instructions with NASM alone. Nothing here has run on a card.

| File | What it is |
| --- | --- |
| `sass_sm61.inc` | One macro per instruction |
| `reference_sm61.ptx` | Our own PTX; `ptxas` compiles it for the byte comparison |
| `test_sass_sm61.py` | The checks |
| `dense/const_kernel.inc`, `dense/dot_kernel.inc` | Two small kernels, byte-equal to `ptxas` |

```sh
make -C 00-engine/kernels/sm61 test CUDA_BIN=/path/to/cuda/bin
```

`CUDA_BIN` needs `nvdisasm` and `ptxas` from CUDA 11.4 to 12.x (tested: 11.4.152 and 12.8, from the redistributable
archives `cuda_nvdisasm` and `cuda_nvcc`). They are test tools only. Without `CUDA_BIN` those tests are skipped.
A kernel says `%include "sass_sm61.inc"`; assemble it with `-I` of this directory.

## Writing code

Arguments are the operands, the control field, then an optional guard. `S_EXIT`, `S_BRA`, `S_SYNC` and `S_BRK` take the guard first, like the SM70 and SM86 macros.

```nasm
    S_FFMA   R8, REUSE(R5), C0(0x150), NEG(R9), CTRL_WAIT(1 << 5, 6)
    S_IADD   CC(R4), R4, IMM(4), CTRL_ALU(6), PRED_NP0
```

- Registers and predicates carry a tag, so a bare number is not an operand: write `IMM(4)`, and `PRED_NP0` for a negated predicate (`!P0` is an error). Only the 32I forms take a plain number.
- `b` operands are a register, `IMM(n)`, `C0(offset)` or `CB(bank, offset)`. Modifiers: `NEG`, `ABS`, `H1`, `REUSE`; `CC` on a destination.
- An immediate has 20 bits: signed for integers, the top 20 bits for FP32. The 32I forms take all 32 bits.
- Kernel parameters start at `c[0x0][0x140]` (0x160 on SM70 and SM86). The block size is at `c[0x0][0x8]`.
- Code is in 32-byte groups: a control word, then three instructions. The macros insert the control words. A label at the start of a group is a valid branch target.
- Start a kernel with `S_KERNEL name` and end it with `S_END_KERNEL`. `TIMES value -1 is negative` means that data stands in the middle of the code, or that the code does not start at a multiple of 32 bytes.
- `MUFU_SIN`, `MUFU_COS` and `MUFU_EX2` need `S_RRO` on their input.
- Diverging branches need `S_SSY` before and `S_SYNC` at the end of each path, or `S_PBK` and `S_BRK` to leave a loop.
- Not covered: LEA, PSETP, ISET, atomics, textures, FP64, and the FTZ, SAT and rounding modifiers of FP32 arithmetic.

## Control field

21 bits per instruction, three per control word, the first in the lowest bits; bit 63 is 0.

| Bits | Field | Meaning |
| --- | --- | --- |
| 0-3 | stall | cycles until this warp's next instruction. 0 issues it together with the next one, never twice in a row |
| 4 | no yield | 0 lets the scheduler prefer another warp. A stall of 12 or more counts in full only with 0: `CTRL_YLD`, `CTRL_WAIT_YLD` |
| 5-7 | write barrier | 0-5, set until the result is there; 7 is none |
| 8-10 | read barrier | 0-5, set until the source registers have been read; 7 is none |
| 11-16 | wait mask | bit *i* waits for barrier *i* |
| 17-19 | reuse | keep operand A, B or C for the next instruction; `REUSE()` sets it. FADD's second operand is in place C |

The meanings come from the maxas project's
[Control Codes](https://github.com/NervanaSystems/maxas/wiki/Control-Codes). `nvdisasm` confirms the reuse bits, stall 0,
and which instructions can set a barrier: it rejects a barrier on an instruction of fixed latency, and so do the macros.
S2R, MUFU, F2F, F2I, I2F, SHFL and all loads may set both barriers. STG, STS, BAR and MEMBAR write no register: read
barrier only.

The macros refuse a stall of 12 or more without yield on an instruction of fixed latency. `ptxas` does it now and then,
but in our kernels only where the next instruction waits for a barrier anyway.

## Latencies

The shortest distance that `ptxas` 12.8 left between two dependent instructions in our test kernels. None was measured on a card.

| From | To | Cycles |
| --- | --- | --- |
| FADD, FMUL, FFMA, FMNMX, IADD, ISCADD, XMAD, IDP, shifts, LOP, BFE, SEL, MOV | arithmetic | 6 |
| the same | carry used by an `_X` form | 6 |
| the same | address of LDG and STG, data of STG, source of MUFU, F2F, F2I and I2F | 2 |
| the same | address of LDS, source of SHFL | 4 |
| ISETP, FSETP | guard or source predicate | 13, with `CTRL_YLD(13)` |
| any that can set a barrier | use of the result | wait for the barrier |

- A barrier takes one more cycle to become active: stall at least 2 if the next instruction waits for it (maxas).
- A load reads its address late. Set a read barrier before you overwrite the address register.
- Loads of one kind end in order, so several can share a barrier. `S_DEPBAR_LE sb, n` waits until at most n are left.
- `ptxas` follows `BAR.SYNC` (stall 15) with `MEMBAR.CTA` when shared memory is read next.
- `ptxas` puts NOPs between a last store and EXIT. Our kernels keep them; the reason is not documented.

## Compared with SM86

| SM86 | SM61 |
| --- | --- |
| HMMA, IMMA, QMMA | none; FFMA for floats, IDP for int8 |
| IDP.4A (DP4A) | **the same instruction**: `S_IDP IDP_4A_S8 \| IDP_BS8`, fixed latency. `ptxas` accepts `dp4a` from sm_61 on, not on sm_60 |
| IMAD | three XMAD, below |
| IMAD.WIDE for addresses | `S_ISCADD CC(lo), i, C0(base), n`, `S_SHR_U32 t, i, IMM(32 - n)`, `S_IADD_X hi, t, C0(base + 4)` |
| HADD2, HFMA2 (FP16 arithmetic) | exist, but `ptxas` sets a barrier on them, so their latency is variable; no macros. They are slow on this card, so convert FP16 inputs to FP32 with `S_F2F F2F_F32_F16` (also with a barrier). NVIDIA gives GP102 a throughput ["similar to double precision"](https://developer.nvidia.com/blog/mixed-precision-programming-cuda-8/); spec databases say 1:64 of FP32. Unmeasured |
| LDSM | LDS |
| uniform registers | none; read `c[bank][offset]` as an operand |

`d = a * b + c` in 32 bits (`d` must be neither `a` nor `b`; `t` is a scratch register, none of `a`, `c` and `d`):

```nasm
    S_XMAD   0, d, a, b, c, CTRL_ALU(1)
    S_XMAD   XMAD_MRG, t, a, H1(b), RZ, CTRL_ALU(6)
    S_XMAD   XMAD_PSL | XMAD_CBCC, d, H1(a), H1(t), d, CTRL_ALU(6)
```

With a 16-bit `b` two are enough: `XMAD d, a, b, c` and `XMAD.PSL d, a.H1, b, d`. Here too `d` must be neither `a` nor `b`.

## Sources

Field positions: [envytools](https://github.com/envytools/envytools) `envydis/gm107.c`, Mesa's
`nv50_ir_emit_gm107.cpp` and [maxas](https://github.com/NervanaSystems/maxas), each confirmed with `nvdisasm`. No code was copied.

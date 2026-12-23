# `kernels/sm61/dense/`: GTX 1080 Ti (Pascal GP102) on Linux

**Status:** the driver part and five test programs. All five pass on a
GTX 1080 Ti with driver 580.196.07, without `nvidia-uvm` (2026-12-23, 21 of 21
runs). There is no inference engine for it yet.

`nvrm.asm` has the calls of [`sm70/dense/nvrm.asm`](../../sm70/dense/nvrm.asm)
and shares its includes. It needs NVIDIA's proprietary driver 580.x; the open
kernel modules do not support Pascal.

It does not use `nvidia-uvm`. The resource manager in `nvidia.ko` can own the
card's page tables itself: `RM_MAP_MEMORY_DMA` maps each buffer at the address
we choose, and channels run in that address space. On sm70 `nvidia-uvm` does
that work.

## On a machine with the card

```sh
make -C 00-engine/kernels/sm61/dense stages
sh 00-engine/kernels/sm61/dense/tests/run_stages.sh      # or: run_stages.sh <card number>
```

The script checks the driver version, runs the stages in order and stops at the
first failure. Each stage ends with one line, `PASS` or `FAIL` with the failed
call, its class or command and the status.

| Stage | Proves |
| --- | --- |
| 1 card | the driver accepts us; name, memory and classes of the card |
| 2 memory | system and video memory, mapped into the card and the program |
| 3 channel | the card reads our command ring and writes a semaphore |
| 4 copy | a copy engine moves 4 KiB and 64 MiB to video memory and back |
| 5 shader | one thread of `const_kernel.inc` stores a constant |

## Without a card

| Target | Does |
| --- | --- |
| `make test` | builds the stages; they are static and fail cleanly without a driver |
| `make check-headers` | compares every offset, number and launch field with NVIDIA's headers |
| `make test-fake` | runs the stages on a fake driver and card, and makes calls fail |

The last two need gcc and the paths `NVSRC` and `NVCLASS`; see the top of the
[`Makefile`](Makefile). The fake does not run shader code.

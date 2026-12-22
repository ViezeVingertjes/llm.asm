# AMD Polaris (RX 580, gfx803) — Bare-Metal UEFI Bring-Up

Status: **M2 PASS on real hardware** (RX 580 8 GB, `1002:67df` rev `e7`, Z170 +
Pentium G4400, UEFI GOP, no Linux running). The 256-thread gfx803 smoke kernel
dispatched and checked out: `out[0]=0x1000 out[255]=0x12FD`. **M2b PASS** as well:
SDMA0 copies sysmem↔VRAM, and the same kernel writes straight into system RAM
(`out[255]=0x22FD`). **M2c PASS**: the HAL entry points (`hal/gpu_ops.inc`)
alone run a 4×256-thread dispatch (`out[1023]=0x3BFD`). **M3a PASS**: the first
five gfx803 decode kernels match a CPU reference on the card. **M3b PASS**: the
Qwen3.5 decode kernels match a Python reference on the card. Each hardware step prints
its own result, so a failed boot log tells you which step to fix next.

| | |
|---|---|
| Target | `make TARGET=amd-polaris10` ([`targets/amd-polaris10.mk`](targets/amd-polaris10.mk)) |
| Driver | [`baremetal/drivers/amd_polaris10/`](baremetal/drivers/amd_polaris10/) |
| SKUs | `1002:67df` RX 470/480/570/580/590, `1002:6fdf` RX 580 2048SP, `1002:67c4` WX 7100, `1002:67c7` WX 5100 |
| Firmware | `polaris10_{smc,smc_sk,k_smc,k2_smc,rlc,ce,pfp,me,mec,sdma,sdma1}.bin` from linux-firmware, linked into the EFI image (~950 KiB) |
| Not covered | Polaris 11/12 (RX 460/550/560: different firmware), SDMA1, a snooped GART, most of the LLM kernel pack (see M3) |

## How it works

The UEFI GOP option ROM has already posted the ASIC: the memory controller is trained
and the display is running. The driver skips the VBIOS ATOM interpreter and power
management, but it **does** need the SMU, because that is the only way to load
microcode on Polaris:

1. **Probe**: match the PCI ID, enable MEM+BusMaster, then take BAR0 (VRAM, 64-bit), BAR2 (doorbells) and BAR5 (MMIO, 256 KiB). It prints `CONFIG_MEMSIZE`, `MC_VM_FB_LOCATION`, `GRBM/SRBM_STATUS` and the SMC die temperature.
2. **VRAM window**: the 64 KiB work area sits on the first 16 MiB boundary past the GOP scanout buffer, inside BAR0. Writing through BAR0 and reading back through `MM_INDEX/MM_DATA` proves that the BAR offset equals the VRAM offset.
3. **SMC** ([`polaris_smu.inc`](baremetal/drivers/amd_polaris10/polaris_smu.inc), from `polaris10_smumgr.c`): after the GOP the SMC RAM firmware is *not* running (`SMC_PC` is around `0x2A44`, below `0x20100`). `SMU_FIRMWARE.SMU_SEL` and the PCI revision pick the image, the same way `amdgpu_cgs_get_firmware_info` does (rev `e7` uses `polaris10_k_smc.bin`). The image is uploaded to SMC SRAM `0x20000` with auto-increment, and the SMC is started in protection mode (`SMU_MODE=1`: `PPSMC_MSG_Test`, then `SMU_STATUS` DONE|PASS) or in non-protection mode.
4. **LoadUcodes** (`smu7_request_smu_load_fw`): RLC, CE, PFP, ME, MEC (and the MEC jump table at `ALIGN(ucode_size, 4K)`), SDMA0 and SDMA1 are copied into VRAM, and a 9-entry `SMU_DRAMData_TOC` is built. The driver sends `SMU_DRAM_ADDR_HI/LO` (scratch), `DRV_DRAM_ADDR_HI/LO` (TOC) and `LoadUcodes(0x47E)`, then waits until `UcodeLoadStatus` (soft regs) contains the mask. On hardware it reads `0x5FE`.
5. **RLC + MEC up**: stop the RLC, soft-reset it, turn CGCG/CGLS and PG off, start F32, then `CP_MEC_CNTL=0`.
6. **HQD**: program ME1/pipe0/queue0 directly through `SRBM_GFX_CNTL` (no KIQ, no HWS, VMID 0). The wptr is rung through the **BAR2 doorbell** (`BIF_DOORBELL_APER_EN`, `CP_MEC_DOORBELL_RANGE`, `CP_HQD_PQ_DOORBELL_CONTROL`). This is the pre-KIQ `gfx_v8_0_cp_compute_resume` sequence.
7. **Dispatch**: send PM4 `SET_SH_REG` (PGM, RSRC, thread mgmt, user data), then `DISPATCH_DIRECT 1x1x1` and `RELEASE_MEM` (TC writeback + fence).
8. **Verify**: check `out[tid] == tid*3 + 0x1000` for all 256 threads. The kernel is 11 hand-encoded GCN3 instructions (14 dwords) that use `s_load` and a raw `buffer_store_dword` with a V#. It uses no FLAT, so the `SH_MEM_BASES` apertures don't matter.

Every buffer the GPU touches (ring, EOP, MQD, writeback, kernarg, code, output, ucode
images, SMU TOC and scratch) is in a 3 MiB VRAM work window.
VMID 0 runs with `VM_CONTEXT0` off, so GPU addresses are plain MC addresses
(`FB_LOCATION.BASE<<24 + offset`). No GART or page tables are needed for M2.

## M2b: SDMA and system memory

Source: [`polaris_sdma.inc`](baremetal/drivers/amd_polaris10/polaris_sdma.inc). It runs right after M2 passes.

1. **Sysmem pool**: the loader allocates 32 MiB (`EfiLoaderData`) before `ExitBootServices`, and `build_tables` maps it **write-combining**.
2. **SDMA0** (`sdma_v3_0_start`): the Polaris10 golden registers, a 4 KiB ring in VRAM, rptr writeback, and doorbell `0x1E0` through BAR2 (with an MMIO `RB_WPTR` fallback). A `WRITE_LINEAR` self-test runs first.
3. **GPU view of the pool**: the MC **AGP aperture** with `AGP_BASE=BOT=0`, so an MC address below the FB equals the physical address (GPU VA == PA). AGP accesses are not snooped. That is why the pool is WC: neither side caches it, so it stays coherent without flushes.
4. **`pol_sdma_copy(dst, src, bytes)`** splits a copy into `COPY_LINEAR` chunks of at most `0x3fffe0` bytes, up to 64 per batch, and waits on a `FENCE` in VRAM after each batch.
5. **Checks**: 1 MiB sysmem→VRAM, 1 MiB VRAM→sysmem, then the M2 kernel with its V# pointing into sysmem.

## M2c: the HAL (`hal/gpu_ops.inc`)

Source: [`polaris_hal.inc`](baremetal/drivers/amd_polaris10/polaris_hal.inc). `pol_hal_publish` fills `pol_gpu_ops` at run time.

| Entry | Polaris meaning |
|---|---|
| `probe_pci` | `gpu_match_pci_id` |
| `init_hw` | 1 if M2 to M2c passed at boot |
| `alloc(bytes, flags)` | `flags & 2`: zeroed WC sysmem, GPU VA == PA. Otherwise: VRAM MC address, 256 B aligned, inside the CPU-visible BAR0 window (`pol_hal_cpu_ptr` gives the CPU address) |
| `dma_copy(dst, src, bytes)` | `pol_sdma_copy` (SDMA0, synchronous) |
| `submit_compute(ib_va, dwords)` | PM4 `ACQUIRE_MEM` (invalidates the scalar, instruction and vector caches), `INDIRECT_BUFFER` on the MEC queue, then a 64-bit `RELEASE_MEM` to `pol_hal_fence_cpu`. Returns the fence value |
| `wait_u64(ptr, target)` | spins until `*ptr >= target`, with a 2 s timeout |
| `fill_launch(ib, code_va, code_bytes, kernarg_va, VGPRs\|SGPRs<<16, LDS bytes)` | writes 39 dwords of PM4 dispatch (block 256×1×1, grid 1×1×1). Patch `POL_LAUNCH_THREADS_X` (+27..29) and `POL_LAUNCH_GRID_X` (+35..37) for other shapes. The kernarg pointer arrives in `s[0:1]` and the workgroup IDs in `s2..s4` |
| `query_telemetry` | `pol_query_telemetry` (SMC die temperature, GUI busy) |

The M2 dispatch itself is built with `fill_launch`. The M2c check uses only these entry points: it uploads the code to VRAM with `dma_copy`, puts the kernarg, IB and output in sysmem, and launches 4 workgroups × 256 threads.

Expected log on this board:

```
M2b SDMA0 ring alive (WRITE_LINEAR) via doorbell 0x1E0
M2b AGP identity aperture, WC sysmem pool PA=...7230E000 AGP_TOP=...1D1
M2b SDMA sysmem->VRAM 1 MiB OK last=...12D6864F
M2b SDMA VRAM->sysmem 1 MiB OK first=...5A5A0000
*** M2b PASS: SDMA sysmem<->VRAM + compute->sysmem (256/256) *** out[255]=22FD
*** M2c PASS: HAL alloc/dma_copy/fill_launch/submit/wait_u64 - 1024 gfx803 threads *** out[1023]=3BFD
```

## M3: gfx803 kernel pack

The kernels live in [`kernels/gfx803/`](kernels/gfx803/) as LLVM AMDGPU assembly. [`tools/build_gfx803.py`](tools/build_gfx803.py) assembles them with `llvm-mc -mcpu=gfx803`, extracts `.text` into `build/gfx803_kernels.bin`, and writes `build/gfx803_kernels.inc` (blob offset, VGPRs|SGPRs, LDS bytes and block size per kernel) from the `// @k` lines. The Makefile runs it, and the blob is linked into the EFI image.

**Same arguments as the SASS kernels.** Kernarg byte `N` is SASS `c0[0x160 + N]`, so the host graph's `args` block can be passed unchanged. Each kernel builds raw buffer descriptors from its 64-bit pointers (stride 0, `num_records 0xffffffff`, `dword3 0x27fac`) and never uses FLAT. DS instructions need `m0 = -1` on gfx8. Reductions go through LDS for now (no DPP yet).

M3a, checked on the card by `polaris_m3.inc` against a scalar SSE reference:

| Kernel | Test | Result |
|---|---|---|
| `k_vec_add_128` | n = 4100 | exact |
| `k_rmsnorm_256` | 2 × 1024, eps 1e-6 | max rel. err ≈ 1e-7 |
| `k_gemv_f32_4w` | M0 = 96 (+ W1 row), K = 1024, batch 2, W0 in VRAM | max rel. err ≈ 7.6e-6 |
| `k_argmax_fast_p1` + `p2` | vocab 50000, planted max + later tie | id 31337 (lowest index wins) |

```
M3 k_vec_add_128    OK   maxerr=...0
M3 k_rmsnorm_256    OK   maxerr=...33CEC2BF
M3 k_gemv_f32_4w    OK   maxerr=...37003794
M3 k_argmax_fast_p1+p2 id=...7A69
*** M3a PASS: 5 gfx803 decode kernels match the CPU reference on Polaris ***
```

### M3b: Qwen3.5 decode kernels

[`decode_qwen35.s`](kernels/gfx803/decode_qwen35.s) has the kernels of the bare-metal decode path for a dense Q8_0 model (`use_imma = 0`, `batch = 1`, f16 KV cache):
- `k_embed_q8_fast`
- `k_gemv_q8_1w`: up to 4 fused projections, residual add, sigmoid gate
- `k_gemv_q8_swiglu_1w`
- `k_rmsnorm_swiglu_heads`
- `k_conv4_l2_fused`
- `k_delta128_fast`
- `k_qk_norm_rope_kv` and `_half`
- `k_attn_gate_128`, `k_attn_gate_256` and their `_half` variants

Each SASS warp becomes one 32-lane half of a wave64 (thread `t` is warp `t >> 5`, lane `t & 31`), so the grids and block sizes are unchanged. Warp reductions are `ds_swizzle` butterflies (`SWAP` 16 to 1). Data written by an earlier dispatch is read with `glc`. Q8_0 quants at any alignment are read with `buffer_load_dwordx3` plus `v_alignbyte_b32`.

There is no readable reference for these kernels besides the SASS, so [`tools/gfx803_testpack.py`](tools/gfx803_testpack.py) implements one in float64 Python. It writes `build/gfx803_tests.bin`: 13 cases at first, 102 now with the batched GEMV, striped attention, Qwen4 K-quant and IQ cases. The inputs and expected outputs are deterministic. The runner in `polaris_m3.inc` allocates each case's buffers (weights and KV caches in VRAM), launches it, and compares every checked buffer:

```
M3b k_embed_q8_fast  OK   maxerr=...0
M3b k_gemv_q8_1w res+sig  OK   maxerr=...35A3A044
M3b k_gemv_q8_1w multi4  OK   maxerr=...3597DDE1
M3b k_gemv_q8_swiglu_1w  OK   maxerr=...35A3AFAB
M3b k_rmsnorm_swiglu_heads  OK   maxerr=...341A1BC6
M3b k_conv4_l2_fused T=1  OK   maxerr=...33F07F29
M3b k_conv4_l2_fused T=20  OK   maxerr=...342AA275
M3b k_delta128_fast  OK   maxerr=...334BB3C6
M3b k_qk_norm_rope_kv_half hd=256  OK   maxerr=...33D05A73
M3b k_qk_norm_rope_kv hd=128  OK   maxerr=...33A88F02
M3b k_attn_gate_256_half pos=300  OK   maxerr=...32B4356C
M3b k_attn_gate_128 pos=2  OK   maxerr=...33351BD0
*** M3b PASS: gfx803 Qwen3.5 decode kernels match the Python reference ***
```

The cases cover:
- GEMV rows that do not fill the last group;
- projection bounds that split the two halves of one wave;
- conv4 over two 16-token chunks;
- 3 delta tokens with the state update;
- attention over 302 f16 cache positions;
- an attention warp with no tokens.

### M3c: the qwen35 engine on the card

With `-DQWEN35_ENGINE` the Polaris image runs the bare-metal Qwen3.5 engine after M3b passes. On the RX 580 it answers its smoke prompt with Qwen3.5-0.8B Q8_0 (unsloth GGUF) at **35 tok/s**, with a 64K FP16 KV cache. The first answer was coherent and ended at the end-of-text token.

Engine side (`baremetal/qwen35`, `GPU_ISA=gfx803`, NASM define `GPU_GFX803`):
- `tools/gfx803_engine_kernels.py` writes `kernels_gfx803.asm` in place of the SASS `kernels.o`.
  - It places the gfx803 blob between `sass_begin` and `sass_end`, with one label per ported kernel.
  - Every other `k_*` symbol the engine declares extern gets a 1-byte stub. Launching one stops the engine with `gfx803: kernel not ported: <name>`.
  - It also writes `g803_ktab` (offset, RSRC, LDS and block size per kernel).
- `kernels/gfx803/host_device_gfx803.asm` replaces `host_device.asm` and keeps its symbols and graph API.
  - `launch_ex` copies `args` into a 256-byte kernarg slot and calls `fill_launch` into a host IB. It then appends `EVENT_WRITE CS_PARTIAL_FLUSH` and `ACQUIRE_MEM (TCL1 | SH_KCACHE)`, 48 dwords per op.
  - `flush_graph` and `bake_decode_pool` upload the kargs and IB to a pool in BAR-visible VRAM. Submits go through `ENV_GPU_SUBMIT` and are synchronous.
- `host_graph.asm`, under `GPU_GFX803`:
  - `forward` runs prompts in batched chunks of up to 15 tokens (see "Batched prefill" below). At first it looped over single tokens.
  - Past position 1024, decode attention takes the striped path (see "Long-context attention" below). At first it always took the vector path.
  - The engine runs with `use_imma = 0`.

EFI side (`drivers/amd_polaris10/polaris_qwen35.inc`):
- Before `ExitBootServices` it allocates the 32 MiB engine arena and reads `\EFI\llmasm\QWEN35.GGUF` from the boot volume.
- After M3b it maps the VRAM BAR at its MC address (`0xF400000000`). One VA is then both the CPU and the GPU pointer for BAR-visible VRAM.
- It fills the `bm_env` table with the Polaris HAL and calls the engine at `0x400000`.
- Allocator flags: `16` gives BAR VRAM, `2` gives the sysmem pool, and anything else gives VRAM past the BAR (weights, KV, activations).
- The NVIDIA GSP-RM temperature and P-state queries in the HUD do nothing on Polaris.

Build the engine EFI with `make -C baremetal TARGET=amd-polaris10 qwen35-efi` (-> `baremetal/build/BOOTX64_QWEN35.EFI`): the gfx803 pack, `qwen35/build/qwen35_bm.bin` (`GPU_ISA=gfx803`) and the image with `-DQWEN35_ENGINE -DGPU_TARGET_POLARIS` (`targets/amd-polaris10.mk`). `build/nasm.flags` records the target and flags and `qwen35/build/isa.stamp` the ISA, so switching between GA10x and Polaris rebuilds instead of reusing objects.

## Build and boot (Linux host)

```sh
sudo apt install nasm make zstd llvm        # llvm only for the ISA check
cd 00-engine
python3 tools/check_polaris.py isa                       # gfx803 encodings vs llvm-mc
python3 tools/check_polaris.py regs --linux /usr/src/linux-source-*   # offsets/masks vs amdgpu headers
make TARGET=amd-polaris10                                # -> bin/BOOTX64.EFI (bring-up, no engine)
make -C baremetal TARGET=amd-polaris10 qwen35-efi        # -> baremetal/build/BOOTX64_QWEN35.EFI
```

There is no Linux-static userland for gfx803 (`UNPORTED_BINS`). Checked with NASM 2.16; NASM 3.01 rejects some of the shared NVIDIA-side sources the EFI includes (`[warning push]` in `endstruc`, `runtime.inc`).

Firmware is read from `/lib/firmware/amdgpu` (`.bin`, `.bin.zst` or `.bin.xz`).
To use another directory, pass `AMD_FW_DIR=/path`.

Boot the image on the RX 580 machine:

1. Copy `bin/BOOTX64.EFI` to a FAT32 USB stick as `EFI/BOOT/BOOTX64.EFI`.
2. In the firmware setup, turn off CSM (the card has to come up through its **UEFI GOP**) and turn off Secure Boot. Above-4G decoding can stay on or off.
3. Boot the stick. Output goes to the screen and to COM1 at 115200 baud. Type `gpu` at the `m0>` prompt to run the probe again.

On success the log ends with:

```
SMC_PC=...2A44 SMC_CLK0=...1000000 SMU_FIRMWARE=...30006
SMC: uploading polaris10_k_smc.bin (P20 kicker)
SMU_STATUS=...3
SMC started PC=...39834 FW_FLAGS=...1
SMU soft_regs_start=...3FA24
SMU_DRAM_ADDR resp=...1
SMU TOC entries=...9 TOC MC=...F4012D0000
LoadUcodes resp=...1 UcodeLoadStatus=...5FE
M2 SMU loaded ucodes, RLC restarted, MEC enabled. MEC ver=...2C1
M2 HQD ME1/P0/Q0 VMID0 CP_HQD_ACTIVE=1
M2 Launching 256-thread gfx803 kernel on REAL Polaris (ZERO LINUX) PM4 dwords=...
M2 RELEASE_MEM fence signaled rptr=...
*** M2 PASS: 256/256 gfx803 THREADS VERIFIED ON POLARIS (ZERO LINUX!) *** out[0]=1000 out[255]=12FD
```

## Reading a failure (`POLARIS M2 ERR step=N`)

| step | Meaning | First thing to check |
|---|---|---|
| 1 | `MC_VM_FB_LOCATION` reads `0xffffffff`, or `CONFIG_MEMSIZE` is 0 | BAR5 not decoded: PCI_CMD, BAR5 address and length in the log |
| 2 | BAR0 too small for GOP fb + 16 MiB | BAR0 `len=`; turn on Above-4G / ReBAR |
| 3 | BAR0 offset does not match the VRAM offset | `HDP_NONSURFACE_BASE` was programmed by the VBIOS; the window needs an offset |
| 4 | SMC did not start (`SMU_STATUS` without PASS, or `FW_FLAGS.INTERRUPTS_ENABLED` never set) | Wrong SMC image for `SMU_SEL`/revision, or the image is truncated |
| 5 | `soft_regs_start=0`, a bad firmware header, or `UcodeLoadStatus` missing bits | Missing bit = that image (`0x400` RLC, `0x40` MEC, `0x8/0x10/0x20` CE/PFP/ME, `0x2/0x4` SDMA); check the TOC MC address is in VRAM |
| 6 | HQD stuck active, or `CP_HQD_ACTIVE` never reads 1 | MEC not running: `CP_MEC_CNTL`, RLC state |
| 8 | Fence timeout (registers are dumped) | `PQ_RPTR == PQ_WPTR`: the CP consumed the PM4, so check the kernel/V#. `PQ_RPTR = 0` with `DB_CONTROL` HIT: the MEC is not running its microcode (step 5) |
| 9 | Wrong `out[]` | ISA encoding or V# `dword3` (`0x27fac`) |
| 10 | SDMA0 self-test timed out on both the doorbell and MMIO `RB_WPTR` | `SDMA F32_CNTL` (HALT bit), `STATUS`, `RPTR/WPTR`, SDMA bits in `UcodeLoadStatus` |
| 12 | No sysmem pool below the FB MC range | `pol_sys_pa` in the log; the loader's `AllocatePages` |
| 13 / 14 | Copy mismatch or SDMA fence timeout | AGP registers in the log, pool PA below the FB MC base, the SDMA dump |
| 15 | Compute to sysmem failed | Same as 8/9, with the V# base in sysmem |
| 16 / 17 | HAL `alloc` or `dma_copy` of the code failed | `m2_vram_cur/limit`, sysmem pool size |
| 19 | HAL fence timeout (`HAL fence=` is printed) | IB address or size (`INDIRECT_BUFFER`), CP dump |
| 20 | Wrong output in the HAL run | Grid patch (`POL_LAUNCH_GRID_X`), V# `num_records` |
| 30 | Could not upload the gfx803 blob | HAL memory (`M3 out of HAL memory`), SDMA |
| 31 to 34 | A kernel check failed or timed out | The `M3 <kernel> FAIL maxerr= bad=` line: first wrong index and worst error |
| 40 | Test pack missing or bad | `M3b test pack missing or bad`: rebuild `build/gfx803_tests.bin` |
| 41 and up | Test case `step - 40` failed or timed out | The `M3b <case> FAIL maxerr= buf= bad=` line: the buffer (in the order of the case in `gfx803_testpack.py`) and the first wrong element |

## What hardware bring-up showed

1. **Direct microcode load does not work on Polaris.** The `RLC_GPM_UCODE_ADDR/DATA` and `CP_MEC_ME1_UCODE_ADDR/DATA` writes are silently dropped: readback is 0/8 and the queue never advances (`PQ_RPTR=0`). That is why amdgpu forces `AMDGPU_FW_LOAD_SMU` for Polaris. The driver now loads through the SMU only.
2. **The SMC firmware is not left running by the GOP**, so the driver uploads and starts it itself, and the card is in protection mode (`SMU_FIRMWARE=0x30006`).
3. **The MEC needs the doorbell.** MMIO `CP_HQD_PQ_WPTR` and the wptr-poll slot alone did not wake the queue. The BAR2 doorbell did.
4. **The firmware may not report BAR2/BAR5 sizes** in the UEFI PCI list. `pol_fixup_bar_lengths` assumes 2 MiB and 256 KiB.
5. **No AVX is required.** `setup_cpu` turns on AVX only when it is present (tested on a Pentium G4400).
6. `CP_MEC_ME1_HEADER_DUMP` reads `DEADBEEF` even when the MEC runs correctly, so it is not a health signal on Polaris.
7. **AGP aperture accesses are not snooped.** The routing is correct (data matches after `WBINVD`), but the GPU misses dirty CPU lines, and the CPU keeps stale lines after GPU writes. Mapping the pool WC fixes this with no flushes.
8. **The context-0 GART is open.** The PTE reads back correctly, there is no protection fault, and yet SDMA reads a constant (`0x69329800`) that is neither the pool data nor VRAM at that offset. Suspects: the VBIOS left `SYSTEM_APERTURE_LOW=HIGH=0`, `VM_L2` state, or the snoop/system path in BIF. The attempt (with diagnostics) is in commit `870e795`. A working snooped GART would let the CPU keep the pool cached (faster CPU reads).
9. **Dispatches need f16 denormals.** With `FLOAT_MODE = 0` in `COMPUTE_PGM_RSRC1`, `v_cvt_f32_f16` flushes subnormal halves to zero. Q8_0 block scales can be subnormal, so the GEMV rows holding one came out slightly wrong. `fill_launch` now sets `FLOAT_MODE = 0xC0` (keep f16/f64 denormals, flush f32 ones), as LLVM does for gfx8. The test pack case `k_gemv_q8_1w f16 denorm` pins this: all its block scales are f16 subnormals, so with FTZ every row comes out 0.
10. **Caches between submits.** A kernel at a reused address, kernargs rewritten at the same VA, or inputs written by the CPU can be stale in the scalar (K$), instruction or vector L1 caches. Each HAL submit starts with `ACQUIRE_MEM` (`TCL1 | TC | SH_KCACHE | SH_ICACHE`), as Linux's `gfx_v8_0_emit_mem_sync_compute` does. Inside a kernel, a VGPR that a pending `buffer_store` reads needs `s_waitcnt expcnt(0)` before it is overwritten.

## Next milestones

- **Optional**: a snooped GART (finding 8) for cached CPU access to the pool, and a larger pool or 64-bit `AllocatePages` placement for model staging.
- **M3d**: the HUD and banners name the RX 580. The `/prof` chat command runs the baked decode graph one dispatch per submit and prints the time per kernel.
  - First profile, one 0.8B token: the whole graph takes 29.2 ms. Of that, `k_gemv_q8_1w` takes 20.0 ms and `k_gemv_q8_swiglu_1w` takes 6.4 ms. The barrier between dispatches costs ~24 µs per submit and is not the bottleneck.
  - The GEMVs read ~30 GB/s because the card runs at its VBIOS boot clocks: **sclk 300 MHz, mclk 300 MHz** (~38 GB/s peak). Linux scales to 1411 and 2000 MHz.
- **M4**: SMU DPM, so the card runs at its rated clocks. Building the DPM tables needs the VBIOS powerplay table and AtomBIOS command tables, so this uses state captured from Linux instead.
  - `tools/polaris_dpm_capture.py` runs on Linux with amdgpu loaded. It reads the SMC SRAM tables the driver uploaded (VFT, MC arb timings, DPM table from `SystemFlags`, fan table, driver soft registers, PM fuses) and the power registers, and writes one board descriptor.
  - The tables hold per-chip fused voltages and clock limits: valid only on the machine and card they came from (the two RX 580s in the test box, same model and VBIOS, already differ). So captures are local and opt-in:
    - none ship with the repo; they go to `drivers/amd_polaris10/boards/` (git-ignored), listed in `boards/local.inc`, and are built in when that file exists (the Makefile sets `POL_DPM_LOCAL`);
    - M4 uses a capture only if the card's PCI address, PCI subsystem ids, VBIOS part number hash (the identity strings `atom_get_vbios_pn` reads; the boot card's legacy POST patches other bytes of its image), SMC image digest and SMC table addresses all match. Otherwise, or in the default build, the card stays at its boot clocks (Qwen3.5-0.8B: 35 tok/s instead of 204).
    - The descriptor also holds the SCLK DPM levels M4 may use on that board (third argument of the capture tool; default all).
  - Steps: on the machine, under Linux, for every card `sudo python3 tools/polaris_dpm_capture.py 0000:01:00.0 baremetal/drivers/amd_polaris10/boards/b0100.inc`; list them in `boards/local.inc` (see `polaris_dpm_board.inc`, also for the power limit); build the EFI.
  - `pol_run_m4` reports one of three results. *Skipped*: no capture matches, nothing was written, the card stays at its boot clocks. *Applied*. *Partial*: an SMC message or a DPM step failed after the SMC was touched, so the clock / voltage state is unknown; `pol_card_init` then fails the card, which stays out of the engine (no workload runs on it). A message the SMC image does not know (`DisableEDCController`, answer 0xFE on Polaris10) is not a failure.
  - `polaris_dpm.inc` (`pol_run_m4`, between M2c and M3) replays `smu7_enable_dpm_tasks` without ULV, deep sleep, DIDT, CAC and power containment. Then it raises SCLK **one level at a time**. Jumping straight from the boot clock to the top level hung the card; stepping lets VDDC follow.
  - Result with SCLK only: 1409 MHz, VDDC 1150 mV, 42 °C. M3a/M3b pass at that clock. The small kernels got 2-4x faster; the GEMVs did not, since the memory is still at its boot clock. Total: 37.5 tok/s.
  - With MCLK (`POL_M4_MCLK=1`, the default): arb F0 -> F1, `MCLKDPM_Enable`, then MCLK raised one level at a time (300 -> 1000 -> 2000 MHz). The GOP scanout survives the switches.
  - Result: **sclk 1411 MHz, mclk 2000 MHz**, 49 °C. M3a/M3b pass. Qwen3.5-0.8B decodes at **204 tok/s** (peak 210), up from 35. One token takes 4.6 ms. The Q8 GEMVs read at ~190-200 GB/s, ~75-80% of the 256 GB/s peak.
- **Batched prefill**: `k_gemv_q8_1w_bt` and `k_gemv_q8_swiglu_1w_bt` read each Q8_0 block once and multiply it with up to 8 tokens (one accumulator per token, groups of 8). They take the 1w kargs plus `+0xf8` T. `launch_ex` switches to them when `grid_y > 1`. `forward` runs up to 512 tokens (`CHUNK`) in one batched graph: on gfx803 `host_graph.asm` sets `PF_BATCH_MIN` out of reach, so the graph never takes the NVIDIA prefill branches (HMMA/IMMA GEMMs, chunked DeltaNet, flash attention) and keeps the batched GEMVs, per-token DeltaNet and vector attention, which take any batch. From 64 tokens the Q8 GEMVs become the `k_gemm_q8_g8` GEMM (below).
  - The 128 threads of a workgroup load the x tile of the token group (8 tokens × 256 floats) in the same batch as the weights and share it through LDS, so each 256-column step waits on memory once.
  - A 23-token prompt prefills in 15 ms (~1500 tok/s), and a 15-token chunk's kernels take 11.7 ms (`/profb`). One token at a time took ~3.3 ms per token (`/pfone` switches modes).
  - The two `_bt` GEMVs are bound by LDS reads and occupancy, not by weight reads:
    - Groups of 16 tokens read the weights only once per chunk, yet measured slower (19.7 ms against 18.5 ms for both kernels).
    - Register blocking: in `k_gemv_q8_1w_bt` each 32-lane half computes two consecutive rows. Every x value read from LDS feeds two rows, and a workgroup's x tile serves 8 rows (grid `(M + 7) / 8`; `launch_ex` halves the grid). 84 VGPRs, still 3 waves per SIMD. The kernel went from 14.3 to 10.4 ms per chunk, and the 23-token prefill from 30 to 24 ms.
    - The same for `k_gemv_q8_swiglu_1w_bt` (gate and up weights for two rows) needs 124 VGPRs, so 2 waves per SIMD. It measured slightly slower (4.23 against 4.09 ms), and still slower with the software pipeline (3.94 against 3.83 ms), so swiglu keeps one row per half. Three waves per SIMD (84 VGPRs) cannot fit two rows: the accumulators (2 rows x gate/up x 8 tokens) take 32, the x tile staging 16 and the in-flight raw weights 16 before any dequantised weights. That would need x loaded straight into LDS (LDS DMA) or 4-token groups.
    - Split K (tried, not kept): `k_gemv_q8_1w_bt` split K over grid y (2, 4 or 8 workgroups per row block). Each wrote its partial sums to VRAM and counted itself in with an atomic; the last one added the partials. It was correct, but no faster: 10.39 ms (up to 4 splits) and 10.48 ms (up to 8) against 10.37 ms unsplit. The first version, where the last workgroup added the partials one load at a time, was slower (13.8 ms). Few workgroups are not the limit for the 1024-row matrices.
    - Software pipelining (kept, both kernels): once a step's weights are dequantised and its x tile is in LDS, the staging registers are free, so the next step's loads go out before this step's math, at no VGPR cost. `k_gemv_q8_1w_bt` 10.4 -> 9.6 ms, swiglu 4.08 -> 3.83 ms per chunk; the 23-token prefill 24 -> 22 ms.
    - x straight into LDS (kept, both kernels): the x tile goes from memory to LDS with `buffer_load_dword ... lds` (gfx8 LDS DMA: LDS address = M0 + offset + lane * 4). Wave w loads tokens 4w .. 4w + 3, 256 bytes per instruction, with the token's x offset in `soffset` and its LDS row in M0 (set back to -1 for the `ds_read`s). The 16 tile staging VGPRs are gone. With one LDS buffer, the next tile is loaded after a step's math, once every wave is past a barrier; the next weights still go out before the math.
      - `k_gemv_q8_swiglu_1w_bt`: 80 -> 64 VGPRs (4 waves per SIMD), 3.83 -> 3.20 ms per chunk.
      - `k_gemv_q8_1w_bt`: 84 -> 68 VGPRs gave 9.6 -> 9.30 ms. The row register is only needed for the stores, so it is recomputed there and v2-v5 hold the second row's raw weights: 64 VGPRs (4 waves per SIMD), 8.61 ms.
      - The 23-token prefill 22 -> 20 ms; decode unchanged (203.9 tok/s).
    - One 8-token group per workgroup row (kept, both kernels): grid y = (T + 7) / 8 instead of one workgroup looping over the groups. Each group reads the weights anyway, so this costs no extra reads and gives T / 8 times the workgroups. 15-token chunk 13.6 -> 11.7 ms; the Q8 GEMVs with M = 16 (DeltaNet, 2 workgroups before) went from 14.7 to 0.7 ms at 256 tokens.
- **Prefill GEMM** (`k_gemm_q8_g8`, from 64 tokens, M % 64 == 0): one workgroup computes 64 rows x 64 tokens.
  - Per 16-column step it dequantises the weight tile and copies the x tile to LDS, k-major. Each thread owns 8 rows x 4 tokens (32 accumulators): per k, 3 `ds_read_b128` (8 weights, 4 x values) feed 32 FMAs, against 2 FMAs per float in the GEMVs. The next k's operands are read during this k's FMAs, and the next step's global loads go out before the step's math.
  - K split inside the workgroup (kept): 256 threads in two halves, each taking every other Q8_0 block with its own LDS tiles; at the end half 1 hands its sums to half 0 through LDS. With 128 threads a 64-token prefill had only M / 64 workgroups (16 for M = 1024), under one wave per SIMD; the halves double the waves without more workgroups. 256 tokens 127.5 -> 103.4 ms per chunk.
  - Swiglu runs as two passes: gate into y, then up with flags bit2, `y = silu(y) * up`. `launch_ex` picks the GEMM from `g8_gemm_min` tokens (64; `/gemm` cycles 64, 16, never) when M % 64 == 0, else the batched GEMVs. Three testpack cases cover T = 70 (two token tiles, residual + sigmoid), 16, and 40 (swiglu pass).
  - Measured (`/profb64`, `/profb256`: one 64- or 256-token chunk, op by op):

    | Prefill | Batched GEMVs | GEMM, 128 threads | GEMM, K split |
    |---|---|---|---|
    | 64 tokens | 40.0 ms | 49.0 ms | 40.9 ms |
    | 256 tokens | 144.6 ms | 127.5 ms | 103.4 ms |
    | 377-token prompt (HTTP, 1 output token) | 0.227 s | 0.183 s | 0.157 s |

    The 377-token prompt took 0.308 s in chunks of 15 before; it now runs at ~2400 tok/s with the same output. At 64 tokens the two paths tie, hence the threshold. The GEMM reaches about half of the FP32 peak; the per-token DeltaNet recurrence (13 ms per 256 tokens) is now the next largest op.
  - `/profb` profiles one batched chunk op by op.
- **M4 pacing**:
  - The bring-up pauses (5 s at start, 300 ms before each SMC message, 800 ms per clock level) now sit behind `-DPOL_M4_DEBUG`.
  - By default, levels still go up one at a time, with 20 ms each to settle. M4 waits ~0.3 s in all, instead of ~18 s, and reaches the same 1411/2000 MHz (204 tok/s).
- **Long-context attention**:
  - The vector kernel (`k_attn_gate_256_half`) is correct at any length, but it runs one workgroup per head, so its cost grows with the context. At 1134 tokens it takes 1.39 ms of a 5.9 ms token.
  - From position 1024, decode now uses `k_attn_gate_256_stripes` and `k_attn_merge_stripes`, as on NVIDIA:
    - The stripes kernel spreads each head's tokens over 8 workgroups (grid z), each writing its partial softmax (m, l, unnormalised O) to the scratch at `+0x40`.
    - The merge kernel combines the partials and applies the gate.
  - At ~1100 tokens: 227.5 tok/s with stripes, 184.1 tok/s with the vector kernel. Both answers are correct.
  - M3b has cases for both kernels and now takes `grid_z` (packed as `grid_y | grid_z << 16`).
  - Test commands: `/fill` adds ~1035 filler tokens to the context; `/stripes` switches between the striped and vector paths.
- **PowerTune, clock gating and AVFS (all enabled)**:
  - On Linux this board caps package power at 175 W (`power1_cap`). With AVFS it runs level 7 (1411 MHz) at 1193 mV VDDGFX. Bare metal uses the DPM table's base voltage, 1150 mV.
  - PowerTune is on by default (`-DPOL_M4_NO_POWERTUNE` turns it off). After DPM starts, M4 follows Linux's `smu7_enable_didt_config`, `smu7_enable_smc_cac`, `smu7_enable_power_containment` and `smu7_power_control_set_level`:
    1. `GCCACConfig_Polaris10`: 20 command writes to `GC_CAC_CNTL` (`GC_CAC_IND_INDEX` 0x129a / `DATA` 0x129b, index 0) in each of the 4 shader engines, selected with `GRBM_GFX_INDEX`;
    2. the DIDT registers of SQ, DB, TD and TCP (`DIDT_IND_INDEX` 0x3280 / `DATA` 0x3281: control, OCP, stall, tuning, weights), as Linux left them, each block's `CTRL0` last;
    3. `Didt_Block_Function` 0x301 with 0x01050303 (SQ, TCP, TD and DB on);
    4. `EnableCac` 0x53, `TDCLimitEnable` 0x169, `PkgPwrLimitEnable` 0x185, `PkgPwrSetLimit` 0x187 at 175 W, and `OverDriveSetTargetTdp` 0x188 at the VBIOS PowerTune table's `usTDP` (145 W), all in 8.8.
  - `tools/polaris_dpm_capture.py` reads the 36 DIDT registers from `amdgpu_regs_didt` and the TDP from the VBIOS PowerPlay table.
  - `pol_read_pkg_w` asks the SMC for its package power estimate (`GetCurrPkgPwr`). `/health` showed it until upstream's HTTP hardening (#157) cut `/health` down to `{"status":"ok"}`; nothing reads it now.
  - The estimate is calibrated. Measured with a wall meter, GPU idle at the forced top clocks (1411/2000 MHz on Linux), one CPU core busy on Linux to match bare metal's spinning core:

    | | Wall | SMC estimate |
    |---|---|---|
    | Linux, GPU idle at auto clocks | 77.5 W | 33 W |
    | Linux, forced top clocks | 121 W | 56 W |
    | Bare metal, forced top clocks, no clock gating | 160 W | 96 W |
    | Bare metal, forced top clocks, clock gating | 109.6 W | 55 W |

    Without clock gating, bare metal read 40 W more than Linux in the estimate and 39 W more at the wall, so the estimate is calibrated and the difference was real. Clock gating removed it: the estimate now matches Linux (55 against 56 W). At the wall bare metal is 11 W below Linux; the CPU side differs (Linux's other cores and its own load), so only the GPU estimate compares directly.
  - Clock gating is on by default (`-DPOL_M4_NO_CG` turns it off). On Polaris the SMC runs it (`smu7_update_clock_gatings`). After the fan table, M4 sends one `EnableClockGatingFeature` 0x260 per feature in Linux's Polaris10 `cg_flags`, in Linux's order (17 messages, `smu74.h` masks):
    1. `vi_common_set_clockgating_state_by_smu`: MC MGCG/LS, SDMA MGCG/LS, HDP MGCG/LS, BIF LS/MGCG, DRM LS, ROM;
    2. `gfx_v8_0_polaris_update_gfx_clock_gating`: CGCG, CGLS, 3D CG, 3D LS, MGCG (CPF, RLC and others), RLC LS, CP LS.

    M4 prints the resulting registers. All six match Linux: `RLC_CGTT_MGCG_OVERRIDE` ffffffe0, `RLC_CGCG_CGLS_CTRL` and `_3D` 0001003f, `CP_MEM_SLP_CNTL` and `RLC_MEM_SLP_CNTL` 00020201, `HDP_MEM_POWER_LS` 00000903. M2/M3a/M3b pass, decode stays at 203.7 tok/s and prefill at 22 ms: the RLC wakes the GFX clocks for each dispatch without changes to the launch path.
  - With PowerTune, M3a/M3b pass, decode stays at 203.8 tok/s and prefill at 22 ms for 23 tokens; this model never reaches the limit.
  - `API_GetSclkFrequency` returns an average. With the 20 ms settle of M4c it reads below each level (~1280 MHz at the top), with or without PowerTune. Decode confirms the clock is at full speed.
  - M4 now prints the SMC's package power estimate (`pkg(W)`).
  - AVFS is on by default (`-DPOL_M4_NO_AVFS` turns it off). It follows `polaris10_thermal_avfs_enable`, between the thermal alert and the fan table:
    1. `SetGBDroopSettings` 0x305 with the VBIOS `ASIC_ProfilingInfo` v3.6 enables (0x5 here);
    2. `EnableAvfs` 0x26A;
    3. `ApplyAvfsCksOffVoltage` 0x415, which Linux always sends on P20/P21 parts (this card is 67DF rev E7).
  - Its tables come with the capture. BTCGB/AVFSGB and `MaxVoltage` are inside the DPM table, already captured. `AvfsMeanNSigma` and `AvfsSclkOffsetTable` (header fields 26 and 27) are now their own regions. `tools/polaris_dpm_capture.py` also emits the droop argument and the CKS-off flag.
  - No `PerformBtc`: Linux leaves `avfs_btc_param` at 0 on Polaris, so it never sends it.
  - Result: M4 reads `FEATURE_STATUS.AVS_ON` = 1 (printed as `avfs=`). Levels 3–6 run 100–175 mV lower (level 4: 1006 against 1181 mV), and level 7 runs at 1162 mV (1150 without; Linux 1193). M3a/M3b pass, decode stays at 203.8 tok/s, and `/prof` is unchanged (4.6 ms per token).
  - AVFS's power saving is not measured yet (`pkg_w` with and without it, under load).
- **Several RX 580s** (first step towards models larger than one card):
  - The board firmware runs the AMD GOP on the boot VGA card only. On the second card the GOP's `DriverBinding.Supported` succeeds but `Start` returns `EFI_UNSUPPORTED`, with or without a monitor, so its memory stays untrained (`CONFIG_MEMSIZE` = 0; Linux logs "GPU posting now...").
  - `polaris_post.inc` runs before `ExitBootServices`. For every card of a supported SKU (1002:67DF, 6FDF, 67C4, 67C7, as in `pci_ids.inc`) with `CONFIG_MEMSIZE` = 0, it runs the card's own VBIOS `ASIC_Init` table through an AtomBIOS interpreter, as amdgpu does. It reads the ROM from `PciIo.RomImage`. Only 67DF has been POSTed on hardware.
  - The real run only follows a dry run that ended cleanly (no abort, unknown opcode or missing table); otherwise the card is left cold and logged (`dry run failed: not POSTed`).
  - The interpreter (`polaris_atom.inc`, ~1200 lines) is a port of Linux's `atom.c`, kept line for line with its Python twin `tools/atombios.py`.
    - Dry mode fakes the register reads and hashes every write. A Linux harness that includes the `.inc` as is gives the same op, read and write counts and hash as the Python port on `ASIC_Init` and on all 81 command tables of the ROM. The bare-metal dry run prints that hash too.
    - On the card: 52674 ops, 1499 register writes, 182 table calls. `CONFIG_MEMSIZE` goes 0 -> 8192 MiB.
    - Each step also goes to the non-volatile variable `LlmPost`, readable from Linux after a hang.
  - Driver state per card: the block from `pol_dev_begin` to `pol_dev_end` (MMIO and BARs, CP/SDMA rings, SMU, VRAM allocator, PM4 buffers) is swapped with the card's slot by `pol_dev_select` (`POL_MAX_DEV` = 4). The code that uses it is unchanged.
    - The sysmem pool (every card's AGP aperture maps the same pages) and the HAL vtable are shared.
    - The SMC image choice and the DPM check use the card's own PCI record and config space.
  - `gpu_probe` runs M2, M2b, M2c, M4, M3a and M3b on every card, then starts the engine on card 0.
  - DPM captures are one local descriptor per card (see M4 above). M4 picks the one that matches the card it brings up.
  - Result, two RX 580s:

    | | Card 1 (bus 1) | Card 2 (bus 2) |
    |---|---|---|
    | POSTed by | firmware GOP | AtomBIOS interpreter |
    | M2, M2b, M2c, M3a, M3b | PASS | PASS |
    | DPM levels 0-7 (MHz) | 195 ... 900 | 356 ... 946 |
    | Forced top clocks | 1288 / 2000 MHz | 1411 / 2000 MHz |
    | SMC power at top | 75 W | 91 W |

- **One model over several cards** (`kernels/gfx803/host_multi_gfx803.asm`):
  - Each card's VRAM gets its own MC address: card n is moved to `0xF4_00000000 + n * 8 GiB` (`pol_fb_relocate`: `MC_VM_FB_LOCATION` and `HDP_NONSURFACE_BASE` only; the rest stays as the VBIOS left it, as on card 0). One pointer then names one card, both as the GPU address and as the CPU address of its BAR window, which the driver maps for every card.
  - The driver gives the engine every card that passed bring-up (`ENV_GPU_COUNT`) and switches alloc, DMA and submit to one of them (`ENV_GPU_SELECT`). The BAR-window allocator (`m2_vram_*`, in `state.inc`) moves with the card's state.
  - `g8_plan` splits the layers into contiguous runs of about equal weight bytes, one per card; card 0 also runs the embedding, the last card the final norm and the LM head. Each card gets only the tensors it uses, packed back to back in its VRAM: each tensor record's `offset` becomes its VRAM address and `[weights]` is 0, so `tensor.offset + [weights]` still works whatever the tensor order in the file (a GGUF may store `output.weight` next to `token_embd.weight`, before the layers). With tied embeddings the last card gets its own copy of the embedding as the LM head. Each card also gets its own graph pools, kernel code, staging buffer, activations, logits and RoPE table (swapped by `g8_dev_switch`), and the KV / DeltaNet state of its layers. `ctrl` (token ids, positions, the argmax result) is sysmem, shared.
  - At a card boundary the dynamic graph runs and the hidden state moves (card A SDMA -> sysmem bounce buffer -> card B SDMA); the decode graph is baked as one segment per card and `run_decode_pool` hops between them.
  - How many cards: the NV variable `LlmGpus` (GUID `6c6c6d61-736d-4f53-8000-706f73740001`, one dword; bit 8 leaves card 0 out, for tests); unset, the fewest cards whose share of the weights fits.
  - The context is the longest (65536 down to 2048) whose FP16 KV fits on every card next to its weights (`g8_ctx_size`, with each card's free VRAM from `ENV_VRAM_FREE_DEV`).
  - Result, Qwen3.5-0.8B split over the two RX 580s (layers 0-11 on card 1, layers 12-23 on card 2, 510 MiB each): 8 rounds of 4 prompts with `/clear` give the same text as one card every time, at 201 / 205 / 190 tok/s (one card: 204 / 208 / 193).
  - Card 2 hangs compute at its top SCLK level (1411 MHz) under sustained load: the CP waits on L2 with no wave active, within minutes of chat, alone or in the split. At level 6 (1300 MHz) the same load runs clean, so that card's local capture limits it to 7 SCLK levels.
- **A model bigger than host RAM, from a SATA disk** (`drivers/amd_polaris10/polaris_disk.inc`):
  - The model stays a plain file on the Linux filesystem. `sudo python3 tools/model_disk_map.py <model.gguf> /boot/efi/EFI/llmasm/QWEN35.MAP` maps it to sectors of the physical disk (ext4 extents through FIEMAP, LVM linear volumes through `dmsetup table`, the partition offset from sysfs), checks every extent's first sector against the raw disk, and writes the map with the GPT disk GUID, a hash of each extent's first sector and a copy of the GGUF header (metadata, tokenizer, tensor index).
  - With `QWEN35.MAP` on the ESP the loader reads only that file before ExitBootServices (it takes precedence over `QWEN35.GGUF`); the engine parses the header copy as the GGUF. After ExitBootServices the driver takes the AHCI controller over (stops each port, gives it a command list of its own), finds the SATA disk with the map's GPT GUID, and re-checks every extent's first sector: a file that moved or changed stops the engine with a message to run the tool again.
  - The engine reads each card's tensors with `ENV_DISK_READ` (READ DMA EXT, 16 MiB per command, polled) into `ENV_DISK_BUF` and uploads them through the staging buffer as before.
  - Result, Qwen3.5-9B Q8_0 (9.1 GiB, 32 layers) from the box's SATA SSD over the two RX 580s (4537 MiB each, 64K context): 23.1-23.5 tok/s, coherent answers of 600 tokens in a row; every token reads all 9.5 GB of weights, about 87% of the two cards' memory bandwidth used in series.
- **Qwen4-35B-A3B (UD-IQ2_S, two shards) over the two RX 580s**:
  - The model shard (13.4 GiB, 41 blocks) loads from the SATA disk as above. The second shard holds only `per_layer_token_embd` (IQ4_NL, 10.7 GiB), the PLE table: `tools/model_disk_map.py` maps it to `\EFI\llmasm\PLE.MAP` (same GPT disk, checked at boot like the model map) and the engine reads the 16 PLE rows of each token from the disk (`ENV_PLE_READ`, `g8_ple_row`) instead of keeping the table in RAM.
  - New gfx803 kernels (`kernels/gfx803/decode_qwen4.s`, IQ tables in `iq_grids.s` from `tools/iq_grids.py`), all with M3b cases against pure-Python ggml dequantisers:
    - routed experts: `k_moe_router_topk_256`, gate + up + SwiGLU for IQ2_S / IQ3_XXS, down with the router weights for IQ3_XXS / IQ3_S;
    - K-quant and BF16 GEMVs (`k_gemv_q4k/q5k/q6k_1w`, the generic `k_gemv_q4k/q5k/q6k/bf16`), `k_swiglu`, `k_shared_gate`;
    - Hyper-Connections (`k_hc_broadcast`, `k_hc_norm4`, `k_hc_down_silu`, `k_hc_gate_mean`, `k_hc_write`), the PLE block (`k_ple_gate_bcast`, `k_ple_conv_add`), `k_embed_iq4nl`, `k_rmsnorm_sigmoid_heads`, `k_vram_copy_128`.
  - Several cards: the HC streams `sR` (4 x dim) and the HC / PLE scratch are per card (`g8_dev_switch` swaps them), a card boundary moves `sR` instead of `sx`, the PLE buffers live on layer 1's card, and `g8_plan` places `output_hc_*` on the last card and the PLE tensors on layer 1's card (without them the head read zeros: every token was id 0).
  - MTP (blk.40) is off on gfx803 for now, and Qwen4 prefills one token per graph.
  - Speed, decode (card 0 layers 0-20, card 1 layers 21-40 + head):
    - first answer: 25.5 tok/s;
    - the K-quant 1w GEMVs take 4 rows per 32-lane half, reusing each lane's x registers (x was read from L2 once per row: 8 KB per row against 1.1 KB of weights): card 1's q4k/q5k/q6k time 10.9 -> 7.2 ms;
    - the expert kernels load the token's ids and router weights once, copy the grid tables to LDS, and take 4 rows per wave (same x reuse) with 4 waves per workgroup: 5.4 -> 2.4 ms per card;
    - result: **36.7 tok/s**, the same answer; the decode graph takes 11.8 + 12.9 ms per token.
    - the 16 PLE rows of a token are read in one NCQ batch (`ENV_PLE_READ_MULTI`, `pol_ple_read_multi`: one READ FPDMA QUEUED per row, all in flight, into a 20 KiB buffer of their own) instead of 16 READ DMA EXT one after the other: 2.45 -> 0.7 ms per token, **39.0 tok/s**. The disk open checks NCQ in the HBA (CAP.SNCQ) and the disk (IDENTIFY word 76); on an NCQ error the driver restarts the port, reads log page 10h (the disk takes no other command before it) and goes back to one row at a time. `-DG8_PLE_CHECK` reads every row again one at a time and prints ` M<n>` when rows differ; a token outside the vocabulary now stops the engine (`bm_tok_check`) instead of hanging the detokenizer.
    - the Q4_K / Q5_K GEMVs (`k_gemv_q4k_1w`, `k_gemv_q5k_1w`, written by `tools/gen_k45w.py`) were bound by how they read memory: each step read 176 bytes of a row with 8 small loads. Now each lane takes two sub-blocks (64 values) of a super-block and a 32-lane half reads 8 whole super-blocks of a row per step with 16-byte loads, 2 rows per half; x is copied once per workgroup into LDS; the 6-bit scales are decoded once per 32 values. Workgroup w takes the 8-row groups w, w + N, w + 2N.. (N = min(groups, 3888)), so the workgroups running at once read neighbouring rows. The Q5_K head (350 MB) went 2.6 -> 1.75 ms (~200 GB/s, ~78% of the peak); **41.9 tok/s**. Tried and dropped: one row per half at 48 VGPRs (5 waves per SIMD, 3.04 ms: twice the x reads and sums), a grid of one workgroup per resident slot (108, 2.34 ms), consecutive groups per workgroup (2.11 ms at 444 workgroups). `/prof` now prints each kernel's longest op.
    - `k_gemv_q6k_1w` is generated the same way. A Q6_K super-block is 210 bytes, so every other one starts 2 bytes past a dword: each 16 bytes are read as 5 dwords from the dword below and shifted with `v_alignbyte`. Most Q6_K ops have K = 256 (8192 x 256, one super-block per row): there a row takes 4 lanes, 16 rows per half-wave, 64 per workgroup. `XLDS` now keeps 4 loads in flight per thread instead of one at a time. Q6_K per token on card 1: 2.56 -> 2.15 ms; **43.4 tok/s**. Tried and dropped: splitting K = 4096 rows over the two row slots of a half-wave (2 steps in flight, twice the workgroups): no change. `-DG8_SHAPES` prints the kernel, M and K of every K-quant 1w GEMV when the graph is built and every op over ~5 us under `/prof`.
    - the decode Q8_0 GEMVs are all small (per card: ~38 of 4 x 8192, ~28 of 32 x 2048, ~40 of 256 x 8192), so `k_gemv_q8_1w` (4 rows per workgroup, each half-wave walking a whole row) left most of the GPU idle. `k_gemv_q8_sk` (`tools/gen_q8sk.py`), used by `launch_ex` for batch 1, M <= 64 and K = 2048 / 4096 / 8192, gives each row a workgroup whose 128 threads split K: thread t takes the half-blocks t + 128 i, x is copied to LDS in one round of loads and kept in registers, and the 4 half-wave sums meet in LDS. 4 x 8192: 20 -> 8 us, 32 x 2048: 7 -> 5 us; Q8 per token on card 1: 1.82 -> ~1.5 ms; **45.1 tok/s**. For 256 x 8192 it is slower (30-43 us against 21: every workgroup copies all of x), so those stay on `k_gemv_q8_1w`.
    - batched prefill: the forward pass takes up to `G8_Q4_BATCH` (default 32) prompt tokens at once instead of one (the Q5_K / Q6_K HMMA GEMMs are only picked from `PF_BATCH_MIN`, bf16 falls back to the generic GEMV). With batch > 1 `launch_ex` sends the Q4_K / Q5_K / Q6_K GEMVs to `k_gemv_q4k_bt` / `k_gemv_q5k_bt` / `k_gemv_q6k_bt` (also from `tools/gen_k45w.py`): the 1w math for 4 tokens per workgroup, 256 threads (groups of 16 rows, 128 for Q6_K with K = 256), grid (min(groups, `G8_KBT_N` = 72), ceil(T / 4)); the x of the 4 tokens is copied once per workgroup into LDS (Q4_K / Q5_K with 16 bytes of skew per 256, so K <= 3840). A 37-token prompt: 750 ms one token at a time, 418 ms in batches of 32 with the 1w kernels, **375 ms** with the batched ones, the same answer; Q4_K for a 15-token chunk 36.9 -> 24.4 ms. The Q4_K / Q5_K ones load the next step while computing this one (two register banks, 156 VGPRs); that changed nothing, the kernel is bound by its ~1100 VALU ops per step. Tried and dropped: 128 threads per workgroup (436 ms), the skew alone (no change). `-DG8_PF_LOG` prints the prompt's tokens and prefill time; `-DG8_PROFB_AUTO` profiles one 15-token chunk op by op after the 10th decode token (the state after it is not valid).
    - Q6_K with K = 4096 also goes batched (x not skewed: 4 x 4096 x 4 = 64 KiB of LDS; dropping the skew of Q4_K / Q5_K to give them K = 4096 too made the prefill slower, 375 -> 424 ms): **357 ms**. The K-quant 1w / batched kernels now take flags bit1 (y *= sigmoid(scale[token]), scale at +0x30, in `KST1`), so the shared expert's Q5_K down projection (2048 x 512, add_res | mul_sigmoid) no longer falls back to the generic GEMV plus a separate pass: **45.9 tok/s**. With K = 512 a row has only 2 super-blocks, so 24 of the 32 lanes of a half-wave had nothing to do: with K = 512 a row now takes 8 lanes and with K = 256 4 (a half-wave 4 / 8 row pairs, the sums over the row's lanes with swizzles); `launch_ex` groups 32 / 64 rows (batched 64 / 128). Shared down per prefill chunk 12.8 -> 7.5 ms; prefill **344 ms**, **46.2 tok/s**.
    - the routed-expert kernels (`k_moe_expert_*`, 2.4 of the 11.6 ms per token on card 1, ~75 GB/s) are bound by their VALU work: ~65 instructions per lane for an 8-value group (sign, conversion and product per value), ~49 us of the GPU's ALU for the 72 us of an IQ2_S gate / up. Tried and dropped: issuing the loads of all 8 row groups before waiting (no change) and copying a wave's rows to LDS with 16-byte loads before decoding from there (44.9 tok/s, 360 ms).
    - `k_gemv_q4k_bt` / `k_gemv_q5k_bt` (8192 x 2048 and 4096 x 2048 per layer) ran at one wave per SIMD (156 VGPRs) and waited for each token's x reads from LDS with nothing else to run. Now a chunk's x reads for the 4 tokens go out together, the chunk's weights are unpacked while they come in, and each token waits only for its own (partial `lgkmcnt`); the sums of x per 32-value block (for dmin) are computed once per workgroup into a table after the x (K / 2 bytes more LDS, so K <= 3584) instead of per row pair and token. Prefill **328 ms**. Tried and dropped: also reading the next chunk's x ahead (two buffer sets, 224 VGPRs: no change), the same overlap in `k_gemv_q6k_bt` (148 VGPRs, one wave instead of two: 333 ms). `-DG8_SHAPES` also prints the batched kernels.
    - a batch of exactly 2 or 4 tokens (the last prefill chunk of a 34-token prompt, a short chat turn) picked the SASS-only `k_gemv_q6k_b2` / `_b4` and stopped the engine: on gfx803 every Q6_K (and Q5_K) GEMV now goes to the 1w kernel, which takes flags bit1 too. A 4-token group of the batched kernels costs ~3.7 1w ops, so batches of fewer than `G8_KBT_TMIN` (4) tokens go to the 1w kernels one token per grid row.
    - MTP, measured before porting it: a forward pass over 1 / 2 / 4 tokens costs 19.9 / 32.5 / 44.3 ms (prompt prefill in chunks of 1, 2, 4). With `MTP_K = 1` a round (a draft through blk.40 and the 350 MB head, ~2.8 ms, then a 2-token verify, ~34.5 ms with the head) gives 1 + acceptance tokens: ~21.5 ms per token at 80% acceptance against 21.7 without MTP. It stays off until a 2-token pass costs well under 1.6 single ones (the MoE and batched GEMVs are bound by their ALU work, not by reading the weights).
    - the expert kernels' products: the grid value is positive, so the sign bit goes straight into its float with `v_bfi_b32` (shift, convert, insert, mac: 4 VALU per value instead of 5); the per-lane constants of the 8-group (bit positions, byte offsets of qh / scales / signs) are set once per kernel (`IQ2S_PRE` ..) instead of per group. **46.7 tok/s**, prefill **322 ms**. Tried and dropped: an LDS table of sign words per sign byte (46.3 tok/s: building it in every workgroup and the extra LDS reads cost more than the shift), the grid tables as floats in LDS (no conversion per value; IQ3_XXS / IQ3_S faster, IQ2_S slower with its 32 KiB table, all together no change).
    - the IQ2_S expert kernels still waited for each group's five loads before computing it (8 waits per step of gate / up). Now `IQ2S_LD` and `IQ2S_CALC` split a group: the next row's gate and up (down: the next two rows) load while this one is computed, two register sets (68 VGPRs), at most 12 loads in flight (gfx8 counts 15). And `IQX8` reads x without `glc`: every wave reads the same x, which was fetched from L2 each time (2 KiB per step against 0.7-1.3 KiB of weights); each dispatch's `ACQUIRE_MEM` drops the vector L1, so x is never stale. Card 1, per token: IQ2_S gate / up 1346 -> 1060 us, down 741 -> 577 us; decode step 21.6 -> 20.9 ms. The M3b cases match bit for bit, the greedy answer is the same; API, the 285-token prompt: **47.2 tok/s** at temperature 0 (45.4 before), 46.3 at 0.6.
    - the Hyper-Connection kernels: `k_hc_norm4` read and summed its stream one element per thread and step (16 waits in a row) and reduced through LDS in 8 barrier steps; at dim 2048 each thread now loads its 8 contiguous values with two `dwordx4` and the group sum is `ds_swizzle` halves plus one barrier. `k_hc_write` and `k_hc_gate_mean` load their four streams at once. The HC write after attention is folded into the norm of the FFN's HC read (`k_hc_write_norm4`, one workgroup per stream: write, then norm): 20 dispatches less per card. Card 1, per token: HC kernels 703 -> 340 us; card 0's segment 8.5 -> 8.1 ms. The greedy answer is the same; API, the 285-token prompt: **48.9 tok/s** at temperature 0 (47.2 before).
    - barriers: every dispatch ends with a CS_PARTIAL_FLUSH and an L1 / scalar cache drop, ~1100 per token. Measured on the decode graph: without any barrier (wrong results) the boot answer runs at 62.7 tok/s against 46.0; without the cache drop alone, 49.8 against 48.9. The wait, not the invalidation, costs ~5 ms per token. Decode GEMVs that read the same x into other outputs now share one barrier: the 4 DeltaNet projections, q / k / v, the HC read's two GEMVs and the routed experts' down with the shared expert's gate / up. The emitter flags the GEMV (`g8_indep`), and `launch_ex` turns the previous op's barrier into a NOP only at batch 1, for listed GEMV kernels whose x / y pointers do not meet. The same 160 greedy tokens; API, the 285-token prompt: **52.5 tok/s** at temperature 0 (48.9 before).
    - the HC read's 256 x 8192 Q8 GEMV (`s_hc_lo`, 41 per card) ran as `k_gemv_q8_1w`: 64 groups of 4 rows, 128 waves for 144 SIMDs, each half-wave waiting for every 256-column chunk: 22.9 us (97 GB/s). `k_gemv_q8_r2k8` takes two rows per 256-thread group and splits K over its eight half-waves; each step loads two chunks of x once for both rows plus their quants and scales (12 loads in flight), and the partials meet in LDS. `launch_ex` picks it for batch-1 Q8 GEMVs with 64 < M <= 1024, M even, K % 4096 == 0 and no flags: 15.6 us. The same 160 greedy tokens; API: **53.3 tok/s**.
    - the LM head (248320 x 2048 Q8_0, 2.5 ms) ran on the last card while card 0 waited. With two or more cards (`G8_LMSPLIT`, on unless `-DG8_NO_LMSPLIT`) the last card holds rows 0 .. 124159 and card 0 the rest, and the layer plan counts the embedding and both halves, so the cards' weights stay even (6536 / 6317 MiB) and the context stays at 65536. In the decode graph, after the final norm, `snorm` goes to card 0. Both halves and a `k_argmax_fast_p1` each are submitted together through the driver's new `ENV_GPU_SUBMIT_ASYNC` / `ENV_GPU_WAIT_FENCE` and waited on together; the host picks the best of the 256 winners. With temperature > 0, card 0's logits also come back before sampling. A dynamic graph's head (the first token after a prefill) runs the two halves one after the other and gathers the logits. The same 24 and 160 greedy tokens; API, the 285-token prompt: **57.4 tok/s** at temperature 0 (53.8 before), 51.8 at temperature 0.7 (49.1).
    - the Q4_K / Q5_K decode GEMVs with K % 512 == 0 (the attention and DeltaNet projections) run on `k_gemv_q4k_s` / `k_gemv_q5k_s` (`tools/gen_kqs.py`, on unless `-DG8_NO_K4S`): one row per 32-lane half, 4 rows per group, x read straight from memory instead of the 1w kernels' copy through LDS. The decode's Q4_K GEMVs take 1551 us a token instead of 1718. The same 24 and 160 greedy tokens; API: **58.1 tok/s** at temperature 0, 52.3 at temperature 0.7. A two-token variant (each weight read serving two tokens, for MTP) was only ~7% faster than two passes, so it is not built.
    - the K-quant decode GEMVs with K % 4096 == 0 and no flags run on `k_gemv_q4k_w` / `q5k_w` / `q6k_w` (`tools/gen_kw.py`, on unless `-DG8_NO_KW`): a lane unpacks 64 weights of a row instead of 16 (Q4_K / Q5_K), and keeps its x in VGPRs for the 16 or 8 rows of its group. All 249 GEMVs of one Qwen3.5-9B Q4_K_M token, run from Linux on an RX 580 2048SP with a 95 W cap: 45.7 -> 32.7 ms (112 -> 156 GB/s); reading the same bytes without computing takes 26.8 ms. The outputs differ from the old kernels' by at most 3.4e-6 of their RMS.
    - prefill over two cards, pipelined (**off by default**, `-DG8_PFPIPE` turns it on: see the soak below): a prompt runs in chunks of `G8_Q4_BATCH` tokens, and each chunk used to run card 0's layers, then the last card's, while the other card waited. Now a chunk's last card is submitted without waiting (`g8_flush_async`, the driver's async submit), so card 0 runs the next chunk meanwhile; `g8_dev_switch` waits for a card's outstanding chunk before anything else goes to it (the next chunk's hop). What the host writes for every chunk and every card reads (`state_va`, the token ids, the RoPE angles) has two copies that consecutive chunks alternate (`g8_pf_parity`: ctrl + 0x13000, rope_va + 256 KiB). The same first tokens and the same 24 / 160 greedy tokens; time to the first token, 298-token prompt 2.35 -> **1.60 s**, 1138 tokens 8.96 -> **5.78 s** (127 -> 197 tok/s of prefill). Not 2x: card 0 also waits while the host builds each chunk's graph and reads its PLE rows from the disk, and the last card has 21 layers to card 0's 19.
    - then the host's part: card 0's part of a chunk is submitted without waiting too, and while it runs the host reads the next chunk's PLE rows from the disk (16 NCQ reads a token, ~0.8 ms; 26 ms a 32-token chunk, card 0 idle meanwhile) into the other copy of `s_ple_emb` (`g8_pf_ple_next`, from `g8_boundary`). And `bm_prefill_ids` hands gfx803 512-token steps instead of 128 (that limit is for the SM86 prefill kernels; `forward` splits them in chunks anyway), so the pipeline drains once per 512 tokens. Time to the first token: 298 tokens **1.26 s**, 1138 tokens **4.69 s** (243 tok/s of prefill), the same first tokens and the same 24 / 160 greedy tokens.
    - long prompts over HTTP: a request had 24 KiB of receive buffer and 16 KiB of message text, and the 16384-entry token buffer cut the text at ~16 KB without a word (`bm_llm_encode` limits the bytes to the free entries). Now 96 KiB, 64 KiB and 65536 entries. A 22 KB prompt (3662 tokens) answers in 30.0 s, a 50 KB one (8439 tokens) in 74.5 s, ~113 tok/s (15.6 and 39.2 s with the pipeline).
    - why the pipeline is off: With the cards at their top clocks (1411 / 1300 MHz) a soak of 12 prompts of 284 to 8439 tokens per boot fails in every boot with it on (10 failures in 59 requests: a card's command processor hangs at the end of its IB with no wave active, or the logits are NaN; one short answer differed without an error), with clock gating off too, and never with it off (156 of 156). With both cards limited to 6 SCLK levels (`-DPOL_M4_SCLK_CAP=6`, 1257 MHz) the pipeline ran 96 of 96 clean and only ~3% slower (4 levels, 1145 MHz: 60 of 60). A separate PCIe power cable for each card changed nothing (8 failures in 61), and waiting for the last card at once, so the cards never overlap, still gave NaN twice in 50. Every hang whose IB size was printed stopped at the very end of the IB (3662 tokens in 16.1 s at 1257 MHz). The cause is still open. A timed-out async submit or wait now prints the card, its fence and the CP state like the synchronous path (`pol_q35_hung`), and a fatal error inside a request no longer leaves HTTP blocked (`net_in_infer`), so `/log` stays readable.
  - Debug builds: `-DG8_TRACE` (progress marks per forward, PLE read and submit), `-DG8_PROBE` (NaN count and max per layer and in the head), `-DG8_PROF_AUTO` (per-card decode profile at the 10th token), `-DG8_STUB_SCAN` (logs unported kernels and skips them).
- Still to do:
  - Prefill: a chunked DeltaNet recurrence and flash attention for long prompts.
  - Speed: fewer barriers between independent dispatches, DPP reductions, wider loads.
  - Qwen4: batched prefill, MTP, more loads in flight in the K-quant GEMVs (the Q5_K head reads 333 MB per token at ~125 GB/s).

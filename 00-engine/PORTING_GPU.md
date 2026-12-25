# Porting `llm.asm` to a New GPU Architecture

`llm.asm` separates hardware bring-up and GPU machine code from the UEFI boot loader, `>4 GiB` BlockIO GGUF streamer, auto-VRAM context sizer, and `1280x800` TUI + `nvtop` HUD. Adding a new GPU family does **not** require rewriting the OS shell, UI, or GGUF engine.

---

## 1. Pick the Right Scope

- **Adding another NVIDIA Ampere (`SM86`) SKU** (e.g., mobile/OEM GA102/GA104/GA106/GA107):
  - Append a single `GPU_SKU` row to [`baremetal/drivers/nvidia_ga10x/pci_ids.inc`](baremetal/drivers/nvidia_ga10x/pci_ids.inc). Done!
- **Adding a new GPU generation or vendor** (e.g., Ada `SM89` RTX 4090, Blackwell `SM120` RTX 5090, AMD RDNA3 `gfx1100`, Intel Arc):
  - Follow the 4-step checklist below.

---

## 2. Four-Step Checklist for a New GPU Family

### Step 1: Create a Target Manifest (`targets/<vendor>-<arch>.mk`)

Copy [`targets/template.mk`](targets/template.mk) to `targets/<vendor>-<arch>.mk` (see [`targets/nvidia-ga10x.mk`](targets/nvidia-ga10x.mk) and [`targets/nvidia-ad10x.mk`](targets/nvidia-ad10x.mk)):

```makefile
TARGET_NAME       := nvidia-ad10x
GPU_VENDOR        := nvidia
GPU_ISA           := sm89
GPU_DRIVER        := nvidia_ad10x
GSP_FIRMWARE      ?= /lib/firmware/nvidia/610.43.02/gsp_ga10x.bin
BAREMETAL_DEFINES := -DQWEN35_ENGINE -DGPU_TARGET_AD10X
```

### Step 2: Implement the 8-Function Bare-Metal HAL Driver (`baremetal/drivers/<vendor_arch>/`)

Copy [`baremetal/drivers/template/`](baremetal/drivers/template/) and implement the contract defined in [`baremetal/hal/gpu_ops.inc`](baremetal/hal/gpu_ops.inc):

| Function / Table | Responsibility |
|---|---|
| `gpu_pci_id_table` | Null-terminated 32B entries (`dev_vendor`, `flags`, card name, arch string, TDP string). Automatically drives PCI discovery and HUD labels. |
| `init_hw()` | Cold-boot GPU from UEFI (firmware/GSP or PSP bring-up, MMU page tables, compute & DMA queues). Must populate `[m1_usable_fb]`, `[m2_vram_base]`, `[m2_vram_cur]`, `[m2_vram_limit]`. |
| `alloc(size, flags)` | `flags & 2`: identity-mapped coherent CPU+GPU sysmem (`PA == GPU_VA`). Otherwise: 2 MiB huge-page VRAM bump allocator. |
| `dma_copy(dst, src, bytes)` | Copy weights from coherent staging sysmem into GPU VRAM and wait on completion fence. |
| `submit_compute(pb_va, dwords)` | Ring compute queue doorbell for a prepared command/pushbuffer. |
| `wait_u64(sem_ptr, target)` | Spin until GPU writes `>= target` to 64-bit coherent semaphore (and optionally sample GPU busy register into `[hud_wait_busy]` / `[hud_wait_tot]` for the live `nvtop` sparkline). |
| `fill_launch(...)` | Populate hardware kernel launch descriptor (NVIDIA QMD, AMD AQL packet, or Intel Xe batch). |
| `query_telemetry()` | Update `[hud_temp_c]` (die temp in °C) and `[hud_pstate_num]` (current P-state). |

> **First milestone (`M2 PASS`):** Before running a full LLM, run the single 256-thread smoke kernel (`out[tid] = tid * 3 + base`) and verify VRAM→Sysmem DMA readback. Everything above `M2` is model-agnostic.

### Step 3: Add the GPU ISA Kernel Pack (`kernels/<isa>/`)

- Create `kernels/<isa>/` mirroring `kernels/sm86/`.
- Use [`tools/sass-toolchain/`](tools/sass-toolchain/) to assemble and verify NVIDIA SM86/SM89 encodings and scoreboard hazards against `nvdisasm`.
- Start with the minimal decode set (`k_embed`, `k_rmsnorm`, `k_gemv_q4k`, `k_gemv_q8`, `k_rope`, `k_attn`, `k_swiglu`, `k_argmax`) before adding Tensor Core IMMA/HMMA prefill tiles.

### Step 4: Verify & Open a PR

```sh
cd 00-engine
make TARGET=<your-target>
make verify-static TARGET=<your-target>
make -C baremetal verify TARGET=<your-target>
make iso MODEL=/path/to/Qwen3.5-0.8B-Q8_0.gguf TARGET=<your-target>
```

---

## 3. Architecture Notes by Upcoming Target

### NVIDIA Ada Lovelace (`SM89` — RTX 4090 / 4080 / 4070 / L40S / L4) — Linux-Static Verified!
- **Linux-Static NVRM Path (unified binary):** Already supported out of the box with zero compile-time flags (`make TARGET=nvidia-ad10x` or default `make`). `kernels/sm86/dense/nvrm.asm` auto-detects `ADA_COMPUTE_A` (`0xC9C0`, QMD DW51 `SASS_VERSION=0x89`) vs `AMPERE_COMPUTE_B` (`0xC7C0`, `SASS_VERSION=0x86`) and R580/R595 (368 B) vs R610 (376 B) `NV_CHANNEL_ALLOC_PARAMS` at runtime. See [`PORTING_SM89.md`](PORTING_SM89.md) for live L40S and L4 verification and benchmarks.
- **Exact `sm86 -> sm89` hardware delta (verified on L40S `10de:26b9`):**
  - Compute class changes `0xC7C0` (`AMPERE_COMPUTE_B`) → `0xC9C0` (`ADA_COMPUTE_A`).
  - Copy class stays `0xC7B5` (`AMPERE_DMA_COPY_B`) — `0xC8B5` (`HOPPER_DMA_COPY_A`) is Hopper-only and rejected on Ada with `NV_ERR_NOT_SUPPORTED` (`0x56`).
  - QMD stays **QMD v03_00** (256 B, `QMD_MAJOR_VERSION=3`, zero offset changes) with DW51 `SASS_VERSION` `0x86` → `0x89` — QMD v04_00 (512 B) is Hopper-only (`0xCBC0`).
- **Boot & GSP (Bare-Metal UEFI):** Verified on RTX 4090 (`10de:2684`) with `TARGET=nvidia-ad10x`. Shares the VBIOS `FWSEC-FRTS` → SEC2 `BooterLoad` → R610 `gsp_ga10x.bin` → GMMU v2 flow and sources of `nvidia_ga10x`; the five-item delta (AD102 booter bindata, `.fwsignature_ad10x`, `0xC9C0`/`0xC997` + DW51 `0x89`, GR context buffer sizes, `MAIN` promote size) is listed in [`PORTING_SM89.md`](PORTING_SM89.md) §4.
- **ISA (`SM89`):** 100% binary-compatible with all 158 existing `SM86` kernels (verified 0 errors via `nvdisasm -b SM89`).

### NVIDIA Kepler (`SM37` — Tesla K80)
- **In progress (`TARGET=nvidia-gk210`: the SM37 kernel pack in [`kernels/sm37/`](kernels/sm37/README.md), checked by `tools/sass-toolchain --arch SM37`, and the host programs built with `SSE2=1`; no driver path yet):** no GSP, driver R470, no usermode doorbell, 64-bit SASS with scheduling control words, and no Tensor Cores; K80 hosts are often pre-AVX Xeons.

### NVIDIA Pascal (`SM61` — GTX 1080 Ti)
- **In progress (Linux driver part and test programs in [`kernels/sm61/dense/`](kernels/sm61/dense/README.md); all of them pass on the card; Qwen3.5-MoE engine for Q4_K_M in [`kernels/sm61/qwen35/`](kernels/sm61/qwen35/), with a DFlash2 draft model if `--draft` names one ([`tools/draft_q40.py`](kernels/sm61/qwen35/tools/draft_q40.py) converts one with Q8_0 tensors); it rounds differently from run to run, so near-ties can go either way):** no GSP, proprietary driver R580, no `nvidia-uvm` needed, no usermode doorbell (`GP_PUT` in USERD starts the work), compute class `0xC1C0`, copy class `0xC1B5`, QMD v02_01, and no Tensor Cores.
- **Bare metal, the same programs pass on the card (in a guest with the card passed through):** `make -C baremetal TARGET=nvidia-gp102 NV_KERNEL=/path/to/nv-kernel.o` builds `BOOTX64.EFI` with [`baremetal/drivers/nvidia_gp102/`](baremetal/drivers/nvidia_gp102/). Pascal has no GSP, so the kernel hosts NVIDIA's own driver core: `nv-kernel.o` from your own download of the FreeBSD driver 580.196.11 (`src/nvidia/`). The shell command `nvidia` starts the core and the card, runs the test programs of `kernels/sm61/dense/`, up to a shader that writes a value, and ends all again. `make -C baremetal qwen35-efi` with the same variables builds `BOOTX64_QWEN35.EFI` with the engine; `baremetal/qwen35/pack_usb.sh` puts it on a drive with a model, and a draft model in the place of the PLE file.
- **Broken voltage sensors (worked around at each start):** the clock of each core part (GPC) follows the lower of its own voltage sensor and a shared one, so a sensor that always gives 0 keeps its part at about 700 MHz. One card was measured with two such parts, 9 of its 28 SMs. The kernel starts the card and looks for such sensors at high clocks. If all work it changes nothing. If not, it starts the card again with one instruction of NVIDIA's core changed, so that only those parts use the shared sensor alone ([`nv_sensors.inc`](baremetal/drivers/nvidia_gp102/nv_sensors.inc)). If the second start fails or the registers do not show the change and a higher clock, it starts once more without that. The messages give the clock of each part before and after. The shared sensor cannot see a drop of the voltage in one part only, and nothing raises the voltage for that yet: a long full load is not tested yet. On the one card that has run it, a chat went from about 100 to about 120 tokens per second.
- **Do not pass the image on:** it contains NVIDIA's code. Nothing of NVIDIA is in this repository, and without `NV_KERNEL` the build stops.
- **Test:** `make -C baremetal TARGET=nvidia-gp102 NV_KERNEL=... nvidia-test` runs the core in QEMU, without a card and with one that only has its IDs. Everything after the reading of the VBIOS needs the real card: `baremetal/tests/nvidia_card.sh` gives it to a guest, runs `nvidia` there, and gives the card back to NVIDIA's driver.

### NVIDIA Blackwell (`SM120` — RTX 5090 / 5080)
- **Boot & GSP:** Uses **GSP-FMC** (direct RISC-V boot on GSP without SEC2 `BooterLoad`), compute class `0xCEC0` (`BLACKWELL_COMPUTE_B`; `0xCD97` is the 3D class), copy class `0xCAB5`, and QMD v05_00.
- **ISA (`SM120`):** New Blackwell SASS encodings + warp-level `mma.sync` FP4/FP6/FP8 Tensor Core instructions (`tcgen05` is `sm_100a`/`sm_103a` only). Linux-static port: [`PORTING_SM120.md`](PORTING_SM120.md).

### AMD Polaris (`gfx803` — RX 470/480/570/580/590) — Bare-Metal M2 Bring-Up
- `make TARGET=amd-polaris10` builds `BOOTX64.EFI` with [`baremetal/drivers/amd_polaris10/`](baremetal/drivers/amd_polaris10/): SMC firmware start + SMU `LoadUcodes` (RLC/CE/PFP/ME/MEC/SDMA via a VRAM TOC), one MEC HQD programmed through `SRBM_GFX_CNTL` with a BAR2 doorbell, PM4 `DISPATCH_DIRECT` of a hand-encoded GCN3 smoke kernel. **M2 PASS on a real RX 580**, plus M2b (SDMA0 sysmem↔VRAM, compute writes to system RAM through the AGP aperture, pool mapped WC) and M2c (the `hal/gpu_ops.inc` entry points, verified by a 1024-thread dispatch). See [`PORTING_POLARIS.md`](PORTING_POLARIS.md).

### AMD RDNA 3 / CDNA (`gfx1100` / `gfx942`)
- **Boot:** Load AMD firmware blobs (`psp`, `me`, `mec`, `sdma`, `rlc`) from ESP, initialize GART/GPUVM page tables, and dispatch AQL/PM4 compute packets directly to MEC ring + SDMA for weight uploads.
- **Telemetry:** Direct MMIO reads from SMU/THM registers for die temperature and GRBM_STATUS for the live `nvtop` HUD sparkline.

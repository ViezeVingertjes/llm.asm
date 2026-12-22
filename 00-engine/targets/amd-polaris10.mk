# Target profile: AMD Polaris 10/20/30 (Ellesmere, GCN4, gfx803)
# Target SKUs: RX 470/480/570/580/590 (67DF), RX 580 2048SP (6FDF), Pro WX 7100 (67C4), WX 5100 (67C7)
# Status: BARE-METAL (UEFI), the Qwen3.5 engine on a gfx803 kernel pack; every card posted, DPM
#   from local board captures. No Linux-static userland.
#   make TARGET=amd-polaris10                          -> bin/BOOTX64.EFI (bring-up: POST, test pack)
#   make -C baremetal TARGET=amd-polaris10 qwen35-efi  -> build/BOOTX64_QWEN35.EFI (engine)
#   Board DPM captures stay local and opt-in: NASMFLAGS=-DPOL_DPM_LOCAL (see PORTING_POLARIS.md, M4).
# Notes:
#   - The UEFI GOP option ROM posts the ASIC; the driver direct-loads RLC + MEC microcode,
#     programs one MEC HQD (no KIQ/HWS, VMID 0) and runs a hand-encoded gfx803 smoke kernel.
#   - Microcode comes from linux-firmware: $(AMD_FW_DIR)/polaris10_{rlc,mec}.bin[.zst|.xz]
#   - See 00-engine/PORTING_POLARIS.md.

TARGET_NAME       := amd-polaris10
GPU_VENDOR        := amd
GPU_ISA           := gfx803
GPU_DRIVER        := amd_polaris10
GSP_FIRMWARE      ?=
AMD_FW_DIR        ?= /lib/firmware/amdgpu
BAREMETAL_DEFINES := -DQWEN35_ENGINE -DGPU_TARGET_POLARIS
BAREMETAL_EFI     := 1
UNPORTED_BINS     := asm-llm-gpu qwen35 multi-arch asm-llm-server llm-asm asm-llm-gpu-os

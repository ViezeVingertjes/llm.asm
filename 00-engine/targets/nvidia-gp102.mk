# Target profile: NVIDIA Pascal GP102 (SM61)
# Target SKUs: GeForce GTX 1080 Ti (1B06)
# Status: BARE-METAL BRING-UP (UEFI), NOT RUN ON THE CARD YET. The image hosts NVIDIA's
#   own driver core; its start and end are tested in QEMU. No kernels and no engine yet.
# Notes:
#   - Pascal has no GSP, so the driver has to run on the CPU. NV_KERNEL is the path of
#     src/nvidia/nv-kernel.o in NVIDIA's own download, NVIDIA-FreeBSD-x86_64-580.196.11.
#     The image contains it: do not pass that on.
#   - See baremetal/drivers/nvidia_gp102/nv_host.inc.

TARGET_NAME       := nvidia-gp102
GPU_VENDOR        := nvidia
GPU_ISA           := sm61
GPU_DRIVER        := nvidia_gp102
GSP_FIRMWARE      ?=
NV_KERNEL         ?=
BAREMETAL_DEFINES := -DGPU_TARGET_GP102 -DNO_PAYLOADS -DGPU_COMMAND=nvidia
BAREMETAL_EFI     := 1
UNPORTED_BINS     := asm-llm-gpu qwen35 multi-arch asm-llm-server llm-asm asm-llm-gpu-os

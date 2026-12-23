; ============================================================================
; drivers/nvidia_gp102/pci_ids.inc - Supported NVIDIA Pascal GPUs (GP102)
; ============================================================================

%macro GPU_SKU 5
    dd ((%2 << 16) | %1)
    dd %3
    dd (%4 - gpu_pci_id_table)
    dd (k_arch_gp102 - gpu_pci_id_table)
    dd (%5 - gpu_pci_id_table)
    dd 0
%endmacro

align 8, db 0
gpu_pci_id_table:
    GPU_SKU 0x10de, 0x1b06, 0, k_sku_1080ti, k_tdp_250w
    dd 0, 0, 0, 0, 0, 0

k_sku_1080ti:  db ` GPU 0 :: GeForce GTX 1080 Ti GP102 `,0
k_arch_gp102:  db `ARCH : Pascal sm_61`,0
k_tdp_250w:    db `(250W)`,0

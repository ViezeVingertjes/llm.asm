; Defines only: gpu_alloc flags and the fields of g_gpu, shared by sm70 and sm61.

; --- GPU Alloc Flags ---
%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_CONTIG    4
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16
%define GPU_ALLOC_CACHED    32

; --- Global GPU Context Struct (g_gpu) ---
%define GPU_FD_CTL          0       ; int32
%define GPU_FD_UVM          4       ; int32
%define GPU_FD_UVM2         8       ; int32
%define GPU_FD_DEV          12      ; int32
%define GPU_HROOT           16      ; u32
%define GPU_HDEVICE         20      ; u32
%define GPU_HSUBDEV         24      ; u32
%define GPU_HVIRTMEM        28      ; u32
%define GPU_HVASPACE        32      ; u32
%define GPU_HCHGRP          36      ; u32
%define GPU_HCTXSHARE       40      ; u32
%define GPU_HUSERMODE       44      ; u32
%define GPU_HCH_COMP        48      ; u32
%define GPU_HOBJ_COMP       52      ; u32
%define GPU_HCH_COPY        56      ; u32
%define GPU_HOBJ_COPY       60      ; u32
%define GPU_TOKEN_COMP      64      ; u32
%define GPU_TOKEN_COPY      68      ; u32
%define GPU_MINOR           72      ; u32
%define GPU_DEV_INST        76      ; u32
%define GPU_ID              80      ; u32
%define GPU_LAST_ERR        84      ; u32 (NVRM / UVM rmStatus)
%define GPU_MMIO_PTR        88      ; u64 (BAR0 usermode CPU ptr; doorbell at +0x90)
%define GPU_GPFIFO_VA       96      ; u64 (3 MiB contiguous VRAM for rings+USERD)
%define GPU_GPFIFO_HMEM     104     ; u32
%define GPU_COMP_PUT        112     ; u64 (running put counter for compute GPFIFO)
%define GPU_COPY_PUT        120     ; u64 (running put counter for copy GPFIFO)
%define GPU_LOW_VA_CUR      128     ; u64 (bump allocator <40-bit)
%define GPU_HIGH_VA_CUR     136     ; u64 (bump allocator >=128GB)
%define GPU_LMEM_VA         144     ; u64 (shader local memory backing)
%define GPU_INIT_PB_VA      152     ; u64 (scratch pushbuffer + sem in sysmem, 64KB)
%define GPU_SEM_SEQ         160     ; u64 (monotonic semaphore counter)
%define GPU_UUID            168     ; 16 bytes
%define GPU_FB_SIZE         184     ; u64
%define GPU_CTX_SIZE        200

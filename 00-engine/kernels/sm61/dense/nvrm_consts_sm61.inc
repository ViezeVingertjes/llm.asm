; Pascal GP102 (sm_61) classes, methods and launch fields that differ from sm70/dense/nvrm_consts.inc.
; Methods missing here have the same number and fields on both; tests/layout.def checks all of them.

%define PASCAL_CHANNEL_GPFIFO_A     0x0000c06f
%define PASCAL_COMPUTE_B            0x0000c1c0
%define PASCAL_DMA_COPY_B           0x0000c1b5

%define NVA06F_CTRL_CMD_GPFIFO_SCHEDULE     0xa06f0103
%define NVA06F_CTRL_CMD_BIND                0xa06f0104
%define NV2080_CTRL_CMD_CE_GET_CAPS_V2      0x20802a03

%define NV2080_CTRL_CMD_GPU_GET_NAME_STRING 0x20800110
%define NV2080_CTRL_CMD_FB_GET_INFO_V2      0x20801303
%define NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2 0x00800292

%define CTRL_NAME_SIZE          132
%define CTRL_NAME_TEXT          4
%define CTRL_FBINFO_SIZE        1028
%define CTRL_FBINFO_COUNT       0
%define CTRL_FBINFO_LIST        4           ; pairs of index and value, in KiB for the two below
%define FBINFO_TOTAL_RAM        8
%define FBINFO_HEAP_FREE        0x16
%define CTRL_CLASSLIST_SIZE     804
%define CTRL_CLASSLIST_COUNT    0
%define CTRL_CLASSLIST_LIST     4

%define CTRL_BIND_SIZE          4
%define CTRL_CE_CAPS_SIZE       8
%define CTRL_CE_CAPS_ENGINE     0
%define CTRL_CE_CAPS_TBL        4
%define CE_CAPS_GRCE            0x01        ; in the first byte
%define ENGINE_TYPE_COPY0       9
%define COPY_ENGINES            10          ; COPY0-COPY9 are numbered in a row

; NVB0B5_ALLOCATION_PARAMETERS
%define NVCOPY_SIZE             8
%define NVCOPY_VERSION          0           ; 1: ENGINETYPE is an engine type, not an index
%define NVCOPY_ENGINETYPE       4

%define USERD_SIZE              512

; NvNotification
%define NOTIFIER_INFO32         8
%define NOTIFIER_STATUS         14

; Host methods: a semaphore holds 32 bits
%define NVC06F_SEMAPHOREA               0x0010
%define NVC06F_SEM_RELEASE_WFI_4B       0x01000002
%define NVC06F_SEM_RELEASE_4B           0x01100002  ; does not wait for an engine
%define NVC06F_PB_NOP                   0x80000002  ; one dword, NOP as immediate method

%define NVC1C0_SET_SHADER_LOCAL_MEM_T_A         0x02f0
%define NVC1C0_SET_SHADER_EXCEPTIONS            0x1528
%define NVC1C0_SET_PROGRAM_REGION_A             0x1608

%define NVC1B5_DMA_COPY_PITCH_NP_FLUSH          0x00000186

; QMD v02_01
%define QMD_VERSION_V02_01      0x00000021  ; DW18[7:0]
%define QMD_CRS_SIZE            0x800       ; DW31[23:0]: stack for branches, bytes per warp (Mesa, nve4_compute.c)
%define QMD_SHARED_MAX          0x3ff00     ; DW17[17:0], in steps of 0x100

; A shader address is 32 bits from here, so shaders sit in the first 4 GiB of the low window.
%define PROGRAM_REGION          GPU_LOW_VA_BASE

%define GPU_ERR_CHANNEL         -5          ; the channel died; g_gpu_rc has the reason
%define GPU_ERR_QMD             -40         ; gpu_fill_qmd_base refused its arguments

; g_last_call: one of these, else the number of the ioctl
%define CALL_open               0
%define CALL_mmap               1

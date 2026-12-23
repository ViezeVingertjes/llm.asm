; ============================================================================
; gpu_strings.inc - Per-target GPU names for console, HUD, web UI and agent text
;
; Selected by the target's BAREMETAL_DEFINES (targets/*.mk). Use as db operands:
;     db `Bare-Metal `, GPU_CARD, ` LLM Online\r\n`,0
; The runtime HUD name/arch come from the PCI table (drivers/*/pci_ids.inc);
; these are the build's fixed strings and fallbacks.
; ============================================================================
%ifndef GPU_STRINGS_INC
%define GPU_STRINGS_INC

%ifdef GPU_TARGET_AD10X
%define GPU_CARD     'RTX 4090'
%define GPU_CHIP     'AD102'
%define GPU_ARCH     'Ada'
%define GPU_SM       'SM89'
%define GPU_COMPUTE  '0xC9C0'
%define GPU_PCI_ID   '10de:2684'
%elifdef GPU_TARGET_GP102
%define GPU_CARD     'GTX 1080 Ti'
%define GPU_CHIP     'GP102'
%define GPU_ARCH     'Pascal'
%define GPU_SM       'SM61'
%define GPU_COMPUTE  '0xC1C0'
%define GPU_PCI_ID   '10de:1b06'
%define GPU_MEM_TEXT   'GDDR5X MEMORY (11 GB)'
%define GPU_FW_TEXT    'RM 580'
%define GPU_POWER_TEXT '(250W)'
%define GPU_WTS_TEXT   'WTS+EXPERTS'
%define GPU_ACT_TEXT   'ACT'
%define GPU_CTX_TEXT   '32K'
%define GPU_MAX_SEQ    32768
%define GPU_TPS_MAX    100              ; of the graph
%define GPU_TPS_TOP    '100'
%define GPU_TPS_HALF   ' 50'
%else
%define GPU_CARD     'RTX 3090'
%define GPU_CHIP     'GA102'
%define GPU_ARCH     'Ampere'
%define GPU_SM       'SM86'
%define GPU_COMPUTE  '0xC7C0'
%define GPU_PCI_ID   '10de:2204'
%endif

%ifndef GPU_MEM_TEXT
%define GPU_MEM_TEXT   'GDDR6X MEMORY (24 GB)'
%define GPU_FW_TEXT    'GSP R610'
%define GPU_POWER_TEXT '(BOOST 2X | 350W)'
%define GPU_WTS_TEXT   'WTS 20.5G'
%define GPU_ACT_TEXT   'IMMA+ACT+GSP'
%define GPU_CTX_TEXT   '64K'
%define GPU_TPS_MAX    250
%define GPU_TPS_TOP    '250'
%define GPU_TPS_HALF   '125'
%endif

%endif

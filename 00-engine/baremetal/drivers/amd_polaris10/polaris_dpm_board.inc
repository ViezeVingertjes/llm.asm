; DPM captures: fused voltages and clock limits of one chip. They are only
; valid on the machine and card they were captured on, so none ship with the
; repo and none are used unless the build asks for them:
;   1. on that machine, under Linux with amdgpu, for every card:
;        sudo python3 tools/polaris_dpm_capture.py 0000:01:00.0 ;            baremetal/drivers/amd_polaris10/boards/b0100.inc
;   2. list them in boards/local.inc (boards/ is git-ignored):
;        pol_dpm_boards:
;        %include "drivers/amd_polaris10/boards/b0100.inc"
;            dd -1
;   3. build the EFI with -DPOL_DPM_LOCAL.
; M4 uses a capture only if the PCI address, PCI subsystem ids, VBIOS hash,
; SMC image and SMC table addresses all match the card; otherwise the card
; stays at its boot clocks.
%ifdef POL_DPM_LOCAL
%include "drivers/amd_polaris10/boards/local.inc"
%else
pol_dpm_boards:
    dd -1
%endif

; DPM captures, one per card (tools/polaris_dpm_capture.py); M4 picks the
; one whose PCI address matches the card it brings up. -1 ends the list.
pol_dpm_boards:
%include "drivers/amd_polaris10/polaris_dpm_b0100.inc"
%include "drivers/amd_polaris10/polaris_dpm_b0200.inc"
    dd -1

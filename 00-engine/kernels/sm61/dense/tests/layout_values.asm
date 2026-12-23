; The left column of layout.def: the values the driver uses, for check_layout.c
%include "nvrm_consts.inc"
%include "nvrm_consts_sm61.inc"
%define CHECK(ours, theirs) dq ours
section .rodata
global layout_values
layout_values:
%include "layout.def"

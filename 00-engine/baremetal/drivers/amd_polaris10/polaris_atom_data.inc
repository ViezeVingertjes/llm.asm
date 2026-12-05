; polaris_atom.inc: opcode dispatch (generated, index = AtomBIOS opcode)
align 4
atom_optab:
    dd atom_op_nop - atom_optab ; 0
    dd atom_op_move - atom_optab ; 1
    dd atom_op_move - atom_optab ; 2
    dd atom_op_move - atom_optab ; 3
    dd atom_op_move - atom_optab ; 4
    dd atom_op_move - atom_optab ; 5
    dd atom_op_move - atom_optab ; 6
    dd atom_op_and - atom_optab ; 7
    dd atom_op_and - atom_optab ; 8
    dd atom_op_and - atom_optab ; 9
    dd atom_op_and - atom_optab ; 10
    dd atom_op_and - atom_optab ; 11
    dd atom_op_and - atom_optab ; 12
    dd atom_op_or - atom_optab ; 13
    dd atom_op_or - atom_optab ; 14
    dd atom_op_or - atom_optab ; 15
    dd atom_op_or - atom_optab ; 16
    dd atom_op_or - atom_optab ; 17
    dd atom_op_or - atom_optab ; 18
    dd atom_op_shift_left - atom_optab ; 19
    dd atom_op_shift_left - atom_optab ; 20
    dd atom_op_shift_left - atom_optab ; 21
    dd atom_op_shift_left - atom_optab ; 22
    dd atom_op_shift_left - atom_optab ; 23
    dd atom_op_shift_left - atom_optab ; 24
    dd atom_op_shift_right - atom_optab ; 25
    dd atom_op_shift_right - atom_optab ; 26
    dd atom_op_shift_right - atom_optab ; 27
    dd atom_op_shift_right - atom_optab ; 28
    dd atom_op_shift_right - atom_optab ; 29
    dd atom_op_shift_right - atom_optab ; 30
    dd atom_op_mul - atom_optab ; 31
    dd atom_op_mul - atom_optab ; 32
    dd atom_op_mul - atom_optab ; 33
    dd atom_op_mul - atom_optab ; 34
    dd atom_op_mul - atom_optab ; 35
    dd atom_op_mul - atom_optab ; 36
    dd atom_op_div - atom_optab ; 37
    dd atom_op_div - atom_optab ; 38
    dd atom_op_div - atom_optab ; 39
    dd atom_op_div - atom_optab ; 40
    dd atom_op_div - atom_optab ; 41
    dd atom_op_div - atom_optab ; 42
    dd atom_op_add - atom_optab ; 43
    dd atom_op_add - atom_optab ; 44
    dd atom_op_add - atom_optab ; 45
    dd atom_op_add - atom_optab ; 46
    dd atom_op_add - atom_optab ; 47
    dd atom_op_add - atom_optab ; 48
    dd atom_op_sub - atom_optab ; 49
    dd atom_op_sub - atom_optab ; 50
    dd atom_op_sub - atom_optab ; 51
    dd atom_op_sub - atom_optab ; 52
    dd atom_op_sub - atom_optab ; 53
    dd atom_op_sub - atom_optab ; 54
    dd atom_op_setport - atom_optab ; 55
    dd atom_op_setport - atom_optab ; 56
    dd atom_op_setport - atom_optab ; 57
    dd atom_op_setregblock - atom_optab ; 58
    dd atom_op_setfbbase - atom_optab ; 59
    dd atom_op_compare - atom_optab ; 60
    dd atom_op_compare - atom_optab ; 61
    dd atom_op_compare - atom_optab ; 62
    dd atom_op_compare - atom_optab ; 63
    dd atom_op_compare - atom_optab ; 64
    dd atom_op_compare - atom_optab ; 65
    dd atom_op_switch - atom_optab ; 66
    dd atom_op_jump - atom_optab ; 67
    dd atom_op_jump - atom_optab ; 68
    dd atom_op_jump - atom_optab ; 69
    dd atom_op_jump - atom_optab ; 70
    dd atom_op_jump - atom_optab ; 71
    dd atom_op_jump - atom_optab ; 72
    dd atom_op_jump - atom_optab ; 73
    dd atom_op_test - atom_optab ; 74
    dd atom_op_test - atom_optab ; 75
    dd atom_op_test - atom_optab ; 76
    dd atom_op_test - atom_optab ; 77
    dd atom_op_test - atom_optab ; 78
    dd atom_op_test - atom_optab ; 79
    dd atom_op_delay - atom_optab ; 80
    dd atom_op_delay - atom_optab ; 81
    dd atom_op_calltable - atom_optab ; 82
    dd atom_op_nop - atom_optab ; 83
    dd atom_op_clear - atom_optab ; 84
    dd atom_op_clear - atom_optab ; 85
    dd atom_op_clear - atom_optab ; 86
    dd atom_op_clear - atom_optab ; 87
    dd atom_op_clear - atom_optab ; 88
    dd atom_op_clear - atom_optab ; 89
    dd atom_op_nop - atom_optab ; 90
    dd atom_op_nop - atom_optab ; 91
    dd atom_op_mask - atom_optab ; 92
    dd atom_op_mask - atom_optab ; 93
    dd atom_op_mask - atom_optab ; 94
    dd atom_op_mask - atom_optab ; 95
    dd atom_op_mask - atom_optab ; 96
    dd atom_op_mask - atom_optab ; 97
    dd atom_op_byte - atom_optab ; 98
    dd atom_op_nop - atom_optab ; 99
    dd atom_op_nop - atom_optab ; 100
    dd atom_op_nop - atom_optab ; 101
    dd atom_op_setdatablock - atom_optab ; 102
    dd atom_op_xor - atom_optab ; 103
    dd atom_op_xor - atom_optab ; 104
    dd atom_op_xor - atom_optab ; 105
    dd atom_op_xor - atom_optab ; 106
    dd atom_op_xor - atom_optab ; 107
    dd atom_op_xor - atom_optab ; 108
    dd atom_op_shl - atom_optab ; 109
    dd atom_op_shl - atom_optab ; 110
    dd atom_op_shl - atom_optab ; 111
    dd atom_op_shl - atom_optab ; 112
    dd atom_op_shl - atom_optab ; 113
    dd atom_op_shl - atom_optab ; 114
    dd atom_op_shr - atom_optab ; 115
    dd atom_op_shr - atom_optab ; 116
    dd atom_op_shr - atom_optab ; 117
    dd atom_op_shr - atom_optab ; 118
    dd atom_op_shr - atom_optab ; 119
    dd atom_op_shr - atom_optab ; 120
    dd atom_op_byte - atom_optab ; 121
    dd atom_op_processds - atom_optab ; 122
    dd atom_op_mul32 - atom_optab ; 123
    dd atom_op_mul32 - atom_optab ; 124
    dd atom_op_div32 - atom_optab ; 125
    dd atom_op_div32 - atom_optab ; 126
atom_oparg:
    dw 0, 0, 1, 2, 3, 6, 7, 0, 1, 2, 3, 6, 7, 0, 1, 2
    dw 3, 6, 7, 0, 1, 2, 3, 6, 7, 0, 1, 2, 3, 6, 7, 0
    dw 1, 2, 3, 6, 7, 0, 1, 2, 3, 6, 7, 0, 1, 2, 3, 6
    dw 7, 0, 1, 2, 3, 6, 7, 0, 1, 2, 0, 0, 0, 1, 2, 3
    dw 6, 7, 0, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 6, 7
    dw 1000, 1, 0, 0, 0, 1, 2, 3, 6, 7, 0, 0, 0, 1, 2, 3
    dw 6, 7, 0, 0, 0, 0, 0, 0, 1, 2, 3, 6, 7, 0, 1, 2
    dw 3, 6, 7, 0, 1, 2, 3, 6, 7, 0, 0, 1, 2, 1, 2
align 4
atom_arg_mask:  dd 0xffffffff, 0xffff, 0xffff00, 0xffff0000, 0xff, 0xff00, 0xff0000, 0xff000000
atom_arg_shift: dd 0, 0, 8, 16, 0, 8, 16, 24
atom_dst_to_src: db 0,0,0,0, 1,2,3,0, 1,2,3,0, 1,2,3,0, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7
atom_def_dst:   db 0, 0, 1, 2, 0, 1, 2, 3
atom_iio_len:   db 1, 2, 3, 3, 3, 3, 4, 4, 4, 3
align 8
atom_rom:         dq 0
atom_scratch:     dq 0
atom_mmio:        dq 0
atom_ps:          times 16 dd 0
atom_iio:         times 256 dw 0
atom_bios_size:   dd 0
atom_cmd_table:   dd 0
atom_data_table:  dd 0
atom_scratch_size: dd 0
atom_data_block:  dd 0
atom_reg_block:   dd 0
atom_fb_base:     dd 0
atom_io_mode:     dd 0
atom_io_attr:     dd 0
atom_shift:       dd 0
atom_divmul:      dd 0, 0
atom_saved:       dd 0
atom_dstv:        dd 0
atom_depth:       dd 0
atom_loop_limit:  dd 0
atom_nops:        dd 0
atom_nread:       dd 0
atom_nwrite:      dd 0
atom_nfar:        dd 0
atom_ncalls:      dd 0
atom_hash:        dd 0
atom_abort_base:  dd 0
atom_abort_ptr:   dd 0
atom_cs_equal:    db 0
atom_cs_above:    db 0
atom_dry:         db 0

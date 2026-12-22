align 4096, db 0
; One DIR64 fixup on the first data qword, which entry checks.
reloc_page:
    dd data_page-image,12
    dw 0xa000,0
align 4096, db 0
data_page:
    dq PREFERRED_BASE+entry-image
acpi20_guid: dd 0x8868e871
    dw 0xe4f1,0x11d3
    db 0xbc,0x22,0x00,0x80,0xc7,0x3c,0x88,0x81

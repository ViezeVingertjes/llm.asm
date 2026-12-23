/* nv-kernel.o and nv_near.o as one flat block. Built for -mcmodel=kernel, the core
   works in the last 2 GiB of the address space only. */
SECTIONS
{
    . = 0xffffffffa0000000;
    NV_BASE = .;
    .near : { *(.near) }
    .parms : { *(.parms) }
    .text : { *(.text) }
    .data : { NV_DATA = .; *(.data) . = ALIGN(8); NV_DATA_END = .; }
    .rodata : { *(.rodata) }
    . = ALIGN(4096);
    NV_BSS = .;
    .bss : { *(.bss) }
    . = ALIGN(4096);
    NV_END = .;
}

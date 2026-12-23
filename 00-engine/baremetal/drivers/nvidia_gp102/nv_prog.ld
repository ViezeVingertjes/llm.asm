/* A program of kernels/sm61/dense as one flat block, for nv_prog.inc. In the last
   2 GiB of the address space, after the core. */
SECTIONS
{
    . = 0xffffffffb0000000;
    PROG_BASE = .;
    .head : { *(.head) }
    .text : { *(.text) }
    .rodata : { *(.rodata .rodata.*) }
    .data : { *(.data) }
    .bss : { *(.bss) }
    PROG_PAGES = (. - PROG_BASE + 4095) / 4096;
}

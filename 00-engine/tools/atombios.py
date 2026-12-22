#!/usr/bin/env python3
"""AtomBIOS command-table interpreter: a line-by-line port of Linux's
drivers/gpu/drm/amd/amdgpu/atom.c, the reference for the bare-metal one in
baremetal/drivers/amd_polaris10/polaris_atom.inc.

Dry run (default): register reads return a deterministic fake value, delays
are skipped, a loop that jumps to the same target ATOM_DRY_LOOP times in a
row aborts its table. The run prints the table call tree, the opcodes used,
and a hash of every register write; the bare-metal interpreter in dry mode
(/atomdry) must print the same hash, op count and write count.

  atombios.py rom.bin                 ASIC_Init, dry
  atombios.py rom.bin --table N       command table N, dry
  atombios.py rom.bin --list          the command and data tables
"""
import argparse
import struct
import sys

M32 = 0xFFFFFFFF
ARG_MASK = [0xFFFFFFFF, 0xFFFF, 0xFFFF00, 0xFFFF0000, 0xFF, 0xFF00, 0xFF0000, 0xFF000000]
ARG_SHIFT = [0, 0, 8, 16, 0, 8, 16, 24]
DST_TO_SRC = [[0, 0, 0, 0], [1, 2, 3, 0], [1, 2, 3, 0], [1, 2, 3, 0],
              [4, 5, 6, 7], [4, 5, 6, 7], [4, 5, 6, 7], [4, 5, 6, 7]]
DEF_DST = [0, 0, 1, 2, 0, 1, 2, 3]
IIO_LEN = [1, 2, 3, 3, 3, 3, 4, 4, 4, 3]
REG, PS, WS, FB, ID, IMM, PLL, MC = range(8)
IO_MM, IO_PCI, IO_SYSIO, IO_IIO = 0, 1, 2, 0x80
ALWAYS, EQUAL, BELOW, ABOVE, BELOWOREQUAL, ABOVEOREQUAL, NOTEQUAL = range(7)
DRY_LOOP = 1000
ARGS6 = [REG, PS, WS, FB, PLL, MC]    # operand kind of each opcode in a group of 6
MAX_DEPTH = 32


class Abort(Exception):
    pass


def lowmask(n):
    # 0xFFFFFFFF >> (32 - n), with x86 shift-count masking (n = 0 -> all ones)
    return M32 >> ((32 - n) & 31)


class Atom:
    def __init__(self, rom, dry=True):
        self.b = rom
        assert struct.unpack_from('<H', rom, 0)[0] == 0xAA55
        base = self.u16(0x48)
        assert rom[base + 4:base + 8] == b'ATOM', 'no ATOM header'
        self.cmd_table = self.u16(base + 0x1E)
        self.data_table = self.u16(base + 0x20)
        self.iio = [0] * 256
        self.index_iio(self.u16(self.data_table + 0x32) + 4)
        usage = 0
        vu = self.u16(self.data_table + 4 + 2 * 11)        # VRAM_UsageByFirmware
        if vu:
            usage = self.u16(vu + 4 + 4) * 1024
        self.scratch_size = usage or 20 * 1024
        self.scratch = [0] * (self.scratch_size // 4)
        self.dry = dry
        self.nread = 0
        self.nwrite = 0
        self.nops = 0
        self.hash = 0x811C9DC5
        self.regs = {}
        self.depth = 0
        self.calls = []
        self.opsused = set()
        self.io_attr = 0
        self.shift = 0
        self.cs_equal = self.cs_above = False

    # ROM access (CU8/U8 etc. are the same in atom.c: bios + offset)
    def u8(self, a):
        return self.b[a] if a < len(self.b) else 0

    def u16(self, a):
        return self.u8(a) | self.u8(a + 1) << 8

    def u32(self, a):
        return self.u16(a) | self.u16(a + 2) << 16

    # card callbacks
    def reg_read(self, idx):
        idx &= M32
        self.nread += 1
        if self.dry:
            return ((idx * 2654435761) ^ (self.nread * 40503)) & M32
        return self.regs.get(idx, 0)

    def reg_write(self, idx, val):
        idx &= M32
        val &= M32
        self.nwrite += 1
        h = self.hash
        h = ((h ^ idx) * 16777619) & M32
        h = ((h ^ val) * 16777619) & M32
        self.hash = h
        self.regs[idx] = val

    def index_iio(self, base):
        while base + 1 < len(self.b) and self.u8(base) == 1:
            index = self.u8(base + 1)
            start = base + 2
            base += 2
            while base < len(self.b) and self.u8(base) != 9:
                op = self.u8(base)
                if op >= len(IIO_LEN):
                    return
                base += IIO_LEN[op]
            if base >= len(self.b):
                return
            self.iio[index] = start
            base += 3

    def iio_execute(self, base, index, data):
        temp = 0xCDCDCDCD
        while base + 3 < len(self.b):
            op = self.u8(base)
            a1, a2, a3 = self.u8(base + 1), self.u8(base + 2), self.u8(base + 3)
            if op == 0:
                base += 1
            elif op == 2:
                temp = self.reg_read(self.u16(base + 1))
                base += 3
            elif op == 3:
                self.reg_write(self.u16(base + 1), temp)
                base += 3
            elif op == 4:
                temp &= ~((lowmask(a1) << (a2 & 31)) & M32) & M32
                base += 3
            elif op == 5:
                temp |= (lowmask(a1) << (a2 & 31)) & M32
                base += 3
            elif op in (6, 7, 8):
                src = {6: index, 7: self.io_attr, 8: data}[op]
                temp &= ~((lowmask(a1) << (a3 & 31)) & M32) & M32
                temp |= (((src >> (a2 & 31)) & lowmask(a1)) << (a3 & 31)) & M32
                base += 4
            elif op == 9:
                return temp
            else:
                return 0
        return 0


class Ctx:
    def __init__(self, g, start, ps, ps_off, ps_size, ws_size, ps_shift):
        self.g = g
        self.start = start
        self.ps = ps            # shared list, this table sees ps[ps_off:]
        self.ps_off = ps_off
        self.ps_size = ps_size
        self.ws = [0] * ws_size
        self.ws_size = ws_size
        self.ps_shift = ps_shift
        self.abort = False
        self.last_jump = 0
        self.jump_count = 0

    # operands
    def get_src_int(self, attr, p, want_saved=False):
        g = self.g
        arg = attr & 7
        align = (attr >> 3) & 7
        val = 0xCDCDCDCD
        if arg == REG:
            idx = (g.u16(p[0]) + g.reg_block) & M32
            p[0] += 2
            if g.io_mode == IO_MM:
                val = g.reg_read(idx)
            elif g.io_mode in (IO_PCI, IO_SYSIO):
                return (0, 0) if want_saved else 0
            else:
                if not (g.io_mode & 0x80) or not g.iio[g.io_mode & 0x7F]:
                    return (0, 0) if want_saved else 0
                val = g.iio_execute(g.iio[g.io_mode & 0x7F], idx, 0)
        elif arg == PS:
            idx = g.u8(p[0])
            p[0] += 1
            if idx < self.ps_size:
                val = self.ps[self.ps_off + idx]
        elif arg == WS:
            idx = g.u8(p[0])
            p[0] += 1
            val = self.ws_read(idx, val)
        elif arg == ID:
            idx = g.u16(p[0])
            p[0] += 2
            val = g.u32(idx + g.data_block)
        elif arg == FB:
            idx = g.u8(p[0])
            p[0] += 1
            if g.fb_base + idx * 4 > g.scratch_size:
                val = 0
            else:
                val = g.scratch[g.fb_base // 4 + idx]
        elif arg == IMM:
            if align == 0:
                val = g.u32(p[0])
                p[0] += 4
            elif align <= 3:
                val = g.u16(p[0])
                p[0] += 2
            else:
                val = g.u8(p[0])
                p[0] += 1
            return (val, 0) if want_saved else val
        elif arg in (PLL, MC):
            p[0] += 1
            val = 0
        saved = val
        val = (val & ARG_MASK[align]) >> ARG_SHIFT[align]
        return (val, saved) if want_saved else val

    def ws_read(self, idx, val):
        g = self.g
        if idx == 0x40:
            return g.divmul[0]
        if idx == 0x41:
            return g.divmul[1]
        if idx == 0x42:
            return g.data_block
        if idx == 0x43:
            return g.shift
        if idx == 0x44:
            return (1 << (g.shift & 31)) & M32
        if idx == 0x45:
            return ~(1 << (g.shift & 31)) & M32
        if idx == 0x46:
            return g.fb_base
        if idx == 0x47:
            return g.io_attr
        if idx == 0x48:
            return g.reg_block
        if idx < self.ws_size:
            return self.ws[idx]
        return val

    def skip_src_int(self, attr, p):
        arg = attr & 7
        align = (attr >> 3) & 7
        if arg in (REG, ID):
            p[0] += 2
        elif arg in (PLL, MC, PS, WS, FB):
            p[0] += 1
        elif arg == IMM:
            p[0] += 4 if align == 0 else 2 if align <= 3 else 1

    def get_src(self, attr, p):
        return self.get_src_int(attr, p)

    def get_src_direct(self, align, p):
        g = self.g
        if align == 0:
            v = g.u32(p[0])
            p[0] += 4
        elif align <= 3:
            v = g.u16(p[0])
            p[0] += 2
        else:
            v = g.u8(p[0])
            p[0] += 1
        return v

    def dattr(self, arg, attr):
        return arg | DST_TO_SRC[(attr >> 3) & 7][(attr >> 6) & 3] << 3

    def get_dst(self, arg, attr, p):
        return self.get_src_int(self.dattr(arg, attr), p, True)

    def skip_dst(self, arg, attr, p):
        self.skip_src_int(self.dattr(arg, attr), p)

    def put_dst(self, arg, attr, p, val, saved):
        g = self.g
        align = DST_TO_SRC[(attr >> 3) & 7][(attr >> 6) & 3]
        val = ((val << ARG_SHIFT[align]) & M32) & ARG_MASK[align]
        saved &= ~ARG_MASK[align] & M32
        val |= saved
        if arg == REG:
            idx = (g.u16(p[0]) + g.reg_block) & M32
            p[0] += 2
            if g.io_mode == IO_MM:
                g.reg_write(idx, (val << 2) & M32 if idx == 0 else val)
            elif g.io_mode in (IO_PCI, IO_SYSIO):
                return
            else:
                # atom.c indexes iio with io_mode & 0xFF here (a quirk kept as is)
                if not (g.io_mode & 0x80) or not g.iio[g.io_mode & 0xFF]:
                    return
                g.iio_execute(g.iio[g.io_mode & 0xFF], idx, val)
        elif arg == PS:
            idx = g.u8(p[0])
            p[0] += 1
            if idx < self.ps_size:
                self.ps[self.ps_off + idx] = val
        elif arg == WS:
            idx = g.u8(p[0])
            p[0] += 1
            if idx == 0x40:
                g.divmul[0] = val
            elif idx == 0x41:
                g.divmul[1] = val
            elif idx == 0x42:
                g.data_block = val
            elif idx == 0x43:
                g.shift = val
            elif idx in (0x44, 0x45):
                pass
            elif idx == 0x46:
                g.fb_base = val
            elif idx == 0x47:
                g.io_attr = val
            elif idx == 0x48:
                g.reg_block = val
            elif idx < self.ws_size:
                self.ws[idx] = val
        elif arg == FB:
            idx = g.u8(p[0])
            p[0] += 1
            if g.fb_base + idx * 4 <= g.scratch_size:
                g.scratch[g.fb_base // 4 + idx] = val
        elif arg in (PLL, MC):
            p[0] += 1

    # opcodes
    def op_alu(self, p, arg, f):
        attr = self.g.u8(p[0])
        p[0] += 1
        dp = [p[0]]
        dst, saved = self.get_dst(arg, attr, p)
        src = self.get_src(attr, p)
        self.put_dst(arg, attr, dp, f(dst, src) & M32, saved)

    def op_move(self, p, arg):
        attr = self.g.u8(p[0])
        p[0] += 1
        dp = [p[0]]
        if (attr >> 3) & 7 != 0:
            _, saved = self.get_dst(arg, attr, p)
        else:
            self.skip_dst(arg, attr, p)
            saved = 0xCDCDCDCD
        src = self.get_src(attr, p)
        self.put_dst(arg, attr, dp, src, saved)

    def op_muldiv(self, p, arg, kind):
        g = self.g
        attr = g.u8(p[0])
        p[0] += 1
        dst, _ = self.get_dst(arg, attr, p)
        src = self.get_src(attr, p)
        if kind == 'mul':
            g.divmul[0] = (dst * src) & M32
        elif kind == 'div':
            if src:
                g.divmul = [dst // src, dst % src]
            else:
                g.divmul = [0, 0]
        elif kind == 'mul32':
            v = dst * src
            g.divmul = [v & M32, v >> 32 & M32]
        elif kind == 'div32':
            if src:
                v = (dst | g.divmul[1] << 32) // src
                g.divmul = [v & M32, v >> 32 & M32]
            else:
                g.divmul = [0, 0]

    def op_shift_old(self, p, arg, left):
        g = self.g
        attr = g.u8(p[0])
        p[0] += 1
        dp = [p[0]]
        attr &= 0x38
        attr |= DEF_DST[attr >> 3] << 6
        dst, saved = self.get_dst(arg, attr, p)
        sh = self.get_src_direct(4, p)
        dst = (dst << (sh & 31)) & M32 if left else dst >> (sh & 31)
        self.put_dst(arg, attr, dp, dst, saved)

    def op_shift_new(self, p, arg, left):
        g = self.g
        attr = g.u8(p[0])
        p[0] += 1
        dp = [p[0]]
        dalign = DST_TO_SRC[(attr >> 3) & 7][(attr >> 6) & 3]
        _, saved = self.get_dst(arg, attr, p)
        dst = saved
        sh = self.get_src(attr, p) & 0xFF
        dst = (dst << (sh & 31)) & M32 if left else dst >> (sh & 31)
        dst = (dst & ARG_MASK[dalign]) >> ARG_SHIFT[dalign]
        self.put_dst(arg, attr, dp, dst, saved)

    def op_cmp(self, p, arg, test):
        g = self.g
        attr = g.u8(p[0])
        p[0] += 1
        dst, _ = self.get_dst(arg, attr, p)
        src = self.get_src(attr, p)
        if test:
            g.cs_equal = (dst & src) == 0
        else:
            g.cs_equal = dst == src
            g.cs_above = dst > src

    def op_clear(self, p, arg):
        g = self.g
        attr = g.u8(p[0])
        p[0] += 1
        dp = [p[0]]
        attr &= 0x38
        attr |= DEF_DST[attr >> 3] << 6
        _, saved = self.get_dst(arg, attr, p)
        self.put_dst(arg, attr, dp, 0, saved)

    def op_mask(self, p, arg):
        g = self.g
        attr = g.u8(p[0])
        p[0] += 1
        dp = [p[0]]
        dst, saved = self.get_dst(arg, attr, p)
        mask = self.get_src_direct((attr >> 3) & 7, p)
        src = self.get_src(attr, p)
        self.put_dst(arg, attr, dp, (dst & mask) | src, saved)

    def op_jump(self, p, cond):
        g = self.g
        target = g.u16(p[0])
        p[0] += 2
        ex = {ALWAYS: True, EQUAL: g.cs_equal, BELOW: not (g.cs_above or g.cs_equal),
              ABOVE: g.cs_above, BELOWOREQUAL: not g.cs_above,
              ABOVEOREQUAL: g.cs_above or g.cs_equal, NOTEQUAL: not g.cs_equal}[cond]
        if ex:
            t = (self.start + target) & 0xFFFF
            if self.last_jump == t:
                self.jump_count += 1
                if self.jump_count > DRY_LOOP:
                    self.abort = True
            else:
                self.last_jump = t
                self.jump_count = 0
            p[0] = t

    def op_switch(self, p):
        g = self.g
        attr = g.u8(p[0])
        p[0] += 1
        src = self.get_src(attr, p)
        while g.u16(p[0]) != 0x5A5A:
            if g.u8(p[0]) == 0x63:
                p[0] += 1
                val = self.get_src((attr & 0x38) | IMM, p)
                target = g.u16(p[0])
                if val == src:
                    p[0] = (self.start + target) & 0xFFFF
                    return
                p[0] += 2
            else:
                return
        p[0] += 2

    def op_setport(self, p, port_kind):
        g = self.g
        if port_kind == 0:
            port = g.u16(p[0])
            g.io_mode = IO_MM if port == 0 else IO_IIO | port
            p[0] += 2
        elif port_kind == 1:
            g.io_mode = IO_PCI
            p[0] += 1
        else:
            g.io_mode = IO_SYSIO
            p[0] += 1

    def op_calltable(self, p):
        g = self.g
        idx = g.u8(p[0])
        p[0] += 1
        r = 0
        if g.u16(g.cmd_table + 4 + 2 * idx):
            r = execute_locked(g, idx, self.ps, self.ps_off + self.ps_shift,
                               self.ps_size - self.ps_shift)
        if r:
            self.abort = True

    def step(self, op, p):
        g = self.g
        if 1 <= op <= 6:
            self.op_move(p, ARGS6[op - 1])
        elif 7 <= op <= 54:
            k, a6 = divmod(op - 7, 6)
            arg = ARGS6[a6]
            kind = ['and', 'or', 'shl', 'shr', 'mul', 'div', 'add', 'sub'][k]
            if kind == 'and':
                self.op_alu(p, arg, lambda d, s: d & s)
            elif kind == 'or':
                self.op_alu(p, arg, lambda d, s: d | s)
            elif kind == 'shl':
                self.op_shift_old(p, arg, True)
            elif kind == 'shr':
                self.op_shift_old(p, arg, False)
            elif kind in ('mul', 'div'):
                self.op_muldiv(p, arg, kind)
            elif kind == 'add':
                self.op_alu(p, arg, lambda d, s: d + s)
            else:
                self.op_alu(p, arg, lambda d, s: d - s)
        elif 55 <= op <= 57:
            self.op_setport(p, op - 55)
        elif op == 58:
            g.reg_block = g.u16(p[0])
            p[0] += 2
        elif op == 59:
            attr = g.u8(p[0])
            p[0] += 1
            g.fb_base = self.get_src(attr, p)
        elif 60 <= op <= 65:
            self.op_cmp(p, ARGS6[op - 60], False)
        elif op == 66:
            self.op_switch(p)
        elif 67 <= op <= 73:
            self.op_jump(p, op - 67)
        elif 74 <= op <= 79:
            self.op_cmp(p, ARGS6[op - 74], True)
        elif op in (80, 81):
            p[0] += 1           # delay (skipped in the dry run)
        elif op == 82:
            self.op_calltable(p)
        elif op in (83, 90, 91, 99, 100, 101):
            pass                # repeat, nop, eot, beep, savereg, restorereg
        elif 84 <= op <= 89:
            self.op_clear(p, ARGS6[op - 84])
        elif 92 <= op <= 97:
            self.op_mask(p, ARGS6[op - 92])
        elif op in (98, 121):
            p[0] += 1           # postcard, debug
        elif op == 102:
            idx = g.u8(p[0])
            p[0] += 1
            g.data_block = 0 if idx == 0 else self.start if idx == 255 else \
                g.u16(g.data_table + 4 + 2 * idx)
        elif 103 <= op <= 108:
            self.op_alu(p, ARGS6[op - 103], lambda d, s: d ^ s)
        elif 109 <= op <= 114:
            self.op_shift_new(p, ARGS6[op - 109], True)
        elif 115 <= op <= 120:
            self.op_shift_new(p, ARGS6[op - 115], False)
        elif op == 122:
            p[0] += g.u16(p[0]) + 2
        elif op in (123, 124):
            self.op_muldiv(p, PS if op == 123 else WS, 'mul32')
        elif op in (125, 126):
            self.op_muldiv(p, PS if op == 125 else WS, 'div32')


def execute_locked(g, index, ps, ps_off, ps_size):
    base = g.u16(g.cmd_table + 4 + 2 * index)
    if not base:
        return -1
    if g.depth >= MAX_DEPTH:
        return -2
    g.depth += 1
    g.calls.append((g.depth, index))
    ws = g.u8(base + 4)
    psz = g.u8(base + 5) & 0x7F
    c = Ctx(g, base, ps, ps_off, ps_size, ws, psz // 4)
    p = [base + 6]
    ret = 0
    while True:
        op = g.u8(p[0])
        p[0] += 1
        if c.abort:
            ret = -3
            break
        if 0 < op < 127:
            g.opsused.add(op)
            g.nops += 1
            c.step(op, p)
        else:
            break
        if op == 91:
            break
    g.depth -= 1
    return ret


def execute(g, index, ps):
    g.data_block = 0
    g.reg_block = 0
    g.fb_base = 0
    g.io_mode = IO_MM
    g.divmul = [0, 0]
    return execute_locked(g, index, ps, 0, len(ps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rom')
    ap.add_argument('--table', type=int, default=None)
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    rom = open(a.rom, 'rb').read()
    g = Atom(rom)
    if a.list:
        for i in range(81):
            o = g.u16(g.cmd_table + 4 + 2 * i)
            if o:
                print(f'cmd {i:2d} @ {o:#06x} size {g.u16(o):5d} ws {g.u8(o + 4)} ps {g.u8(o + 5) & 0x7f}')
        return
    ps = [0] * 16
    idx = 0
    if a.table is None:
        fwi = g.u16(g.data_table + 0xC)
        ps[0] = g.u32(fwi + 8)
        ps[1] = g.u32(fwi + 0xC)
        print(f'ASIC_Init: sclk {ps[0] * 10} kHz, mclk {ps[1] * 10} kHz, scratch {g.scratch_size} B')
    else:
        idx = a.table
    r = execute(g, idx, ps)
    print('calls:', ' '.join(f'{"." * (d - 1)}{i}' for d, i in g.calls))
    print('ops used:', sorted(g.opsused))
    print(f'ret {r} ops {g.nops} reads {g.nread} writes {g.nwrite} hash {g.hash:08x}')


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""cu2inc.py - turn our CUDA C kernels into a NASM include for the Pascal engine.

usage: cu2inc.py KERNELS.cu KERNELS.inc [nvcc option...]

nvcc (CUDA 11.4 to 12.x) compiles the source for sm_61 and schedules it; the
machine code becomes dq lines, so the engine itself builds with NASM alone. Every
kernel becomes

    NAME:       its code, a multiple of 64 bytes, position independent
    NAME_end:
    NAME_BLOCK, NAME_REGS, NAME_SHARED, NAME_PARAMS equ, for its QMD

Its parameters are at c[0x0][0x140]. A kernel that needs what the engine does not
set up is refused: local memory, relocations, calls. Constants of its own go to
    NAME_c2:    NAME_C2 bytes, for constant buffer 2
"""
import os
import struct
import subprocess
import sys
import tempfile

SHT_NOBITS = 8
EIATTR = {0x11: "frame", 0x12: "min_stack", 0x1e: "crs", 0x05: "block"}
QMD_CRS_SIZE = 0x800                    # nvrm_consts_sm61.inc


def sections(elf):
    assert elf[:4] == b"\x7fELF" and elf[4] == 2, "not a 64-bit ELF file"
    off, = struct.unpack_from("<Q", elf, 0x28)
    size, count, names = struct.unpack_from("<HHH", elf, 0x3a)
    raw = [struct.unpack_from("<IIQQQQIIQQ", elf, off + i * size) for i in range(count)]
    base = raw[names][4]
    out = {}
    for name, kind, flags, _, at, length, link, info, *_ in raw:
        end = elf.index(b"\0", base + name)
        out[elf[base + name:end].decode()] = dict(
            kind=kind, flags=flags, info=info, size=length,
            data=b"" if kind == SHT_NOBITS else elf[at:at + length])
    return out


def attributes(data):
    """(format, attribute, value bytes) of a .nv.info section"""
    at = 0
    while at < len(data):
        fmt, attr, size = struct.unpack_from("<BBH", data, at)
        at += 4
        value = b""
        if fmt == 4:
            value = data[at:at + size]
            at += size
        yield fmt, attr, size, value


def convert(elf, source):
    secs = sections(elf)
    kernels = [n[6:] for n in secs if n.startswith(".text.")]
    assert kernels, "no kernels"
    out = [f"; Made by tools/cu2inc.py from {source}: do not edit.", ""]
    for name in kernels:
        text = secs[".text." + name]
        for bad in (".rel.text.", ".rela.text.", ".nv.constant3"):
            full = bad + name if bad.endswith(".") else bad
            if secs.get(full, {}).get("size"):
                sys.exit(f"{name}: has {full}")
        crs = block = 0
        for fmt, attr, size, value in attributes(secs.get(".nv.info." + name, {"data": b""})["data"]):
            if EIATTR.get(attr) == "crs" and len(value) == 4:
                crs, = struct.unpack("<I", value)
            if EIATTR.get(attr) == "block":
                block = struct.unpack_from("<I", value)[0]
        for fmt, attr, size, value in attributes(secs[".nv.info"]["data"]):
            if EIATTR.get(attr) in ("frame", "min_stack") and len(value) == 8:
                sym, stack = struct.unpack("<II", value)
                if stack:
                    sys.exit(f"{name}: some kernel here needs {stack} bytes of local memory")
        if crs > QMD_CRS_SIZE:
            sys.exit(f"{name}: needs a branch stack of {crs} bytes")
        if not block:
            sys.exit(f"{name}: no __launch_bounds__, so its block size is unknown")
        shared = secs.get(".nv.shared." + name, {"size": 0})["size"]
        params = secs[".nv.constant0." + name]["size"] - 0x140
        const = secs.get(".nv.constant2." + name, {"data": b""})["data"]
        code = text["data"]
        assert len(code) % 64 == 0, f"{name}: {len(code)} bytes"
        out += [f"{name}_BLOCK equ {block}",
                f"{name}_REGS equ {text['info'] >> 24}",
                f"{name}_SHARED equ {shared}",
                f"{name}_PARAMS equ {params}",
                f"{name}_C2 equ {len(const)}",
                "align 64,db 0", f"{name}:"]
        words = struct.unpack(f"<{len(code) // 8}Q", code)
        out += ["    dq " + ",".join(f"0x{w:016x}" for w in words[i:i + 4]) for i in range(0, len(words), 4)]
        out += [f"{name}_end:"]
        if const:
            const += b"\0" * (-len(const) % 4)
            values = struct.unpack(f"<{len(const) // 4}I", const)
            out += ["align 256,db 0", f"{name}_c2:"]
            out += ["    dd " + ",".join(f"0x{v:08x}" for v in values[i:i + 8]) for i in range(0, len(values), 8)]
        out.append("")
    return "\n".join(out)


def main():
    source, target, *options = sys.argv[1:]
    with tempfile.TemporaryDirectory() as work:
        cubin = os.path.join(work, "k.cubin")
        subprocess.run([os.environ.get("NVCC", "nvcc"), "-cubin", "-arch=sm_61", "-O3", "-o", cubin, *options, source], check=True)
        with open(cubin, "rb") as f:
            text = convert(f.read(), os.path.basename(source))
    with open(target, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()

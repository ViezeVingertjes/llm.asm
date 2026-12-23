"""Check sass_sm61.inc with NVIDIA's nvdisasm and ptxas (CUDA 11.4 to 12.x, no GPU).

NVDISASM and PTXAS name the tools; "make test CUDA_BIN=dir" sets them. Tests
whose tool is missing are skipped.
- Each macro, with random and edge-case operands: nvdisasm must print the
  instruction that was meant.
- reference_sm61.ptx compiled by ptxas -arch=sm_61: every instruction, written
  as a macro call, must give ptxas's bytes, control words included.
- The kernels in dense must equal what ptxas makes of the same reference.
- Bad operands, control fields and positions must stop NASM.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
DENSE = HERE / "dense"
sys.path.insert(0, str(HERE.parent.parent / "tools" / "sass-toolchain"))
from images import cubin_text_sections  # noqa: E402

NASM = os.environ.get("NASM", "nasm")
NVDISASM = os.environ.get("NVDISASM")
PTXAS = os.environ.get("PTXAS")
CASES = 60          # random operand sets per instruction form
HEAD = 'bits 64\n%include "sass_sm61.inc"\nsection .text align=256\n'
WIDTHS = {"U8": 0, "S8": 1, "U16": 2, "S16": 3, "32": 4, "64": 5, "128": 6}
WIDTH_NAMES = ["MEM_U8", "MEM_S8", "MEM_U16", "MEM_S16", "MEM_32", "MEM_64", "MEM_128"]


def nasm(body, tmp):
    src, out = Path(tmp) / "t.asm", Path(tmp) / "t.bin"
    src.write_text(HEAD + body + "\n")
    run = subprocess.run([NASM, "-Werror", "-f", "bin", f"-I{HERE}/", f"-I{DENSE}/", "-o", out, src],
                         capture_output=True, text=True)
    return run, out.read_bytes() if run.returncode == 0 else b""


def assemble(body):
    with tempfile.TemporaryDirectory() as tmp:
        run, code = nasm(body, tmp)
    if run.returncode:
        raise AssertionError(run.stderr[:2000])
    return code


def disassemble(code):
    """[(address, word, control field, text)] for each instruction."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "code.bin"
        path.write_bytes(code)
        run = subprocess.run([NVDISASM, "-b", "SM61", path], capture_output=True, text=True)
    if run.returncode or run.stderr:
        raise AssertionError(run.stderr[:2000])
    text = {int(m[1], 16): normal(m[2]) for m in
            re.finditer(r"^\s*/\*([0-9a-f]{4,})\*/([^\n]*)", run.stdout, re.M)}
    out = []
    for group in range(0, len(code), 32):
        control, *words = struct.unpack_from("<4Q", code, group)
        for i, word in enumerate(words):
            at = group + 8 + 8 * i
            out.append((at, word, control >> (21 * i) & 0x1fffff, text[at]))
    return out


def normal(text):
    text = re.sub(r"/\*.*?\*/|[{};]", " ", text)
    text = " ".join(text.split())
    text = text.replace("] [", "][")
    return re.sub(r"\s+,", ",", text)


# ---------------------------------------------------------------------------
# nvdisasm's text of one instruction -> the macro call that makes it
# ---------------------------------------------------------------------------
def float_bits(text):
    text = text.strip()
    return struct.unpack("<I", struct.pack("<f", float(text)))[0]


def operand(text, fp=False):
    reuse = text.endswith(".reuse")
    text = text.removesuffix(".reuse")
    mods = []
    if text[0] in "-~" and re.match(r"[-~](\|?R|\|?c\[)", text):
        mods.append("NEG")
        text = text[1:]
    if text[0] == "|":
        mods.append("ABS")
        text = text[1:-1]
    for suffix, name in ((".CC", "CC"), (".H1", "H1")):
        if text.endswith(suffix):
            mods.append(name)
            text = text.removesuffix(suffix)
    if m := re.fullmatch(r"c\[(0x[0-9a-f]+)\]\[(0x[0-9a-f]+)\]", text):
        text = f"CB({m[1]}, {m[2]})"
    elif not re.fullmatch(r"R\d+|RZ", text):
        text = f"IMM({float_bits(text):#x})" if fp else f"IMM({int(text, 0)})"
    if reuse:
        mods.append("REUSE")
    for name in mods:
        text = f"{name}({text})"
    return text


def predicate(text):
    return "PRED_N" + text[1:] if text[0] == "!" else "PRED_" + text


def address(text):
    m = re.fullmatch(r"\[(R\d+|RZ)?\+?(-?0x[0-9a-f]+)?\]", text)
    offset = int(m[2] or "0", 0)
    return m[1] or "RZ", offset - 0x1000000 if offset > 0x7fffff else offset


def macro_call(text, control):
    """The macro call for text; raises ValueError for an instruction without a macro."""
    guard = "PRED_PT"
    if text[0] == "@":
        name, text = text.split(" ", 1)
        guard = predicate(name[1:])
    head, _, rest = text.partition(" ")
    args = [a.strip() for a in rest.split(",")] if rest else []
    root, *mods = head.split(".")
    control &= 0x1ffff                  # .reuse sets the other four bits
    tail = f"{control:#x}, {guard}"
    flow = f"{guard}, {control:#x}"
    mod = set(mods)
    fp = root in ("FADD", "FMUL", "FFMA", "FSETP", "FMNMX", "RRO")

    def ops(*names):
        return ", ".join(names)

    def plain(name, count, *first):
        if len(args) != count:
            raise ValueError(text)
        return f"{name} " + ops(*first, *(operand(a, fp) for a in args), tail)

    def only(allowed):
        if mod - set(allowed.split()):
            raise ValueError(text)

    if root == "NOP":
        only("")
        if guard != "PRED_PT":
            raise ValueError(text)
        return f"S_NOP {control:#x}"
    if root in ("EXIT", "SYNC", "BRK"):
        return f"S_{root} {flow}"
    if root in ("BRA", "SSY", "PBK"):
        only("")
        target = f"$$ + {int(args[0], 0):#x}"
        return f"S_BRA {target}, {flow}" if root == "BRA" else f"S_{root} {target}, {control:#x}"
    if text == "BAR.SYNC 0x0":
        return f"S_BAR_SYNC {control:#x}"
    if root == "MEMBAR":
        return "S_MEMBAR " + " | ".join(f"MEMBAR_{m}" for m in mods) + f", {control:#x}"
    if root == "DEPBAR" and mods == ["LE"]:
        return f"S_DEPBAR_LE {args[0][2:]}, {args[1]}, {control:#x}"
    if root == "MOV":
        only("")
        return plain("S_MOV", 2)
    if root in ("MOV32I", "IADD32I", "LOP32I", "FADD32I", "FMUL32I"):
        value = f"{float_bits(args[-1]):#x}" if root[0] == "F" else args[-1]
        name = f"S_{root}"
        first = []
        if root == "LOP32I":
            first = [f"LOP_{mods[0]}"]
        elif mods == ["X"]:
            name += "_X"
        elif mods:
            raise ValueError(text)
        return f"{name} " + ops(*first, *(operand(a) for a in args[:-1]), value, tail)
    if root == "S2R":
        return f"S_S2R {args[0]}, {args[1].replace('.', '_')}, {tail}"
    if root in ("SEL", "FMNMX", "IMNMX"):
        source = predicate(args.pop())
        if root == "SEL":
            return "S_SEL " + ops(*(operand(a) for a in args), source, tail)
        if source not in ("PRED_PT", "PRED_NPT"):
            raise ValueError(text)
        only("" if fp else "U32")
        name = "S_" + root[0] + ("MIN" if source == "PRED_PT" else "MAX")
        return plain(name + ("" if fp else "_U32" if mods else "_S32"), 3)
    if root == "IADD3" and re.match("0x", args[2]) and int(args[2], 0) > 0x7ffff:
        args[2] = str(int(args[2], 0) - 0x100000)
    if root in ("IADD", "IADD3"):
        only("X" if root == "IADD" else "X RS LS")
        return plain("_".join([f"S_{root}", *mods]), 3 if root == "IADD" else 4)
    if root == "ISCADD":
        only("")
        return "S_ISCADD " + ops(*(operand(a) for a in args[:3]), args[3], tail)
    if root == "XMAD":
        mode = ["0"] + [f"XMAD_{m}" for m in mods if m not in ("U16", "S16")]
        signs = [m for m in mods if m in ("U16", "S16")]
        if signs:
            mode += [flag for sign, flag in zip(signs, ("XMAD_AS16", "XMAD_BS16")) if sign == "S16"]
        return plain("S_XMAD", 4, " | ".join(mode))
    if root == "IDP":
        first = "_".join(["IDP", *mods[:-1]])
        return plain("S_IDP", 4, first + (" | IDP_BS8" if mods[-1] == "S8" else ""))
    if root in ("SHL", "BFI", "PRMT"):
        only("")
        return plain(f"S_{root}", 3 if root == "SHL" else 4)
    if root in ("SHR", "BFE"):
        only("U32")
        return plain(f"S_{root}_" + ("U32" if mods else "S32"), 3)
    if root == "SHF":
        only("L R W HI U64 S64")
        return plain(f"S_SHF_{mods[0]}", 4, " | ".join(["0"] + [f"SHF_{m}" for m in mods[1:]]))
    if root == "LOP":
        only("AND OR XOR PASS_B")
        return plain("S_LOP", 3, f"LOP_{mods[0]}")
    if root == "LOP3" and mods == ["LUT"] and len(args) == 5:
        return "S_LOP3 " + ops(*(operand(a) for a in args[:4]), args[4], tail)
    if root in ("ISETP", "FSETP"):
        compare, *more = mods
        if fp and len(compare) == 3 and compare.endswith("U"):
            more, compare = [*more, "UNORD"], compare[:2]
        first = " | ".join(f"CMP_{m}" for m in [compare, *more] if m != "AND")
        return f"S_{root} " + ops(first, args[0], args[1], operand(args[2], fp), operand(args[3], fp),
                                  predicate(args[4]), tail)
    if root in ("FADD", "FMUL", "FFMA"):
        only("")
        return plain(f"S_{root}", 4 if root == "FFMA" else 3)
    if root in ("MUFU", "RRO"):
        return plain(f"S_{root}", 2, f"{root}_{mods[0]}")
    if root in ("F2F", "F2I", "I2F"):
        source = args[1]
        if m := re.search(r"\.B([0-3])", source):
            source = source.replace(m[0], "")
        first = [f"{root}_{mods[0]}_{mods[1]}"] + ([f"I2F_BYTE({m[1]})"] if m else [])
        for name in mods[2:]:
            first.append({"RZ": "RND_TRUNC", "RM": "RND_FLOOR", "RP": "RND_CEIL",
                          "ROUND": "F2F_ROUND"}.get(name) or
                         ("F2F_ROUND | " if root == "F2F" else "") + f"RND_{name}")
        return f"S_{root} " + ops(" | ".join(first), operand(args[0]), operand(source), tail)
    if root in ("LDG", "STG", "LDS", "STS"):
        if root[2] == "G":
            mods.remove("E")
        flag = ""
        if "U" in mods:
            mods.remove("U")
            flag = " | LDS_U"
        width = WIDTH_NAMES[WIDTHS[mods[0]] if mods else 4]
        where = next(i for i, a in enumerate(args) if a[0] == "[")
        reg, offset = address(args[where])
        data = args[1 - where]
        order = (reg, str(offset), data) if where == 0 else (data, reg, str(offset))
        return f"S_{root} " + ops(width + flag, *order, tail)
    if root == "LDC":
        m = re.fullmatch(r"c\[(0x[0-9a-f]+)\](\[.*\])", args[1])
        reg, offset = address(m[2])
        return "S_LDC " + ops(WIDTH_NAMES[WIDTHS[mods[0]] if mods else 4], args[0], m[1], reg, str(offset), tail)
    if root == "SHFL" and args[0] == "PT":
        return f"S_SHFL SHFL_{mods[0]}, " + ops(*(operand(a) for a in args[1:]), tail)
    raise ValueError(text)


# ---------------------------------------------------------------------------
# Random instructions, written the way nvdisasm prints them
# ---------------------------------------------------------------------------
class Random(random.Random):
    def reg(self, top=254):
        n = self.choice([0, 1, 7, 128, top, 255, self.randrange(top + 1)])
        return "RZ" if n == 255 else f"R{n}"

    def src(self, mods=""):
        """A register source: mods may hold - (negate), | (absolute), h (.H1), r (.reuse)."""
        text = self.reg()
        if "h" in mods and self.random() < .5:
            text += ".H1"
        if "|" in mods and self.random() < .3:
            text = f"|{text}|"
        if "-" in mods and self.random() < .3:
            text = "-" + text
        if "~" in mods and self.random() < .3:
            text = "~" + text
        if "r" in mods and self.random() < .3 and "RZ" not in text:
            text += ".reuse"
        return text

    def const(self, mods=""):
        text = f"c[{self.choice([0, 1, 2, 17]):#x}][{4 * self.choice([0, 0x50, 0x1fff, self.randrange(0x2000)]):#x}]"
        if "h" in mods and self.random() < .5:
            text += ".H1"
        if "|" in mods and self.random() < .3:
            text = f"|{text}|"
        if "-" in mods and self.random() < .3:
            text = "-" + text
        if "~" in mods and self.random() < .3:
            text = "~" + text
        return text

    def int20(self):
        return hexadecimal(self.choice([0, 1, -1, 0x7ffff, -0x80000, self.randrange(-0x80000, 0x80000)]))

    def int32(self):
        return hexadecimal(self.choice([0, 1, -1, 0x7fffffff, -0x80000000, self.randrange(-2**31, 2**31)]))

    def fp20(self):
        return ("fp", self.choice([0, 0x80000000, 0x3f800000, 0xc0000000, 0x00800000, 0x7f7ff000,
                                   self.randrange(0x7f800) << 12, self.randrange(0x80000, 0xff800) << 12]))

    def fp32(self):
        return ("fp", self.choice([0, 0x80000000, 0x3f800001, 0x7f7fffff, self.randrange(0x7f800000)]))

    def b(self, mods="", fp=False, imm=True, reuse="r"):
        kind = self.randrange(3 if imm else 2)
        if kind == 0:
            return self.src(mods + reuse)
        return self.const(mods) if kind == 1 else self.fp20() if fp else self.int20()

    def bc(self, mods_b="", mods_c="", fp=False):
        """The last two operands of a three-source instruction."""
        if self.random() < .25:
            return self.src(mods_b + "r"), self.const(mods_c)
        return self.b(mods_b, fp), self.src(mods_c + "r")

    def pred(self):
        return self.choice(["", "!"]) + self.choice(["PT", "P0", "P1", "P2", "P3", "P4", "P5", "P6"])

    def pd(self):
        return self.pred().lstrip("!")

    def vec(self, n):
        return self.choice(["RZ"] + [f"R{i}" for i in range(0, 256 - n, n)])

    def mem(self, pair=False):
        reg = self.vec(2) if pair else self.reg()
        offset = self.choice([0, 4, -4, 0x7fffff, -0x800000, self.randrange(-0x800000, 0x800000)])
        return reg, offset


def hexadecimal(n):
    return f"-{-n:#x}" if n < 0 else f"{n:#x}"


def show(args):
    """Text and the FP32 immediates in it (nvdisasm prints those in decimal)."""
    return ", ".join("<fp>" if isinstance(a, tuple) else a for a in args), [a[1] for a in args if isinstance(a, tuple)]


COMPARE = ["LT", "EQ", "LE", "GT", "NE", "GE"]


def negated_once(r, make):
    """Operands of which at most one is negated."""
    while True:
        args = make()
        if sum(isinstance(a, str) and a.startswith("-") and a[1] in "Rc" for a in args) < 2:
            return args


FORMS = {
    "NOP": lambda r: ("NOP", []),
    "EXIT": lambda r: ("EXIT", []),
    "SYNC": lambda r: ("SYNC", []),
    "BRK": lambda r: ("BRK", []),
    "BRA": lambda r: ("BRA", [f"{8 * r.randrange(4096):#x}"]),
    "SSY": lambda r: ("SSY", [f"{8 * r.randrange(4096):#x}"]),
    "PBK": lambda r: ("PBK", [f"{8 * r.randrange(4096):#x}"]),
    "BAR": lambda r: ("BAR.SYNC", ["0x0"]),
    "MEMBAR": lambda r: ("MEMBAR." + r.choice(["CTA", "GL", "SYS"]) + r.choice(["", ".IVALLD"]), []),
    "DEPBAR": lambda r: ("DEPBAR.LE", [f"SB{r.randrange(6)}", f"{r.randrange(64):#x}"]),
    "MOV": lambda r: ("MOV", [r.reg(), r.b()]),
    "MOV32I": lambda r: ("MOV32I", [r.reg(), f"{r.randrange(2**32):#x}"]),
    "S2R": lambda r: ("S2R", [r.reg(), r.choice(["SR_LANEID", *(f"SR_{a}.{b}" for a in ("TID", "CTAID") for b in "XYZ")])]),
    "SEL": lambda r: ("SEL", [r.reg(), r.src("r"), r.b(), r.pred()]),
    "IADD": lambda r: ("IADD" + r.choice(["", ".X"]),
                       negated_once(r, lambda: [r.reg() + r.choice(["", ".CC"]), r.src("-r"), r.b("-")])),
    "IADD32I": lambda r: ("IADD32I" + r.choice(["", ".X"]),
                          [r.reg() + r.choice(["", ".CC"]), r.src("-r"), r.int32()]),
    "IADD3": lambda r: ("IADD3" + r.choice(["", ".X"]),
                        [r.reg() + r.choice(["", ".CC"]), r.src("-r"), iadd3_b(r), r.src("-r")]),
    "IADD3.RS/LS": lambda r: ("IADD3." + r.choice(["RS", "LS"]),
                              [r.reg(), r.src("-r"), r.src("-r"), r.src("-r")]),
    "ISCADD": lambda r: ("ISCADD", negated_once(r, lambda: [r.reg() + r.choice(["", ".CC"]), r.src("-r"), r.b("-")])
                         + [f"{r.randrange(32):#x}"]),
    "XMAD": lambda r: xmad(r),
    "IDP": lambda r: ("IDP." + r.choice(["4A.U8", "4A.S8", "2A.LO.U16", "2A.LO.S16", "2A.HI.U16", "2A.HI.S16"])
                      + r.choice([".U8", ".S8"]), [r.reg(), r.src("r"), r.b(imm=False), r.src("r")]),
    "SHL": lambda r: ("SHL", [r.reg(), r.src("r"), r.b()]),
    "SHR": lambda r: ("SHR" + r.choice(["", ".U32"]), [r.reg(), r.src("r"), r.b()]),
    "SHF": lambda r: ("SHF." + r.choice("LR") + r.choice(["", ".W"]) + r.choice(["", ".U64", ".S64"])
                      + r.choice(["", ".HI"]),
                      [r.reg(), r.src("r"), r.choice([r.src("r"), f"{r.randrange(64):#x}"]), r.src("r")]),
    "LOP": lambda r: ("LOP." + r.choice(["AND", "OR", "XOR", "PASS_B"]), [r.reg(), r.src("~r"), r.b("~")]),
    "LOP32I": lambda r: ("LOP32I." + r.choice(["AND", "OR", "XOR"]),
                         [r.reg(), r.src("~r"), f"{r.randrange(2**32):#x}"]),
    "LOP3": lambda r: ("LOP3.LUT", [r.reg(), r.src("r"), r.b(), r.src("r"), f"{r.randrange(256):#x}"]),
    "BFE": lambda r: ("BFE" + r.choice(["", ".U32"]), [r.reg(), r.src("r"), r.b()]),
    "BFI": lambda r: ("BFI", [r.reg(), r.src("r"), *r.bc()]),
    "PRMT": lambda r: ("PRMT", [r.reg(), r.src("r"), *r.bc()]),
    "ISETP": lambda r: (f"ISETP.{r.choice(COMPARE)}{r.choice(['', '.U32'])}{r.choice(['', '.X'])}."
                        + r.choice(["AND", "OR", "XOR"]), [r.pd(), r.pd(), r.src("r"), r.b(), r.pred()]),
    "FSETP": lambda r: (f"FSETP.{r.choice(COMPARE)}{r.choice(['', 'U'])}." + r.choice(["AND", "OR", "XOR"]),
                        [r.pd(), r.pd(), r.src("-|r"), r.b("-|", fp=True), r.pred()]),
    "IMNMX": lambda r: ("IMNMX" + r.choice(["", ".U32"]), [r.reg(), r.src("r"), r.b(), r.choice(["PT", "!PT"])]),
    "FMNMX": lambda r: ("FMNMX", [r.reg(), r.src("-|r"), r.b("-|", fp=True), r.choice(["PT", "!PT"])]),
    "FADD": lambda r: ("FADD", [r.reg(), r.src("-|r"), r.b("-|", fp=True)]),
    "FADD32I": lambda r: ("FADD32I", [r.reg(), r.src("-|r"), r.fp32()]),
    "FMUL": lambda r: ("FMUL", [r.reg(), r.src("r"), r.b("-", fp=True)]),
    "FMUL32I": lambda r: ("FMUL32I", [r.reg(), r.src("r"), r.fp32()]),
    "FFMA": lambda r: ("FFMA", [r.reg(), r.src("r"), *r.bc("-", "-", fp=True)]),
    "MUFU": lambda r: ("MUFU." + r.choice(["COS", "SIN", "EX2", "LG2", "RCP", "RSQ", "SQRT"]), [r.reg(), r.src("-|")]),
    "RRO": lambda r: ("RRO." + r.choice(["SINCOS", "EX2"]), [r.reg(), r.b("-|", fp=True)]),
    "F2F": lambda r: f2f(r),
    "F2I": lambda r: ("F2I." + r.choice(["S32.F32", "U32.F32", "S16.F32"]) + r.choice(["", ".FLOOR", ".CEIL", ".TRUNC"]),
                      [r.reg(), r.b("-|", imm=False, reuse="")]),
    "I2F": lambda r: i2f(r),
    "LDG": lambda r: memory(r, "LDG.E", True, True),
    "STG": lambda r: memory(r, "STG.E", False, True),
    "LDS": lambda r: memory(r, "LDS" + r.choice(["", ".U"]), True, False),
    "STS": lambda r: memory(r, "STS", False, False),
    "LDC": lambda r: ldc(r),
    "SHFL": lambda r: ("SHFL." + r.choice(["IDX", "UP", "DOWN", "BFLY"]),
                       ["PT", r.reg(), r.reg(), r.choice([r.reg(), f"{r.randrange(32):#x}"]),
                        r.choice([r.reg(), f"{r.choice([31, 0, 0x1fff, r.randrange(0x2000)]):#x}"])]),
}


def iadd3_b(r):
    """nvdisasm prints IADD3's signed 20-bit immediate as unsigned."""
    b = r.b("-")
    return f"{int(b, 0) & 0xfffff:#x}" if re.match(r"-?0x", b) else b


def f2f(r):
    kind = r.choice(["F16.F32", "F16.F32.RM", "F16.F32.RP", "F16.F32.RZ", "F32.F16", "F32.F32", "F32.F32.ROUND",
                     "F32.F32.FLOOR", "F32.F32.CEIL", "F32.F32.TRUNC"])
    source = r.b("-|" + ("h" if kind == "F32.F16" else ""), imm=False, reuse="")
    return f"F2F.{kind}", [r.reg(), source]


def i2f(r):
    kind = r.choice(["S32", "U32", "S16", "U16", "S8", "U8"])
    source = r.b("-" + ("h" if "16" in kind else ""), imm=False, reuse="")
    if "8" in kind and (byte := r.randrange(4)):
        source += f".B{byte}"
    return f"I2F.F32.{kind}", [r.reg(), source]


def xmad(r):
    signs = r.choice(["", ".U16.S16", ".S16.U16", ".S16.S16"])
    a = r.src("hr")
    rd = r.reg() + r.choice(["", ".CC"])
    form = r.randrange(4)
    mode = r.choice(["", ".CLO", ".CHI", ".CSFU"])
    carry = r.choice(["", ".X"])
    if form in (0, 1):
        low = -0x8000 if signs.endswith("S16") else 0
        b = r.src("hr") if form == 0 else hexadecimal(low + r.choice([0, 0xffff, r.randrange(0x10000)]))
        mode = r.choice(["", ".PSL"]) + r.choice([mode, ".CBCC"]) + r.choice(["", ".MRG"])
        return f"XMAD{signs}{mode}{carry}", [rd, a, b, r.src("r")]
    if form == 2:
        mode = r.choice(["", ".PSL"]) + mode + r.choice(["", ".MRG"])
        return f"XMAD{signs}{mode}{carry}", [rd, a, r.const("h"), r.src("r")]
    return f"XMAD{signs}{mode}{carry}", [rd, a, r.src("hr"), r.const()]


def bracket(reg, offset):
    if not offset:
        return f"[{reg}]"
    return f"[{offset & 0xffffff:#x}]" if reg == "RZ" else f"[{reg}+{hexadecimal(offset)}]"


def memory(r, head, load, pair):
    width = r.choice(list(WIDTHS))
    data = r.vec(int(width) // 32) if width in ("64", "128") else r.reg()
    if width != "32" or head.endswith(".U"):
        head += f".{width}"
    where = bracket(*r.mem(pair))
    return head, [data, where] if load else [where, data]


def ldc(r):
    width = r.choice(["U8", "S8", "U16", "S16", "32", "64"])
    offset = r.choice([0, 4, 0x7fff, r.randrange(0x8000)])
    reg = r.reg()
    where = f"c[{r.randrange(18):#x}]" + (f"[{offset:#x}]" if reg == "RZ" else bracket(reg, offset))
    return "LDC" + ("" if width == "32" else f".{width}"), [r.vec(2) if width == "64" else r.reg(), where]


UNGUARDED = ("NOP", "SSY", "PBK", "BAR", "MEMBAR", "DEPBAR")
FLOW = ("EXIT", "SYNC", "BRK", "BRA", "SSY", "PBK", "DEPBAR")
READ_BARRIER = ("BAR", "MEMBAR", "STG", "STS")      # may set a read barrier only
VARIABLE = ("S2R", "MUFU", "F2F", "F2I", "I2F", "LDG", "LDS", "LDC", "SHFL")       # may set both


def random_control(r, form):
    write = [0, 1, 2, 3, 4, 5, 7] if form in VARIABLE else [7]
    read = [0, 1, 2, 3, 4, 5, 7] if form in VARIABLE + READ_BARRIER else [7]
    stall, no_yield = r.randrange(16), r.randrange(2)
    if stall >= 12 and form not in VARIABLE + READ_BARRIER + FLOW:
        no_yield = 0
    return stall | no_yield << 4 | r.choice(write) << 5 | r.choice(read) << 8 | r.randrange(64) << 11


CONSTANTS = [
    ("CTRL_ALU(6)", 0x7f6), ("CTRL_YLD(13)", 0x7ed), ("CTRL_WAIT(5, 6)", 0x2ff6), ("CTRL_WAIT_YLD(5, 6)", 0x2fe6),
    ("CTRL_WR(1, 2)", 0x732), ("CTRL_WR_WAIT(1, 5, 2)", 0x2f32), ("CTRL_RD(1, 2)", 0x1f2),
    ("CTRL_RD_WAIT(1, 5, 2)", 0x29f2), ("CTRL_WR_RD_WAIT(1, 2, 5, 3)", 0x2a33), ("SASS_CTRL(3, 0, 4, 1, 32)", 0x10183),
    ("LOP3_A", 0xf0), ("LOP3_B", 0xcc), ("LOP3_C", 0xaa), ("LOP3_AND", 0xc0), ("LOP3_OR", 0xfc), ("LOP3_XOR", 0x3c),
    ("LOP3_AB_OR_C", 0xea), ("LOP3_A_OR_BC", 0xf8),
]

BAD = """
S_MOV R1, R2, CTRL_ALU(12)
S_MOV R1, R2, CTRL_WAIT(1, 15)
S_ISETP CMP_LT, P0, PT, R1, R2, PRED_PT, CTRL_ALU(13)
S_NOP CTRL_ALU(15)
S_MOV R1, R2, CTRL_ALU(16)
S_MOV R1, R2, CTRL_ALU(20)
S_MOV R1, R2, CTRL_ALU(-1)
S_MOV R1, R2, CTRL_YLD(16)
S_MOV R1, R2, CTRL_WAIT(64, 2)
S_MOV R1, R2, CTRL_WAIT_YLD(-1, 2)
S_MOV R1, R2, SASS_CTRL(1, 2, 7, 7, 0)
S_MOV R1, R2, 0x20000
S_LDG MEM_32, R1, R2, 0, CTRL_WR(8, 2)
S_LDG MEM_32, R1, R2, 0, CTRL_WR(6, 2)
S_LDG MEM_32, R1, R2, 0, CTRL_WR(-1, 2)
S_LDG MEM_32, R1, R2, 0, CTRL_RD(9, 2)
S_LDG MEM_32, R1, R2, 0, CTRL_RD(6, 2)
S_LDG MEM_32, R1, R2, 0, CTRL_WR_WAIT(8, 1, 2)
S_LDG MEM_32, R1, R2, 0, CTRL_RD_WAIT(1, 64, 2)
S_LDG MEM_32, R1, R2, 0, CTRL_WR_RD_WAIT(0, 8, 1, 2)
S_LDG MEM_32, R1, R2, 0, 0x7d2
S_LDG MEM_32, R1, R2, 0, 0x6f2

S_MOV R1, R2, CTRL_ALU(6), !P0
S_MOV R1, R2, CTRL_ALU(6), !P1
S_MOV R1, R2, CTRL_ALU(6), 1
S_MOV R1, R2, CTRL_ALU(6), R1
S_EXIT !P0
S_BRA $$, !P0
S_EXIT CTRL_ALU(15), PRED_P0
S_SEL R1, R2, R3, !P0, CTRL_ALU(6)
S_ISETP CMP_LT, P0, PT, R1, R2, !P1, CTRL_ALU(6)
S_FSETP CMP_LT, P0, PT, R1, R2, !P1, CTRL_ALU(6)
S_ISETP CMP_LT, PRED_NP0, PT, R1, R2, PRED_PT, CTRL_ALU(6)
S_ISETP CMP_LT, P0, 7, R1, R2, PRED_PT, CTRL_ALU(6)
S_FSETP CMP_LT, 8, PT, R1, R2, PRED_PT, CTRL_ALU(6)

S_IADD R4, R4, 4, CTRL_ALU(6)
S_IADD R4, 4, R4, CTRL_ALU(6)
S_IADD 4, R4, R4, CTRL_ALU(6)
S_IADD R4, R4, P0, CTRL_ALU(6)
S_IADD R4, R4, ~R4, CTRL_ALU(6)
S_IADD R4, R4, -R4, CTRL_ALU(6)
S_FFMA R1, R2, R3, 4, CTRL_ALU(6)
S_XMAD 0, R1, R2, 5, R3, CTRL_ALU(6)
S_XMAD 0, R1, R2, R3, 5, CTRL_ALU(6)
S_LDG MEM_32, R1, 2, 0, CTRL_ALU(2)
S_SHFL SHFL_BFLY, R1, R2, 16, IMM(31), CTRL_ALU(2)
S_SHFL SHFL_BFLY, R1, R2, IMM(16), 31, CTRL_ALU(2)
S_MOV 256, C0(0x20), CTRL_ALU(6)
S_MOV R254 + 2, R1, CTRL_ALU(6)
S_MOV REUSE(R1), R2, CTRL_ALU(6)
S_MOV R1, NEG(R2), CTRL_ALU(6)

S_IADD32I R4, R4, NEG(IMM(4)), CTRL_ALU(6)
S_IADD32I R4, R4, R5, CTRL_ALU(6)
S_IADD32I_X R4, R4, 0x123456789, CTRL_ALU(6)
S_MOV32I R4, C0(0x140), CTRL_ALU(6)
S_MOV32I R4, 0x123456789, CTRL_ALU(6)
S_MOV32I R4, -0x80000001, CTRL_ALU(6)
S_MOV32I R4, IMM(0x100000000), CTRL_ALU(6)
S_LOP32I LOP_AND, R4, R4, R5, CTRL_ALU(6)
S_FADD32I R4, R4, NEG(IMM(0x3f800000)), CTRL_ALU(6)
S_FMUL32I R4, R4, C0(0), CTRL_ALU(6)
S_MOV R1, IMM(0x100000000), CTRL_ALU(6)
S_MOV R1, IMM(-0x80000001), CTRL_ALU(6)
S_MOV R1, IMM(0x80000), CTRL_ALU(6)
S_IADD R1, R2, IMM(-0x80001), CTRL_ALU(6)
S_IADD R1, R2, NEG(IMM(1)), CTRL_ALU(6)
S_MOV R1, C0(0x22), CTRL_ALU(6)
S_MOV R1, C0(0x8000), CTRL_ALU(6)
S_MOV R1, C0(-4), CTRL_ALU(6)
S_MOV R1, C0(0x100000000), CTRL_ALU(6)
S_MOV R1, CB(32, 0), CTRL_ALU(6)

S_STG MEM_32, R2, 0, R1, CTRL_WR(0, 2)
S_STS MEM_32, R2, 0, R1, CTRL_WR(0, 2)
S_BAR_SYNC CTRL_WR(0, 2)
S_MEMBAR MEMBAR_GL, CTRL_WR(0, 2)
S_FADD R1, R2, R3, CTRL_WR(0, 6)
S_IADD R1, R2, R3, CTRL_RD(1, 6)
S_EXIT PRED_PT, CTRL_WR(0, 6)

S_LDG MEM_32 | LDS_U, R1, R2, 0, CTRL_ALU(2)
S_STG MEM_32 | LDS_U, R2, 0, R1, CTRL_ALU(2)
S_STS MEM_32 | LDS_U, R2, 0, R1, CTRL_ALU(2)
S_LDC MEM_32 | LDS_U, R4, 0, RZ, 0, CTRL_ALU(2)
S_MEMBAR 3, CTRL_ALU(2)
S_MEMBAR 7, CTRL_ALU(2)
S_IDP 4, R1, R2, R3, R4, CTRL_ALU(6)
S_IDP 6 | IDP_BS8, R1, R2, R3, R4, CTRL_ALU(6)
S_F2F F2F_F32_F32 | RND_FLOOR, R1, R2, CTRL_ALU(2)
S_F2F F2F_F16_F32 | F2F_ROUND, R1, R2, CTRL_ALU(2)
S_F2F F2F_F16_F32, R1, H1(R2), CTRL_ALU(2)
S_F2F F2F_F32_F32, R1, H1(R2), CTRL_ALU(2)
S_F2F F2I_S32_F32, R1, R2, CTRL_ALU(2)
S_F2I F2F_F32_F32, R1, R2, CTRL_ALU(2)
S_F2I I2F_F32_U32, R1, R2, CTRL_ALU(2)
S_F2I F2I_S32_F32 | F2F_ROUND, R1, R2, CTRL_ALU(2)
S_F2I F2I_S32_F32, R1, H1(R2), CTRL_ALU(2)
S_F2I F2I_S32_F32, R1, IMM(0), CTRL_ALU(2)
S_I2F F2I_U32_F32, R1, R2, CTRL_ALU(2)
S_I2F I2F_F32_S32 | RND_FLOOR, R1, R2, CTRL_ALU(2)
S_I2F I2F_F32_S32, R1, H1(R2), CTRL_ALU(2)
S_I2F I2F_F32_S8, R1, H1(R2), CTRL_ALU(2)
S_I2F I2F_F32_S8, R1, REUSE(R2), CTRL_ALU(2)
S_I2F I2F_F32_S8 | I2F_BYTE(4), R1, R2, CTRL_ALU(2)
S_I2F I2F_F32_S16 | I2F_BYTE(1), R1, R2, CTRL_ALU(2)

S_IADD R1, NEG(R2), NEG(R3), CTRL_ALU(6)
S_IADD3_RS R1, R2, IMM(1), R3, CTRL_ALU(6)
S_ISCADD R1, R2, R3, 32, CTRL_ALU(6)
S_XMAD 0, R1, R2, IMM(0x10000), R3, CTRL_ALU(6)
S_XMAD XMAD_AS16, R1, R2, IMM(-1), R3, CTRL_ALU(6)
S_XMAD XMAD_CBCC, R1, R2, C0(0), R3, CTRL_ALU(6)
S_XMAD XMAD_CBCC | XMAD_CHI, R1, R2, R3, R4, CTRL_ALU(6)
S_XMAD XMAD_PSL, R1, R2, R3, C0(0), CTRL_ALU(6)
S_XMAD 0, R1, C0(0), R2, R3, CTRL_ALU(6)
S_IDP IDP_4A_S8, R1, R2, IMM(1), R3, CTRL_ALU(6)
S_SHF_L 0, R1, R2, IMM(64), R3, CTRL_ALU(6)
S_SHF_L 0, R1, R2, C0(0), R3, CTRL_ALU(6)
S_SHF_R 1, R1, R2, R4, R3, CTRL_ALU(6)
S_SHF_R 16, R1, R2, R4, R3, CTRL_ALU(6)
S_PRMT R1, R2, C0(0), C0(4), CTRL_ALU(6)
S_LOP3 R1, R2, R3, R4, 256, CTRL_ALU(6)
S_FADD R1, R2, IMM(0x3f800001), CTRL_ALU(6)
S_FMUL R1, NEG(R2), R3, CTRL_ALU(6)
S_FFMA R1, R2, C0(0), C0(4), CTRL_ALU(6)
S_FFMA R1, R2, ABS(R3), R4, CTRL_ALU(6)
S_ISETP CMP_UNORD | CMP_LT, P0, PT, R1, R2, PRED_PT, CTRL_ALU(6)
S_FSETP CMP_OR, P0, PT, R1, R2, PRED_PT, CTRL_ALU(6)
S_LDG MEM_64, R1, R2, 0, CTRL_ALU(2)
S_LDG MEM_32, R1, R3, 0, CTRL_ALU(2)
S_LDG MEM_128, R2, R4, 0, CTRL_ALU(2)
S_LDG MEM_32, R1, R254, 0, CTRL_ALU(2)
S_LDG 7, R1, R2, 0, CTRL_ALU(2)
S_STG MEM_32, R2, 0x800000, R1, CTRL_ALU(2)
S_LDC MEM_128, R4, 0, RZ, 0, CTRL_ALU(2)
S_SHFL SHFL_BFLY, R1, R2, IMM(32), IMM(31), CTRL_ALU(2)
S_MUFU 6, R1, R2, CTRL_ALU(2)
S_MUFU 9, R1, R2, CTRL_ALU(2)
S_MOV R1, R2, CTRL_ALU(0) & S_MOV R3, R4, CTRL_ALU(0)

S_MOV R1, R2, CTRL_ALU(1) & S_KERNEL second
db 1 & S_MOV R1, R2, CTRL_ALU(1)
dq 0 & S_MOV R1, R2, CTRL_ALU(1)
S_MOV R1, R2, CTRL_ALU(1) & dq 0 & S_MOV R1, R2, CTRL_ALU(1)
S_MOV R1, R2, CTRL_ALU(1) & align 32 & S_MOV R1, R2, CTRL_ALU(1)
S_KERNEL first & S_EXIT & S_END_KERNEL & dd 5 & S_MOV R1, R2, CTRL_ALU(1)
"""


def parallel(function, items):
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(function, items))


class MacroTests(unittest.TestCase):
    @unittest.skipUnless(NVDISASM, "NVDISASM is not set")
    def test_macros_print_as_meant(self):
        r = Random(61)
        meant, calls = [], []
        for form, make in FORMS.items():
            for _ in range(CASES):
                head, args = make(r)
                shown, floats = show(args)
                text = f"{head} {shown}".strip()
                if form not in UNGUARDED and r.random() < .5:
                    text = f"@{r.pred()} {text}".replace("@PT ", "")
                control = random_control(r, form)
                source = text
                for bits in floats:
                    source = source.replace("<fp>", repr(struct.unpack("<f", struct.pack("<I", bits))[0]), 1)
                if control & 31 == 16 and calls and meant[-1][3] & 31 == 16:
                    control |= 1        # never two dual issues in a row
                calls.append(macro_call(source, control))
                meant.append((form, text, floats, control))
        got = disassemble(assemble("\n".join(calls) + "\nS_ALIGN 32"))
        for (form, text, floats, control), call, (_, _, field, printed) in zip(meant, calls, got):
            if floats:
                parts, where = printed.split(", "), text.split(", ").index("<fp>")
                self.assertEqual(float_bits(parts[where]), floats[0], call)
                parts[where] = "<fp>"
                printed = ", ".join(parts)
            self.assertEqual(printed, text, call)
            reuse = field >> 17
            self.assertEqual(field & 0x1ffff, control, call)
            self.assertEqual(bin(reuse).count("1"), text.count(".reuse"), call)
        print(f"\n{len(meant)} macro calls in {len(FORMS)} instruction groups print as meant")

    @unittest.skipUnless(NVDISASM, "NVDISASM is not set")
    def test_which_instructions_set_barriers(self):
        r = Random(3)

        def accepts(form, text):
            """Does NASM take write barrier 0, and read barrier 0; does nvdisasm take a barrier?"""
            with tempfile.TemporaryDirectory() as tmp:
                write, read = (nasm(f"{macro_call(text, control)}\nS_ALIGN 32", tmp)[0].returncode == 0
                               for control in (0x702, 0x0e2))
            code = assemble(macro_call(text, 0x7e2) + "\nS_ALIGN 32")
            control = struct.unpack_from("<Q", code)[0] & ~(7 << 5)     # write barrier 0
            try:
                disassemble(struct.pack("<Q", control) + code[8:])
            except AssertionError:
                return form, write, read, False
            return form, write, read, True

        texts = []
        for form, make in FORMS.items():
            head, args = make(r)
            texts.append((form, f"{head} {show(args)[0]}".strip().replace("<fp>", "1")))
        for form, write, read, tool in parallel(lambda item: accepts(*item), texts):
            with self.subTest(form=form):
                self.assertEqual(write, form in VARIABLE)
                self.assertEqual(read, form in VARIABLE + READ_BARRIER)
                self.assertEqual(tool, form in VARIABLE + READ_BARRIER)

    def test_constants(self):
        values = assemble("dq " + ", ".join(name for name, _ in CONSTANTS))
        for (name, expected), value in zip(CONSTANTS, struct.unpack(f"<{len(CONSTANTS)}Q", values)):
            with self.subTest(name=name):
                self.assertEqual(value, expected)

    def test_bad_operands_stop_the_build(self):
        self.assertTrue(assemble("S_KERNEL first\nS_MOV R1, C0(0x20), CTRL_ALU(6)\nS_END_KERNEL\n"
                                 "S_KERNEL second\nS_EXIT\nS_END_KERNEL"))
        cases = [line for line in BAD.splitlines() if line]

        def stopped(line):
            with tempfile.TemporaryDirectory() as tmp:
                run, _ = nasm(line.replace(" & ", "\n") + "\nS_ALIGN 32", tmp)
            return run.returncode, run.stderr

        for line, (code, message) in zip(cases, parallel(stopped, cases)):
            with self.subTest(line=line):
                self.assertNotEqual(code, 0)
                self.assertRegex(message, "sm61:|TIMES value -1 is negative")
        print(f"\n{len(cases)} bad operands stop the build")


# Macros that ptxas does not use in reference_sm61.ptx
NOT_IN_REFERENCE = {"S_IADD3_LS"}


class PtxasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PTXAS:
            raise unittest.SkipTest("PTXAS is not set")
        with tempfile.TemporaryDirectory() as tmp:
            cubin = Path(tmp) / "reference.cubin"
            subprocess.run([PTXAS, "-arch=sm_61", HERE / "reference_sm61.ptx", "-o", cubin], check=True)
            cls.kernels = cubin_text_sections(cubin.read_bytes())

    @unittest.skipUnless(NVDISASM, "NVDISASM is not set")
    def test_ptxas_code_from_macros(self):
        total, used = 0, Counter()
        for name, code in self.kernels.items():
            with self.subTest(kernel=name):
                ops, calls, wanted = disassemble(code), [], int.from_bytes(code, "little")
                for (at, _, field, text), following in zip(ops, ops[1:] + ops[:1]):
                    root = re.sub(r"^@\S+ ", "", text).split()[0].split(".")[0]
                    if field & 0x1c == 0x1c and root not in VARIABLE + READ_BARRIER + FLOW:
                        # The macros refuse this. ptxas does it only before a wait for a barrier,
                        # where the stall need not count in full.
                        self.assertTrue(following[2] >> 11 & 63, text)
                        field ^= 16
                        wanted ^= 16 << 8 * (at & ~31) + 21 * ((at & 31) // 8 - 1)
                    calls.append(macro_call(text, field))
                self.assertEqual(assemble("\n".join(calls)), wanted.to_bytes(len(code), "little"))
                total += len(calls)
                used.update(call.split()[0] for call in calls)
        r = Random(5)
        macros = {macro_call(f"{head} {show(args)[0]}".strip().replace("<fp>", "1"), 0x7e2).split()[0]
                  for make in FORMS.values() for head, args in (make(r) for _ in range(CASES))}
        self.assertEqual(macros - set(used), NOT_IN_REFERENCE)
        print(f"\n{total} instructions in {len(self.kernels)} ptxas kernels, {len(used)} of {len(macros)} macros: "
              + " ".join(f"{k[2:]}:{n}" for k, n in sorted(used.items())))

    def test_dense_kernels_match_ptxas(self):
        for name in ("const_kernel", "dot_kernel"):
            with self.subTest(kernel=name):
                code = assemble(f'%include "{name}.inc"')
                self.assertEqual(code, self.kernels[name])
                print(f"\n{name}: {len(code)} bytes equal to ptxas")


if __name__ == "__main__":
    unittest.main()

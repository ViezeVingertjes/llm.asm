"""Make a DFlash2 draft model readable for this engine: GGUF tensors of type Q8_0 become Q4_0,
those of the convolutions and the selector F16. Everything else is copied.

usage: draft_q40.py IN.gguf OUT.gguf
"""
import os
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "gfx1032/tools"))
from qwen3_ref import GGUF  # noqa: E402

F16, Q4_0, Q8_0 = 1, 2, 8


def q4_0(x):
    """As ggml does: the value furthest from 0 becomes -8."""
    x = x.reshape(-1, 32).astype(np.float32)
    d = np.take_along_axis(x, np.abs(x).argmax(1)[:, None], 1) / -8
    q = x * np.divide(1, d, out=np.zeros_like(d), where=d != 0) + 8.5
    q = np.minimum(15, q.astype(np.int8)).astype(np.uint8)
    return np.hstack([d.astype("<f2").view(np.uint8), q[:, :16] | q[:, 16:] << 4])


if os.path.exists(sys.argv[2]) and os.path.samefile(sys.argv[1], sys.argv[2]):
    sys.exit("OUT is IN: give the new file another name")
g = GGUF(sys.argv[1])
align = g.kv.get("general.alignment", 32)
head = bytearray(g.mm[:g.data])
entry = g.p - sum(24 + len(name.encode()) + 8 * len(dims) for name, (dims, _, _) in g.t.items())
ends = sorted(off for _, _, off in g.t.values()) + [len(g.mm) - g.data]
with open(sys.argv[2], "wb") as f:
    f.seek(len(head))
    for name, (dims, kind, off) in g.t.items():
        entry += 24 + len(name.encode()) + 8 * len(dims)
        if kind == Q8_0:
            kind = F16 if "conv_proj" in name or name.startswith("selector_") else Q4_0
            raw = g.tensor(name).astype("<f2") if kind == F16 else q4_0(g.tensor(name))
            print(name, "->", "F16" if kind == F16 else "Q4_0")
        else:
            raw = g.mm[g.data + off:g.data + ends[ends.index(off) + 1]]
        struct.pack_into("<IQ", head, entry - 12, kind, f.tell() - len(head))
        f.write(raw.tobytes())
        f.write(bytes(-(f.tell() - len(head)) % align))
    f.seek(0)
    f.write(head)

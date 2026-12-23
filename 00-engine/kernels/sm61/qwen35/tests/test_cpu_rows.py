#!/usr/bin/env python3
"""The CPU's part of the expert layers against the float64 reference. Needs AVX2, FMA and F16C."""
import ctypes as C
import math
import os
import subprocess
import sys
import tempfile
import time

import reference as ref

HERE = os.path.dirname(os.path.abspath(__file__))


def floats(v):
    return (C.c_float * len(v))(*v)


def check(name, got, want, limit):
    worst = max(abs(g - w) / (abs(w) + 1) if g == g else math.inf for g, w in zip(got, want))
    ok = worst <= limit
    print(f"{'ok  ' if ok else 'FAIL'} {name:24} worst {worst:.2e}  limit {limit:.0e}")
    return not ok


def main():
    with tempfile.TemporaryDirectory() as work:
        obj, so = os.path.join(work, "r.o"), os.path.join(work, "r.so")
        subprocess.run([os.environ.get("NASM", "nasm"), "-Wall", "-Werror", "-w-reloc-rel-dword", "-f", "elf64", "-I", HERE + "/../", "-o", obj, HERE + "/cpu_rows.asm"], check=True)
        subprocess.run(["ld", "-shared", "-z", "noexecstack", "-o", so, obj], check=True)
        lib = C.CDLL(so)
    p, bad = ref.Pack(), 0
    for kind, per in (("q4k", 32), ("q6k", 16)):
        size, rows_fn = ref.KQ[kind][0], getattr(lib, "cpu_rows_" + kind)
        for rows, k in ((5, 256), (6, 512), (9, 2048)):
            raw, w = ref.kq_rows(p, kind, rows, k)
            x = p.u(k)
            cx, sums, out = floats(x), (C.c_float * (k // per))(), (C.c_float * (rows + 1))(*[7.0] * (rows + 1))
            getattr(lib, f"cpu_sums_{per}")(cx, sums, k)
            rows_fn(raw, cx, sums, rows, out, k // 256)
            bad += check(f"{kind} {rows}x{k}", list(out), ref.gemv_ref(w, x) + [7.0], 2e-6)
        raw = ref.kq_rows(p, kind, 64, 2048)[0]
        t, n = time.perf_counter(), 2000
        out = (C.c_float * 64)()
        for _ in range(n):
            rows_fn(raw, cx, sums, 64, out, 8)
        print(f"     {kind}: {64 * 8 * size * n / (time.perf_counter() - t) / 1e9:.1f} GB/s of weights on one CPU, from its cache")
    g, u = p.u(64, -30, 30) + [0.0, -100.0, 100.0, -87.5, 88.5, 1e-3, -1e-3, 5.0], p.u(72, -2, 2)
    out = (C.c_float * 72)()
    lib.cpu_silu_mul(floats(g), floats(u), out, 72, C.c_float(0.25))
    bad += check("silu", list(out), [(a / (1 + math.exp(-a)) if a > -700 else 0.0) * b * 0.25 for a, b in zip(g, u)], 1e-6)
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())

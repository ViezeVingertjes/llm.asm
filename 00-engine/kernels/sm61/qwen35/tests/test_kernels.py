#!/usr/bin/env python3
"""Run the Pascal kernels of the Qwen3.5 engine on the card, under Linux, against a
float64 reference in plain Python.

usage: test_kernels.py KERNELS.cubin KERNELS.inc [name part]

Needs NVIDIA's driver (libcuda.so.1) and an sm_61 card, nothing else. A float matches
when |gpu - ref| / (|ref| + 1) <= tol.
"""
import ctypes as C
import math
import re
import struct
import sys

import reference as tp

ALL = 0xFFFFFFFF


class Card:
    def __init__(self, cubin):
        self.l = C.CDLL("libcuda.so.1")
        self.ck(self.l.cuInit(0))
        dev, ctx, self.mod = C.c_int(), C.c_void_p(), C.c_void_p()
        self.ck(self.l.cuDeviceGet(C.byref(dev), 0))
        self.ck(self.l.cuCtxCreate_v2(C.byref(ctx), 4, dev))       # block on wait
        with open(cubin, "rb") as f:
            self.image = f.read()
        self.ck(self.l.cuModuleLoadData(C.byref(self.mod), self.image))

    @staticmethod
    def ck(r):
        if r:
            raise RuntimeError(f"CUDA error {r}")

    def alloc(self, size):
        p = C.c_uint64()
        self.ck(self.l.cuMemAlloc_v2(C.byref(p), C.c_size_t(size)))
        return p.value

    def free(self, p):
        self.ck(self.l.cuMemFree_v2(C.c_uint64(p)))

    def put(self, p, data):
        self.ck(self.l.cuMemcpyHtoD_v2(C.c_uint64(p), bytes(data), C.c_size_t(len(data))))

    def get(self, p, size):
        b = C.create_string_buffer(size)
        self.ck(self.l.cuMemcpyDtoH_v2(b, C.c_uint64(p), C.c_size_t(size)))
        return b.raw

    def launch(self, name, grid, block, args, wait=True):
        fn = C.c_void_p()
        self.ck(self.l.cuModuleGetFunction(C.byref(fn), self.mod, name.encode()))
        buf, size = C.create_string_buffer(bytes(args), len(args)), C.c_size_t(len(args))
        extra = (C.c_void_p * 5)(1, C.cast(buf, C.c_void_p), 2, C.cast(C.byref(size), C.c_void_p), 0)
        self.ck(self.l.cuLaunchKernel(fn, *grid, block, 1, 1, 0, None, None, extra))
        if wait:
            self.ck(self.l.cuCtxSynchronize())


class Cases(tp.Pack):
    """Collects cases; the generators ask k for the kernels that exist."""
    def __init__(self, inc):
        super().__init__()
        for m in re.finditer(r"^(k_\w+)_(BLOCK|PARAMS) equ (\d+)", open(inc).read(), re.M):
            self.k.setdefault(m[1], {})[m[2]] = int(m[3])


def run(card, case):
    name, k, grid, tol, args, bufs, *then = case            # then: (kernel, grid, args) that runs after it
    args, mem = bytearray(args), []
    then = [(k2, grid2, bytearray(args2)) for k2, grid2, args2 in then]
    for b in bufs:
        init, exp = b.get("init"), b.get("expect")
        size = b.get("size") or len(init if init is not None else exp)
        at = card.alloc(size + 256)
        card.put(at, (init if init is not None else bytes([b.get("fill", 0)]) * size) + b"\xee" * 256)
        mem.append((at, size))
        for key in ("arg", "arg2"):
            if b.get(key) is not None:
                struct.pack_into("<Q", args, b[key], at)
        for _, _, args2 in then:
            if b.get("then") is not None:
                struct.pack_into("<Q", args2, b["then"], at)
        for off, target, delta in b.get("points", ()):      # an address inside this buffer
            card.put(at + off, struct.pack("<Q", mem[target][0] + delta))
    for k, grid, args in [(k, grid, args), *then]:
        card.launch(k["name"], (*grid, 1, 1)[:3], k["BLOCK"], args[:k["PARAMS"]])
    worst = 0.0
    for b, (at, size) in zip(bufs, mem):
        got = card.get(at, size + 256)
        if got[size:] != b"\xee" * 256:
            worst = math.inf
        exp = b.get("expect")
        if exp is not None:
            fmt = {tp.CMP_F32: "f", tp.CMP_F16: "e", tp.CMP_U32: "I"}[b.get("flags", 0) & 0x30]
            for g, e in zip(struct.iter_unpack("<" + fmt, got[:len(exp)]), struct.iter_unpack("<" + fmt, exp)):
                d = abs(g[0] - e[0]) / (abs(e[0]) + 1)
                worst = max(worst, d) if d == d else math.inf
        elif b.get("init") is not None and got[:size] != b["init"] and not b.get("points"):
            worst = math.inf            # an input was written
        card.free(at)
    return worst, tol


# ---- cases that the shared pack does not have
def t_rms(p, dim, nb):
    eps = 1e-6
    x, w = p.u(nb * dim, -2, 2), p.u(dim, 0.5, 1.5)
    exp = []
    for t in range(nb):
        s = x[t * dim:(t + 1) * dim]
        r = 1 / math.sqrt(sum(v * v for v in s) / dim + eps)
        exp += [v * r * c for v, c in zip(s, w)]
    p.case(f"k_rmsnorm_256 {dim}", "k_rmsnorm_256", (nb, 1), [(0x18, "I", dim), (0x1c, "f", eps), (0x20, "f", 1 / dim)],
           [dict(init=tp.pf(x), arg=0), dict(init=tp.pf(w), arg=8), dict(expect=tp.pf(exp), arg=0x10)])


def t_add(p, n):
    a, b = p.u(n), p.u(n)
    p.case("k_vec_add_128", "k_vec_add_128", ((n + 511) // 512, 1), [(0x18, "I", n)],
           [dict(init=tp.pf(a), arg=0), dict(init=tp.pf(b), arg=8), dict(expect=tp.pf([x + y for x, y in zip(a, b)]), arg=0x10)])


def t_to_host(p, n, m):
    x, ids, prob = p.u(n), [p.rng.randrange(256) for _ in range(m)], p.u(m)
    p.case("k_to_host", "k_to_host", ((n + 1023) // 1024, 1), [(0x30, "I", n), (0x34, "I", m)],
           [dict(init=tp.pf(x), arg=0), dict(init=tp.pu(ids), arg=8), dict(init=tp.pf(prob), arg=0x10), dict(expect=tp.pf(x), arg=0x18),
            dict(expect=tp.pu(ids), arg=0x20, flags=tp.CMP_U32), dict(expect=tp.pf(prob), arg=0x28)], tol=0)


def t_f32(p, m, k, nb, extra):
    w, x, w1 = p.u(m * k), p.u(nb * k), p.u(k)
    rows = [w[r * k:(r + 1) * k] for r in range(m)]
    exp = [v for t in range(nb) for v in tp.gemv_ref(rows, x[t * k:(t + 1) * k])]
    bufs = [dict(init=tp.pf(w), arg=0), dict(init=tp.pf(x), arg=8), dict(expect=tp.pf(exp), arg=0x10)]
    if extra:
        bufs += [dict(init=tp.pf(w1), arg=0x28),
                 dict(expect=tp.pf([tp.gemv_ref([w1], x[t * k:(t + 1) * k])[0] for t in range(nb)]), arg=0x30)]
    p.case(f"k_gemv_f32_4w {m}x{k} +{extra}", "k_gemv_f32_4w", (m + extra, nb), [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", 4 * k)], bufs)


def t_argmax(p, vocab, win, later):
    v = p.u(vocab, -5, 5)
    v[win] = v[later] = 9.0
    pairs = []
    for g in range(128):
        ids = [i for i in range(vocab) if (i >> 8) % 128 == g]
        b = max(ids, key=lambda i: (v[i], -i)) if ids else ALL
        pairs.append((v[b] if ids else -math.inf, b))
    scratch = b"".join(struct.pack("<fI", *q) for q in pairs)
    p.case(f"k_argmax_fast_p1 {vocab}", "k_argmax_fast_p1", (128, 1), [(0x10, "I", vocab)],
           [dict(init=tp.pf(v), arg=0), dict(expect=scratch, arg=8, flags=tp.CMP_U32)], tol=0)
    p.case("k_argmax_fast_p2", "k_argmax_fast_p2", (1, 1), [(0x10, "I", 128)],
           [dict(init=scratch, arg=0), dict(expect=tp.pu([win]), arg=8, flags=tp.CMP_U32)], tol=0)


def t_experts(p, down, n, k_in, nb, topk, missing):
    """gate_up and down of one layer; the table leads from an expert to its place."""
    ne = 9
    size = n * k_in // 256 * 144
    up, dn = size, 2 * size
    ids = [i for t in range(nb) for i in p.rng.sample(range(ne), topk)]
    slots = list(range(ne))
    p.rng.shuffle(slots)
    exp, blob = {}, {}
    for e in range(ne):
        g, wg = tp.kq_rows(p, "q4k", n, k_in)
        u, wu = tp.kq_rows(p, "q4k", n, k_in)
        d, wd = tp.kq_rows(p, down, k_in, n)
        blob[slots[e]], exp[e] = g + u + d, (wg, wu, wd)
    esize = len(blob[0])
    raw = b"".join(blob[s] for s in range(ne))
    table = dict(init=bytes(8 * ne), arg=0, points=[(8 * e, 0, slots[e] * esize) for e in range(ne) if e not in missing])
    x, prob, h = p.u(nb * k_in), p.u(nb * topk, 0.05, 0.6), p.u(nb * topk * n)
    y0, y, out = p.u(nb * k_in), [], []
    old = p.u(nb * topk * n)
    for t in range(nb):
        s = [0.0] * k_in
        for z in range(topk):
            e, at = ids[t * topk + z], (t * topk + z) * n
            if e in missing:
                y += old[at:at + n]
                continue
            wg, wu, wd = exp[e]
            xs = x[t * k_in:(t + 1) * k_in]
            y += [tp.silu(a) * b for a, b in zip(tp.gemv_ref(wg, xs), tp.gemv_ref(wu, xs))]
            pr = prob[t * topk + z]
            s = [a + pr * b for a, b in zip(s, tp.gemv_ref(wd, h[at:at + n]))]
        out += [a + b for a, b in zip(s, y0[t * k_in:])]
    tag = f"n={n} miss={len(missing)}"
    p.case(f"k_moe_gate_up_q4k {tag}", "k_moe_gate_up_q4k", ((n + 15) // 16, topk, nb),
           [(0x20, "I", n), (0x24, "I", k_in), (0x28, "I", k_in // 256 * 144), (0x2c, "I", topk), (0x30, "I", up)],
           [dict(init=raw), table, dict(init=tp.pf(x), arg=8), dict(init=tp.pf(old), expect=tp.pf(y), arg=0x10),
            dict(init=tp.pu(ids), arg=0x18)], tol=2e-4)
    p.case(f"k_moe_down_{down} {tag}", f"k_moe_down_{down}", ((k_in + 15) // 16, nb),
           [(0x28, "I", k_in), (0x2c, "I", n), (0x30, "I", n // 256 * tp.KQ[down][0]), (0x34, "I", topk), (0x38, "I", 1), (0x3c, "I", dn)],
           [dict(init=raw), table, dict(init=tp.pf(h), arg=8), dict(init=tp.pf(y0), expect=tp.pf(out), arg=0x10),
            dict(init=tp.pu(ids), arg=0x18), dict(init=tp.pf(prob), arg=0x20)], tol=2e-4)


# ---- the draft model
def t_f16(p, m, k, nb):
    w, x = [tp.f16(v) for v in p.u(m * k)], p.u(nb * k)
    rows = [w[r * k:(r + 1) * k] for r in range(m)]
    p.case(f"k_gemv_f16 {m}x{k}", "k_gemv_f16", (m, (nb + 3) // 4),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", 2 * k), (0xf8, "I", nb)],
           [dict(init=tp.ph(w), arg=0), dict(init=tp.pf(x), arg=8),
            dict(expect=tp.pf([v for t in range(nb) for v in tp.gemv_ref(rows, x[t * k:(t + 1) * k])]), arg=0x10)])


def t_copy(p, n, t, y_row):
    x, y = p.u(t * n * 4), p.u(t * y_row * 4)
    exp = list(y)
    for b in range(t):
        exp[b * y_row * 4:(b * y_row + n) * 4] = x[b * n * 4:(b + 1) * n * 4]
    p.case("k_copy_rows", "k_copy_rows", ((n + 127) // 128, t), [(0x10, "I", n), (0x14, "I", y_row)],
           [dict(init=tp.pf(x), arg=0), dict(init=tp.pf(y), expect=tp.pf(exp), arg=8)], tol=0)


def t_block_conv(p, dim, t, side):
    g = dim // 16
    x, dyn, base, y = p.u(t * dim), p.u(t * 4 * g), p.u(4 * dim), p.u(t * dim)
    exp = []
    for b in range(t):
        for i in range(dim):
            v = y[b * dim + i] if side else 0.0
            for tap in range(min(b + 1, 2)):
                at = 2 * side + tap
                v += (dyn[(4 * b + at) * g + i // 16] + base[at * dim + i]) * x[(b - tap) * dim + i]
            exp.append(v)
    p.case(f"k_block_conv side={side}", "k_block_conv", ((dim + 255) // 256, t),
           [(0x20, "I", dim), (0x24, "I", side)],
           [dict(init=tp.pf(x), arg=0), dict(init=tp.pf(dyn), arg=8), dict(init=tp.pf(base), arg=0x10),
            dict(init=tp.pf(y), expect=tp.pf(exp), arg=0x18)])


def t_draft_qk(p, heads, kv, t, start, ring):
    q, k, v = p.u(t * heads * 128, -2, 2), p.u(t * kv * 128, -2, 2), p.u(t * kv * 128, -2, 2)
    qn, kn, rope = p.u(128, 0.5, 1.5), p.u(128, 0.5, 1.5), []
    for b in range(t):
        ang = [(start + b) * 1e7 ** (-i / 64) for i in range(64)]
        rope += [tp.f32(math.cos(a)) for a in ang] + [tp.f32(math.sin(a)) for a in ang]

    def norm_rope(x, w, b):
        r = 1 / math.sqrt(sum(a * a for a in x) / 128 + 1e-6)
        x, c, s = [a * r * n for a, n in zip(x, w)], rope[b * 128:b * 128 + 64], rope[b * 128 + 64:b * 128 + 128]
        return ([x[i] * c[i] - x[i + 64] * s[i] for i in range(64)] + [x[i] * s[i] + x[i + 64] * c[i] for i in range(64)])
    sq = [a for b in range(t) for h in range(heads) for a in norm_rope(q[(b * heads + h) * 128:][:128], qn, b)]
    kc, vc = [0.0] * (ring * kv * 128), [0.0] * (ring * kv * 128)
    for b in range(t):
        for h in range(kv):
            at, src = ((start + b) % ring * kv + h) * 128, (b * kv + h) * 128
            kc[at:at + 128], vc[at:at + 128] = norm_rope(k[src:src + 128], kn, b), v[src:src + 128]
    size = ring * kv * 256
    bufs = [dict(init=tp.pf(k), arg=8), dict(init=tp.pf(v), arg=0x10),
            dict(expect=tp.ph(kc), arg=0x20, flags=tp.CMP_F16, size=size), dict(expect=tp.ph(vc), arg=0x28, flags=tp.CMP_F16, size=size),
            dict(init=tp.pf(qn), arg=0x30), dict(init=tp.pf(kn), arg=0x38), dict(init=tp.pf(rope), arg=0x40),
            dict(init=tp.pu([0, start]), arg=0x48)]
    if heads:
        bufs += [dict(init=tp.pf(q), arg=0), dict(expect=tp.pf(sq), arg=0x18)]
    p.case(f"k_draft_qk heads={heads}", "k_draft_qk", (heads + 2 * kv, t),
           [(0x50, "I", heads), (0x54, "I", kv), (0x58, "I", ring), (0x5c, "f", 1e-6)], bufs, tol=2e-3)


def t_draft_attn(p, heads, kv, t, start, ring, window):
    gqa = heads // kv
    kc, vc = [tp.f16(v) for v in p.u(ring * kv * 128)], [tp.f16(v) for v in p.u(ring * kv * 128)]
    sq, out = p.u(t * heads * 128), []
    for b in range(t):
        for h in range(heads):
            q, head = sq[(b * heads + h) * 128:][:128], h // gqa * 128
            seen = [pos % ring * kv * 128 + head for pos in range(max(0, start + b + 1 - window), start + t)]
            sc = [sum(x * y for x, y in zip(q, kc[at:at + 128])) / math.sqrt(128) for at in seen]
            pr = [math.exp(s - max(sc)) for s in sc]
            out += [sum(w * vc[at + e] for w, at in zip(pr, seen)) / sum(pr) for e in range(128)]
    p.case(f"k_draft_attn pos={start}", "k_draft_attn", (heads, t),
           [(0x28, "I", heads), (0x2c, "I", gqa), (0x30, "I", kv), (0x34, "I", ring), (0x38, "I", t), (0x3c, "I", window)],
           [dict(init=tp.pf(sq), arg=0), dict(init=tp.ph(kc), arg=8), dict(init=tp.ph(vc), arg=0x10),
            dict(expect=tp.pf(out), arg=0x18), dict(init=tp.pu([0, start]), arg=0x20)])


def t_attn_two(p, heads, kv, t, start, slices, size=1):
    """k_attn_read, then k_attn_join; large queries make the scores jump"""
    sq, kc, vc, gates, out, state = tp.attn_ref(p, True, heads, kv, 256, t, start, size)
    p.case(f"k_attn_read, k_attn_join {t} {start} {slices} {size}", "k_attn_read", (slices, kv, (t + 1) // 2),
           [(0x28, "I", heads), (0x2c, "I", kv), (0x30, "f", 1 / 16), (0x34, "I", t), (0x38, "I", slices)],
           [dict(sq, arg=0), dict(kc, arg=8), dict(vc, arg=0x10), dict(size=heads * slices * 4 * (t + 1) * 258 * 4, fill=0xff, arg=0x18, then=0),
            dict(state, arg=0x20), dict(gates, then=8), dict(out, then=0x10)], tol=2e-5)
    p.cases[-1] += ((p.k["k_attn_join"], (heads, t), struct.pack("<24x3I", heads, t, slices).ljust(256, b"\0")),)


def t_top16(p, n, t):
    def best(pairs):
        top = sorted((q for q in pairs if q[1] != ALL), key=lambda q: (-q[0], q[1]))[:16]
        return top + [(-math.inf, ALL)] * (16 - len(top))

    def pack(pairs):
        return b"".join(struct.pack("<fI", *q) for q in pairs)
    v, blocks, mid, out = p.u(t * n, -5, 5), (n + 1023) // 1024, [], []
    for b in range(t):
        for i in (3, 700, n - 1):
            v[b * n + i] = 9.0                              # a tie: the lowest id first
        tiles = [best([(v[b * n + i], i) for i in range(g * 1024, min(n, g * 1024 + 1024))]) for g in range(blocks)]
        mid += [q for tile in tiles for q in tile]
        out += best([q for tile in tiles for q in tile])
    p.case(f"k_top16_p1 {n}", "k_top16_p1", (blocks, t), [(0x10, "I", n), (0x14, "I", blocks)],
           [dict(init=tp.pf(v), arg=0), dict(expect=pack(mid), arg=8, flags=tp.CMP_U32)], tol=0)
    p.case(f"k_top16_p2 {n}", "k_top16_p2", (1, t), [(0x10, "I", blocks * 16)],
           [dict(init=pack(mid), arg=0), dict(expect=pack(out), arg=8, flags=tp.CMP_U32)], tol=0)


def all_cases(p):
    t_rms(p, 2048, 2)
    t_rms(p, 1000, 1)
    t_add(p, 2048)
    t_to_host(p, 6144, 24)
    t_f32(p, 40, 2048, 2, 1)
    t_f32(p, 3, 1024, 1, 0)
    t_argmax(p, 50000, 31337, 44000)
    t_argmax(p, 1000, 3, 999)
    tp.t_router_topk(p)
    for kind in ("q4k", "q6k"):
        for m, k, nb, flags in ((13, 512, 2, 1), (32, 512, 2, 3), (32, 2048, 1, 0), (37, 2048, 1, 0), (19, 2304, 1, 1), (5, 256, 1, 2), (32, 4096, 2, 3)):
            tp.t_gemv(p, kind, m, k, nb, flags)
        for m, k, nb, flags in ((13, 512, 6, 1), (9, 3584, 3, 0), (40, 2048, 5, 3)):
            tp.t_gemv(p, kind, m, k, nb, flags, "bt")
        for m, k, nb, flags in ((13, 512, 3, 1), (48, 2048, 2, 3), (32, 4096, 2, 0)):
            tp.t_gemv(p, kind, m, k, nb, flags, "b2")
        t_experts(p, kind, 256, 512, 1, 8, ())
        t_experts(p, kind, 256, 512, 2, 3, (1, 4))
        t_experts(p, kind, 512, 512, 1, 8, (0, 2, 5))
    tp.t_vec_gate(p, "k_swiglu", 70, 2)
    tp.t_vec_gate(p, "k_shared_gate", 45, 2)
    tp.t_embed_q4k(p, 4096)
    tp.t_embed_q4k(p, 256)
    tp.t_rms_swiglu(p)
    tp.t_conv4(p, 1)
    tp.t_conv4(p, 20)
    tp.t_conv4(p, 4, hold=1)
    tp.t_conv4(p, 4, hold=2)
    tp.t_delta(p)
    tp.t_delta(p, hold=1)
    tp.t_delta(p, hold=2)
    tp.t_qk(p, True, 4, 2, 256, 64, 2, 5)
    tp.t_attn(p, True, 4, 2, 256, 2, 300)
    tp.t_attn(p, True, 2, 1, 256, 1, 2)
    t_attn_two(p, 16, 2, 1, 0, 14)
    t_attn_two(p, 16, 2, 3, 300, 7)
    t_attn_two(p, 8, 1, 4, 129, 14)
    t_attn_two(p, 16, 2, 2, 90, 1, 60)
    t_attn_two(p, 8, 1, 1, 200, 14, 60)
    for m, k, nb in ((13, 512, 6), (40, 2048, 4), (9, 4096, 1), (16, 6144, 4), (16, 16384, 4)):
        tp.t_gemv(p, "q40", m, k, nb, 0, "bt")
    t_f16(p, 5, 2048, 3)
    t_f16(p, 5, 2048, 6)
    t_f16(p, 3, 300, 1)
    t_copy(p, 512, 3, 4096)
    t_copy(p, 130, 2, 200)
    for side in (0, 1):
        t_block_conv(p, 512, 4, side)
    t_draft_qk(p, 4, 2, 4, 5, 16)
    t_draft_qk(p, 0, 2, 3, 14, 16)
    t_draft_attn(p, 4, 2, 4, 0, 64, 40)
    t_draft_attn(p, 4, 2, 4, 17, 64, 40)
    t_draft_attn(p, 4, 2, 4, 100, 64, 40)
    t_top16(p, 5000, 2)
    t_top16(p, 1010, 1)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    p = Cases(sys.argv[2])
    for n, v in p.k.items():
        v["name"] = n
    all_cases(p)
    part = sys.argv[3] if len(sys.argv) > 3 else ""
    card, bad, tested = Card(sys.argv[1]), 0, set()
    for case in p.cases:
        if part not in case[0]:
            continue
        worst, tol = run(card, case)
        tested |= {case[1]["name"], *(then[0]["name"] for then in case[6:])}
        ok = worst <= tol
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {case[0]:34} worst {worst:.2e}  limit {tol:.0e}", flush=True)
    left = sorted(set(p.k) - tested)
    if left and not part:
        print("FAIL no case for:", *left)
        bad += 1
    print(f"{len(p.cases)} cases, {bad} bad")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Build the gfx803 kernel test pack checked on the card by polaris_m3.inc.

    python3 tools/gfx803_testpack.py build/gfx803_kernels.inc build/gfx803_tests.bin

Each case is one launch of one kernel with deterministic inputs and the
outputs of a float64 Python reference of the SASS kernel it replaces
(kernels/sm86/qwen35-moe/kernels_decode.asm). Pure Python, no numpy.

Layout (little endian, offsets from the start of the pack):
  header  : "G8TP", u32 ncases, u32 size, u32 0
  case    : char name[32], u32 kernel_off, res, lds, block, grid_x, grid_y,
            f32 tol, u32 nbuf, u8 kernarg[256]          (320 bytes)
            nbuf x { u32 size, init_off, expect_off, karg_off, karg_off2, flags }
  data    : 256-byte aligned blobs
init_off / expect_off / karg_off(2) are 0xffffffff when unused. flags bit0:
place in VRAM (input only); bits 4-5: compare as 0 f32, 1 f16, 2 u32.
A float matches when |gpu - ref| / (|ref| + 1) <= tol.
"""
import math
import os
import random
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iq_grids  # noqa: E402

NONE = 0xFFFFFFFF
VRAM = 1
CMP_F32, CMP_F16, CMP_U32 = 0, 1 << 4, 2 << 4


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def pf(vals):
    return struct.pack(f"<{len(vals)}f", *vals)


def ph(vals):
    return struct.pack(f"<{len(vals)}e", *vals)


def pu(vals):
    return struct.pack(f"<{len(vals)}I", *vals)


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def silu(x):
    return x * sigmoid(x)


class Pack:
    def __init__(self, kinc):
        self.k = {}
        for line in open(kinc, encoding="utf-8"):
            m = re.match(r"G803_(\w+?)(_RES|_LDS|_BLK)?\s+equ\s+(.*)", line)
            if m and m.group(1) != "BLOB_SIZE":
                self.k.setdefault(m.group(1), {})[m.group(2) or ""] = eval(m.group(3))
        self.cases = []
        self.rng = random.Random(0x6F803)

    def u(self, n, lo=-1.0, hi=1.0):
        return [f32(self.rng.uniform(lo, hi)) for _ in range(n)]

    def q8_rows(self, rows, k, subnormal=False):
        """Q8_0 matrix: (bytes, dequantised rows). subnormal: every block
        scale is a nonzero f16 subnormal (|d| < 2^-14)."""
        raw, deq = bytearray(), []
        for _ in range(rows):
            row = []
            for _ in range(k // 32):
                if subnormal:
                    d = f16(self.rng.choice((-1, 1)) * self.rng.uniform(1e-6, 6e-5))
                    assert 0 < abs(d) < 2.0 ** -14
                else:
                    d = f16(self.rng.uniform(-0.02, 0.02))
                q = [self.rng.randint(-127, 127) for _ in range(32)]
                raw += struct.pack("<e", d) + struct.pack("<32b", *q)
                row += [d * v for v in q]
            deq.append(row)
        return bytes(raw), deq

    def case(self, name, kernel, grid, args, bufs, tol=1e-4, lds=None):
        """args: [(offset, fmt, value)]; bufs: [dict(init=, expect=, arg=, arg2=, flags=, size=)];
        lds: LDS bytes when the launch sizes it (default: the kernel's)"""
        ka = bytearray(256)
        for off, fmt, val in args:
            struct.pack_into("<" + fmt, ka, off, val)
        k = dict(self.k[kernel])
        if lds is not None:
            k["_LDS"] = lds
        self.cases.append((name, k, grid, tol, bytes(ka), bufs))

    def write(self, path):
        hdr = 16
        body = sum(320 + 24 * len(c[5]) for c in self.cases)
        data = bytearray()
        base = hdr + body

        def put(blob):
            if blob is None:
                return NONE
            while (base + len(data)) & 255:
                data.append(0)
            off = base + len(data)
            data.extend(blob)
            return off

        recs = bytearray()
        for name, k, grid, tol, ka, bufs in self.cases:
            recs += name.encode().ljust(32, b"\0")[:32]
            gz = grid[2] if len(grid) > 2 else 1    # M3b: grid y | grid z << 16
            recs += struct.pack("<6If", k[""], k["_RES"], k["_LDS"], k["_BLK"],
                                grid[0], grid[1] | gz << 16, tol)
            recs += struct.pack("<I", len(bufs)) + ka
            for b in bufs:
                init, exp = b.get("init"), b.get("expect")
                size = b.get("size") or len(init if init is not None else exp)
                recs += struct.pack("<6I", size, put(init), put(exp),
                                    b.get("arg", NONE), b.get("arg2", NONE), b.get("flags", 0))
        out = struct.pack("<4sIII", b"G8TP", len(self.cases), base + len(data), 0) + recs + data
        open(path, "wb").write(out)
        return len(out)


def t_embed(p):
    dim, vocab, ids = 512, 80, [5, 77]
    raw, deq = p.q8_rows(vocab, dim)
    out = [deq[t][c] for t in ids for c in range(dim)]
    p.case("k_embed_q8_fast", "k_embed_q8_fast", (dim // 256, len(ids)),
           [(0x18, "I", dim), (0x1c, "I", dim // 32 * 34)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(expect=pf(out), arg=0x8),
            dict(init=pu(ids), arg=0x10)])


def gemv_ref(w, x):
    return [sum(a * b for a, b in zip(r, x)) for r in w]


def t_gemv_single(p):
    m, k, nb = 42, 512, 2
    raw, w = p.q8_rows(m, k)
    x, y0, sc = p.u(nb * k), p.u(nb * m), p.u(nb, -3, 3)
    exp = []
    for b in range(nb):
        dots = gemv_ref(w, x[b * k:(b + 1) * k])
        exp += [y0[b * m + r] + dots[r] * sigmoid(sc[b]) for r in range(m)]
    p.case("k_gemv_q8_1w res+sig", "k_gemv_q8_1w", ((m + 3) // 4, nb),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 32 * 34), (0x24, "I", 3)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(init=pf(y0), expect=pf(exp), arg=0x10), dict(init=pf(sc), arg=0x28)])


def t_gemv_denorm(p):
    """Q8_0 scales that are f16 subnormals: v_cvt_f32_f16 keeps them only
    with FLOAT_MODE's f16/f64 denormals on (fill_launch sets 0xC0); with
    FLOAT_MODE 0 every row of this case comes out 0."""
    m, k = 8, 512
    raw, w = p.q8_rows(m, k, subnormal=True)
    x = p.u(k)
    p.case("k_gemv_q8_1w f16 denorm", "k_gemv_q8_1w", ((m + 3) // 4, 1),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 32 * 34), (0x24, "I", 0)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(expect=pf(gemv_ref(w, x)), arg=0x10)])


def t_q8_sk(p, m, k, nb, flags):
    raw, w = p.q8_rows(m, k)
    x, y0 = p.u(nb * k), p.u(nb * m)
    exp = []
    for b in range(nb):
        dots = gemv_ref(w, x[b * k:(b + 1) * k])
        exp += [dots[r] + (y0[b * m + r] if flags & 1 else 0.0) for r in range(m)]
    n = (m + 1) // 2
    p.case(f"k_gemv_q8_sk M={m} K={k}", "k_gemv_q8_sk", (n, nb),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 32 * 34), (0x24, "I", flags),
            (0x2c, "I", n)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(init=pf(y0), expect=pf(exp), arg=0x10)], tol=2e-4, lds=k * 4 + 32)


def t_q8_r2k8(p, m, k):
    raw, w = p.q8_rows(m, k)
    x = p.u(k)
    p.case(f"k_gemv_q8_r2k8 M={m} K={k}", "k_gemv_q8_r2k8", (m // 2, 1),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 32 * 34), (0x24, "I", 0)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(expect=pf(gemv_ref(w, x)), arg=0x10)], tol=2e-4)


def t_kq_s(p, kind, m, k, nb, flags):
    """k_gemv_<kind>_s: grid y = tokens"""
    raw, w = kq_rows(p, kind, m, k)
    x, y0, sc = p.u(nb * k), p.u(nb * m), p.u(nb, -3, 3)
    exp = []
    for b in range(nb):
        dots = gemv_ref(w, x[b * k:(b + 1) * k])
        exp += [dots[r] * (sigmoid(sc[b]) if flags & 2 else 1.0) +
                (y0[b * m + r] if flags & 1 else 0.0) for r in range(m)]
    name = f"k_gemv_{kind}_s"
    p.case(f"{name} M={m} K={k} T={nb} f={flags}", name, ((m + 3) // 4, nb),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 256 * KQ[kind][0]), (0x24, "I", flags)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(init=pf(y0), expect=pf(exp), arg=0x10), dict(init=pf(sc), arg=0x30)], tol=2e-4)


def t_kq_w(p, kind, m, k, nb):
    """k_gemv_<kind>_w: grid y = tokens, no flags"""
    raw, w = kq_rows(p, kind, m, k)
    x = p.u(nb * k)
    exp = [v for b in range(nb) for v in gemv_ref(w, x[b * k:(b + 1) * k])]
    rows = 16 if kind == "q4k" else 8
    name = f"k_gemv_{kind}_w"
    p.case(f"{name} M={m} K={k} T={nb}", name, ((m + rows - 1) // rows, nb),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 256 * KQ[kind][0])],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(expect=pf(exp), arg=0x10)], tol=2e-4)


def t_gemv_multi(p):
    k = 1024
    ms = [25, 16, 6, 7]                 # bounds 25, 41, 47 split rows of one wave
    mats = [p.q8_rows(m, k) for m in ms]
    x = p.u(k)
    b = [0, 25, 41, 47]
    args = [(0x18, "I", 25), (0x1c, "I", k), (0x20, "I", k // 32 * 34), (0x24, "I", 4),
            (0x40, "I", 41), (0x44, "I", 54), (0x58, "I", 47)]
    woff, yoff = [0x0, 0x30, 0x48, 0x60], [0x10, 0x38, 0x50, 0x68]
    bufs = [dict(init=pf(x), arg=0x8)]
    for i, (raw, w) in enumerate(mats):
        bufs.append(dict(init=raw, arg=woff[i], flags=VRAM if i == 0 else 0))
        bufs.append(dict(expect=pf(gemv_ref(w, x)), arg=yoff[i]))
    p.case("k_gemv_q8_1w multi4", "k_gemv_q8_1w", ((54 + 3) // 4, 1), args, bufs)


def t_swiglu(p):
    m, k, nb = 30, 512, 2
    rg, wg = p.q8_rows(m, k)
    ru, wu = p.q8_rows(m, k)
    x = p.u(nb * k)
    exp = []
    for b in range(nb):
        xb = x[b * k:(b + 1) * k]
        exp += [silu(g) * u for g, u in zip(gemv_ref(wg, xb), gemv_ref(wu, xb))]
    p.case("k_gemv_q8_swiglu_1w", "k_gemv_q8_swiglu_1w", ((m + 3) // 4, nb),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 32 * 34)],
           [dict(init=rg, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(expect=pf(exp), arg=0x10), dict(init=ru, arg=0x28)])


def t_gemv_bt(p, nb, flags):
    m, k = 37, 768
    raw, w = p.q8_rows(m, k)
    x, y0, sc = p.u(nb * k), p.u(nb * m), p.u(nb, -3, 3)
    exp = []
    for b in range(nb):
        dots = gemv_ref(w, x[b * k:(b + 1) * k])
        for r in range(m):
            v = dots[r] * (sigmoid(sc[b]) if flags & 2 else 1.0)
            exp.append(v + (y0[b * m + r] if flags & 1 else 0.0))
    p.case(f"k_gemv_q8_1w_bt T={nb} f={flags}", "k_gemv_q8_1w_bt", ((m + 7) // 8, (nb + 7) // 8),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 32 * 34), (0x24, "I", flags),
            (0xf8, "I", nb)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(init=pf(y0), expect=pf(exp), arg=0x10), dict(init=pf(sc), arg=0x28)])


def t_swiglu_bt(p, nb):
    m, k = 30, 512
    rg, wg = p.q8_rows(m, k)
    ru, wu = p.q8_rows(m, k)
    x = p.u(nb * k)
    exp = []
    for b in range(nb):
        xb = x[b * k:(b + 1) * k]
        exp += [silu(g) * u for g, u in zip(gemv_ref(wg, xb), gemv_ref(wu, xb))]
    p.case(f"k_gemv_q8_swiglu_1w_bt T={nb}", "k_gemv_q8_swiglu_1w_bt", ((m + 3) // 4, (nb + 7) // 8),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 32 * 34), (0xf8, "I", nb)],
           [dict(init=rg, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(expect=pf(exp), arg=0x10), dict(init=ru, arg=0x28)])


def t_gemm(p, nb, flags):
    m, k = 128, 512
    raw, w = p.q8_rows(m, k)
    x, y0, sc = p.u(nb * k), p.u(nb * m), p.u(nb, -3, 3)
    exp = []
    for b in range(nb):
        dots = gemv_ref(w, x[b * k:(b + 1) * k])
        for r in range(m):
            v = dots[r] * (sigmoid(sc[b]) if flags & 2 else 1.0)
            if flags & 4:
                v = silu(y0[b * m + r]) * v
            elif flags & 1:
                v += y0[b * m + r]
            exp.append(v)
    p.case(f"k_gemm_q8_g8 T={nb} f={flags}", "k_gemm_q8_g8", (m // 64, (nb + 63) // 64),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 32 * 34), (0x24, "I", flags),
            (0xf8, "I", nb)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(init=pf(y0), expect=pf(exp), arg=0x10), dict(init=pf(sc), arg=0x28)])


def t_rms_swiglu(p):
    hv, t, eps = 3, 2, 1e-6
    vw = hv * 128
    x, w, z = p.u(t * vw, -2, 2), p.u(128, 0.5, 1.5), p.u(t * vw, -3, 3)
    out = []
    for b in range(t):
        for h in range(hv):
            seg = x[b * vw + h * 128:b * vw + h * 128 + 128]
            r = 1.0 / math.sqrt(sum(v * v for v in seg) / 128 + eps)
            out += [seg[i] * r * w[i] * silu(z[b * vw + h * 128 + i]) for i in range(128)]
    p.case("k_rmsnorm_swiglu_heads", "k_rmsnorm_swiglu_heads", (hv, t),
           [(0x20, "I", vw), (0x24, "f", eps)],
           [dict(init=pf(x), arg=0x0), dict(init=pf(w), arg=0x8),
            dict(init=pf(z), arg=0x10), dict(expect=pf(out), arg=0x18)])


def t_conv4(p, t):
    hkey, eps = 2, 1e-6
    kw, vw = hkey * 128, 512
    cw = 2 * kw + vw
    x, taps, hist = p.u(t * cw, -2, 2), p.u(cw * 4), p.u(cw * 3, -2, 2)
    y = []
    for b in range(t):
        row = []
        for ch in range(cw):
            seq = hist[ch * 3:ch * 3 + 3] + [x[i * cw + ch] for i in range(b + 1)]
            h = seq[-4:]
            row.append(silu(sum(taps[ch * 4 + j] * h[j] for j in range(4))))
        for head in range(2 * hkey):
            seg = row[head * 128:head * 128 + 128]
            r = 1.0 / math.sqrt(sum(v * v for v in seg) + eps)
            row[head * 128:head * 128 + 128] = [v * r for v in seg]
        y.append(row)
    sq = [v for r in y for v in r[:kw]]
    sk = [v for r in y for v in r[kw:2 * kw]]
    sv = [v for r in y for v in r[2 * kw:]]
    nh = []
    for ch in range(cw):
        seq = hist[ch * 3:ch * 3 + 3] + [x[i * cw + ch] for i in range(t)]
        nh += seq[-3:]
    p.case(f"k_conv4_l2_fused T={t}", "k_conv4_l2_fused", (cw // 128, (t + 15) // 16),
           [(0x30, "I", cw), (0x34, "I", kw), (0x38, "I", vw), (0x3c, "I", hkey),
            (0x40, "I", t), (0x44, "f", eps)],
           [dict(init=pf(x), arg=0x0), dict(init=pf(taps), arg=0x8),
            dict(init=pf(hist), expect=pf(nh), arg=0x10), dict(expect=pf(sq), arg=0x18),
            dict(expect=pf(sk), arg=0x20), dict(expect=pf(sv), arg=0x28)])


def t_delta(p):
    hk, hv, t = 2, 4, 3
    vw = hv * 128
    q, k = p.u(t * hk * 128, -0.2, 0.2), p.u(t * hk * 128, -0.2, 0.2)
    v, a, bb = p.u(t * vw), p.u(t * hv, -2, 2), p.u(t * hv, -2, 2)
    acoef = [f32(-math.exp(p.rng.uniform(-1, 1))) for _ in range(hv)]
    dt = p.u(hv)
    st = p.u(hv * 128 * 128, -0.5, 0.5)
    out, nst = [0.0] * (t * vw), list(st)
    for vi in range(vw):
        h = vi >> 7
        kh = h & (hk - 1)
        s = st[vi * 128:vi * 128 + 128]
        for b in range(t):
            kk = k[b * hk * 128 + kh * 128:][:128]
            qq = q[b * hk * 128 + kh * 128:][:128]
            xx = a[b * hv + h] + dt[h]
            sp = max(xx, 0.0) + math.log1p(math.exp(-abs(xx)))
            g = math.exp(acoef[h] * sp)
            beta = sigmoid(bb[b * hv + h])
            dot = sum(si * ki for si, ki in zip(s, kk))
            delta = beta * (v[b * vw + vi] - g * dot)
            s = [g * si + ki * delta for si, ki in zip(s, kk)]
            out[b * vw + vi] = sum(si * qi for si, qi in zip(s, qq)) / math.sqrt(128)
        nst[vi * 128:vi * 128 + 128] = s
    p.case("k_delta128_fast", "k_delta128_fast", (vw // 4, 1),
           [(0x48, "I", hk), (0x4c, "I", hv), (0x50, "I", vw), (0x54, "I", t)],
           [dict(init=pf(q), arg=0x0), dict(init=pf(k), arg=0x8), dict(init=pf(v), arg=0x10),
            dict(init=pf(a), arg=0x18), dict(init=pf(bb), arg=0x20),
            dict(init=pf(acoef), arg=0x28), dict(init=pf(dt), arg=0x30),
            dict(init=pf(st), expect=pf(nst), arg=0x38), dict(expect=pf(out), arg=0x40)],
           tol=2e-4)


def t_qk(p, half, nhead, nkv, hd, rope, t, start):
    eps = 1e-6
    qw, kvw = nhead * hd, nkv * hd
    seq = start + t + 1
    sqkv, skin, svin = p.u(t * 2 * qw, -2, 2), p.u(t * kvw, -2, 2), p.u(t * kvw, -2, 2)
    qn, kn = p.u(hd, 0.5, 1.5), p.u(hd, 0.5, 1.5)
    hr = rope // 2
    ropet = []
    for b in range(t):
        ang = [(start + b) * 10000 ** (-2 * i / rope) for i in range(hr)]
        ropet += [f32(math.cos(v)) for v in ang] + [f32(math.sin(v)) for v in ang]

    def norm_rope(x, w, b):
        r = 1.0 / math.sqrt(sum(v * v for v in x) / hd + eps)
        xn = [x[i] * r * w[i] for i in range(hd)]
        c, s = ropet[b * rope:b * rope + hr], ropet[b * rope + hr:b * rope + rope]
        o = list(xn)
        for i in range(hr):
            o[i] = xn[i] * c[i] - xn[i + hr] * s[i]
            o[i + hr] = xn[i] * s[i] + xn[i + hr] * c[i]
        return o

    sq = []
    kc, vc = [0.0] * (seq * kvw), [0.0] * (seq * kvw)
    for b in range(t):
        for h in range(nhead):
            base = b * 2 * qw + h * 2 * hd
            sq += norm_rope(sqkv[base:base + hd], qn, b)
        for h in range(nkv):
            pos = (start + b) * kvw + h * hd
            kc[pos:pos + hd] = norm_rope(skin[b * kvw + h * hd:][:hd], kn, b)
            vc[pos:pos + hd] = svin[b * kvw + h * hd:][:hd]
    pc, cmp, es = (ph, CMP_F16, 2) if half else (pf, CMP_F32, 4)
    name = "k_qk_norm_rope_kv_half" if half else "k_qk_norm_rope_kv"
    p.case(f"{name} hd={hd}", name, (nhead + 2 * nkv, t),
           [(0x50, "I", nhead), (0x54, "I", nkv), (0x58, "I", hd), (0x5c, "I", rope),
            (0x60, "f", eps), (0x64, "f", 1.0 / hd)],
           [dict(init=pf(sqkv), arg=0x0), dict(init=pf(skin), arg=0x8),
            dict(init=pf(svin), arg=0x10), dict(expect=pf(sq), arg=0x18),
            dict(expect=pc(kc), arg=0x20, flags=cmp, size=seq * kvw * es),
            dict(expect=pc(vc), arg=0x28, flags=cmp, size=seq * kvw * es),
            dict(init=pf(qn), arg=0x30), dict(init=pf(kn), arg=0x38),
            dict(init=pf(ropet), arg=0x40), dict(init=pu([0, start, 0, 0]), arg=0x48)],
           tol=2e-3 if half else 1e-4)


def t_attn(p, half, nhead, nkv, hd, t, start):
    gqa = (nhead // nkv).bit_length() - 1
    seq = start + t
    kvw = nkv * hd
    scale = 1.0 / math.sqrt(hd)
    conv = f16 if half else (lambda v: v)
    kc = [conv(v) for v in p.u(seq * kvw)]
    vc = [conv(v) for v in p.u(seq * kvw)]
    sq = p.u(t * nhead * hd, -0.5, 0.5)
    sqkv = p.u(t * nhead * 2 * hd, -3, 3)
    out = []
    for b in range(t):
        for h in range(nhead):
            kh = h >> gqa
            q = sq[(b * nhead + h) * hd:][:hd]
            sc = [sum(qi * ki for qi, ki in zip(q, kc[tt * kvw + kh * hd:][:hd])) * scale
                  for tt in range(start + b + 1)]
            mx = max(sc)
            pr = [math.exp(s - mx) for s in sc]
            tot = sum(pr)
            g = sqkv[(b * nhead + h) * 2 * hd + hd:][:hd]
            for e in range(hd):
                o = sum(pr[tt] * vc[tt * kvw + kh * hd + e] for tt in range(len(pr))) / tot
                out.append(o * sigmoid(g[e]))
    pc = ph if half else pf
    name = f"k_attn_gate_{hd}" + ("_half" if half else "")
    p.case(f"{name} pos={start}", name, (nhead, t),
           [(0x30, "I", nhead), (0x34, "I", nkv), (0x38, "I", gqa), (0x3c, "f", scale)],
           [dict(init=pf(sq), arg=0x0), dict(init=pc(kc), arg=0x8, flags=VRAM),
            dict(init=pc(vc), arg=0x10, flags=VRAM), dict(init=pf(sqkv), arg=0x18),
            dict(expect=pf(out), arg=0x20), dict(init=pu([0, start, 0, 0]), arg=0x28)])


def t_attn_stripes(p, nhead, nkv, start):
    """k_attn_gate_256_stripes (f16 KV, T = 1): each stripe's partial softmax."""
    hd, st = 256, 8
    gqa = (nhead // nkv).bit_length() - 1
    seq = start + 1
    kvw = nkv * hd
    scale = 1.0 / math.sqrt(hd)
    kc = [f16(v) for v in p.u(seq * kvw)]
    vc = [f16(v) for v in p.u(seq * kvw)]
    sq = p.u(nhead * hd, -0.5, 0.5)
    sqkv = p.u(nhead * 2 * hd, -3, 3)
    o_part, ml = [], []
    for h in range(nhead):
        kh = h >> gqa
        q = sq[h * hd:][:hd]
        for z in range(st):
            ts = [t for t in range(seq) if (t % 32) // 4 == z]
            sc = [sum(qi * ki for qi, ki in zip(q, kc[t * kvw + kh * hd:][:hd])) * scale
                  for t in ts]
            m = max(sc)
            pr = [math.exp(s - m) for s in sc]
            o_part += [sum(pr[i] * vc[t * kvw + kh * hd + e] for i, t in enumerate(ts))
                       for e in range(hd)]
            ml += [m, sum(pr)]
    p.case(f"k_attn_gate_256_stripes pos={start}", "k_attn_gate_256_stripes", (nhead, 1, st),
           [(0x30, "I", nhead), (0x34, "I", nkv), (0x38, "I", gqa), (0x3c, "f", scale)],
           [dict(init=pf(sq), arg=0x0), dict(init=ph(kc), arg=0x8, flags=VRAM),
            dict(init=ph(vc), arg=0x10, flags=VRAM), dict(init=pf(sqkv), arg=0x18),
            dict(init=pu([0, start, 0, 0]), arg=0x28),
            dict(expect=pf(o_part + ml), arg=0x40)], tol=1e-3)


def t_attn_merge(p, nhead):
    hd, st = 256, 8
    o_part = p.u(nhead * st * hd, -20, 20)
    ml = []
    for h in range(nhead):
        for z in range(st):
            ml += [f32(p.rng.uniform(-4, 4)), 0.0 if (h, z) == (1, 5) else f32(p.rng.uniform(1, 40))]
    sqkv = p.u(nhead * 2 * hd, -3, 3)
    out = []
    for h in range(nhead):
        ms = [ml[(h * st + z) * 2] for z in range(st)]
        ls = [ml[(h * st + z) * 2 + 1] for z in range(st)]
        mx = max(ms)
        w = [math.exp(m - mx) if l > 0 else 0.0 for m, l in zip(ms, ls)]
        den = sum(wi * li for wi, li in zip(w, ls))
        g = sqkv[h * 2 * hd + hd:][:hd]
        for e in range(hd):
            num = sum(w[z] * o_part[(h * st + z) * hd + e] for z in range(st))
            out.append(num / den * sigmoid(g[e]))
    p.case("k_attn_merge_stripes", "k_attn_merge_stripes", (nhead, 1),
           [(0x30, "I", nhead)],
           [dict(init=pf(o_part + ml), arg=0x40), dict(init=pf(sqkv), arg=0x18),
            dict(expect=pf(out), arg=0x20)])


IQ_TYPES = {"iq2s": (82, iq_grids.deq_iq2_s), "iq3xxs": (98, iq_grids.deq_iq3_xxs),
            "iq3s": (110, iq_grids.deq_iq3_s), "iq4xs": (136, iq_grids.deq_iq4_xs)}


def iq_rows(p, kind, rows, k):
    """Random i-quant matrix (any byte pattern is a valid block): (bytes, rows)."""
    bs, deq = IQ_TYPES[kind]
    raw, out = bytearray(), []
    for _ in range(rows):
        row = []
        for _ in range(k // 256):
            d = f16(p.rng.choice((-1, 1)) * p.rng.uniform(1e-4, 6e-4))
            blk = struct.pack("<e", d) + bytes(p.rng.randrange(256) for _ in range(bs - 2))
            raw += blk
            row += deq(blk)
        out.append(row)
    return bytes(raw), out


def t_expert_gu(p, kind, k=1024):
    n, ne, cnt, nb = 12, 5, 3, 2
    rg, wg = iq_rows(p, kind, ne * n, k)
    ru, wu = iq_rows(p, kind, ne * n, k)
    ids = [4, 0, 2, 1, 3, 4]
    x = p.u(nb * k)
    exp = []
    for b in range(nb):
        xb = x[b * k:(b + 1) * k]
        for z in range(cnt):
            e = ids[b * cnt + z]
            for r in range(n):
                g = sum(a * c for a, c in zip(wg[e * n + r], xb))
                u = sum(a * c for a, c in zip(wu[e * n + r], xb))
                exp.append(silu(g) * u)
    bs = IQ_TYPES[kind][0]
    p.case(f"k_moe_expert_gu_{kind} K={k}", f"k_moe_expert_gate_up_swiglu_{kind}", ((n + 15) // 16, nb, cnt),
           [(0x20, "Q", k), (0x28, "Q", k // 256 * bs), (0x30, "Q", n), (0x38, "Q", cnt)],
           [dict(init=rg, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(expect=pf(exp), arg=0x10), dict(init=pu(ids), arg=0x18),
            dict(init=ru, arg=0x50, flags=VRAM)], tol=2e-4)


def t_expert_gemv(p, kind, k=1024):
    """k_gemv_<iq>: one expert matrix per slot (gate / up of different types)."""
    n, ne, cnt, nb = 12, 5, 3, 2
    rw, w = iq_rows(p, kind, ne * n, k)
    ids = [4, 0, 2, 1, 3, 4]
    x = p.u(nb * k)
    exp = []
    for b in range(nb):
        xb = x[b * k:(b + 1) * k]
        for z in range(cnt):
            e = ids[b * cnt + z]
            exp += [sum(a * c for a, c in zip(w[e * n + r], xb)) for r in range(n)]
    bs = IQ_TYPES[kind][0]
    p.case(f"k_gemv_{kind} K={k}", f"k_gemv_{kind}", ((n + 15) // 16, nb, cnt),
           [(0x20, "Q", k), (0x28, "Q", k // 256 * bs), (0x30, "Q", n), (0x38, "Q", cnt)],
           [dict(init=rw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(expect=pf(exp), arg=0x10), dict(init=pu(ids), arg=0x18)], tol=2e-4)


def t_expert_down(p, kind, k=512, cnt=3):
    n, ne, nb = 20, 9, 2
    raw, w = iq_rows(p, kind, ne * n, k)
    ids = [(5 * i + 3) % ne for i in range(nb * cnt)]
    prob = p.u(nb * cnt, 0.05, 0.6)
    x = p.u(nb * cnt * k)
    exp = []
    for b in range(nb):
        for r in range(n):
            acc = 0.0
            for z in range(cnt):
                sl = b * cnt + z
                e = ids[sl]
                acc += prob[sl] * sum(a * c for a, c in zip(w[e * n + r], x[sl * k:(sl + 1) * k]))
            exp.append(acc)
    bs = IQ_TYPES[kind][0]
    p.case(f"k_moe_expert_down_{kind} K={k} c={cnt}", f"k_moe_expert_down_accum_{kind}", ((n + 15) // 16, nb),
           [(0x20, "Q", k), (0x28, "Q", k // 256 * bs), (0x30, "Q", n), (0x38, "Q", cnt)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(init=pf([7.0] * (nb * n)), expect=pf(exp), arg=0x10), dict(init=pu(ids), arg=0x18),
            dict(init=pf(prob), arg=0x50)], tol=2e-4)


def t_router_topk(p):
    ne, k, nb, scale = 256, 8, 2, 2.5
    logits = p.u(nb * ne, -4, 4)
    logits[0 * ne + 200] = logits[0 * ne + 7] = 9.0      # tie: 7 first
    logits[1 * ne + 255] = 8.5
    ids, probs = [], []
    for b in range(nb):
        row = logits[b * ne:(b + 1) * ne]
        order = sorted(range(ne), key=lambda i: (-row[i], i))[:k]
        ps = [math.exp(row[i] - row[order[0]]) for i in order]
        ids += order
        probs += [v * scale / sum(ps) for v in ps]
    p.case("k_moe_router_topk_256", "k_moe_router_topk_256", (nb, 1),
           [(0x18, "I", ne), (0x1c, "I", k), (0x20, "f", scale)],
           [dict(init=pf(logits), arg=0x0), dict(expect=pu(ids), arg=0x8, flags=CMP_U32),
            dict(expect=pf(probs), arg=0x10)], tol=1e-5)


def _scale_min_k4(j, q):
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def deq_q4_k(b):
    d, dmin = struct.unpack_from("<ee", b, 0)
    sc, qs, out = b[4:16], b[16:144], []
    for i in range(4):
        s1, m1 = _scale_min_k4(2 * i, sc)
        s2, m2 = _scale_min_k4(2 * i + 1, sc)
        out += [d * s1 * (qs[32 * i + l] & 15) - dmin * m1 for l in range(32)]
        out += [d * s2 * (qs[32 * i + l] >> 4) - dmin * m2 for l in range(32)]
    return out


def deq_q5_k(b):
    d, dmin = struct.unpack_from("<ee", b, 0)
    sc, qh, qs, out = b[4:16], b[16:48], b[48:176], []
    for i in range(4):
        s1, m1 = _scale_min_k4(2 * i, sc)
        s2, m2 = _scale_min_k4(2 * i + 1, sc)
        out += [d * s1 * ((qs[32 * i + l] & 15) + 16 * ((qh[l] >> (2 * i)) & 1)) - dmin * m1
                for l in range(32)]
        out += [d * s2 * ((qs[32 * i + l] >> 4) + 16 * ((qh[l] >> (2 * i + 1)) & 1)) - dmin * m2
                for l in range(32)]
    return out


def deq_q6_k(b):
    ql, qh = b[0:128], b[128:192]
    sc = struct.unpack_from("<16b", b, 192)
    d = struct.unpack_from("<e", b, 208)[0]
    out = [0.0] * 256
    for n in range(2):
        for l in range(32):
            is_ = 8 * n + l // 16
            q1 = ((ql[64 * n + l] & 15) | (((qh[32 * n + l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[64 * n + l + 32] & 15) | (((qh[32 * n + l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[64 * n + l] >> 4) | (((qh[32 * n + l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[64 * n + l + 32] >> 4) | (((qh[32 * n + l] >> 6) & 3) << 4)) - 32
            out[128 * n + l] = d * sc[is_] * q1
            out[128 * n + l + 32] = d * sc[is_ + 2] * q2
            out[128 * n + l + 64] = d * sc[is_ + 4] * q3
            out[128 * n + l + 96] = d * sc[is_ + 6] * q4
    return out


def deq_bf16(b):
    return [struct.unpack("<f", b"\x00\x00" + b[i:i + 2])[0] for i in range(0, len(b), 2)]


def kq_block(p, kind):
    r = p.rng
    if kind == "bf16":
        vals = [r.uniform(-0.05, 0.05) for _ in range(256)]
        return b"".join(struct.pack("<f", v)[2:] for v in vals)
    if kind == "q6k":
        return bytes(r.randrange(256) for _ in range(192)) +             struct.pack("<16b", *[r.randint(-64, 63) for _ in range(16)]) +             struct.pack("<e", f16(r.uniform(1e-4, 4e-4)))
    hd = struct.pack("<ee", f16(r.uniform(1e-4, 5e-4)), f16(r.uniform(1e-4, 5e-4)))
    return hd + bytes(r.randrange(256) for _ in range({"q4k": 140, "q5k": 172}[kind]))


KQ = {"q4k": (144, deq_q4_k), "q5k": (176, deq_q5_k), "q6k": (210, deq_q6_k), "bf16": (512, deq_bf16)}


def kq_rows(p, kind, rows, k):
    raw, out = bytearray(), []
    for _ in range(rows):
        row = []
        for _ in range(k // 256):
            blk = kq_block(p, kind)
            raw += blk
            row += KQ[kind][1](blk)
        out.append(row)
    return bytes(raw), out


def kq_shift(kind, k, base):
    """log2 rows per workgroup row group (launch_ex .kq16)"""
    return base + (3 if k == 256 else 2 if k == 512 and kind != "q6k" else 0)


def t_kq_1w(p, kind, m, k, nb, flags, g=1):
    raw, w = kq_rows(p, kind, m, k)
    x, y0, sc = p.u(nb * k), p.u(nb * m), p.u(nb, -3, 3)
    exp = []
    for b in range(nb):
        dots = gemv_ref(w, x[b * k:(b + 1) * k])
        exp += [dots[r] * (sigmoid(sc[b]) if flags & 2 else 1.0) +
                (y0[b * m + r] if flags & 1 else 0.0) for r in range(m)]
    groups = (m + (1 << kq_shift(kind, k, 3)) - 1) >> kq_shift(kind, k, 3)
    p.case(f"k_gemv_{kind}_1w f={flags} G={g}", f"k_gemv_{kind}_1w", ((groups + g - 1) // g, nb),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 256 * KQ[kind][0]), (0x24, "I", flags),
            (0x28, "I", g), (0x2c, "I", (groups + g - 1) // g)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(init=pf(y0), expect=pf(exp), arg=0x10), dict(init=pf(sc), arg=0x30)],
           tol=2e-4, lds=k * 4)


def t_kq_bt(p, kind, m, k, nt, flags, n=None):
    raw, w = kq_rows(p, kind, m, k)
    x, y0, sc = p.u(nt * k), p.u(nt * m), p.u(nt, -3, 3)
    exp = []
    for b in range(nt):
        dots = gemv_ref(w, x[b * k:(b + 1) * k])
        exp += [dots[r] * (sigmoid(sc[b]) if flags & 2 else 1.0) +
                (y0[b * m + r] if flags & 1 else 0.0) for r in range(m)]
    n = n or (m + (1 << kq_shift(kind, k, 4)) - 1) >> kq_shift(kind, k, 4)
    p.case(f"k_gemv_{kind}_bt T={nt} f={flags} N={n}", f"k_gemv_{kind}_bt", (n, (nt + 3) // 4),
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 256 * KQ[kind][0]), (0x24, "I", flags),
            (0x2c, "I", n), (0xf8, "I", nt)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(init=pf(y0), expect=pf(exp), arg=0x10), dict(init=pf(sc), arg=0x30)], tol=2e-4,
           lds=k * 16 if kind == "q6k" else k * 35 // 2)


def t_kq_gen(p, kind, m, k, nb):
    raw, w = kq_rows(p, kind, m, k)
    x = p.u(nb * k)
    exp = []
    for b in range(nb):
        exp += gemv_ref(w, x[b * k:(b + 1) * k])
    p.case(f"k_gemv_{kind}", f"k_gemv_{kind}", (m, nb),
           [(0x20, "Q", k), (0x28, "Q", k // 256 * KQ[kind][0]), (0x30, "Q", m), (0x38, "Q", 1)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(init=pf(x), arg=0x8),
            dict(expect=pf(exp), arg=0x10)], tol=2e-4)


def t_vec_gate(p, name, n, nb):
    bs = n if name == "k_swiglu" else 3
    a, bv = p.u(nb * n, -2, 2), p.u(nb * bs, -3, 3)
    exp = []
    for t in range(nb):
        for i in range(n):
            g = bv[t * bs + i] if name == "k_swiglu" else bv[t * bs]
            exp.append(a[t * n + i] * (silu(g) if name == "k_swiglu" else sigmoid(g)))
    p.case(name, name, ((n + 31) // 32, nb), [(0x18, "I", n), (0x20, "I", bs)],
           [dict(init=pf(a), arg=0x0), dict(init=pf(bv), arg=0x8), dict(expect=pf(exp), arg=0x10)])


def t_rms_sigmoid(p):
    hv, t, eps = 3, 2, 1e-6
    vw = hv * 128
    x, w, z = p.u(t * vw, -2, 2), p.u(128, 0.5, 1.5), p.u(t * vw, -3, 3)
    out = []
    for b in range(t):
        for h in range(hv):
            seg = x[b * vw + h * 128:b * vw + h * 128 + 128]
            r = 1.0 / math.sqrt(sum(v * v for v in seg) / 128 + eps)
            out += [seg[i] * r * w[i] * sigmoid(z[b * vw + h * 128 + i]) for i in range(128)]
    p.case("k_rmsnorm_sigmoid_heads", "k_rmsnorm_sigmoid_heads", (hv, t),
           [(0x20, "I", vw), (0x24, "f", eps)],
           [dict(init=pf(x), arg=0x0), dict(init=pf(w), arg=0x8),
            dict(init=pf(z), arg=0x10), dict(expect=pf(out), arg=0x18)])


def t_hc(p):
    dim, nb, eps = 300, 2, 1e-6
    src = p.u(nb * dim)
    p.case("k_hc_broadcast", "k_hc_broadcast", ((dim + 255) // 256, nb), [(0x10, "I", dim)],
           [dict(init=pf(src), arg=0x0),
            dict(expect=pf([src[b * dim + d] for b in range(nb) for _ in range(4) for d in range(dim)]),
                 arg=0x8)])
    d4 = 520
    x, w = p.u(nb * 4 * d4, -2, 2), p.u(4 * d4, 0.5, 1.5)
    out = []
    for b in range(nb):
        for c in range(4):
            seg = x[(b * 4 + c) * d4:(b * 4 + c + 1) * d4]
            r = 1.0 / math.sqrt(sum(v * v for v in seg) / d4 + eps)
            out += [seg[i] * r * w[c * d4 + i] for i in range(d4)]
    p.case("k_hc_norm4", "k_hc_norm4", (4, nb), [(0x18, "I", d4), (0x1c, "f", eps), (0x20, "f", 1.0 / d4)],
           [dict(init=pf(x), arg=0x0), dict(init=pf(w), arg=0x8), dict(expect=pf(out), arg=0x10)])
    cnt = 600
    lo = p.u(cnt, -6, 6)
    p.case("k_hc_down_silu", "k_hc_down_silu", ((cnt + 255) // 256, 1), [(0x8, "I", cnt), (0xc, "f", 0.25)],
           [dict(init=pf(lo), expect=pf([silu(v * 0.25) for v in lo]), arg=0x0)])
    xn, gr = p.u(nb * 4 * dim, -2, 2), p.u(nb * 4 * dim, -3, 3)
    out = [0.25 * sum(xn[(b * 4 + c) * dim + d] * sigmoid(gr[(b * 4 + c) * dim + d]) for c in range(4))
           for b in range(nb) for d in range(dim)]
    p.case("k_hc_gate_mean", "k_hc_gate_mean", ((dim + 255) // 256, nb), [(0x18, "I", dim)],
           [dict(init=pf(xn), arg=0x0), dict(init=pf(gr), arg=0x8), dict(expect=pf(out), arg=0x10)])
    R, bo, inj = p.u(nb * 4 * dim, -2, 2), p.u(nb * dim, -2, 2), p.u(nb * 4, -4, 4)
    out = [R[(b * 4 + c) * dim + d] + bo[b * dim + d] * 2 * sigmoid(inj[b * 4 + c] * 0.25)
           for b in range(nb) for c in range(4) for d in range(dim)]
    p.case("k_hc_write", "k_hc_write", ((dim + 255) // 256, nb), [(0x18, "I", dim)],
           [dict(init=pf(R), expect=pf(out), arg=0x0), dict(init=pf(bo), arg=0x8), dict(init=pf(inj), arg=0x10)])


def t_hc2048(p):
    """The dim-2048 paths: k_hc_norm4's register path and k_hc_write_norm4."""
    d4, nb, eps = 2048, 2, 1e-6

    def norm(xs, w):
        out = []
        for b in range(nb):
            for c in range(4):
                seg = xs[(b * 4 + c) * d4:(b * 4 + c + 1) * d4]
                r = 1.0 / math.sqrt(sum(v * v for v in seg) / d4 + eps)
                out += [seg[i] * r * w[c * d4 + i] for i in range(d4)]
        return out
    x, w = p.u(nb * 4 * d4, -2, 2), p.u(4 * d4, 0.5, 1.5)
    p.case("k_hc_norm4 d=2048", "k_hc_norm4", (4, nb), [(0x18, "I", d4), (0x1c, "f", eps), (0x20, "f", 1.0 / d4)],
           [dict(init=pf(x), arg=0x0), dict(init=pf(w), arg=0x8), dict(expect=pf(norm(x, w)), arg=0x10)])
    R, bo, inj = p.u(nb * 4 * d4, -2, 2), p.u(nb * d4, -2, 2), p.u(nb * 4, -4, 4)
    w = p.u(4 * d4, 0.5, 1.5)
    R2 = [R[(b * 4 + c) * d4 + d] + bo[b * d4 + d] * 2 * sigmoid(inj[b * 4 + c] * 0.25)
          for b in range(nb) for c in range(4) for d in range(d4)]
    p.case("k_hc_write_norm4", "k_hc_write_norm4", (4, nb),
           [(0x28, "I", d4), (0x2c, "f", eps), (0x30, "f", 1.0 / d4)],
           [dict(init=pf(R), expect=pf(R2), arg=0x0), dict(init=pf(bo), arg=0x8), dict(init=pf(inj), arg=0x10),
            dict(init=pf(w), arg=0x18), dict(expect=pf(norm(R2, w)), arg=0x20)])


def t_ple(p):
    dim, nb = 520, 2
    key, qry, val = p.u(nb * 4 * dim, -1, 1), p.u(nb * 4 * dim, -1, 1), p.u(nb * dim, -2, 2)
    isd = 1.0 / math.sqrt(dim)
    out = []
    for b in range(nb):
        for c in range(4):
            sv = sum(key[(b * 4 + c) * dim + d] * qry[(b * 4 + c) * dim + d] for d in range(dim)) * isd
            g = sigmoid(math.copysign(math.sqrt(max(abs(sv), 1e-6)), sv))
            out += [val[b * dim + d] * g for d in range(dim)]
    p.case("k_ple_gate_bcast", "k_ple_gate_bcast", (4, nb), [(0x20, "I", dim), (0x24, "f", isd)],
           [dict(init=pf(key), arg=0x0), dict(init=pf(qry), arg=0x8), dict(init=pf(val), arg=0x10),
            dict(expect=pf(out), arg=0x18)])
    hd, nt = 300, 3
    R, gated, norm = p.u(nt * hd, -2, 2), p.u(nt * hd, -2, 2), p.u(nt * hd, -2, 2)
    hist, kw = p.u(hd * 9, -2, 2), [f16(v) for v in p.u(hd * 4, -1, 1)]
    Rout, hout = list(R), []
    for ch in range(hd):
        h = hist[ch * 9:ch * 9 + 9]
        w = kw[ch * 4:ch * 4 + 4]
        for b in range(nt):
            h9 = norm[b * hd + ch]
            conv = w[0] * h[0] + w[1] * h[3] + w[2] * h[6] + w[3] * h9
            Rout[b * hd + ch] = R[b * hd + ch] + gated[b * hd + ch] + silu(conv)
            h = h[1:] + [h9]
        hout += h
    p.case("k_ple_conv_add", "k_ple_conv_add", ((hd + 255) // 256, 1), [(0x28, "I", hd), (0x2c, "I", nt)],
           [dict(init=pf(R), expect=pf(Rout), arg=0x0), dict(init=pf(gated), arg=0x8),
            dict(init=pf(norm), arg=0x10), dict(init=pf(hist), expect=pf(hout), arg=0x18),
            dict(init=ph(kw), arg=0x20)])


def t_misc_q4(p):
    n = 2000
    src = p.u(n)
    p.case("k_vram_copy_128", "k_vram_copy_128", ((n + 1023) // 1024, 1), [(0x10, "I", n)],
           [dict(init=pf([0.0] * n), expect=pf(src), arg=0x0), dict(init=pf(src), arg=0x8)])
    k, vocab, ids = 320, 9, [5, 2]
    raw, rows = bytearray(), []
    for _ in range(vocab):
        row = []
        for _ in range(k // 32):
            blk = struct.pack("<e", f16(p.rng.uniform(-0.02, 0.02))) + bytes(p.rng.randrange(256) for _ in range(16))
            raw += blk
            row += iq_grids.deq_iq4_nl(blk)
        rows.append(row)
    p.case("k_embed_iq4nl", "k_embed_iq4nl", (1, len(ids)), [(0x20, "Q", k), (0x28, "Q", k // 32 * 18)],
           [dict(init=bytes(raw), arg=0x0, flags=VRAM), dict(expect=pf([v for t in ids for v in rows[t]]), arg=0x10),
            dict(init=pu(ids), arg=0x18)])


def t_embed_q4k(p, k):
    ids = [3, 0, 2]
    raw, rows = kq_rows(p, "q4k", 4, k)
    p.case(f"k_embed_q4k K={k}", "k_embed_q4k", (1, len(ids)), [(0x20, "Q", k), (0x28, "Q", k // 256 * 144)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(expect=pf([v for t in ids for v in rows[t]]), arg=0x10),
            dict(init=pu(ids), arg=0x18)])


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    p = Pack(sys.argv[1])
    t_embed(p)
    t_gemv_single(p)
    t_gemv_multi(p)
    if "k_gemv_q8_sk" in p.k:
        t_q8_sk(p, 4, 8192, 1, 0)
        t_q8_sk(p, 7, 2048, 2, 1)
        t_q8_sk(p, 33, 4096, 1, 1)
        t_q8_sk(p, 20, 8192, 1, 0)
        t_q8_sk(p, 9, 8192, 2, 1)
    t_swiglu(p)
    t_gemv_bt(p, 3, 3)
    t_gemv_bt(p, 11, 0)
    t_gemv_bt(p, 20, 1)
    t_swiglu_bt(p, 9)
    t_swiglu_bt(p, 15)
    t_gemm(p, 70, 3)
    t_gemm(p, 16, 0)
    t_gemm(p, 40, 4)
    t_rms_swiglu(p)
    t_conv4(p, 1)
    t_conv4(p, 20)
    t_delta(p)
    t_qk(p, True, 4, 2, 256, 64, 2, 5)
    t_qk(p, False, 2, 1, 128, 32, 1, 3)
    t_attn(p, True, 4, 2, 256, 2, 300)
    t_attn(p, False, 2, 2, 128, 1, 2)
    t_gemv_denorm(p)                    # after the cases above: they keep their RNG draws
    t_attn_stripes(p, 4, 2, 500)
    t_attn_merge(p, 3)
    if "k_moe_router_topk_256" in p.k:
        t_router_topk(p)
        t_expert_gu(p, "iq2s")
        t_expert_gu(p, "iq3xxs")
        t_expert_gu(p, "iq2s", 2048)
        t_expert_gu(p, "iq3xxs", 2048)
        t_expert_down(p, "iq3xxs")
        t_expert_down(p, "iq3s")
        t_expert_down(p, "iq3xxs", 512, 8)
        t_expert_down(p, "iq3s", 512, 8)
    if "k_gemv_q4k_1w" in p.k:
        t_kq_1w(p, "q4k", 13, 512, 2, 1)
        t_kq_1w(p, "q5k", 10, 768, 1, 0)
        t_kq_1w(p, "q6k", 9, 512, 2, 1)
        t_kq_1w(p, "q6k", 5, 256, 1, 0)
        t_kq_1w(p, "q5k", 37, 512, 1, 1)
        t_kq_1w(p, "q5k", 70, 512, 2, 0, g=2)
        t_kq_1w(p, "q4k", 50, 256, 1, 1, g=3)
        t_kq_1w(p, "q6k", 70, 512, 1, 0, g=2)
        t_kq_1w(p, "q5k", 19, 2304, 1, 1, g=2)
        t_kq_1w(p, "q4k", 9, 2048, 2, 0)
        t_kq_1w(p, "q6k", 19, 2304, 1, 1, g=2)
        t_kq_1w(p, "q6k", 11, 768, 2, 0)
        t_kq_1w(p, "q6k", 100, 256, 2, 1)
        t_kq_1w(p, "q6k", 13, 4096, 2, 1)
        t_kq_1w(p, "q6k", 6, 8192, 1, 0, g=2)
        t_kq_1w(p, "q6k", 200, 256, 1, 0, g=2)
        t_kq_1w(p, "q5k", 40, 512, 2, 3)
        t_kq_1w(p, "q6k", 70, 256, 2, 2)
        t_kq_1w(p, "q4k", 100, 512, 2, 1)
        t_kq_1w(p, "q5k", 75, 256, 1, 3)
        t_kq_1w(p, "q5k", 140, 512, 1, 0, g=2)
        if "k_gemv_q4k_bt" in p.k:
            t_kq_bt(p, "q4k", 13, 512, 6, 1)
            t_kq_bt(p, "q5k", 21, 2048, 4, 0)
            t_kq_bt(p, "q4k", 9, 3584, 3, 0)
            t_kq_bt(p, "q6k", 40, 4096, 5, 1)
            t_kq_bt(p, "q5k", 30, 256, 9, 1)
            t_kq_bt(p, "q4k", 50, 2048, 5, 1, n=2)
            t_kq_bt(p, "q5k", 70, 512, 8, 0, n=3)
            t_kq_bt(p, "q6k", 21, 2048, 6, 1)
            t_kq_bt(p, "q6k", 300, 256, 5, 0)
            t_kq_bt(p, "q6k", 50, 768, 7, 1, n=2)
            t_kq_bt(p, "q6k", 70, 256, 3, 0, n=1)
            t_kq_bt(p, "q5k", 40, 512, 6, 3)
            t_kq_bt(p, "q4k", 20, 1024, 5, 2, n=1)
            t_kq_bt(p, "q6k", 130, 256, 7, 3)
            t_kq_bt(p, "q5k", 150, 512, 7, 3)
            t_kq_bt(p, "q4k", 140, 256, 5, 1)
            t_kq_bt(p, "q5k", 300, 512, 6, 2, n=2)
        t_kq_gen(p, "q5k", 7, 512, 2)
        t_kq_gen(p, "q4k", 5, 256, 1)
        t_kq_gen(p, "q6k", 6, 512, 1)
        t_kq_gen(p, "bf16", 6, 768, 2)
        t_vec_gate(p, "k_swiglu", 70, 2)
        t_vec_gate(p, "k_shared_gate", 45, 2)
    if "k_hc_norm4" in p.k:
        t_rms_sigmoid(p)
        t_hc(p)
        t_ple(p)
        t_misc_q4(p)
    if "k_moe_router_topk_256" in p.k:          # after the others: their data stays as before
        t_expert_gu(p, "iq3s")
        t_expert_gu(p, "iq3s", 2048)
        t_expert_gu(p, "iq4xs")
        t_expert_gu(p, "iq4xs", 2048)
        t_expert_down(p, "iq2s")
        t_expert_down(p, "iq2s", 512, 8)
        t_expert_down(p, "iq4xs")
        t_expert_down(p, "iq4xs", 512, 8)
        for kind in ("iq2s", "iq3s", "iq4xs"):
            t_expert_gemv(p, kind, 2048)
    if "k_hc_write_norm4" in p.k:               # last: the data of the others stays as before
        t_hc2048(p)
    if "k_gemv_q4k_s" in p.k:
        t_kq_s(p, "q4k", 37, 1024, 2, 3)
        t_kq_s(p, "q4k", 70, 2048, 1, 0)
        t_kq_s(p, "q5k", 9, 4096, 1, 1)
        t_kq_s(p, "q5k", 38, 512, 2, 3)
    if "k_gemv_q4k_w" in p.k:
        t_kq_w(p, "q4k", 37, 4096, 1)
        t_kq_w(p, "q4k", 5, 12288, 2)
        t_kq_w(p, "q5k", 19, 4096, 1)
        t_kq_w(p, "q5k", 3, 8192, 2)
        t_kq_w(p, "q6k", 19, 4096, 1)
        t_kq_w(p, "q6k", 5, 12288, 2)
    if "k_embed_q4k" in p.k:
        t_embed_q4k(p, 4096)
        t_embed_q4k(p, 256)
    if "k_gemv_q8_r2k8" in p.k:
        t_q8_r2k8(p, 98, 8192)
        t_q8_r2k8(p, 66, 4096)
    size = p.write(sys.argv[2])
    print(f"{sys.argv[2]}: {size} bytes, {len(p.cases)} cases")


if __name__ == "__main__":
    main()

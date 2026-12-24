"""Reference of the Pascal kernels: cases with deterministic inputs and the outputs of a
float64 model in plain Python. test_kernels.py runs them on the card."""
import math
import random
import struct

VRAM = 1
CMP_F32, CMP_F16, CMP_U32 = 0, 1 << 4, 2 << 4


class Pack:
    def __init__(self):
        self.k, self.cases, self.rng = {}, [], random.Random(0x6F803)

    def u(self, n, lo=-1.0, hi=1.0):
        return [f32(self.rng.uniform(lo, hi)) for _ in range(n)]

    def case(self, name, kernel, grid, args, bufs, tol=1e-4):
        """args: [(offset, format, value)]; bufs: [dict(init=, expect=, arg=, flags=, size=)]"""
        ka = bytearray(256)
        for off, fmt, val in args:
            struct.pack_into("<" + fmt, ka, off, val)
        self.cases.append((name, self.k[kernel], grid, tol, bytes(ka), bufs))


def kq_block(p, kind):
    r = p.rng
    if kind == "q6k":
        return (bytes(r.randrange(256) for _ in range(192)) + struct.pack("<16b", *[r.randint(-64, 63) for _ in range(16)])
                + struct.pack("<e", r.uniform(1e-4, 4e-4)))
    if kind == "q40":
        return struct.pack("<8e", *[r.uniform(-0.02, 0.02) for _ in range(8)]) + bytes(r.randrange(256) for _ in range(128))
    return struct.pack("<ee", r.uniform(1e-4, 5e-4), r.uniform(1e-4, 5e-4)) + bytes(r.randrange(256) for _ in range(140))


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


def gemv_ref(w, x):
    return [sum(a * b for a, b in zip(r, x)) for r in w]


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


def result(vals, hold, arg):
    """What a kernel computes beside a state; hold = 2 leaves it alone."""
    return dict(init=pf([7.0] * len(vals)), expect=pf([7.0] * len(vals)), arg=arg) if hold == 2 else dict(expect=pf(vals), arg=arg)


def t_conv4(p, t, hold=0):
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
    p.case(f"k_conv4_l2_fused T={t} hold={hold}", "k_conv4_l2_fused", (cw // 128, 1),
           [(0x30, "I", cw), (0x34, "I", kw), (0x38, "I", vw), (0x3c, "I", hkey),
            (0x40, "I", t), (0x44, "f", eps), (0x48, "I", hold)],
           [dict(init=pf(x), arg=0x0), dict(init=pf(taps), arg=0x8),
            dict(init=pf(hist), expect=pf(hist if hold == 1 else nh), arg=0x10), result(sq, hold, 0x18),
            result(sk, hold, 0x20), result(sv, hold, 0x28)])


def t_delta(p, hold=0):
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
    p.case(f"k_delta128_fast hold={hold}", "k_delta128_fast", (vw // 4, 1),
           [(0x48, "I", hk), (0x4c, "I", hv), (0x50, "I", vw), (0x54, "I", t), (0x58, "I", hold)],
           [dict(init=pf(q), arg=0x0), dict(init=pf(k), arg=0x8), dict(init=pf(v), arg=0x10),
            dict(init=pf(a), arg=0x18), dict(init=pf(bb), arg=0x20),
            dict(init=pf(acoef), arg=0x28), dict(init=pf(dt), arg=0x30),
            dict(init=pf(st), expect=pf(st if hold == 1 else nst), arg=0x38), result(out, hold, 0x40)],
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


def attn_ref(p, half, nhead, nkv, hd, t, start, size=0.5):
    """-> the inputs and the output of attention as buffers without their places; size = of the queries"""
    gqa = (nhead // nkv).bit_length() - 1
    seq = start + t
    kvw = nkv * hd
    scale = 1.0 / math.sqrt(hd)
    conv = f16 if half else (lambda v: v)
    kc = [conv(v) for v in p.u(seq * kvw)]
    vc = [conv(v) for v in p.u(seq * kvw)]
    sq = p.u(t * nhead * hd, -size, size)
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
    return (dict(init=pf(sq)), dict(init=pc(kc), flags=VRAM), dict(init=pc(vc), flags=VRAM), dict(init=pf(sqkv)),
            dict(expect=pf(out)), dict(init=pu([0, start, 0, 0])))


def t_attn(p, half, nhead, nkv, hd, t, start):
    bufs = attn_ref(p, half, nhead, nkv, hd, t, start)
    name = f"k_attn_gate_{hd}" + ("_half" if half else "")
    p.case(f"{name} pos={start}", name, (nhead, t),
           [(0x30, "I", nhead), (0x34, "I", nkv), (0x38, "I", (nhead // nkv).bit_length() - 1), (0x3c, "f", 1 / math.sqrt(hd))],
           [dict(b, arg=8 * i) for i, b in enumerate(bufs)])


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


def deq_q40(b):
    """Eight Q4_0 blocks as draft.inc packs them."""
    d, qs, out = struct.unpack_from("<8e", b, 0), b[16:144], []
    for i in range(4):
        out += [d[2 * i] * ((qs[32 * i + l] & 15) - 8) for l in range(32)]
        out += [d[2 * i + 1] * ((qs[32 * i + l] >> 4) - 8) for l in range(32)]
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


def t_embed_q4k(p, k):
    ids = [3, 0, 2]
    raw, rows = kq_rows(p, "q4k", 4, k)
    p.case(f"k_embed_q4k K={k}", "k_embed_q4k", (1, len(ids)), [(0x20, "Q", k), (0x28, "Q", k // 256 * 144)],
           [dict(init=raw, arg=0x0, flags=VRAM), dict(expect=pf([v for t in ids for v in rows[t]]), arg=0x10),
            dict(init=pu(ids), arg=0x18)])


KQ = {"q4k": (144, deq_q4_k), "q6k": (210, deq_q6_k), "q40": (144, deq_q40)}


def t_gemv(p, kind, m, k, nb, flags, form="1w"):
    raw, w = kq_rows(p, kind, m, k)
    x, y0, sc = p.u(nb * k), p.u(nb * m), p.u(nb, -3, 3)
    exp = []
    for b in range(nb):
        dots = gemv_ref(w, x[b * k:(b + 1) * k])
        exp += [dots[r] * (sigmoid(sc[b]) if flags & 2 else 1.0) + (y0[b * m + r] if flags & 1 else 0.0) for r in range(m)]
    name = f"k_gemv_{kind}_{form}"
    rows, tokens = {"1w": (16, 1), "b2": (16, 2), "bt": (8, 4)}[form]
    grid = ((m + rows - 1) // rows, (nb + tokens - 1) // tokens)
    p.case(f"{name} {m}x{k} T={nb} f={flags}", name, grid,
           [(0x18, "I", m), (0x1c, "I", k), (0x20, "I", k // 256 * KQ[kind][0]), (0x24, "I", flags), (0xf8, "I", nb)],
           [dict(init=raw, arg=0x0), dict(init=pf(x), arg=0x8), dict(init=pf(y0), expect=pf(exp), arg=0x10),
            dict(init=pf(sc), arg=0x30)], tol=2e-4)

// Kernels of the Qwen3.5 / Qwen3.5-MoE engine for Pascal (sm_61): Q4_K, Q6_K and F32.
// tools/cu2inc.py turns this file into kernels.inc; the engine needs only that.
//
// Every kernel takes one struct, at c[0x0][0x140]. All arrays are row major, T is the
// number of tokens. The block size is in __launch_bounds__, the grid in the comment.
//
// K-quant weights become floats without I2F, which runs at a quarter of the speed of
// logic and FMA: the bits of q go into the mantissa of 1.0, which gives 1 + q/2^n exactly.
// x is scaled by 2^n beforehand and the surplus is taken off with a sum of x. Two weights
// share one shift, so run a sits lower in the mantissa than run b.
#include <cuda_runtime.h>

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define KERNEL(name, threads, args) extern "C" __global__ __launch_bounds__(threads) void name(const args a)
// The same with room for at least so many blocks on an SM, which limits the registers. Measured:
// with 2 the products get 128; with fewer their loads wait for each other.
#define KERNEL_MIN(name, threads, blocks, args) extern "C" __global__ __launch_bounds__(threads, blocks) void name(const args a)
#define LANE (threadIdx.x & 31)
#define WARP (threadIdx.x >> 5)
#define UNROLL _Pragma("unroll")

__device__ __forceinline__ float half_to_float(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ float4 halves(uint2 p) { return make_float4(half_to_float((u16)p.x), half_to_float((u16)(p.x >> 16)), half_to_float((u16)p.y), half_to_float((u16)(p.y >> 16))); }
__device__ __forceinline__ u16 float_to_half(float f) { u16 h; asm("cvt.f16.rn.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
// Loads from global memory. A pointer that was itself loaded, such as that of an expert, is a
// generic one to nvcc: each load through it then costs a range check of 13 cycles.
__device__ __forceinline__ uint4 load_16(const u8 *p) { uint4 v; asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ u32 load_4(const u8 *p) { u32 v; asm("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ u16 load_2(const u8 *p) { u16 v; asm("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p)); return v; }
__device__ __forceinline__ float load_s8(const u8 *p) { short v; asm("ld.global.s8 %0, [%1];" : "=h"(v) : "l"(p)); return (float)v; }
__device__ __forceinline__ float byte_to_float(u32 v) { float f; asm("cvt.rn.f32.u8 %0, %1;" : "=f"(f) : "r"(v)); return f; }     // the low 8 bits
__device__ __forceinline__ float exp2_approx(float v) { float f; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(f) : "f"(v)); return f; }
__device__ __forceinline__ float sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float silu(float v) { return v * sigmoid(v); }
__device__ __forceinline__ float warp_sum(float v)
{
    UNROLL for (int b = 16; b; b >>= 1) v += __shfl_xor_sync(~0u, v, b);
    return v;
}
// Sum over a block of up to 8 warps. s has one float per warp.
__device__ __forceinline__ float block_sum(float v, float *s, int warps)
{
    v = warp_sum(v);
    if (LANE == 0) s[WARP] = v;
    __syncthreads();
    v = 0;
    UNROLL for (int i = 0; i < warps; i++) v += s[i];
    __syncthreads();
    return v;
}

// ---------------------------------------------------------------- K-quant products
// One warp takes one block of 256 weights, a lane eight of them: two runs of four
// (a and b) that differ in scale.
struct X8 { float4 a, b; float ca, cb, sa, sb; };       // scaled x, start of the sums, plain sums

template <class Q> __device__ __forceinline__ X8 load_x8(const float *x, float scale)
{
    const float4 a = *(const float4 *)(x + Q::at_a()), b = *(const float4 *)(x + Q::at_b());
    const float fa = Q::XA * scale, fb = Q::XB * scale;
    X8 v;
    v.sa = (a.x + a.y + a.z + a.w) * scale;
    v.sb = (b.x + b.y + b.z + b.w) * scale;
    v.ca = -Q::CA * v.sa;
    v.cb = -Q::CB * v.sb;
    v.a = make_float4(a.x * fa, a.y * fa, a.z * fa, a.w * fa);
    v.b = make_float4(b.x * fb, b.y * fb, b.z * fb, b.w * fb);
    return v;
}

// A constant in a register: LOP3 can then mask and merge in one instruction.
__device__ __forceinline__ u32 in_reg(u32 v) { u32 r; asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(v)); return r; }
__device__ __forceinline__ u32 and_or(u32 a, u32 b, u32 c) { u32 r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ u32 select(u32 mask, u32 a, u32 b) { u32 r; asm("lop3.b32 %0, %1, %2, %3, 0xE2;" : "=r"(r) : "r"(a), "r"(mask), "r"(b)); return r; }

struct Q4K {
    static const int BYTES = 144, ALSO_K = 512, WIDE_K = 0;     // widths that are worth code of their own
    static constexpr float XA = 256, XB = 16, CA = 256, CB = 16;
    static __device__ __forceinline__ int at_a() { return 64 * (LANE >> 3) + 4 * (LANE & 7); }
    static __device__ __forceinline__ int at_b() { return at_a() + 32; }
    struct W { float4 a, b; float d, dmin, sa, sb, ma, mb; };
    u32 one, na, nb, m6, m4, sh, sh6;
    __device__ __forceinline__ Q4K()
    {
        const u32 pair = LANE >> 3;
        one = in_reg(0x3f800000u); na = in_reg(0x78000u); nb = in_reg(0x780000u);
        // Scales 0-3 are the low 6 bits of a byte; 4-7 have their low 4 bits in s[8..11]
        // and the high 2 on top of scales 0-3.
        m6 = pair < 2 ? 0x3f3fu : 0x3030u;
        m4 = pair < 2 ? 0 : 0x0f0fu;
        sh = 16 * (pair & 1);
        sh6 = sh + (pair < 2 ? 0 : 2);
    }
    // What a lane reads of the block at p. The same block of another row is `o` bytes further on:
    // a constant, which costs nothing in the address of a load.
    struct At { const u8 *head, *q; };
    __device__ __forceinline__ At at(const u8 *p) const { At a; a.head = p; a.q = p + 16 + 4 * LANE; return a; }
    __device__ __forceinline__ W load(const At &p, int o) const { return unpack(load_16(p.head + o), load_4(p.q + o)); }
    __device__ __forceinline__ W load(const u8 *p) const { return load(at(p), 0); }
    struct Raw { uint4 h; u32 q; };         // the two halves of load
    __device__ __forceinline__ Raw raw(const At &p, int o) const { Raw r; r.q = load_4(p.q + o); r.h = load_16(p.head + o); return r; }
    __device__ __forceinline__ W unpack(const Raw &r) const { return unpack(r.h, r.q); }
    __device__ __forceinline__ W unpack(uint4 h, u32 q) const
    {
        const u32 sc = and_or(h.y >> sh6, m6, (h.w >> sh) & m4);
        const u32 mn = and_or(h.z >> sh6, m6, (h.w >> (sh + 4)) & m4);
        const u32 q0 = q << 15, q1 = q << 7, q2 = q >> 1, q3 = q >> 9;
        W w;
        w.d = half_to_float((u16)h.x);
        w.dmin = half_to_float((u16)(h.x >> 16));
        w.sa = byte_to_float(sc); w.sb = byte_to_float(sc >> 8);
        w.ma = byte_to_float(mn); w.mb = byte_to_float(mn >> 8);
        w.a = make_float4(__uint_as_float(and_or(q0, na, one)), __uint_as_float(and_or(q1, na, one)),
                          __uint_as_float(and_or(q2, na, one)), __uint_as_float(and_or(q3, na, one)));
        w.b = make_float4(__uint_as_float(and_or(q0, nb, one)), __uint_as_float(and_or(q1, nb, one)),
                          __uint_as_float(and_or(q2, nb, one)), __uint_as_float(and_or(q3, nb, one)));
        return w;
    }
    static __device__ __forceinline__ float dot(const W &w, const X8 &x, float acc)
    {
        const float a = fmaf(w.a.w, x.a.w, fmaf(w.a.z, x.a.z, fmaf(w.a.y, x.a.y, fmaf(w.a.x, x.a.x, x.ca))));
        const float b = fmaf(w.b.w, x.b.w, fmaf(w.b.z, x.b.z, fmaf(w.b.y, x.b.y, fmaf(w.b.x, x.b.x, x.cb))));
        acc = fmaf(w.d, fmaf(w.sa, a, w.sb * b), acc);
        return fmaf(-w.dmin, fmaf(w.ma, x.sa, w.mb * x.sb), acc);
    }
};

// Q4_0: a scale and 32 signed weights. draft.inc packs eight such blocks like one of Q4_K: the
// eight scales (f16), then the weights in the order of Q4_K. So the nibbles are read as there,
// and taking 8 from each only changes the surplus.
struct Q40 {
    static const int BYTES = 144, ALSO_K = 6144, WIDE_K = 16384;    // 8 taps of 2048
    static constexpr float XA = 256, XB = 16, CA = 256 + 8, CB = 16 + 8;
    static __device__ __forceinline__ int at_a() { return Q4K::at_a(); }
    static __device__ __forceinline__ int at_b() { return Q4K::at_b(); }
    struct W { float4 a, b; float sa, sb; };
    u32 one, na, nb;
    __device__ __forceinline__ Q40() { one = in_reg(0x3f800000u); na = in_reg(0x78000u); nb = in_reg(0x780000u); }
    struct At { const u8 *head, *q; };
    __device__ __forceinline__ At at(const u8 *p) const { At a; a.head = p + 4 * (LANE >> 3); a.q = p + 16 + 4 * LANE; return a; }
    struct Raw { u32 h, q; };
    __device__ __forceinline__ Raw raw(const At &p, int o) const { Raw r; r.h = load_4(p.head + o); r.q = load_4(p.q + o); return r; }
    __device__ __forceinline__ W unpack(const Raw &r) const
    {
        const u32 q0 = r.q << 15, q1 = r.q << 7, q2 = r.q >> 1, q3 = r.q >> 9;
        W w;
        w.sa = half_to_float((u16)r.h); w.sb = half_to_float((u16)(r.h >> 16));
        w.a = make_float4(__uint_as_float(and_or(q0, na, one)), __uint_as_float(and_or(q1, na, one)),
                          __uint_as_float(and_or(q2, na, one)), __uint_as_float(and_or(q3, na, one)));
        w.b = make_float4(__uint_as_float(and_or(q0, nb, one)), __uint_as_float(and_or(q1, nb, one)),
                          __uint_as_float(and_or(q2, nb, one)), __uint_as_float(and_or(q3, nb, one)));
        return w;
    }
    static __device__ __forceinline__ float dot(const W &w, const X8 &x, float acc)
    {
        const float a = fmaf(w.a.w, x.a.w, fmaf(w.a.z, x.a.z, fmaf(w.a.y, x.a.y, fmaf(w.a.x, x.a.x, x.ca))));
        const float b = fmaf(w.b.w, x.b.w, fmaf(w.b.z, x.b.z, fmaf(w.b.y, x.b.y, fmaf(w.b.x, x.b.x, x.cb))));
        return fmaf(w.sa, a, fmaf(w.sb, b, acc));
    }
};

struct Q6K {
    static const int BYTES = 210, ALSO_K = 512, WIDE_K = 0;
    static constexpr float XA = 1024, XB = 64, CA = 1024 + 32, CB = 64 + 32;
    static __device__ __forceinline__ int at_a() { return 128 * (LANE >> 4) + 32 * ((LANE >> 3) & 1) + 4 * (LANE & 7); }
    static __device__ __forceinline__ int at_b() { return at_a() + 64; }
    struct W { float4 a, b; float d, sa, sb; };
    u32 one, la, lb, sa, sb, quarter;
    int at_h, at_s;
    __device__ __forceinline__ Q6K()
    {
        const int half = LANE >> 4, e = LANE & 7;
        one = in_reg(0x3f800000u);
        la = in_reg(0x1e000u); sa = in_reg(0x7e000u);
        lb = in_reg(0x1e0000u); sb = in_reg(0x7e0000u);
        quarter = 2 * ((LANE >> 3) & 1);
        at_h = 128 + 32 * half + 4 * e;
        at_s = 192 + 8 * half + quarter + (e >> 2);
    }
    __device__ __forceinline__ float six(u32 l, u32 h, u32 low, u32 all) const { return __uint_as_float(and_or(select(low, l, h), all, one)); }
    // As in Q4K. A block starts on an even address, not always on a multiple of 4: words are
    // shifted by `shift` bits. `o` is a multiple of 4, so all rows share that shift.
    struct At { const u8 *d, *l, *h, *s; u32 shift; };
    __device__ __forceinline__ At at(const u8 *p) const
    {
        At a;
        a.d = p + 208;
        a.l = (const u8 *)((u64)(p + 4 * LANE) & ~3ull);
        a.h = (const u8 *)((u64)(p + at_h) & ~3ull);
        a.s = p + at_s;
        a.shift = ((u32)(u64)p & 2) * 8;
        return a;
    }
    __device__ __forceinline__ W load(const u8 *p) const { return load(at(p), 0); }
    struct Raw { u32 l0, l1, h0, h1; float sa, sb; u32 shift; u16 d; };
    __device__ __forceinline__ Raw raw(const At &p, int o) const
    {
        Raw r;
        r.l0 = load_4(p.l + o); r.l1 = load_4(p.l + o + 4); r.h0 = load_4(p.h + o); r.h1 = load_4(p.h + o + 4);
        r.d = load_2(p.d + o); r.sa = load_s8(p.s + o); r.sb = load_s8(p.s + o + 4); r.shift = p.shift;
        return r;
    }
    __device__ __forceinline__ W load(const At &p, int o) const { return unpack(raw(p, o)); }
    __device__ __forceinline__ W unpack(const Raw &r) const
    {
        const u32 l = __funnelshift_rc(r.l0, r.l1, r.shift);
        const u32 h = __funnelshift_rc(r.h0, r.h1, r.shift) >> quarter;
        const u32 l0 = l << 13, l1 = l << 5, l2 = l >> 3, l3 = l >> 11, h0 = h << 17, h1 = h << 9, h2 = h << 1, h3 = h >> 7;
        W w;
        w.d = half_to_float(r.d);
        w.sa = r.sa; w.sb = r.sb;
        w.a = make_float4(six(l0, h0, la, sa), six(l1, h1, la, sa), six(l2, h2, la, sa), six(l3, h3, la, sa));
        w.b = make_float4(six(l0, h0, lb, sb), six(l1, h1, lb, sb), six(l2, h2, lb, sb), six(l3, h3, lb, sb));
        return w;
    }
    static __device__ __forceinline__ float dot(const W &w, const X8 &x, float acc)
    {
        const float a = fmaf(w.a.w, x.a.w, fmaf(w.a.z, x.a.z, fmaf(w.a.y, x.a.y, fmaf(w.a.x, x.a.x, x.ca))));
        const float b = fmaf(w.b.w, x.b.w, fmaf(w.b.z, x.b.z, fmaf(w.b.y, x.b.y, fmaf(w.b.x, x.b.x, x.cb))));
        return fmaf(w.d, fmaf(w.sa, a, w.sb * b), acc);
    }
};

// Address of row r of the group at p; rows past the last are the last again.
__device__ __forceinline__ const u8 *row_at(const u8 *p, u32 r, u32 r0, u32 rows, u32 row)
{
    return p + (u64)(r0 + r < rows ? r : rows - 1 - r0) * row;
}

// acc[STEP * r] += row r of the group at p times v, for 16 rows. ROW is the row size when it is
// known at build time, a multiple of 4: no address arithmetic then.
template <class Q, int ROW, int STEP> __device__ __forceinline__ void add_16(const Q &q, const u8 *p, const X8 &v, u32 r0, u32 rows, u32 row, float *acc)
{
    const typename Q::At at = q.at(p);
    UNROLL for (int r = 0; r < 16; r++) {
        const typename Q::W w = ROW ? q.load(at, r * ROW) : q.load(row_at(p, r, r0, rows, row));
        acc[STEP * r] = Q::dot(w, v, acc[STEP * r]);
    }
}

// Sums v[0..N-1] over the 256 threads; afterwards thread i < N holds sum i.
// The lanes halve the list at each step, so N values cost about N shuffles.
template <int N> __device__ __forceinline__ float reduce_rows(float *v, float *s)
{
    int bit = 16;
    if (N == 32) {
        UNROLL for (int i = 0; i < 16; i++) { const bool up = LANE & 16; const float keep = up ? v[i + 16] : v[i], send = up ? v[i] : v[i + 16]; v[i] = keep + __shfl_xor_sync(~0u, send, 16); }
        bit = 8;
    }
    UNROLL for (int i = 0; i < 8; i++) { const bool up = LANE & bit; const float keep = up ? v[i + 8] : v[i], send = up ? v[i] : v[i + 8]; v[i] = keep + __shfl_xor_sync(~0u, send, bit); }
    bit >>= 1;
    UNROLL for (int i = 0; i < 4; i++) { const bool up = LANE & bit; const float keep = up ? v[i + 4] : v[i], send = up ? v[i] : v[i + 4]; v[i] = keep + __shfl_xor_sync(~0u, send, bit); }
    bit >>= 1;
    UNROLL for (int i = 0; i < 2; i++) { const bool up = LANE & bit; const float keep = up ? v[i + 2] : v[i], send = up ? v[i] : v[i + 2]; v[i] = keep + __shfl_xor_sync(~0u, send, bit); }
    bit >>= 1;
    { const bool up = LANE & bit; const float keep = up ? v[1] : v[0], send = up ? v[0] : v[1]; v[0] = keep + __shfl_xor_sync(~0u, send, bit); }
    if (N == 16) v[0] += __shfl_xor_sync(~0u, v[0], 1);
    if (N == 32) s[WARP * N + LANE] = v[0];
    else if (!(LANE & 1)) s[WARP * N + (LANE >> 1)] = v[0];
    __syncthreads();
    float r = 0;
    if (threadIdx.x < N) UNROLL for (int i = 0; i < 8; i++) r += s[i * N + threadIdx.x];
    return r;
}

struct GemvArgs {
    const u8 *w;            // 00 [M, K]
    const float *x;         // 08 [T, K]
    float *y;               // 10 [T, M]
    u32 m, k, row, flags;   // 18, 1c, 20, 24: 1 = add to y, 2 = times sigmoid(scale[t])
    u32 unused[2];          // 28
    const float *scale;     // 30 [T]
};

// Grid (ceil(M/16), T).
template <class Q, int ROW> __device__ __forceinline__ void gemv_sum(const GemvArgs &a, float *acc)
{
    const Q q;
    const u32 r0 = blockIdx.x * 16;
    const float *x = a.x + (u64)blockIdx.y * a.k;
    for (u32 b = WARP; b < a.k / 256; b += 8) {
        const X8 v = load_x8<Q>(x + 256 * b, 1.0f);
        const u8 *p = a.w + (u64)r0 * a.row + b * Q::BYTES;
        add_16<Q, ROW, 1>(q, p, v, r0, a.m, a.row, acc);
    }
}
template <class Q> __device__ __forceinline__ void gemv(const GemvArgs &a)
{
    __shared__ float s[8 * 16];
    const u32 r = blockIdx.x * 16 + threadIdx.x, t = blockIdx.y;
    float acc[16];
    UNROLL for (int i = 0; i < 16; i++) acc[i] = 0;
    if (a.k == 2048 && !(a.m & 15)) gemv_sum<Q, 8 * Q::BYTES>(a, acc);
    else if (a.k == 4096 && !(a.m & 15)) gemv_sum<Q, 16 * Q::BYTES>(a, acc);
    else if (a.k == 512 && !(a.m & 15)) gemv_sum<Q, 2 * Q::BYTES>(a, acc);
    else gemv_sum<Q, 0>(a, acc);
    float v = reduce_rows<16>(acc, s);
    if (threadIdx.x < 16 && r < a.m) {
        float *y = a.y + (u64)t * a.m + r;
        if (a.flags & 2) v *= sigmoid(a.scale[t]);
        if (a.flags & 1) v += *y;
        *y = v;
    }
}
KERNEL_MIN(k_gemv_q4k_1w, 256, 2, GemvArgs) { gemv<Q4K>(a); }
KERNEL_MIN(k_gemv_q6k_1w, 256, 2, GemvArgs) { gemv<Q6K>(a); }

struct GemvBtArgs { GemvArgs g; u32 unused[48]; u32 t; };       // T at f8

// acc[T * r + t] += row r of the group times token t, for R rows of ROW bytes and T tokens.
template <class Q, int R, int T, int ROW> __device__ __forceinline__ void add_rows(const GemvBtArgs &b4, float *acc)
{
    const GemvArgs &a = b4.g;
    const Q q;
    const u32 t0 = blockIdx.y * T;
    const u8 *p = a.w + (u64)blockIdx.x * R * ROW + WARP * Q::BYTES;
    const float *x[T];
    UNROLL for (int t = 0; t < T; t++) x[t] = a.x + (u64)(t0 + t < b4.t ? t0 + t : t0) * a.k + 256 * WARP;
    for (u32 b = WARP; b < a.k / 256; b += 8, p += 8 * Q::BYTES) {
        X8 v[T];
        UNROLL for (int t = 0; t < T; t++) { v[t] = load_x8<Q>(x[t], 1.0f); x[t] += 2048; }
        const typename Q::At at = q.at(p);
        UNROLL for (int r = 0; r < R; r += 2) {     // two rows are on their way at the same time
            const typename Q::Raw raw0 = q.raw(at, r * ROW), raw1 = q.raw(at, (r + 1) * ROW);
            const typename Q::W w0 = q.unpack(raw0);
            UNROLL for (int t = 0; t < T; t++) acc[T * r + t] = Q::dot(w0, v[t], acc[T * r + t]);
            const typename Q::W w1 = q.unpack(raw1);
            UNROLL for (int t = 0; t < T; t++) acc[T * r + T + t] = Q::dot(w1, v[t], acc[T * r + T + t]);
        }
    }
}
// The same for any shape, with few registers: a row and a token at a time.
template <class Q, int R, int T> __device__ __forceinline__ void add_rows_any(const GemvBtArgs &b4, float *acc)
{
    const GemvArgs &a = b4.g;
    const Q q;
    for (u32 i = 0; i < R * T; i++) {
        const u32 r = blockIdx.x * R + i / T, t = blockIdx.y * T + i % T;
        float sum = 0;
        if (r < a.m && t < b4.t) for (u32 b = WARP; b < a.k / 256; b += 8)
            sum = Q::dot(q.unpack(q.raw(q.at(a.w + (u64)r * a.row + b * Q::BYTES), 0)), load_x8<Q>(a.x + (u64)t * a.k + 256 * b, 1.0f), sum);
        UNROLL for (int j = 0; j < R * T; j++) if (i == j) acc[j] = sum;
    }
}
// T tokens per block, so that a weight is read once for all of them; R * T = 32.
// Grid (ceil(M/R), ceil(tokens/T)).
template <class Q, int R, int T> __device__ __forceinline__ void gemv_bt(const GemvBtArgs &b4)
{
    __shared__ float s[8 * 32];
    const GemvArgs &a = b4.g;
    float acc[32];
    UNROLL for (int i = 0; i < 32; i++) acc[i] = 0;
    const bool whole = !(a.m % R);
    if (a.k == 2048 && whole) add_rows<Q, R, T, 8 * Q::BYTES>(b4, acc);
    else if (a.k == 4096 && whole) add_rows<Q, R, T, 16 * Q::BYTES>(b4, acc);
    else if (a.k == Q::ALSO_K && whole) add_rows<Q, R, T, Q::ALSO_K / 256 * Q::BYTES>(b4, acc);
    else if (Q::WIDE_K && a.k == Q::WIDE_K && whole) add_rows<Q, R, T, Q::WIDE_K / 256 * Q::BYTES>(b4, acc);
    else add_rows_any<Q, R, T>(b4, acc);
    float v = reduce_rows<32>(acc, s);
    const u32 r = blockIdx.x * R + threadIdx.x / T, t = blockIdx.y * T + threadIdx.x % T;
    if (threadIdx.x < 32 && r < a.m && t < b4.t) {
        float *y = a.y + (u64)t * a.m + r;
        if (a.flags & 2) v *= sigmoid(a.scale[t]);
        if (a.flags & 1) v += *y;
        *y = v;
    }
}
KERNEL_MIN(k_gemv_q4k_b2, 256, 2, GemvBtArgs) { gemv_bt<Q4K, 16, 2>(a); }
KERNEL_MIN(k_gemv_q6k_b2, 256, 2, GemvBtArgs) { gemv_bt<Q6K, 16, 2>(a); }
KERNEL_MIN(k_gemv_q4k_bt, 256, 2, GemvBtArgs) { gemv_bt<Q4K, 8, 4>(a); }
KERNEL_MIN(k_gemv_q6k_bt, 256, 2, GemvBtArgs) { gemv_bt<Q6K, 8, 4>(a); }
KERNEL_MIN(k_gemv_q40_bt, 256, 2, GemvBtArgs) { gemv_bt<Q40, 8, 4>(a); }

// f16 weights; flags as above are not supported. Grid (M, ceil(T/4)): one row and four tokens per block.
KERNEL(k_gemv_f16, 128, GemvBtArgs)
{
    __shared__ float s[4 * 4];
    const u32 r = blockIdx.x, t0 = blockIdx.y * 4;
    const u8 *w = a.g.w + (u64)r * a.g.row;
    float v[4] = { 0, 0, 0, 0 };
    const float *x[4];
    UNROLL for (u32 t = 0; t < 4; t++) x[t] = a.g.x + (u64)(t0 + t < a.t ? t0 + t : t0) * a.g.k;
    for (u32 k = threadIdx.x * 4; k < a.g.k; k += 512) {
        const float4 p = halves(*(const uint2 *)(w + 2 * k));
        UNROLL for (int t = 0; t < 4; t++) {
            const float4 q = *(const float4 *)(x[t] + k);
            v[t] += p.x * q.x + p.y * q.y + p.z * q.z + p.w * q.w;
        }
    }
    UNROLL for (int t = 0; t < 4; t++) { v[t] = warp_sum(v[t]); if (LANE == 0) s[4 * WARP + t] = v[t]; }
    __syncthreads();
    const u32 t = threadIdx.x;
    if (t < 4 && t0 + t < a.t) a.g.y[(u64)(t0 + t) * a.g.m + r] = s[t] + s[4 + t] + s[8 + t] + s[12 + t];
}

struct GemvF32Args {
    const float *w0, *x;    // 00 [M0, K], 08 [T, K]
    float *y0;              // 10 [T, M0]
    u32 m0, k, row, unused; // 18, 1c, 20
    const float *w1;        // 28 [K] or 0
    float *y1;              // 30 [T]
};
// Grid (M0 + (w1 != 0), T): one row per block.
KERNEL(k_gemv_f32_4w, 128, GemvF32Args)
{
    __shared__ float s[4];
    const u32 r = blockIdx.x, t = blockIdx.y;
    const float *w = r < a.m0 ? (const float *)((const u8 *)a.w0 + (u64)r * a.row) : a.w1;
    const float *x = a.x + (u64)t * a.k;
    float v = 0;
    for (u32 k = threadIdx.x * 4; k < a.k; k += 512) {
        const float4 p = *(const float4 *)(w + k), q = *(const float4 *)(x + k);
        v += p.x * q.x + p.y * q.y + p.z * q.z + p.w * q.w;
    }
    v = block_sum(v, s, 4);
    if (threadIdx.x == 0) *(r < a.m0 ? a.y0 + (u64)t * a.m0 + r : a.y1 + t) = v;
}

// ---------------------------------------------------------------- experts
// table[e] is the address of expert e of this layer in video memory: gate, up and down
// one after another. 0 = not there: the CPU computes that expert, these kernels skip it.
struct GateUpArgs {
    const u64 *table;       // 00 [experts]
    const float *x;         // 08 [T, K]
    float *y;               // 10 [T, topk, N]
    const u32 *ids;         // 18 [T, topk]
    u32 n, k, row, topk;    // 20, 24, 28, 2c
    u32 up;                 // 30 offset of up in an expert
};
template <int ROW> __device__ __forceinline__ void gate_up_sum(const GateUpArgs &a, const u8 *e, float *acc)
{
    const Q4K q;
    const u32 r0 = blockIdx.x * 16;
    for (u32 b = WARP; b < a.k / 256; b += 8) {
        const X8 v = load_x8<Q4K>(a.x + (u64)blockIdx.z * a.k + 256 * b, 1.0f);
        const u8 *g = e + r0 * a.row + b * Q4K::BYTES, *u = g + a.up;
        add_16<Q4K, ROW, 2>(q, g, v, r0, a.n, a.row, acc);
        add_16<Q4K, ROW, 2>(q, u, v, r0, a.n, a.row, acc + 1);
    }
}
// y = silu(gate . x) * (up . x). Grid (ceil(N/16), topk, T).
KERNEL_MIN(k_moe_gate_up_q4k, 256, 2, GateUpArgs)
{
    __shared__ float s[8 * 32];
    const u32 z = blockIdx.y, t = blockIdx.z;
    const u8 *e = (const u8 *)a.table[a.ids[t * a.topk + z]];
    if (!e) return;
    float acc[32];
    UNROLL for (int i = 0; i < 32; i++) acc[i] = 0;
    if (a.k == 2048 && !(a.n & 15)) gate_up_sum<8 * Q4K::BYTES>(a, e, acc);
    else gate_up_sum<0>(a, e, acc);
    const float v = reduce_rows<32>(acc, s);
    if (threadIdx.x < 32) {
        // Lane 2r has gate, lane 2r + 1 up.
        const float up = __shfl_xor_sync(~0u, v, 1);
        const u32 r = blockIdx.x * 16 + (threadIdx.x >> 1);
        if (!(threadIdx.x & 1) && r < a.n) a.y[((u64)t * a.topk + z) * a.n + r] = silu(v) * up;
    }
}

struct DownArgs {
    const u64 *table;       // 00 [experts]
    const float *x;         // 08 [T, topk, K]
    float *y;               // 10 [T, N]
    const u32 *ids;         // 18 [T, topk]
    const float *prob;      // 20 [T, topk]
    u32 n, k, row, topk;    // 28, 2c, 30, 34: topk <= 8
    u32 flags, down;        // 38: 1 = add to y; 3c offset of down in an expert
};
template <class Q, int ROW> __device__ __forceinline__ void down_sum(const DownArgs &a, const u8 *e, u32 at, float *acc)
{
    const Q q;
    const u32 r0 = blockIdx.x * 16;
    for (u32 b = 0; b < a.k / 256; b++) {
        const X8 v = load_x8<Q>(a.x + (u64)at * a.k + 256 * b, a.prob[at]);
        const u8 *p = e + a.down + r0 * a.row + b * Q::BYTES;
        add_16<Q, ROW, 1>(q, p, v, r0, a.n, a.row, acc);
    }
}
// y (+)= sum of prob[z] * (down[z] . x[z]), a warp per expert. Grid (ceil(N/16), T).
template <class Q> __device__ __forceinline__ void moe_down(const DownArgs &a)
{
    __shared__ float s[8 * 16];
    const u32 r = blockIdx.x * 16 + threadIdx.x, t = blockIdx.y, z = WARP, at = t * a.topk + z;
    float acc[16];
    UNROLL for (int i = 0; i < 16; i++) acc[i] = 0;
    const u8 *e = z < a.topk ? (const u8 *)a.table[a.ids[at]] : 0;
    if (e) {
        if (a.k == 512 && !(a.n & 15)) down_sum<Q, 2 * Q::BYTES>(a, e, at, acc);
        else down_sum<Q, 0>(a, e, at, acc);
    }
    const float v = reduce_rows<16>(acc, s);
    if (threadIdx.x < 16 && r < a.n) {
        float *y = a.y + (u64)t * a.n + r;
        *y = a.flags & 1 ? *y + v : v;
    }
}
KERNEL_MIN(k_moe_down_q4k, 256, 2, DownArgs) { moe_down<Q4K>(a); }
KERNEL_MIN(k_moe_down_q6k, 256, 2, DownArgs) { moe_down<Q6K>(a); }

struct RouterArgs {
    const float *logits;    // 00 [T, experts]
    u32 *ids;               // 08 [T, topk]
    float *prob;            // 10 [T, topk]
    u32 experts, topk;      // 18 <= 256, 1c <= 16
    float scale;            // 20
};
// The topk largest, falling, ties by the lowest id; softmax over the chosen ones. Grid (T).
KERNEL(k_moe_router_topk_256, 256, RouterArgs)
{
    __shared__ float v[256];
    __shared__ u32 id[16];
    const u32 i = threadIdx.x, t = blockIdx.x;
    const float mine = i < a.experts ? a.logits[t * a.experts + i] : 0;
    v[i] = mine;
    __syncthreads();
    if (i < a.experts) {
        u32 rank = 0;
        for (u32 j = 0; j < a.experts; j++) rank += v[j] > mine || (v[j] == mine && j < i);
        if (rank < a.topk) id[rank] = i;
    }
    __syncthreads();
    if (i < a.topk) {
        float sum = 0;
        for (u32 j = 0; j < a.topk; j++) sum += expf(v[id[j]] - v[id[0]]);
        a.ids[t * a.topk + i] = id[i];
        a.prob[t * a.topk + i] = expf(v[id[i]] - v[id[0]]) / sum * a.scale;
    }
}

// ---------------------------------------------------------------- vectors
struct RmsArgs { const float *x, *w; float *y; u32 dim; float eps, inv_dim; };
// y = x * w / sqrt(mean(x^2) + eps). Grid (T).
KERNEL(k_rmsnorm_256, 256, RmsArgs)
{
    __shared__ float s[8];
    const float *x = a.x + (u64)blockIdx.x * a.dim;
    float *y = a.y + (u64)blockIdx.x * a.dim, sum = 0;
    for (u32 i = threadIdx.x; i < a.dim; i += 256) sum += x[i] * x[i];
    const float r = rsqrtf(block_sum(sum, s, 8) * a.inv_dim + a.eps);
    for (u32 i = threadIdx.x; i < a.dim; i += 256) y[i] = x[i] * r * a.w[i];
}

struct AddArgs { const float *a, *b; float *dst; u32 n; };
// Grid (ceil(n/512)).
KERNEL(k_vec_add_128, 128, AddArgs)
{
    const u32 i = (blockIdx.x * 128 + threadIdx.x) * 4;
    UNROLL for (int j = 0; j < 4; j++) if (i + j < a.n) a.dst[i + j] = a.a[i + j] + a.b[i + j];
}

struct ToHostArgs {
    const u32 *x, *ids, *prob;  // 00, 08, 10
    u32 *hx, *hids, *hprob;     // 18, 20, 28 in system memory
    u32 n, m;                   // 30 words of x, a multiple of 4; 34 of ids and of prob
};
// What the CPU needs for the experts that are not in video memory. Grid (ceil(n/1024)).
KERNEL(k_to_host, 256, ToHostArgs)
{
    const u32 i = blockIdx.x * 256 + threadIdx.x;
    if (i < a.n / 4) ((uint4 *)a.hx)[i] = ((const uint4 *)a.x)[i];
    if (i < a.m) { a.hids[i] = a.ids[i]; a.hprob[i] = a.prob[i]; }
}

struct GateArgs { const float *a, *b; float *out; u32 n, unused, bs; };
// Grid (ceil(n/32), T).
KERNEL(k_swiglu, 32, GateArgs)
{
    const u32 i = blockIdx.x * 32 + threadIdx.x, t = blockIdx.y;
    if (i < a.n) a.out[t * a.n + i] = a.a[t * a.n + i] * silu(a.b[t * a.bs + i]);
}
KERNEL(k_shared_gate, 32, GateArgs)
{
    const u32 i = blockIdx.x * 32 + threadIdx.x, t = blockIdx.y;
    if (i < a.n) a.out[t * a.n + i] = a.a[t * a.n + i] * sigmoid(a.b[t * a.bs]);
}

struct EmbedArgs { const u8 *w; u64 unused; float *out; const u32 *ids; u64 k, row; };
// Grid (1, T).
KERNEL(k_embed_q4k, 256, EmbedArgs)
{
    const u32 t = blockIdx.y;
    const u8 *p = a.w + a.ids[t] * a.row;
    float *out = a.out + t * a.k;
    const Q4K q;
    for (u32 b = WARP; b < a.k / 256; b += 8) {
        const Q4K::W w = q.load(p + b * Q4K::BYTES);
        const float sa = w.d * w.sa, sb = w.d * w.sb, ma = w.dmin * w.ma, mb = w.dmin * w.mb;
        *(float4 *)(out + 256 * b + Q4K::at_a()) = make_float4((w.a.x - 1) * 256 * sa - ma, (w.a.y - 1) * 256 * sa - ma, (w.a.z - 1) * 256 * sa - ma, (w.a.w - 1) * 256 * sa - ma);
        *(float4 *)(out + 256 * b + Q4K::at_b()) = make_float4((w.b.x - 1) * 16 * sb - mb, (w.b.y - 1) * 16 * sb - mb, (w.b.z - 1) * 16 * sb - mb, (w.b.w - 1) * 16 * sb - mb);
    }
}

struct Best { float v; u32 id; };
__device__ __forceinline__ bool better(float v, u32 id, const Best &b) { return v > b.v || (v == b.v && id < b.id); }
// The best of a block of 256 threads, in thread 0.
__device__ __forceinline__ Best block_best(Best b, Best *s)
{
    UNROLL for (int k = 16; k; k >>= 1) {
        const float v = __shfl_xor_sync(~0u, b.v, k);
        const u32 id = __shfl_xor_sync(~0u, b.id, k);
        if (better(v, id, b)) { b.v = v; b.id = id; }
    }
    if (LANE == 0) s[WARP] = b;
    __syncthreads();
    if (threadIdx.x == 0) for (int i = 1; i < 8; i++) if (better(s[i].v, s[i].id, b)) b = s[i];
    return b;
}
struct Argmax1Args { const float *logits; Best *scratch; u32 vocab; };
// Grid (128).
KERNEL(k_argmax_fast_p1, 256, Argmax1Args)
{
    __shared__ Best s[8];
    Best b = { -INFINITY, 0xffffffffu };
    for (u32 i = blockIdx.x * 256 + threadIdx.x; i < a.vocab; i += 32768) if (better(a.logits[i], i, b)) { b.v = a.logits[i]; b.id = i; }
    b = block_best(b, s);
    if (threadIdx.x == 0) a.scratch[blockIdx.x] = b;
}
struct Argmax2Args { const Best *scratch; u32 *out; u32 count; };
// Grid (1).
KERNEL(k_argmax_fast_p2, 256, Argmax2Args)
{
    __shared__ Best s[8];
    Best b = { -INFINITY, 0xffffffffu };
    if (threadIdx.x < a.count) b = a.scratch[threadIdx.x];
    b = block_best(b, s);
    if (threadIdx.x == 0) *a.out = b.id;
}

// ---------------------------------------------------------------- DeltaNet
struct ConvArgs {
    const float *x, *taps;  // 00 [T, convwidth], 08 [convwidth, 4]
    float *hist;            // 10 [convwidth, 3], the last raw inputs, oldest first
    float *sq, *sk, *sv;    // 18, 20 [T, keywidth], 28 [T, valuewidth]
    u32 convwidth, keywidth, valuewidth, hk, t;     // 30 .. 40
    float eps;              // 44
    u32 hold;               // 48: 1 = leave the history as it is, 2 = change only that
};
// Causal convolution of 4 taps per channel, silu, then q and k to length 1 per head of 128.
// One block walks all tokens, so the history has one reader and writer. Grid (convwidth/128).
KERNEL(k_conv4_l2_fused, 128, ConvArgs)
{
    __shared__ float s[4];
    const u32 c0 = blockIdx.x * 128, c = c0 + threadIdx.x;
    const float4 w = *(const float4 *)(a.taps + 4 * c);
    float h0 = a.hist[3 * c], h1 = a.hist[3 * c + 1], h2 = a.hist[3 * c + 2];
    const bool key = c0 < 2 * a.keywidth;
    float *out = c0 < a.keywidth ? a.sq + c : key ? a.sk + (c - a.keywidth) : a.sv + (c - 2 * a.keywidth);
    const u32 width = key ? a.keywidth : a.valuewidth;
    for (u32 t = 0; t < a.t; t++) {
        const float h3 = a.x[(u64)t * a.convwidth + c];
        if (a.hold != 2) {
            float y = silu(w.x * h0 + w.y * h1 + w.z * h2 + w.w * h3);
            if (key) y *= rsqrtf(block_sum(y * y, s, 4) + a.eps);
            out[(u64)t * width] = y;
        }
        h0 = h1; h1 = h2; h2 = h3;
    }
    if (a.hold == 1) return;
    a.hist[3 * c] = h0; a.hist[3 * c + 1] = h1; a.hist[3 * c + 2] = h2;
}

struct DeltaArgs {
    const float *sq, *sk, *sv, *sa, *sb;    // 00 .. 20
    const float *A, *dt;    // 28, 30 [Hv]
    float *S, *out;         // 38 [Hv, 128 value columns, 128 keys], 40 [T, valuewidth]
    u32 hk, hv, v_stride, t;    // 48 .. 54
    u32 hold;               // 58: 1 = leave S as it is, 2 = change only that
};
// The gated delta rule, a warp per value column. Grid (valuewidth/4).
KERNEL(k_delta128_fast, 128, DeltaArgs)
{
    const u32 col = blockIdx.x * 4 + WARP, h = col >> 7, kh = h & (a.hk - 1), at = kh * 128 + 4 * LANE;
    float4 *sp = (float4 *)(a.S + (u64)col * 128) + LANE;
    float4 S = *sp;
    const float A = a.A[h], dt = a.dt[h];
    for (u32 t = 0; t < a.t; t++) {
        const float4 k = *(const float4 *)(a.sk + (u64)t * a.hk * 128 + at);
        const float4 q = *(const float4 *)(a.sq + (u64)t * a.hk * 128 + at);
        const float v = a.sa[t * a.hv + h] + dt;
        const float g = expf(A * (fmaxf(v, 0.0f) + log1pf(expf(-fabsf(v)))));
        const float dot = warp_sum(S.x * k.x + S.y * k.y + S.z * k.z + S.w * k.w);
        const float e = sigmoid(a.sb[t * a.hv + h]) * (a.sv[(u64)t * a.v_stride + col] - g * dot);
        S.x = g * S.x + k.x * e; S.y = g * S.y + k.y * e; S.z = g * S.z + k.z * e; S.w = g * S.w + k.w * e;
        if (a.hold == 2) continue;
        const float o = warp_sum(S.x * q.x + S.y * q.y + S.z * q.z + S.w * q.w);
        if (LANE == 0) a.out[(u64)t * a.hv * 128 + col] = o * 0.0883883461356163f;     // 1/sqrt(128)
    }
    if (a.hold != 1) *sp = S;
}

struct HeadNormArgs { const float *x, *w, *z; float *y; u32 width; float eps; };
// Per head of 128: x * w / sqrt(mean(x^2) + eps) * silu(z). Grid (Hv, T).
KERNEL(k_rmsnorm_swiglu_heads, 128, HeadNormArgs)
{
    __shared__ float s[4];
    const u64 i = (u64)blockIdx.y * a.width + blockIdx.x * 128 + threadIdx.x;
    const float x = a.x[i];
    a.y[i] = x * rsqrtf(block_sum(x * x, s, 4) * (1.0f / 128) + a.eps) * a.w[threadIdx.x] * silu(a.z[i]);
}

// ---------------------------------------------------------------- attention
struct QkArgs {
    const float *sqkv, *sk, *sv;    // 00 [T, heads, 2*hdim], 08, 10 [T, kvheads*hdim]
    float *sq;              // 18 [T, heads*hdim]
    u16 *kc, *vc;           // 20, 28 [positions, kvheads*hdim] f16
    const float *qn, *kn;   // 30, 38 [hdim]
    const float *rope;      // 40 [T, rope_dim]: cosines, then sines
    const u32 *state;       // 48 start_pos at +4
    u32 heads, kvheads, hdim, rope_dim;     // 50 .. 5c: hdim <= 256, rope_dim <= 256
    float eps, inv_hdim;    // 60, 64
};
// Norm and rotation of q and k; k and v go to the cache. Grid (heads + 2*kvheads, T).
KERNEL(k_qk_norm_rope_kv_half, 128, QkArgs)
{
    __shared__ float s[256];
    __shared__ float w4[4];
    const u32 g = blockIdx.x, t = blockIdx.y, kvw = a.kvheads * a.hdim;
    const u64 row = (u64)(a.state[1] + t) * kvw;
    if (g >= a.heads + a.kvheads) {
        const u32 h = (g - a.heads - a.kvheads) * a.hdim;
        for (u32 i = threadIdx.x; i < a.hdim; i += 128) a.vc[row + h + i] = float_to_half(a.sv[(u64)t * kvw + h + i]);
        return;
    }
    const bool q = g < a.heads;
    const float *x = q ? a.sqkv + ((u64)t * a.heads + g) * 2 * a.hdim : a.sk + (u64)t * kvw + (g - a.heads) * a.hdim;
    const float *w = q ? a.qn : a.kn;
    float sum = 0;
    for (u32 i = threadIdx.x; i < a.hdim; i += 128) sum += x[i] * x[i];
    const float r = rsqrtf(block_sum(sum, w4, 4) * a.inv_hdim + a.eps);
    for (u32 i = threadIdx.x; i < a.hdim; i += 128) s[i] = x[i] * w[i] * r;
    __syncthreads();
    const u32 H = a.rope_dim / 2;
    const float *rope = a.rope + (u64)t * a.rope_dim;
    for (u32 i = threadIdx.x; i < a.hdim; i += 128) {
        float y = s[i];
        if (i < H) y = y * rope[i] - s[i + H] * rope[i + H];
        else if (i < 2 * H) y = s[i - H] * rope[i] + y * rope[i - H];
        if (q) a.sq[((u64)t * a.heads + g) * a.hdim + i] = y;
        else a.kc[row + (g - a.heads) * a.hdim + i] = float_to_half(y);
    }
}

struct AttnArgs {
    const float *sq;        // 00 [T, heads, 256]
    const u16 *kc, *vc;     // 08, 10
    const float *sqkv;      // 18 the gates: [T, heads, 2, 256], second half
    float *out;             // 20 [T, heads, 256]
    const u32 *state;       // 28
    u32 heads, kvheads, gqa_shift;  // 30 .. 38
    float scale;            // 3c 1/sqrt(256)
};
// Attention of one head over positions 0 .. start_pos + t, times sigmoid(gate). A warp
// takes every 16th group of four positions and keeps the largest score m, the sum l of
// exp(s - m) and the weighted sum O of the values. Grid (heads, T).
KERNEL(k_attn_gate_256_half, 512, AttnArgs)
{
    __shared__ float so[16][256];
    __shared__ float sm[16], sl[16];
    const u32 h = blockIdx.x, t = blockIdx.y, end = a.state[1] + t + 1, kvw = a.kvheads * 256;
    const u64 head = (u64)t * a.heads + h;
    const u32 at = (h >> a.gqa_shift) * 256 + 8 * LANE;
    const float *qp = a.sq + head * 256 + 8 * LANE;
    float q[8], O[8], m = -1e30f, l = 0;
    UNROLL for (int i = 0; i < 8; i++) { q[i] = qp[i] * a.scale; O[i] = 0; }
    for (u32 p = 4 * WARP; p < end; p += 64) {
        u32 kv[4][4], vv[4][4];
        float s[4];
        UNROLL for (int j = 0; j < 4; j++) {            // positions past the end: the last again, with score -1e30
            const u64 o = (u64)(p + j < end ? p + j : end - 1) * kvw + at;
            const uint4 k4 = *(const uint4 *)(a.kc + o), v4 = *(const uint4 *)(a.vc + o);
            kv[j][0] = k4.x; kv[j][1] = k4.y; kv[j][2] = k4.z; kv[j][3] = k4.w;
            vv[j][0] = v4.x; vv[j][1] = v4.y; vv[j][2] = v4.z; vv[j][3] = v4.w;
        }
        UNROLL for (int j = 0; j < 4; j++) {
            s[j] = 0;
            UNROLL for (int i = 0; i < 4; i++) s[j] += q[2 * i] * half_to_float((u16)kv[j][i]) + q[2 * i + 1] * half_to_float((u16)(kv[j][i] >> 16));
        }
        UNROLL for (int b = 16; b; b >>= 1) UNROLL for (int j = 0; j < 4; j++) s[j] += __shfl_xor_sync(~0u, s[j], b);
        float top = m;
        UNROLL for (int j = 0; j < 4; j++) { if (p + j >= end) s[j] = -1e30f; top = fmaxf(top, s[j]); }
        const float old = expf(m - top);
        m = top;
        l *= old;
        UNROLL for (int i = 0; i < 8; i++) O[i] *= old;
        UNROLL for (int j = 0; j < 4; j++) {
            const float w = expf(s[j] - top);
            l += w;
            UNROLL for (int i = 0; i < 4; i++) {
                O[2 * i] += w * half_to_float((u16)vv[j][i]);
                O[2 * i + 1] += w * half_to_float((u16)(vv[j][i] >> 16));
            }
        }
    }
    UNROLL for (int i = 0; i < 8; i++) so[WARP][8 * LANE + i] = O[i];
    if (LANE == 0) { sm[WARP] = m; sl[WARP] = l; }
    __syncthreads();
    if (threadIdx.x >= 256) return;
    float top = -1e30f, den = 0, num = 0;
    UNROLL for (int i = 0; i < 16; i++) top = fmaxf(top, sm[i]);
    UNROLL for (int i = 0; i < 16; i++) {
        const float w = sl[i] > 0 ? expf(sm[i] - top) : 0.0f;       // a warp without positions counts for nothing
        den += w * sl[i];
        num += w * so[i][threadIdx.x];
    }
    a.out[head * 256 + threadIdx.x] = num / den * sigmoid(a.sqkv[head * 512 + 256 + threadIdx.x]);
}

// The same in two steps, for a long conversation. The heads of a kv head share its keys and values:
// a warp follows four queries at once through two positions at a time, so each read serves four.
// A block has a kv head, its eight heads and two tokens (or the last one), so 4 or 2 warps share
// the positions out as 4 or 8 parts; `slices` blocks do that together. Per query, a part keeps a
// reference m, the sum l of exp(s - m) and the weighted sum O of the values. m only moves when a
// score is 40 above it: until then nothing needs a new scale. Grid (slices, kvheads, ceil(T / 2)).
struct AttnReadArgs {
    const float *sq;        // 00 [T, heads, 256]
    const u16 *kc, *vc;     // 08, 10
    float *part;            // 18 [T, heads, slices * parts, ATTN_PART]: O, m, l
    const u32 *state;       // 20
    u32 heads, kvheads;     // 28, 2c: eight heads per kv head
    float scale;            // 30 1/sqrt(256)
    u32 t, slices;          // 34, 38
};
#define ATTN_PART 258
// The parts of token t: 8 if it is alone in its block, the last one. attn_part: where those of a
// head start; the tokens before have 4.
__device__ __forceinline__ u32 attn_parts(u32 t, u32 count) { return (t | 1) < count ? 4 : 8; }
__device__ __forceinline__ float *attn_part(float *part, u32 heads, u32 slices, u32 parts, u32 t, u32 h) { return part + (u64)(t * heads * 4 + h * parts) * slices * ATTN_PART; }

KERNEL(k_attn_read, 512, AttnReadArgs)
{
    __shared__ float ws[16][8];
    const u32 g = blockIdx.y, t0 = blockIdx.z * 2, parts = attn_parts(t0, a.t), sets = 16 / parts, set = WARP % sets, sub = WARP / sets;
    const u32 t = t0 + set / 2, h = g * 8 + set % 2 * 4, kvw = a.kvheads * 256, end = a.state[1] + t + 1;
    float q[4][8], O[4][8], m[4];
    UNROLL for (int n = 0; n < 4; n++) {
        const float *qp = a.sq + ((u64)t * a.heads + h + n) * 256 + 8 * LANE;
        UNROLL for (int i = 0; i < 8; i++) { q[n][i] = qp[i] * a.scale; O[n][i] = 0; }
        m[n] = -1e30f;
    }
    float mine = -1e30f, l = 0;         // of the query and position of this lane: LANE / 2 % 4 and LANE % 2
    u32 p = (blockIdx.x * parts + sub) * 2;
    const u32 step = a.slices * parts * 2;
    const u64 skip = (u64)step * kvw, start = (u64)p * kvw + g * 256 + 8 * LANE;
    const u16 *kp = a.kc + start, *vp = a.vc + start;
    for (; p < end; p += step, kp += skip, vp += skip) {
        uint4 v[2];
        float s[8];
        UNROLL for (int j = 0; j < 2; j++) {                    // a position past the end: the last again, with weight 0
            const u32 o = j && p + 1 < end ? kvw : 0;
            const uint4 k = *(const uint4 *)(kp + o);
            v[j] = *(const uint4 *)(vp + o);
            const float4 x = halves(make_uint2(k.x, k.y)), y = halves(make_uint2(k.z, k.w));
            UNROLL for (int n = 0; n < 4; n++)
                s[2 * n + j] = q[n][0] * x.x + q[n][1] * x.y + q[n][2] * x.z + q[n][3] * x.w + q[n][4] * y.x + q[n][5] * y.y + q[n][6] * y.z + q[n][7] * y.w;
        }
        UNROLL for (int k = 4; k; k >>= 1) {                    // lane i ends with sum i % 8
            const bool up = LANE & k;
            UNROLL for (int i = 0; i < k; i++) s[i] = (up ? s[i + k] : s[i]) + __shfl_xor_sync(~0u, up ? s[i] : s[i + k], k);
        }
        s[0] += __shfl_xor_sync(~0u, s[0], 8);
        s[0] += __shfl_xor_sync(~0u, s[0], 16);
        const float score = p + LANE % 2 < end ? s[0] : -2e30f;
        if (__any_sync(~0u, score - mine > 40.0f)) {
            float top = fmaxf(score, mine);
            top = fmaxf(top, __shfl_xor_sync(~0u, top, 1));
            l *= expf(mine - top);
            mine = top;
            UNROLL for (int n = 0; n < 4; n++) {
                const float to = __shfl_sync(~0u, top, 2 * n), old = expf(m[n] - to);
                m[n] = to;
                UNROLL for (int i = 0; i < 8; i++) O[n][i] *= old;
            }
        }
        const float w = exp2_approx((score - mine) * 1.44269504f);
        l += w;
        if (LANE < 8) ws[WARP][LANE] = w;
        __shfl_sync(~0u, 0, 0);                                 // the warp waits for its lanes
        float w2[4][2];
        UNROLL for (int n = 0; n < 4; n++) { const float2 z = *(const float2 *)&ws[WARP][2 * n]; w2[n][0] = z.x; w2[n][1] = z.y; }
        UNROLL for (int j = 0; j < 2; j++) {
            const float4 x = halves(make_uint2(v[j].x, v[j].y)), y = halves(make_uint2(v[j].z, v[j].w));
            UNROLL for (int n = 0; n < 4; n++) {
                O[n][0] += w2[n][j] * x.x; O[n][1] += w2[n][j] * x.y; O[n][2] += w2[n][j] * x.z; O[n][3] += w2[n][j] * x.w;
                O[n][4] += w2[n][j] * y.x; O[n][5] += w2[n][j] * y.y; O[n][6] += w2[n][j] * y.z; O[n][7] += w2[n][j] * y.w;
            }
        }
    }
    l += __shfl_xor_sync(~0u, l, 1);
    float *out = attn_part(a.part, a.heads, a.slices, parts, t, h) + (blockIdx.x * parts + sub) * ATTN_PART;
    UNROLL for (int n = 0; n < 4; n++, out += (u64)a.slices * parts * ATTN_PART) {
        UNROLL for (int i = 0; i < 8; i++) out[8 * LANE + i] = O[n][i];
        if (LANE == 2 * n) { out[256] = m[n]; out[257] = l; }
    }
}

struct AttnJoinArgs {
    float *part;            // 00 up to 128 per head
    const float *sqkv;      // 08 the gates, as above
    float *out;             // 10 [T, heads, 256]
    u32 heads, t, slices;   // 18 .. 20
};
// The parts of a head together, times sigmoid(gate). Grid (heads, T).
KERNEL(k_attn_join, 256, AttnJoinArgs)
{
    __shared__ float w[128], s[8];
    const u32 h = blockIdx.x, t = blockIdx.y, i = threadIdx.x, parts = attn_parts(t, a.t), count = a.slices * parts;
    const u64 head = (u64)t * a.heads + h;
    const float *p = attn_part(a.part, a.heads, a.slices, parts, t, h);
    float m = -1e30f, l = 0;
    if (i < count) { m = p[i * ATTN_PART + 256]; l = p[i * ATTN_PART + 257]; }
    float top = m;
    UNROLL for (int b = 16; b; b >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, b));
    if (LANE == 0) s[WARP] = top;
    __syncthreads();
    UNROLL for (int j = 0; j < 8; j++) top = fmaxf(top, s[j]);
    const float share = l > 0 ? expf(m - top) : 0.0f;           // a part without positions counts for nothing
    if (i < count) w[i] = share;
    __syncthreads();
    const float den = block_sum(l * share, s, 8);
    float num = 0;
    for (u32 j = 0; j < count; j++) num += w[j] * p[j * ATTN_PART + i];
    a.out[head * 256 + i] = num / den * sigmoid(a.sqkv[head * 512 + 256 + i]);
}

// ---------------------------------------------------------------- the draft model (draft.inc)
struct CopyArgs { const uint4 *x; uint4 *y; u32 n, y_row; };            // in units of 16 bytes
// T rows of n, each y_row after the one before in y. Grid (ceil(n/128), T).
KERNEL(k_copy_rows, 128, CopyArgs)
{
    const u32 i = blockIdx.x * 128 + threadIdx.x, t = blockIdx.y;
    if (i < a.n) a.y[t * a.y_row + i] = a.x[t * a.n + i];
}

struct BlockConvArgs {
    const float *x, *dyn;   // 00 [T, dim], 08 [T, 2 sides, 2 taps, dim/16]
    const float *base;      // 10 [2 sides, 2 taps, dim]
    float *y;               // 18 [T, dim]
    u32 dim, side;          // 20, 24: side 1 is added to y
};
// Each token plus the one before it in the block, with weights per channel. Grid (ceil(dim/256), T).
KERNEL(k_block_conv, 256, BlockConvArgs)
{
    const u32 i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y, g = a.dim / 16;
    if (i >= a.dim) return;
    float v = 0;
    UNROLL for (u32 tap = 0; tap < 2; tap++) if (t >= tap) {
        const u32 at = 2 * a.side + tap;
        v += (a.dyn[(4 * t + at) * g + i / 16] + a.base[at * a.dim + i]) * a.x[(t - tap) * a.dim + i];
    }
    float *y = a.y + t * a.dim + i;
    *y = a.side ? *y + v : v;
}

struct DraftQkArgs {
    const float *q, *k, *v; // 00 [T, heads, 128], 08, 10 [T, kvheads, 128]
    float *sq;              // 18 [T, heads, 128]
    u16 *kc, *vc;           // 20, 28 [ring, kvheads, 128] f16
    const float *qn, *kn;   // 30, 38 [128]
    const float *rope;      // 40 [T, 128]: cosines, then sines
    const u32 *state;       // 48 start position at +4
    u32 heads, kvheads, ring;   // 50 .. 58: heads = 0 for k and v alone
    float eps;              // 5c
};
// As k_qk_norm_rope_kv_half, for heads of 128 and a cache that is a ring. Grid (heads + 2*kvheads, T).
KERNEL(k_draft_qk, 128, DraftQkArgs)
{
    __shared__ float s[128];
    __shared__ float w4[4];
    const u32 g = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const u32 row = (a.state[1] + t) % a.ring * a.kvheads;
    if (g >= a.heads + a.kvheads) {
        const u32 h = g - a.heads - a.kvheads;
        a.vc[(row + h) * 128 + i] = float_to_half(a.v[(t * a.kvheads + h) * 128 + i]);
        return;
    }
    const bool q = g < a.heads;
    const float x = q ? a.q[(t * a.heads + g) * 128 + i] : a.k[(t * a.kvheads + g - a.heads) * 128 + i];
    s[i] = x * rsqrtf(block_sum(x * x, w4, 4) * (1.0f / 128) + a.eps) * (q ? a.qn[i] : a.kn[i]);
    __syncthreads();
    const float *rope = a.rope + t * 128;
    const float y = i < 64 ? s[i] * rope[i] - s[i + 64] * rope[i + 64] : s[i - 64] * rope[i] + s[i] * rope[i - 64];
    if (q) a.sq[(t * a.heads + g) * 128 + i] = y;
    else a.kc[(row + g - a.heads) * 128 + i] = float_to_half(y);
}

struct DraftAttnArgs {
    const float *sq;        // 00 [T, heads, 128]
    const u16 *kc, *vc;     // 08, 10 [ring, kvheads, 128]
    float *out;             // 18 [T, heads, 128]
    const u32 *state;       // 20
    u32 heads, gqa, kvheads, ring;  // 28 .. 34: gqa = heads per kv head
    u32 t, window;          // 38, 3c
};
// Every token sees the whole block and the positions before it that are less than `window` back.
// A warp takes every 16th position, as in k_attn_gate_256_half. Grid (heads, T).
KERNEL(k_draft_attn, 512, DraftAttnArgs)
{
    __shared__ float so[16][128];
    __shared__ float sm[16], sl[16];
    const u32 h = blockIdx.x, t = blockIdx.y, me = a.state[1] + t, end = a.state[1] + a.t;
    const u32 lo = me + 1 > a.window ? me + 1 - a.window : 0, lo_at = lo % a.ring, count = end - lo;
    const u32 at = h / a.gqa * 128 + 4 * LANE;
    const float4 q = *(const float4 *)(a.sq + (t * a.heads + h) * 128 + 4 * LANE);
    float4 O = make_float4(0, 0, 0, 0);
    float m = -1e30f, l = 0;
    for (u32 j = WARP; j < count; j += 16) {
        u32 p = lo_at + j;
        if (p >= a.ring) p -= a.ring;
        const u64 o = (u64)p * a.kvheads * 128 + at;
        const float4 k = halves(*(const uint2 *)(a.kc + o)), v = halves(*(const uint2 *)(a.vc + o));
        const float s = warp_sum(q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w) * 0.0883883476483184f;    // 1/sqrt(128)
        const float top = fmaxf(m, s), old = expf(m - top), w = expf(s - top);
        m = top;
        l = l * old + w;
        O.x = O.x * old + w * v.x; O.y = O.y * old + w * v.y; O.z = O.z * old + w * v.z; O.w = O.w * old + w * v.w;
    }
    *(float4 *)&so[WARP][4 * LANE] = O;
    if (LANE == 0) { sm[WARP] = m; sl[WARP] = l; }
    __syncthreads();
    if (threadIdx.x >= 128) return;
    float top = -1e30f, den = 0, num = 0;
    UNROLL for (int i = 0; i < 16; i++) top = fmaxf(top, sm[i]);
    UNROLL for (int i = 0; i < 16; i++) {
        const float w = sl[i] > 0 ? expf(sm[i] - top) : 0.0f;
        den += w * sl[i];
        num += w * so[i][threadIdx.x];
    }
    a.out[(t * a.heads + h) * 128 + threadIdx.x] = num / den;
}

// The 16 best of the N per thread in b, falling, ties by the lowest id. b is used up.
template <int N> __device__ __forceinline__ void best_16(Best *b, Best *s, Best *out)
{
    for (int r = 0; r < 16; r++) {
        Best m = b[0];
        UNROLL for (int i = 1; i < N; i++) if (better(b[i].v, b[i].id, m)) m = b[i];
        m = block_best(m, s);
        if (threadIdx.x == 0) { s[0] = m; out[r] = m; }
        __syncthreads();
        const u32 id = s[0].id;
        UNROLL for (int i = 0; i < N; i++) if (b[i].id == id) { b[i].v = -INFINITY; b[i].id = 0xffffffffu; }
        __syncthreads();
    }
}
struct Top1Args { const float *v; Best *out; u32 n, blocks; };          // [T, n] -> [T, blocks, 16]
// Grid (blocks = ceil(n/1024), T).
KERNEL(k_top16_p1, 256, Top1Args)
{
    __shared__ Best s[8];
    Best b[4];
    UNROLL for (u32 i = 0; i < 4; i++) {
        const u32 id = blockIdx.x * 1024 + i * 256 + threadIdx.x;
        b[i].v = -INFINITY; b[i].id = 0xffffffffu;
        if (id < a.n) { b[i].v = a.v[(u64)blockIdx.y * a.n + id]; b[i].id = id; }
    }
    best_16<4>(b, s, a.out + (blockIdx.y * a.blocks + blockIdx.x) * 16);
}
struct Top2Args { const Best *in; Best *out; u32 n; };                  // [T, n] -> [T, 16], n <= 2048
// Grid (1, T).
KERNEL(k_top16_p2, 256, Top2Args)
{
    __shared__ Best s[8];
    Best b[8];
    UNROLL for (u32 i = 0; i < 8; i++) {
        const u32 at = i * 256 + threadIdx.x;
        b[i].v = -INFINITY; b[i].id = 0xffffffffu;
        if (at < a.n) b[i] = a.in[blockIdx.y * a.n + at];
    }
    best_16<8>(b, s, a.out + blockIdx.y * 16);
}

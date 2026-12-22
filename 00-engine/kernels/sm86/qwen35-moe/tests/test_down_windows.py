"""Compare the two SM86 Down windows with scalar Q4_K on the same routed inputs."""
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from sass_emu import Kernels, Memory


class Trace(Memory):
    """Reject padding reads and attribute every store to the launching window."""
    active = False

    def buf(self, data):
        ptr = self.alloc(data.nbytes)
        self.put(ptr, data)
        return ptr

    def read(self, va, n):
        if self.active:
            for i, (base, size) in enumerate(self.inputs):
                if base <= va and va + n <= base + size:
                    self.counts[i] += n
                    break
            else:
                raise AssertionError(f"invalid read {va:#x}+{n}")
        return super().read(va, n)

    def write(self, va, data):
        if self.active:
            assert len(data) in (4, 8)
            for pos in range(va, va + len(data), 4):
                assert pos in self.outputs, hex(pos)
                self.outputs.remove(pos)
        super().write(va, data)


def check(code, n, tile, concentrated=False):
    rng = np.random.default_rng(971+n)
    ids = np.stack([rng.choice(256, 8, replace=False) for _ in range(n)]).astype('<u4')
    ids[0] = [255, 0, 1, 2, 3, 4, 5, 6]
    ids[1] = ids[0]                         # same expert at every rank
    ids[2:4] = np.arange(16).reshape(2, 8)  # no matches
    ids[4] = ids[0]                         # same IDs, different window
    ids[5] = ids[4, [0, 2, 1, 3, 5, 4, 6, 7]]
    if n == 14:  # disjoint routing
        ids[:] = np.arange(n*8).reshape(n, 8)
    ids[-1, -1] = 255
    prob = rng.uniform(0, 1, (n, 8)).astype('<f4')
    prob /= prob.sum(axis=1, keepdims=True)
    x = rng.standard_normal((n, 8, 512)).astype('<f4')
    if concentrated:
        # Reuse the same ranks across windows, including the second
        # pass. Force different owners for the only contributing rank.
        ids[:] = ids[0]
        prob.fill(0)
        prob[np.arange(n), np.arange(n) % 8] = 1
        x[::3] = 0
    m = Trace()
    m.top = (1 << 32) - 4096
    size = 256 * 2048 * 288
    w = m.alloc(size)
    for expert in np.unique(ids):
        data = rng.integers(256, size=(4, 2, 144), dtype='u1')
        data[:, :, :4] = rng.uniform(-.002, .002, (4, 2, 2)).astype('<f2').view('u1')
        m.put(w + (int(expert)*2048 + tile*4)*288, data)
    src, routes, scores = map(m.buf, (x, ids, prob))
    m.inputs = [(w, size), (src, x.nbytes), (routes, ids.nbytes), (scores, prob.nbytes)]
    y, ref = [m.buf(np.full((n, 2048), np.nan, '<f4')) for _ in range(2)]

    def args(dst):
        return struct.pack('<5Q5I', w, src, dst, routes, scores, 2048, 512, 288, 8, 0)

    def launch(name, grid, params, block, ctas, dst, tokens, regs):
        m.outputs = {dst + 4*(2048*t + r) for t in tokens for r in range(tile*4, tile*4+4)}
        m.counts = [0]*4
        m.active = True
        code.launch(name, grid, block, params, m, regs=regs, shmem=1024, ctas=ctas)
        m.active = False
        assert not m.outputs, m.outputs
        return m.counts

    # Stock uses R60. Enforce a four-register margin on the window kernel.
    before = launch('k_moe_down_q4k_accum', (512, n), args(ref), 128,
                    [(tile, t, 0) for t in range(n)], ref, range(n), regs=60)
    after = np.zeros(4, dtype=np.int64)
    for window in (1, 0):
        tokens = [t for t in range(n) if (t//4)%2 == window]
        after += launch('k_q4_down_window', (512, 2), args(y)+struct.pack('<I', n),
                        256, [(tile, window, 0)], y, tokens, regs=59)
    got = m.get(y, '<u4', n*2048)
    np.testing.assert_array_equal(got, m.get(ref, '<u4', n*2048))
    assert np.isfinite(got.view('<f4')).sum() == 4*n
    # Two rows consume one copy of each activation, even for disjoint experts.
    assert before == [n*8*4*32*2*(16+4), 4*x.nbytes, ids.nbytes, prob.nbytes]
    assert list(after) == [before[0], 2*x.nbytes, ids.nbytes, prob.nbytes]
    print(f"B={n} tile={tile}: {4*n} exact, activation lane bytes "
          f"{before[1]} -> {after[1]}", flush=True)


if __name__ == '__main__':
    obj = Path(sys.argv[1])
    refs = subprocess.check_output(['nm', '-u', obj.with_name('main.o')], text=True).split()
    assert {'k_q4_down_window', 'k_moe_down_q4k_accum'} <= set(refs)
    kernels = Kernels.from_object(obj)
    for n, tile in enumerate((0, 1, 127, 257, 383, 510, 511), 9):
        check(kernels, n, tile)
    check(kernels, 9, 511, concentrated=True)
    check(kernels, 15, 0, concentrated=True)

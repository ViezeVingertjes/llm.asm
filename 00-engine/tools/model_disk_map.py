#!/usr/bin/env python3
"""Map a GGUF on a Linux filesystem to sectors of its physical disk.

The bare-metal Polaris loader reads the model with its own AHCI driver after
ExitBootServices, so the file must stay where it is: this tool records where
that is. It writes one file, to be copied to \\EFI\\llmasm\\QWEN35.MAP on the
ESP:

  0   'LLMDMAP1'
  8   u64 file size
  16  u64 header bytes (GGUF metadata and tensor index, up to the tensor data)
  24  u32 extent count, u32 logical sector size (512)
  32  16 bytes GPT disk GUID (LBA 1, offset 56) of the disk holding the file
  48  u64 offset in this file of the header copy (4 KiB aligned)
  56  u64 reserved
  64  extents, 32 bytes each: u64 file offset, u64 LBA, u64 sectors,
      u64 FNV-1a 64 of the extent's first sector
  ..  the header bytes

Every extent is checked here by reading its first sector from the raw disk and
comparing it with the file; the loader checks the GUID and those hashes again
before it trusts the map. Moving, rewriting or defragmenting the file breaks
the map: run this again afterwards.

Handles plain partitions and LVM linear volumes (device-mapper 'linear'
targets). Run as root:

  sudo python3 tools/model_disk_map.py ~/models/Qwen3.5-9B-Q8_0.gguf /boot/efi/EFI/llmasm/QWEN35.MAP
"""
import fcntl
import os
import struct
import subprocess
import sys

FS_IOC_FIEMAP = 0xC020660B
FIEMAP_FLAG_SYNC = 1
FIEMAP_EXTENT_LAST = 0x1
FIEMAP_BAD = 0x2 | 0x4 | 0x8 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800


def fnv1a64(b):
    h = 0xCBF29CE484222325
    for c in b:
        h = ((h ^ c) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def gguf_data_offset(f):
    """Byte offset where the tensor data starts."""
    def rd(fmt):
        n = struct.calcsize('<' + fmt)
        return struct.unpack('<' + fmt, f.read(n))

    def rstr():
        (n,) = rd('Q')
        return f.read(n)

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(t):
        if t in sizes:
            f.seek(sizes[t], 1)
        elif t == 8:
            rstr()
        elif t == 9:
            et, n = rd('IQ')
            if et in sizes:
                f.seek(sizes[et] * n, 1)
            else:
                for _ in range(n):
                    skip(et)
        else:
            sys.exit(f'GGUF: unknown value type {t}')

    f.seek(0)
    magic, ver = rd('4sI')
    if magic != b'GGUF' or ver not in (2, 3):
        sys.exit('not a GGUF v2/v3 file')
    ntens, nkv = rd('QQ')
    align = 32
    for _ in range(nkv):
        key = rstr()
        (t,) = rd('I')
        if key == b'general.alignment' and t == 4:
            (align,) = rd('I')
        else:
            skip(t)
    for _ in range(ntens):
        rstr()
        (nd,) = rd('I')
        f.seek(8 * nd + 4 + 8, 1)
    pos = f.tell()
    return (pos + align - 1) // align * align


def fiemap(fd, size):
    out = []
    start = 0
    while start < size:
        n = 256
        req = struct.pack('QQIIII', start, size - start, FIEMAP_FLAG_SYNC, 0, n, 0)
        buf = bytearray(req + b'\0' * (56 * n))
        fcntl.ioctl(fd, FS_IOC_FIEMAP, buf)
        (mapped,) = struct.unpack_from('I', buf, 20)
        if mapped == 0:
            break
        last = False
        for i in range(mapped):
            lo, ph, ln, _, _, fl = struct.unpack_from('QQQQQI', buf, 32 + 56 * i)
            if fl & FIEMAP_BAD:
                sys.exit(f'extent at {lo} has flags {fl:#x}: not plain allocated data')
            out.append((lo, ph, ln))
            start = lo + ln
            last = bool(fl & FIEMAP_EXTENT_LAST)
        if last:
            break
    pos = 0
    for lo, ph, ln in out:
        if lo != pos:
            sys.exit(f'hole in the file at {pos}: write it out fully first')
        pos = lo + ln
    if pos < size:
        sys.exit('extents do not cover the file')
    return out


def sysfs(dev, name):
    with open(f'/sys/dev/block/{dev}/{name}') as f:
        return f.read().strip()


def to_disk(dev):
    """[(start_sector, sectors, disk_name, disk_sector)] for a block device."""
    if os.path.exists(f'/sys/dev/block/{dev}/dm'):
        maj, mnr = dev.split(':')
        tbl = subprocess.run(['dmsetup', 'table', '-j', maj, '-m', mnr],
                             capture_output=True, text=True, check=True).stdout
        segs = []
        for line in tbl.splitlines():
            p = line.split()
            if p[2] != 'linear':
                sys.exit(f'device-mapper target {p[2]} is not supported')
            s, n, under, off = int(p[0]), int(p[1]), p[3], int(p[4])
            if not under[0].isdigit():
                under = sysfs_name_to_dev(under)
            for us, un, disk, ds in to_disk(under):
                lo, hi = max(us, off), min(us + un, off + n)
                if lo < hi:
                    segs.append((s + lo - off, hi - lo, disk, ds + lo - us))
        return segs
    if os.path.exists(f'/sys/dev/block/{dev}/partition'):
        start = int(sysfs(dev, 'start'))
        size = int(sysfs(dev, 'size'))
        disk = os.path.basename(os.path.dirname(os.path.realpath(f'/sys/dev/block/{dev}')))
        return [(0, size, disk, start)]
    name = os.path.basename(os.path.realpath(f'/sys/dev/block/{dev}'))
    return [(0, int(sysfs(dev, 'size')), name, 0)]


def sysfs_name_to_dev(path):
    st = os.stat(path)
    return f'{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}'


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, 'rb') as f:
        size = os.fstat(f.fileno()).st_size
        hdr_bytes = gguf_data_offset(f)
        os.fsync(f.fileno())
        ext = fiemap(f.fileno(), size)
        st = os.fstat(f.fileno())
        dev = f'{os.major(st.st_dev)}:{os.minor(st.st_dev)}'
        segs = to_disk(dev)
        disks = {d for _, _, d, _ in segs}
        if len(disks) != 1:
            sys.exit(f'volume spans disks {disks}: not supported')
        disk = disks.pop()
        if int(open(f'/sys/block/{disk}/queue/logical_block_size').read()) != 512:
            sys.exit('only 512-byte logical sectors are supported')
        recs = []
        with open(f'/dev/{disk}', 'rb') as d:
            d.seek(512)
            gpt = d.read(512)
            if gpt[:8] != b'EFI PART':
                sys.exit(f'/dev/{disk} has no GPT')
            guid = gpt[56:72]
            for lo, ph, ln in ext:
                if lo % 512 or ph % 512 or ln % 512:
                    sys.exit('extent not sector aligned')
                vs, n = ph // 512, ln // 512
                while n:
                    for s, cnt, _, ds in segs:
                        if s <= vs < s + cnt:
                            take = min(n, s + cnt - vs)
                            lba = ds + vs - s
                            break
                    else:
                        sys.exit(f'volume sector {vs} is not mapped')
                    d.seek(lba * 512)
                    raw = d.read(512)
                    f.seek(lo)
                    want = f.read(min(512, size - lo))
                    if raw[:len(want)] != want:
                        sys.exit(f'file offset {lo}: disk LBA {lba} holds other data')
                    recs.append((lo, lba, take, fnv1a64(raw)))
                    lo += take * 512
                    vs += take
                    n -= take
        f.seek(0)
        header = f.read(hdr_bytes)
    # merge physically contiguous extents (ext4 caps them at 128 MiB)
    merged = []
    for r in recs:
        if merged:
            plo, plba, pn, ph = merged[-1]
            if plo + pn * 512 == r[0] and plba + pn == r[1] and pn + r[2] < (1 << 40):
                merged[-1] = (plo, plba, pn + r[2], ph)
                continue
        merged.append(r)
    hdr_pos = (64 + 32 * len(merged) + 4095) // 4096 * 4096
    out = bytearray(struct.pack('<8sQQII16sQQ', b'LLMDMAP1', size, hdr_bytes,
                                len(merged), 512, guid, hdr_pos, 0))
    for r in merged:
        out += struct.pack('<QQQQ', *r)
    out += b'\0' * (hdr_pos - len(out))
    out += header
    with open(dst, 'wb') as o:
        o.write(out)
        o.flush()
        os.fsync(o.fileno())
    print(f'{src}: {size} bytes, header {hdr_bytes}, /dev/{disk}, '
          f'{len(merged)} extents (from {len(ext)}), map {len(out)} bytes -> {dst}')


if __name__ == '__main__':
    main()

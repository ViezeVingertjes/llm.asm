#!/usr/bin/env python3
"""Test-only slot peer: one input byte per prompt token, repeat the first."""
import struct
import sys
import time

assert sys.argv[1:3] == ["--slot-http", "--no-think"]
slots = 2
if sys.argv[3:]:
    assert len(sys.argv) == 5 and sys.argv[3] == "--slots"
    slots = int(sys.argv[4])
    assert slots in (2, 4, 8, 16)
reader = sys.stdin.buffer
writer = sys.stdout.buffer
live = {}
starts = 0
refill_steps = None


def frame(kind, slot, data=b""):
    writer.write(struct.pack("<IIQ", kind, len(data), slot) + data)


ack = b""
while True:
    frame(0x1104, sum(1 << s for s in live), ack)
    writer.flush()
    header = reader.read(12)
    if not header:
        break
    op, slot, size = struct.unpack("<III", header)
    ack = b""
    assert slot < slots and (op == 1 or size == 0)
    if not live or op == 2:
        starts = 0
    if op == 1:
        starts += 1
        assert starts <= slots, "admission starved active decoders"
        limit, = struct.unpack("<I", reader.read(4))
        prompt = reader.read(size)
        assert slot not in live and len(prompt) == size and size > 0
        accepted = size + limit <= 4096
        ack = struct.pack("<I", size if accepted else 0)
        if accepted:
            if refill_steps is not None and len(live) >= 2:
                if refill_steps == 0 and starts > 1:
                    assert starts <= max(1, slots // 4), ("oversized refill group", starts)
                else:
                    assert refill_steps >= 4, ("refill interrupted decoders", refill_steps)
            if refill_steps is not None:
                refill_steps = 0
            live[slot] = (prompt[:1], limit)
    elif op == 2:
        time.sleep(.002)
        if refill_steps is not None:
            refill_steps += 1
        for s, (piece, left) in reversed(list(live.items())):
            frame(0x1102, s, piece)
            if left == 1:
                del live[s]
                if refill_steps is None or refill_steps >= 4:
                    refill_steps = 0
            else:
                live[s] = (piece, left - 1)
    else:
        assert op == 3
        del live[slot]
    if not live:
        refill_steps = None

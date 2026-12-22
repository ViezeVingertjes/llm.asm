"""Run the real Qwen engine in QEMU on a simulated GPU (tests/sim_gpu.inc).

usage: engine_qemu.py EFI GGUF LOG [--tcg]

EFI is the Qwen image built with -DGPU_SIM and GGUF a tiny model from
mk_synth_qwen35.py. Boots from disk, lets the engine load the model and answer
its own first prompt, then chats over HTTP and at the console. No shader runs:
this checks everything around the GPU, not the text.
"""
import argparse
import json
import os
import struct
import tempfile
import time

from qemu_guest import boot, kvm_usable

SUPERBLOCK = 104 << 20          # where qwen35/pack_iso.sh puts it
TOKENS = 32

ap = argparse.ArgumentParser()
ap.add_argument("efi")
ap.add_argument("gguf")
ap.add_argument("log")
ap.add_argument("--tcg", action="store_true", help="do not use KVM")
a = ap.parse_args()
kvm = not a.tcg and kvm_usable()


def write_disk(path):
    with open(a.gguf, "rb") as f:
        model = f.read()
    with open(path, "wb") as f:
        f.seek(SUPERBLOCK)
        f.write(struct.pack("<8sQQQQ", b"ASMLGGUF", len(model), SUPERBLOCK + 4096, 0, 0))
        f.seek(SUPERBLOCK + 4096)
        f.write(model)
        f.truncate((f.tell() + 0xffff) & ~0xffff)


def chat(guest, stream, text="hello"):
    # Temperature 0: all logits are zero, and sampling could pick the end token
    return guest.request("POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": TOKENS, "temperature": 0, "stream": stream}, timeout=60)


def reply_done(guest, start):
    """Wait for the end of a console reply and the prompt after it."""
    guest.wait_for(b" tok | ", 60, start)       # only console replies print this
    guest.wait_for(b"You> ", 10, guest.log.index(b" tok | ", start))


def check(guest):
    guest.wait_for(b"Online", 60)
    reply_done(guest, guest.log.index(b"Online"))
    print("engine: ready, first prompt answered", flush=True)

    time.sleep(1)
    idle = guest.idle_percent(2)
    print(f"engine: idle host CPU {idle:.1f}%", flush=True)
    assert idle <= 15, "the chat prompt does not sleep"

    models = json.load(guest.request("GET", "/v1/models"))
    assert "Sim" in models["data"][0]["id"], models

    reply = json.load(chat(guest, False))
    assert reply["usage"]["completion_tokens"] == TOKENS, reply
    assert reply["choices"][0]["finish_reason"] == "length", reply

    events = [line[6:].strip() for line in chat(guest, True) if line.startswith(b"data: ")]
    assert events[-1] == b"[DONE]", events[-1]
    chunks = [json.loads(e)["choices"][0] for e in events[:-1]]
    assert chunks[-1]["finish_reason"] == "length", chunks[-1]
    assert len(chunks) > 1, "the reply came in one piece"

    reply = json.load(chat(guest, False, "too long " * 1000))
    assert reply["usage"]["completion_tokens"] == 0, reply
    assert reply["choices"][0]["finish_reason"] == "length", reply

    # At the console: a prompt that does not fit (the tools' own prompt is too long
    # for this model), then two replies that run until the context is full
    start = len(guest.log)
    guest.type("hello\r")
    reply_done(guest, start)
    assert b"conversation cleared" in guest.log[start:]
    start = len(guest.log)
    guest.type("/tools\r")
    guest.wait_for(b"OFF", 10, start)
    for _ in range(2):
        start = len(guest.log)
        guest.type("hello\r")
        reply_done(guest, start)
        assert b"[token limit reached]" in guest.log[start:]
    guest.type("/shutdown\r")
    assert guest.proc.wait(timeout=10) == 0


with tempfile.TemporaryDirectory(prefix="engine-qemu-", dir=os.environ.get("TMPDIR")) as work:
    disk = os.path.join(work, "model.img")
    write_disk(disk)
    guest = boot("engine", a.efi, work, kvm, cpus=4, memory="4G", http=True, devices=[
        "-drive", f"if=none,id=model,format=raw,file={disk}", "-device", "virtio-blk-pci,drive=model"])
    try:
        check(guest)
        print("engine: PASS")
    finally:
        guest.kill()
        with open(a.log, "wb") as f:
            f.write(guest.log)

"""Run the real Qwen engine in QEMU on a simulated GPU (tests/sim_gpu.inc).

usage: engine_qemu.py BUILD_DIR GGUF LOG [--scenario NAME] [--tcg]

BUILD_DIR holds engine-sim*.EFI, the Qwen image built with -DGPU_SIM, and GGUF is
a tiny model from mk_synth_qwen35.py. No shader runs: this checks everything
around the GPU, not the text.

Scenarios (default: all):
  chat    four CPUs: chat over HTTP and at the console, full contexts
  single  as chat with one CPU, which then runs the engine as well
  serve   other requests are answered while a reply is generated; chats queue
  stop    a GPU that takes 200 ms per launch: a long prompt can be cancelled
  ahead   the same GPU: typing goes on while the system prompt is read
  crash   the engine's CPU crashes in the middle of a reply
  hang    the GPU stops answering in the middle of a reply
  hang1   as hang with one CPU
"""
import argparse
import json
import os
import struct
import sys
import tempfile
import threading
import time
import traceback

from qemu_guest import boot, kvm_usable

SUPERBLOCK = 104 << 20          # where qwen35/pack_iso.sh puts it
TOKENS = 32

def write_disk(path):
    with open(a.gguf, "rb") as f:
        model = f.read()
    with open(path, "wb") as f:
        f.seek(SUPERBLOCK)
        f.write(struct.pack("<8sQQQQ", b"ASMLGGUF", len(model), SUPERBLOCK + 4096, 0, 0))
        f.seek(SUPERBLOCK + 4096)
        f.write(model)
        f.truncate((f.tell() + 0xffff) & ~0xffff)


def chat(guest, stream=False, text="hello", tokens=TOKENS):
    # Temperature 0: all logits are zero, and sampling could pick the end token
    return guest.request("POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": tokens, "temperature": 0, "stream": stream}, timeout=60)


def reply_done(guest, start):
    """Wait for the end of a console reply and the prompt after it."""
    guest.wait_for(b" tok | ", 60, start)       # only console replies print this
    guest.wait_for(b"You> ", 10, guest.log.index(b" tok | ", start))


def check_chat(guest):
    time.sleep(1)
    idle = guest.idle_percent(2)
    print(f"idle host CPU {idle:.1f}%", flush=True)
    assert idle <= 15, "the chat prompt does not sleep"

    models = json.load(guest.request("GET", "/v1/models"))
    assert "Sim" in models["data"][0]["id"], models

    reply = json.load(chat(guest))
    assert reply["usage"]["completion_tokens"] == TOKENS, reply
    assert reply["choices"][0]["finish_reason"] == "length", reply

    events = [line[6:].strip() for line in chat(guest, stream=True) if line.startswith(b"data: ")]
    assert events[-1] == b"[DONE]", events[-1]
    chunks = [json.loads(e)["choices"][0] for e in events[:-1]]
    assert chunks[-1]["finish_reason"] == "length", chunks[-1]
    assert len(chunks) > 1, "the reply came in one piece"

    reply = json.load(chat(guest, text="too long " * 1000))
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


def health(guest):
    """-> seconds until GET /health was answered"""
    t0 = time.monotonic()
    assert json.load(guest.request("GET", "/health"))["status"] == "ok"
    return time.monotonic() - t0


def check_serve(guest):
    done = []

    def generate(tokens):
        done.append(json.load(chat(guest, tokens=tokens))["usage"]["completion_tokens"])

    first = threading.Thread(target=generate, args=(1000,))
    second = threading.Thread(target=generate, args=(TOKENS,))
    first.start()
    time.sleep(0.2)
    second.start()
    times = []
    while first.is_alive():
        times.append(health(guest))
    second.join()
    # Not the slowest: QEMU's user network itself delays every 64th connection by 500 ms
    slow = sorted(times)[len(times) * 95 // 100]
    print(f"serve: {len(times)} requests during a reply, 95% within {slow * 1000:.0f} ms", flush=True)
    assert done == [1000, TOKENS], done
    assert len(times) > 20 and slow < 0.1


def check_stop(guest):
    start = len(guest.log)
    guest.type("/tools\r")
    guest.wait_for(b"OFF", 10, start)
    health(guest)                       # from here on, launches are slow
    start = len(guest.log)
    guest.type("long prompt " * 80 + "\r")
    guest.wait_for(b"Qwen3.5> ", 10, start)
    time.sleep(0.5)
    for _ in range(3):                  # the uptime counts on, between slow tokens too
        before = guest.screen()
        time.sleep(1.1)
        assert guest.screen() != before, "the display is frozen during a reply"
    t0 = time.monotonic()
    guest.type("\x1b")
    guest.wait_for(b"[stopped]", 10, start)
    took = time.monotonic() - t0
    print(f"stop: Esc took {took:.2f} s", flush=True)
    assert took < 1                     # the whole prompt takes 2 s or more


def check_ahead(guest):
    """The system prompt is read while the user types; a chat over HTTP goes first"""
    start = len(guest.log)
    guest.type("/tools\r")
    guest.wait_for(b"OFF", 10, start)
    health(guest)                       # from here on, launches are slow
    for esc in False, True:
        start = len(guest.log)
        guest.type("/clear\r")
        guest.wait_for(b"You> ", 10, start)
        guest.request("GET", "/", timeout=1).read()     # and so do the pages
        t0 = time.monotonic()
        start = len(guest.log)
        guest.type("/clear\rhello")     # no key gets lost while it stops reading
        guest.wait_for(b"You> hello", 10, start)
        took = time.monotonic() - t0
        print(f"ahead: typing took {took:.2f} s", flush=True)
        assert took < 1
        guest.type("\r")
        if esc:
            guest.type("\x1b")
            guest.wait_for(b"[stopped]", 10, start)
            guest.wait_for(b"You> ", 10, guest.log.index(b"[stopped]", start))
        else:
            guest.wait_for(b"Qwen3.5> ", 20, start)
            guest.type("\x1b")
            guest.wait_for(b"You> ", 20, start)
    assert json.load(chat(guest, tokens=2))["usage"]["completion_tokens"] == 2


def check_failure(guest):
    if guest.cpus > 1:
        reply = chat(guest, stream=True, tokens=1000)
        reply.readline()
        health(guest)                   # the next launch fails
        assert b"[DONE]" not in reply.read(), "a broken reply must not look complete"
    health(guest)
    try:
        chat(guest)
    except AssertionError as e:
        assert "503" in str(e), e
    else:
        raise AssertionError("chat still answers")
    start = len(guest.log)
    guest.type("hello\r")
    guest.wait_for(b"engine has stopped", 10, start)
    guest.wait_for(b"You> ", 10, guest.log.index(b"engine has stopped", start))
    before = guest.screen()
    guest.type("/help\r")
    time.sleep(0.5)
    assert guest.screen() != before, "the display is frozen"


# name: (image suffix, CPUs, check)
SCENARIOS = {
    "chat": ("", 4, check_chat),
    "single": ("", 1, check_chat),
    "serve": ("", 4, check_serve),
    "stop": ("-slow", 4, check_stop),
    "ahead": ("-slow", 4, check_ahead),
    "crash": ("-crash", 4, check_failure),
    "hang": ("-hang", 4, check_failure),
    "hang1": ("-hang", 1, check_failure),
}

ap = argparse.ArgumentParser()
ap.add_argument("build")
ap.add_argument("gguf")
ap.add_argument("log")
ap.add_argument("--scenario", choices=SCENARIOS)
ap.add_argument("--tcg", action="store_true", help="do not use KVM")
a = ap.parse_args()
kvm = not a.tcg and kvm_usable()


def run(name, disk, work):
    image, cpus, check = SCENARIOS[name]
    guest = boot(name, os.path.join(a.build, f"engine-sim{image}.EFI"), os.path.join(work, name), kvm,
                 cpus=cpus, memory="4G", http=True, devices=[
                     "-drive", f"if=none,id=model,format=raw,file={disk}", "-device", "virtio-blk-pci,drive=model"])
    try:
        guest.wait_for(b"Online", 60)
        guest.wait_for(b"You> ", 10, guest.log.index(b"Online"))
        guest.wait_for(b" http_reqs=", 15)      # the last line about the network
        check(guest)
        guest.type("/shutdown\r")
        assert guest.proc.wait(timeout=10) == 0
        print(f"{name}: PASS", flush=True)
    finally:
        guest.kill()
        with open(a.log, "ab") as f:
            f.write(f"=== {name}\n".encode() + guest.log)


open(a.log, "wb").close()
failed = False
with tempfile.TemporaryDirectory(prefix="engine-qemu-", dir=os.environ.get("TMPDIR")) as work:
    disk = os.path.join(work, "model.img")
    write_disk(disk)
    for name in [a.scenario] if a.scenario else SCENARIOS:
        try:
            run(name, disk, work)
        except Exception:
            traceback.print_exc()
            print(f"{name}: FAIL", flush=True)
            failed = True
sys.exit(failed)

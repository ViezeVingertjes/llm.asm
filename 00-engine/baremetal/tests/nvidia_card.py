"""Run shell commands in a guest that has the real GTX 1080 Ti; nvidia_card.sh gives it the card.

usage: nvidia_card.py EFI ROM LOG SECONDS CARD COMMAND...

CARD is its PCI address without the function, such as 03:00. Each command must bring
the prompt back within SECONDS. For "nvidia", all programs must pass too.

With MODEL_DISK in the environment, a disk made by qwen35/pack_usb.sh, EFI is the image
with the engine, and each COMMAND is a message for the model. MEMORY is what the guest
gets, by default 26G. SMP is QEMU's -smp.
"""
import json
import os
import re
import sys
import tempfile
import time

from qemu_guest import boot

efi, rom, log, limit, card, *commands = sys.argv[1:]
model = os.environ.get("MODEL_DISK")
screen = os.environ.get("SCREEN")       # PNG of the screen during a reply


def ask(guest, text, temperature):
    began = time.monotonic()
    reply = guest.request("POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": text}], "max_tokens": 128, "temperature": temperature, "stream": True},
        timeout=int(limit))
    times, parts = [], []
    for line in reply:
        if line.startswith(b"data: {"):
            delta = json.loads(line[6:])["choices"][0]["delta"]
            part = delta.get("content") or delta.get("reasoning_content")
            if part:
                times.append(time.monotonic())
                parts.append(part)
                if screen and len(parts) == 60:
                    guest.monitor(f"screendump {screen} -f png").close()
    assert len(times) > 1, "no reply"
    print(f"{text!r}: first after {times[0] - began:.2f} s, then {(len(times) - 1) / (times[-1] - times[0]):.1f}"
          f" pieces/s\n    {''.join(parts)!r}", flush=True)


with tempfile.TemporaryDirectory(prefix="nvidia-card-", dir=os.environ.get("TMPDIR")) as work:
    options = dict(cpus=4, memory="6G", devices=["-net", "none"])
    if model:
        options = dict(memory=os.environ.get("MEMORY", "26G"), smp=os.environ.get("SMP", "4"), http=True,
                       vga=os.environ.get("VGA", "std"), devices=[
            "-drive", f"if=none,id=model,format=raw,readonly=on,cache=none,aio=native,file={model}",
            "-device", "virtio-blk-pci,drive=model"])
        options["devices"] += os.environ.get("QEMU_MORE", "").split()
    options["devices"] += [
        "-device", "pcie-root-port,id=rp,chassis=1",
        "-device", f"vfio-pci,host={card}.0,bus=rp,addr=0.0,multifunction=on,romfile={rom}",
        "-device", f"vfio-pci,host={card}.1,bus=rp,addr=0.1"]
    guest = boot("card", efi, work, True, **options)
    try:
        if model:
            began = time.monotonic()
            guest.wait_for(b"Online", int(limit))
            guest.wait_for(b" http_reqs=", int(limit))
            print(f"ready after {time.monotonic() - began:.0f} s", flush=True)
            for at, text in enumerate(commands):
                ask(guest, text, at % 2 * 0.6)   # greedy and sampled
        else:
            guest.wait_for(b"m0> ", 120)
            for line in commands:
                began = time.monotonic()
                text = guest.command(line, int(limit))
                if line == "nvidia":
                    passed = re.search(r"programs passed=(\d+) of (\d+)", text)
                    assert passed and passed[1] == passed[2], "a program failed"
                print(f"{line}: PASS, {time.monotonic() - began:.1f} s")
    finally:
        guest.kill()
        with open(log, "wb") as f:
            f.write(guest.log)
print("nvidia card: PASS")

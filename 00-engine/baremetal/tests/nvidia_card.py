"""Run shell commands in a guest that has the real GTX 1080 Ti; nvidia_card.sh gives it the card.

usage: nvidia_card.py EFI ROM LOG SECONDS CARD COMMAND...

CARD is its PCI address without the function, such as 03:00. Each command must bring
the prompt back within SECONDS. For `nvidia`, all programs must pass too.
"""
import os
import re
import sys
import tempfile
import time

from qemu_guest import boot

efi, rom, log, limit, card, *commands = sys.argv[1:]
with tempfile.TemporaryDirectory(prefix="nvidia-card-", dir=os.environ.get("TMPDIR")) as work:
    guest = boot("card", efi, work, True, cpus=4, memory="6G", devices=[
        "-net", "none", "-device", "pcie-root-port,id=rp,chassis=1",
        "-device", f"vfio-pci,host={card}.0,bus=rp,addr=0.0,multifunction=on,romfile={rom}",
        "-device", f"vfio-pci,host={card}.1,bus=rp,addr=0.1"])
    try:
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

"""Start and end NVIDIA's driver core in QEMU/OVMF, without a card.

usage: nvidia_qemu.py LOG [EFI FAKE_EFI]

EFI is the image of TARGET=nvidia-gp102, FAKE_EFI the same built with -DNV_FAKE_GPU.
Without them there is nothing to test: they need NVIDIA's nv-kernel.o.

Scenarios:
  plain   EFI: the `nvidia` command starts and ends the core twice; it must reach the
          same stubs each time and give back all memory
  high    FAKE_EFI, with memory above 4 GiB: the command first tests our functions for
          the core (nv_os_test.inc). Then there is a card that only has its IDs, and
          another flaw each time (nv_fake_gpu.inc): the core must recognize it, fail to
          read its VBIOS, and end as cleanly
  tcg     the same with 2 GiB and without KVM
"""
import os
import re
import sys
import tempfile

from qemu_guest import boot, kvm_usable

PROMPT = b"m0> "
STARTED = ("rm_is_supported_device=0", "rm_init_private_state=1", "rm_init_event_locks=1",
           "vector=0x[1-9a-f][0-9a-f]", "starting the card", "Failed to copy vbios", "rm_init_adapter=0")
FLAWS = (  # what each run must print about the card, and what not
    (STARTED, "the length of BAR|screen waits"),
    (("BAR 0, it has 16 MiB", "BAR 1, it has 256 MiB", "BAR 3, it has 32 MiB") + STARTED, "screen waits"),
    (("gave BAR 3 no address",), "rm_is_supported_device"),
    (("screen waits until",) + STARTED, "no address"),
)
if len(sys.argv) == 2:
    sys.exit(print("nvidia: SKIP, no NV_KERNEL given"))
log, efi, fake_efi = sys.argv[1:]


def ends(text, count):
    """What was printed before each clean end, and after the last."""
    *parts, rest = re.split(r"NVIDIA: altstack=\w+ init=\w+ blocks=0{16} pages=0{16}\n", text)
    assert len(parts) == count, f"want {count} clean ends: {text}"
    assert text.count("altstack=0000000000000001 init=0000000000000001") == min(count, 3), text
    return parts, rest


def stubs(part):
    return re.findall(r"stub (\w+)", part)


def run(scenario):
    kvm = kvm_usable() and scenario != "tcg"
    with tempfile.TemporaryDirectory(prefix="nvidia-qemu-", dir=os.environ.get("TMPDIR")) as work:
        fake = scenario != "plain"
        guest = boot(scenario, fake_efi if fake else efi, work, kvm, cpus=2,
                     memory="6G" if scenario == "high" else "2G", devices=["-net", "none"])
        try:
            guest.wait_for(PROMPT, 300)
            for wanted, unwanted in FLAWS if fake else [((), "")] * 2:
                parts, rest = ends(guest.command("nvidia"), 4 if fake else 2)
                if fake:
                    tested = parts.pop(0)
                    assert "functions tested, errors: 0\n" in tested, tested
                    # Without a card the first program gets as far as asking for it
                    for part in parts[:2]:
                        assert "FAIL 1 card: ioctl RM_CONTROL command 0x205" in part, part
                        assert "no high clocks to check the voltage sensors, error 0x" in part, part
                    for line in ("in the list=1", "NVIDIA GeForce GTX 1080 Ti") + wanted:
                        assert re.search(line + r"\b", parts[2]), f"no {line}: {parts[2]}"
                    assert not re.search(unwanted, parts[2]), parts[2]
                else:
                    assert "no GP102" in rest, rest
                assert stubs(parts[0]) and stubs(parts[0]) == stubs(parts[1]), parts
            print(f"{scenario}: stubs reached: {' '.join(dict.fromkeys(s for p in parts for s in stubs(p)))}")
            before = guest.screen()
            assert re.search(r"here=0{15}F other=0{15}F", guest.command("threads"))
            assert re.search(r"passed=0{15}F", guest.command("memory"))
            assert guest.screen() != before, "the screen did not come back"
            assert b"exception" not in guest.log
            print(f"{scenario}: PASS", flush=True)
        finally:
            guest.kill()
            with open(log, "ab") as f:
                f.write(f"=== {scenario}\n".encode() + guest.log)


open(log, "wb").close()
for name in ("plain", "high", "tcg"):
    run(name)
print("nvidia: PASS")

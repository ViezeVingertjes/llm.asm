"""Boot the loader in QEMU/OVMF without a GPU: CPU start-up, threads, idle sleep, input, HTTP.

usage: loader_qemu.py EFI LOG [--scenario NAME] [--max-idle PERCENT] [--fault-efi EFI EFI] [--tcg]

Scenarios (default: all that this host can run):
  plain   four CPUs, 6 GiB: each CPU must run a job, then sleep; no NIC
  tcg     the same without KVM, where a CPU surely keeps a mapping until told not to
  fault1  EFI built with -DCPU_FAULT_TEST=1: the job crashes on one CPU, a thread
          overruns its stack on the next, four more misuse the page allocator, and one
          reads past a view of pages; the rest must carry on (needs --fault-efi)
  fault2  the same with -DCPU_FAULT_TEST=2: instead of the overrun, a CPU crashes
          with the scheduler's lock while the boot CPU runs a thread
  net     one CPU, e1000: the cable is plugged in after the prompt appears, and
          HTTP must still answer while the prompt sleeps
  lan     as net, on a segment with 100 broadcast frames per second and no DHCP
  x2apic  four CPUs, firmware hands over in x2APIC mode (KVM only)
  c1e     AMD family 10h, where HLT can stop the timer: must poll, not sleep

Each run boots to the shell, measures the host CPU time QEMU uses over 4 s at
the prompt, types commands, runs the self-test and powers off through ACPI S5.
KVM is used when /dev/kvm is writable, else TCG.
"""
import argparse
import http.client
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time

from qemu_guest import boot, kvm_usable

PROMPT = b"m0> "
SCENARIOS = ("plain", "tcg", "fault1", "fault2", "net", "lan", "x2apic", "c1e")
FAULTS = {"fault1": "E", "fault2": "6"}     # and the exception that ends the threads
ap = argparse.ArgumentParser()
ap.add_argument("efi")
ap.add_argument("log")
ap.add_argument("--scenario", choices=SCENARIOS)
ap.add_argument("--max-idle", type=float, default=15.0)
ap.add_argument("--fault-efi", nargs=len(FAULTS))
ap.add_argument("--tcg", action="store_true", help="do not use KVM")
a = ap.parse_args()
kvm = not a.tcg and kvm_usable()


class Lan:
    """A network segment on which another host broadcasts 100 ARP requests per second."""

    def __init__(self):
        # QEMU sends each datagram that arrives here to the guest as one frame.
        self.wire = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.wire.bind(("127.0.0.1", 0))
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind(("127.0.0.1", 0))
            self.guest = s.getsockname()
        self.devices = ["-netdev", f"socket,id=n0,udp=127.0.0.1:{self.wire.getsockname()[1]},"
                        f"localaddr=127.0.0.1:{self.guest[1]}", "-device", "e1000,netdev=n0,romfile="]

    def chatter(self, stop):
        arp = (b"\xff" * 6 + b"\x52\x54\0\0\0\x01" + b"\x08\x06\0\x01\x08\0\x06\x04\0\x01"
               + b"\x52\x54\0\0\0\x01" + bytes([192, 168, 1, 7]) + bytes(6) + bytes([192, 168, 1, 8]))
        while not stop.wait(0.01):
            self.wire.sendto(arp.ljust(60, b"\0"), self.guest)


def command(guest, line, timeout=10):
    """Type a shell command; return its output and the time to the next prompt."""
    start, t0 = len(guest.log), time.monotonic()
    guest.type(line + "\r")
    guest.wait_for(PROMPT, timeout, start)
    return guest.log[start:].decode(errors="replace"), time.monotonic() - t0


def fields(text):
    return [int(v, 16) for v in re.findall(r"=([0-9A-F]{16})", text)]


def run(scenario):
    with tempfile.TemporaryDirectory(prefix="loader-qemu-", dir=os.environ.get("TMPDIR")) as work:
        fault = scenario in FAULTS
        options = {"cpus": 9 if fault else 4 if scenario in ("plain", "tcg", "x2apic") else 1, "devices": ["-net", "none"]}
        if scenario == "plain":
            options["memory"] = "6G"            # some of it above 4 GiB
        if scenario == "net":
            options.update(http=True, devices=[])
        if scenario == "lan":
            lan = Lan()
            options["devices"] = lan.devices
        if scenario == "x2apic":
            # OVMF switches to x2APIC mode when more than 255 CPUs are possible.
            options.update(machine="q35,kernel-irqchip=split", smp="4,maxcpus=288")
            options["devices"] += ["-device", "intel-iommu,intremap=on,eim=on"]
        if scenario == "c1e":
            options["cpu"] = "phenom,vendor=AuthenticAMD"
        # This device sends interrupts on request. Once on a bus that is far away
        edu = ["-device", "edu"]
        if scenario == "plain":
            edu = ["-device", "pxb-pcie,id=far,bus_nr=64,bus=pcie.0",
                   "-device", "pcie-root-port,id=farport,bus=far,chassis=1", "-device", "edu,bus=farport"]
        options["devices"] += edu
        guest = boot(scenario, dict(zip(FAULTS, a.fault_efi))[scenario] if fault else a.efi, work, kvm and scenario != "tcg", **options)
        try:
            if scenario == "net":
                guest.monitor("set_link n0 off").close()
            guest.wait_for(PROMPT, 60)
            if scenario in ("net", "lan"):
                # The prompt does not wait for the address, which appears later
                assert b"http://" not in guest.log, "the prompt waited for the network"
                guest.type("hel")               # must survive the message
                if scenario == "net":
                    # Without a link: the static address, and DHCP once there is one
                    guest.wait_for(b"(STATIC)", 30)
                    guest.monitor("set_link n0 on").close()
                address = b"(DHCP)" if scenario == "net" else b"(STATIC)"
                guest.wait_for(address, 15)
                guest.wait_for(PROMPT + b"hel", 5, guest.log.index(address))
                assert "help" in command(guest, "p")[0]
            stop = threading.Event()
            if scenario == "lan":
                threading.Thread(target=lan.chatter, args=(stop,), daemon=True).start()
            time.sleep(1)
            idle = guest.idle_percent()
            stop.set()
            print(f"{scenario}: idle host CPU {idle:.1f}%", flush=True)
            sleeps = scenario != "c1e"
            assert not sleeps or idle <= a.max_idle, f"idle prompt uses {idle:.1f}% of a CPU (limit {a.max_idle}%)"

            status, _ = command(guest, "idle")
            values = dict((k, int(v, 16)) for k, v in re.findall(r"(\w+)=([0-9A-F]{16})", status))
            # Naps of 1 ms, or 4 ms without a NIC, over the 5 s at the prompt; far fewer
            # means they run long
            least = 2000 if scenario in ("net", "lan") else 800
            assert values["sleeps"] > least if sleeps else values["sleeps"] == 0, status
            assert values["ticks"] >= values["sleeps"] and values["stray"] == 0, status
            assert values["x2apic"] == (scenario == "x2apic"), status
            cpus, _ = command(guest, "cpus")
            found = fields(cpus)
            good = guest.cpus - fault
            assert found[-3:] == [guest.cpus, good, good], f"want {guest.cpus} CPUs found, {good} good: {cpus}"
            threads, _ = command(guest, "threads")
            if fault:
                # A page fault from the overrun, or an invalid opcode; and no more threads
                assert f"vector=000000000000000{FAULTS[scenario]}" in threads and fields(threads)[-1] == 0, threads
                threads, _ = command(guest, "threads")
                assert fields(threads) == [0, 0], f"threads ran after the crash: {threads}"
            else:
                want = [15, 15 if guest.cpus > 1 else 0]
                assert fields(threads) == want, f"want all four parts (F) passed: {threads}"
            if scenario == "fault2":            # the rest is as in fault1
                guest.type("shutdown\r")
                assert guest.proc.wait(timeout=10) == 0
                print(f"{scenario}: PASS", flush=True)
                return
            memory, _ = command(guest, "memory", 30)
            if fault:
                # One CPU after the other frees pages twice, the middle of a block, and
                # a page of the kernel: invalid opcode, and nothing lost
                for memory in memory, command(guest, "memory", 30)[0], command(guest, "memory", 30)[0]:
                    assert "vector=0000000000000006" in memory and fields(memory)[-1] == 11, memory
            else:
                assert fields(memory)[-1] == 15, f"want all four parts (F) passed: {memory}"
                # Small blocks are used again, so the heap stops growing
                memory, _ = command(guest, "memory", 30)
                free, heap, passed = fields(memory)
                assert free > 10000 and 0 < heap < 200 and passed == 15, memory
            maps, _ = command(guest, "maps", 30)
            want = [15, 15 if guest.cpus > 1 else 0]
            assert fields(maps)[-2:] == want, f"want all four parts (F) passed: {maps}"
            assert ("vector=000000000000000E" in maps) == fault, maps
            irqs, _ = command(guest, "irqs", 30)
            if fault:
                want = [0, 0]                   # there are no more threads
            assert fields(irqs) == want, f"want all four parts (F) passed: {irqs}"
            before = guest.screen()
            command(guest, "help")
            assert guest.screen() != before, "the display no longer shows shell output"
            before = guest.screen()
            guest.type("x\x7f")
            guest.wait_for(b"x\b \b", 5)
            assert guest.screen() == before, "a backspace leaves the character on the display"
            slowest = max(command(guest, "help")[1] for _ in range(10))
            print(f"{scenario}: slowest of 10 'help' round trips {slowest * 1000:.0f} ms")
            assert slowest < 0.25

            if scenario == "lan":
                received = int(re.search(r"rx_pkts=(\d+)", command(guest, "net")[0])[1])
                assert received > 300, f"guest saw only {received} broadcast frames"
            if scenario == "net":
                times = []
                for _ in range(10):
                    t0 = time.monotonic()
                    guest.request("GET", "/v1/models").read()
                    times.append(time.monotonic() - t0)
                print(f"net: slowest of 10 HTTP requests {max(times) * 1000:.0f} ms")
                assert max(times) < 0.25

            result, _ = command(guest, "selftest", 30)
            assert "exception vector=0000000000000003" in result and "selftest PASS" in result, result
            if fault:
                # Another CPU crashes while it changes the free lists: only that memory is lost
                memory, _ = command(guest, "memory", 30)
                assert "vector=0000000000000006" in memory and fields(memory)[-1] == 1, memory
            guest.type("shutdown\r")
            assert guest.proc.wait(timeout=10) == 0
            print(f"{scenario}: PASS", flush=True)
        finally:
            guest.kill()
            with open(a.log, "ab") as f:
                f.write(f"=== {scenario}\n".encode() + guest.log)


open(a.log, "wb").close()
failed = False
for name in [a.scenario] if a.scenario else SCENARIOS:
    if name in FAULTS and not a.fault_efi:
        print(f"{name}: SKIP (needs --fault-efi)")
        continue
    if name == "tcg" and not kvm and not a.scenario:
        print("tcg: SKIP (same as plain)")
        continue
    if name == "x2apic" and not kvm:
        print("x2apic: SKIP (needs KVM)")
        continue
    try:
        run(name)
    except (AssertionError, KeyError, OSError, http.client.HTTPException, subprocess.TimeoutExpired) as e:
        print(f"{name}: FAIL: {type(e).__name__}: {e}", flush=True)
        failed = True
sys.exit(failed)

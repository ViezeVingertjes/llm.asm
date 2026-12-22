"""Boot the loader in QEMU/OVMF without a GPU: CPU start-up, idle sleep, input, HTTP.

usage: loader_qemu.py EFI LOG [--scenario NAME] [--max-idle PERCENT] [--fault-efi EFI] [--tcg]

Scenarios (default: all that this host can run):
  plain   four CPUs: each must run a job, then sleep; no NIC
  fault   as plain with EFI built with -DCPU_FAULT_TEST: the job crashes on one
          CPU, and the others must carry on (needs --fault-efi)
  net     one CPU, e1000: HTTP must still answer while the prompt sleeps
  lan     as net, on a segment with 100 broadcast frames per second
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
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

from ovmf import resolve_ovmf

PROMPT = b"m0> "
ap = argparse.ArgumentParser()
ap.add_argument("efi")
ap.add_argument("log")
ap.add_argument("--scenario", choices=("plain", "fault", "net", "lan", "x2apic", "c1e"))
ap.add_argument("--max-idle", type=float, default=15.0)
ap.add_argument("--fault-efi")
ap.add_argument("--tcg", action="store_true", help="do not use KVM")
a = ap.parse_args()
kvm = not a.tcg and os.access("/dev/kvm", os.R_OK | os.W_OK)
code, vars_template = resolve_ovmf(None, None)


class Guest:
    def __init__(self, scenario, work):
        esp = os.path.join(work, "esp/EFI/BOOT")
        os.makedirs(esp)
        shutil.copyfile(a.fault_efi if scenario == "fault" else a.efi, os.path.join(esp, "BOOTX64.EFI"))
        shutil.copyfile(vars_template, os.path.join(work, "vars.fd"))
        self.cpus = 4 if scenario in ("plain", "fault", "x2apic") else 1
        machine, smp, extra = "q35", str(self.cpus), ["-net", "none"]
        if scenario == "net":
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                self.port = s.getsockname()[1]
            extra = ["-netdev", f"user,id=n0,hostfwd=tcp:127.0.0.1:{self.port}-:8080",
                     "-device", "e1000,netdev=n0,romfile="]
        if scenario == "lan":
            # QEMU sends each datagram that arrives here to the guest as one frame.
            self.wire = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.wire.bind(("127.0.0.1", 0))
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.bind(("127.0.0.1", 0))
                self.guest_wire = s.getsockname()
            extra = ["-netdev", f"socket,id=n0,udp=127.0.0.1:{self.wire.getsockname()[1]},"
                     f"localaddr=127.0.0.1:{self.guest_wire[1]}", "-device", "e1000,netdev=n0,romfile="]
        if scenario == "x2apic":
            # OVMF switches to x2APIC mode when more than 255 CPUs are possible.
            machine, smp = "q35,kernel-irqchip=split", "4,maxcpus=288"
            extra += ["-device", "intel-iommu,intremap=on,eim=on"]
        self.work = work
        self.log = b""
        self.proc = subprocess.Popen(
            ["qemu-system-x86_64", "-machine", f"{machine},accel={'kvm' if kvm else 'tcg'}",
             "-cpu", "phenom,vendor=AuthenticAMD" if scenario == "c1e" else "host" if kvm else "max", "-m", "2G", "-smp", smp, "-vga", "std",
             "-display", "none", "-serial", "stdio",
             "-monitor", f"unix:{work}/monitor,server,nowait", "-no-reboot", *extra,
             "-drive", f"if=pflash,unit=0,format=raw,readonly=on,file={code}",
             "-drive", f"if=pflash,unit=1,format=raw,file={work}/vars.fd",
             "-drive", f"format=raw,file=fat:rw:{work}/esp"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        os.set_blocking(self.proc.stdout.fileno(), False)

    def pump(self):
        self.log += self.proc.stdout.read() or b""

    def wait_for(self, text, timeout, start=0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.pump()
            if text in self.log[start:]:
                return
            if self.proc.poll() is not None:
                break
            time.sleep(0.002)
        raise AssertionError(f"no {text!r} within {timeout} s")

    def command(self, line, timeout=10):
        """Type a command; return its output and the time to the next prompt."""
        start, t0 = len(self.log), time.monotonic()
        self.proc.stdin.write(line.encode() + b"\r")
        self.proc.stdin.flush()
        self.wait_for(PROMPT, timeout, start)
        return self.log[start:].decode(errors="replace"), time.monotonic() - t0

    def chatter(self, stop):
        """Broadcast ARP requests for another host, 100 per second."""
        arp = (b"\xff" * 6 + b"\x52\x54\0\0\0\x01" + b"\x08\x06\0\x01\x08\0\x06\x04\0\x01"
               + b"\x52\x54\0\0\0\x01" + bytes([192, 168, 1, 7]) + bytes(6) + bytes([192, 168, 1, 8]))
        while not stop.wait(0.01):
            self.wire.sendto(arp.ljust(60, b"\0"), self.guest_wire)

    def screen(self):
        """The pixels on the display right now."""
        path = os.path.join(self.work, "screen.ppm")
        with socket.socket(socket.AF_UNIX) as s:
            s.connect(os.path.join(self.work, "monitor"))
            s.sendall(f"screendump {path}\n".encode())
            end = time.monotonic() + 5
            size = -1
            while time.monotonic() < end:       # complete once it stops growing
                time.sleep(0.1)
                now = os.path.getsize(path) if os.path.exists(path) else -1
                if now > 0 and now == size:
                    break
                size = now
        with open(path, "rb") as f:
            pixels = f.read()
        os.remove(path)
        return pixels

    def cpu_seconds(self):
        with open(f"/proc/{self.proc.pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def boot(scenario, work):
    """Start a guest. OVMF under KVM sometimes locks up before it loads any image
    (seen in about 1 of 10 boots, on unrelated images too), so restart only then:
    a hang after the firmware has started the loader stays a failure."""
    for attempt in range(5):
        guest = Guest(scenario, os.path.join(work, str(attempt)))
        try:
            guest.wait_for(b"BdsDxe: starting", 20 if kvm else 90)
            return guest
        except AssertionError:
            guest.proc.kill()
            guest.proc.wait()
            print(f"{scenario}: firmware never started the loader, restarting", flush=True)
    raise AssertionError("firmware never started the loader in 5 boots")


def run(scenario):
    with tempfile.TemporaryDirectory(prefix="loader-qemu-", dir=os.environ.get("TMPDIR")) as work:
        guest = boot(scenario, work)
        try:
            guest.wait_for(PROMPT, 60)
            stop = threading.Event()
            if scenario == "lan":
                threading.Thread(target=guest.chatter, args=(stop,), daemon=True).start()
            time.sleep(1)
            t0, c0 = time.monotonic(), guest.cpu_seconds()
            time.sleep(4)
            idle = 100 * (guest.cpu_seconds() - c0) / (time.monotonic() - t0)
            stop.set()
            print(f"{scenario}: idle host CPU {idle:.1f}%", flush=True)
            sleeps = scenario != "c1e"
            assert not sleeps or idle <= a.max_idle, f"idle prompt uses {idle:.1f}% of a CPU (limit {a.max_idle}%)"

            status, _ = guest.command("idle")
            values = dict((k, int(v, 16)) for k, v in re.findall(r"(\w+)=([0-9A-F]{16})", status))
            # Naps of 1 ms over the 5 s at the prompt; far fewer means they run long
            assert values["sleeps"] > 2000 if sleeps else values["sleeps"] == 0, status
            assert values["ticks"] >= values["sleeps"] and values["stray"] == 0, status
            assert values["x2apic"] == (scenario == "x2apic"), status
            cpus, _ = guest.command("cpus")
            found = [int(v, 16) for v in re.findall(r"=([0-9A-F]{16})", cpus)]
            good = guest.cpus - (scenario == "fault")
            assert found[-3:] == [guest.cpus, good, good], f"want {guest.cpus} CPUs found, {good} good: {cpus}"
            before = guest.screen()
            guest.command("help")
            assert guest.screen() != before, "the display no longer shows shell output"
            slowest = max(guest.command("help")[1] for _ in range(10))
            print(f"{scenario}: slowest of 10 'help' round trips {slowest * 1000:.0f} ms")
            assert slowest < 0.25

            if scenario == "lan":
                received = int(re.search(r"rx_pkts=(\d+)", guest.command("net")[0])[1])
                assert received > 300, f"guest saw only {received} broadcast frames"
            if scenario == "net":
                token = re.search(rb"Bearer ([0-9a-f]{32})", guest.log)[1].decode()
                times = []
                for _ in range(10):
                    t0 = time.monotonic()
                    conn = http.client.HTTPConnection("127.0.0.1", guest.port, timeout=10)
                    conn.request("GET", "/v1/models", headers={
                        "Host": "10.0.2.15:8080", "Authorization": f"Bearer {token}"})
                    reply = conn.getresponse()
                    assert reply.status == 200, reply.status
                    reply.read()
                    conn.close()
                    times.append(time.monotonic() - t0)
                print(f"net: slowest of 10 HTTP requests {max(times) * 1000:.0f} ms")
                assert max(times) < 0.25

            result, _ = guest.command("selftest", 30)
            assert "exception vector=0000000000000003" in result and "selftest PASS" in result, result
            guest.proc.stdin.write(b"shutdown\r")
            guest.proc.stdin.flush()
            assert guest.proc.wait(timeout=10) == 0
            print(f"{scenario}: PASS", flush=True)
        finally:
            if guest.proc.poll() is None:
                guest.proc.kill()
                guest.proc.wait()
            guest.pump()
            with open(a.log, "ab") as f:
                f.write(f"=== {scenario}\n".encode() + guest.log)


open(a.log, "wb").close()
failed = False
for name in [a.scenario] if a.scenario else ["plain", "fault", "net", "lan", "x2apic", "c1e"]:
    if name == "fault" and not a.fault_efi:
        print("fault: SKIP (needs --fault-efi)")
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

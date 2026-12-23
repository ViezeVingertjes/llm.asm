"""A QEMU/OVMF guest that boots one EFI image, for the loader and engine tests."""
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import time

from ovmf import resolve_ovmf


def kvm_usable():
    return os.access("/dev/kvm", os.R_OK | os.W_OK)


class Guest:
    def __init__(self, efi, work, kvm, cpus=1, machine="q35", smp=None, cpu=None, memory="2G", http=False, vga="std", devices=()):
        code, vars_template = resolve_ovmf(None, None)
        esp = os.path.join(work, "esp/EFI/BOOT")
        os.makedirs(esp)
        shutil.copyfile(efi, os.path.join(esp, "BOOTX64.EFI"))
        shutil.copyfile(vars_template, os.path.join(work, "vars.fd"))
        if http:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                self.port = s.getsockname()[1]
            devices = ["-netdev", f"user,id=n0,hostfwd=tcp:127.0.0.1:{self.port}-:8080",
                       "-device", "e1000,netdev=n0,romfile=", *devices]
        self.cpus = cpus
        self.work = work
        self.log = b""
        self.proc = subprocess.Popen(
            ["qemu-system-x86_64", "-machine", f"{machine},accel={'kvm' if kvm else 'tcg'}",
             "-cpu", cpu or ("host" if kvm else "max"), "-m", memory, "-smp", smp or str(cpus), "-vga", vga,
             "-display", "none", "-serial", "stdio",
             "-monitor", f"unix:{work}/monitor,server,nowait", "-no-reboot", *devices,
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

    def type(self, text):
        self.proc.stdin.write(text.encode())
        self.proc.stdin.flush()

    def command(self, line, timeout=300):
        """Give the shell a command; what it printed, once the prompt is back."""
        start = len(self.log)
        self.type(line + "\r")
        self.wait_for(b"m0> ", timeout, start)
        return self.log[start:].decode(errors="replace").replace("\r", "")

    def request(self, method, path, body=None, timeout=10):
        """Send an HTTP request with the token from the guest's log; return the open reply."""
        token = re.search(rb"Bearer ([0-9a-f]{32})", self.log)[1].decode()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        conn.request(method, path, body and json.dumps(body), {
            "Host": "10.0.2.15:8080", "Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        reply = conn.getresponse()
        assert reply.status == 200, f"{method} {path}: {reply.status}"
        return reply

    def monitor(self, line):
        """Give QEMU a command; the connection to close once it is done."""
        s = socket.socket(socket.AF_UNIX)
        s.connect(os.path.join(self.work, "monitor"))
        s.sendall(f"{line}\n".encode())
        return s

    def screen(self):
        """The pixels on the display right now."""
        path = os.path.join(self.work, "screen.ppm")
        with self.monitor(f"screendump {path}"):
            end = time.monotonic() + 30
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

    def idle_percent(self, seconds=4):
        """Host CPU time QEMU uses, in percent of one CPU."""
        t0, c0 = time.monotonic(), self.cpu_seconds()
        time.sleep(seconds)
        return 100 * (self.cpu_seconds() - c0) / (time.monotonic() - t0)

    def kill(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.pump()


def boot(name, efi, work, kvm, **options):
    """Start a guest. OVMF under KVM sometimes locks up before it loads any image
    (seen in about 1 of 10 boots, on unrelated images too), so restart only then:
    a hang after the firmware has started the loader stays a failure."""
    for attempt in range(5):
        guest = Guest(efi, os.path.join(work, str(attempt)), kvm, **options)
        try:
            guest.wait_for(b"BdsDxe: starting", 60 if kvm else 90)
            return guest
        except AssertionError:
            if guest.proc.poll() is not None:
                guest.pump()
                raise AssertionError("QEMU ended: " + guest.log[-500:].decode(errors="replace"))
            guest.kill()
            print(f"{name}: firmware never started the loader, restarting", flush=True)
    raise AssertionError("firmware never started the loader in 5 boots")

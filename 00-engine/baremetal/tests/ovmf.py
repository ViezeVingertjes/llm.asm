"""Find a matching OVMF code/vars pair for the QEMU tests (OVMF_CODE/OVMF_VARS override it)."""
import os

OVMF_PAIRS = [
    ("/usr/share/OVMF/OVMF_CODE_4M.fd", "/usr/share/OVMF/OVMF_VARS_4M.fd"),
    ("/usr/share/OVMF/OVMF_CODE.fd", "/usr/share/OVMF/OVMF_VARS.fd"),
    ("/usr/share/edk2/x64/OVMF_CODE.4m.fd", "/usr/share/edk2/x64/OVMF_VARS.4m.fd"),
    ("/usr/share/edk2/x64/OVMF_CODE.fd", "/usr/share/edk2/x64/OVMF_VARS.fd"),
    ("/usr/share/qemu/OVMF.fd", "/usr/share/qemu/OVMF_VARS.fd"),
    ("/opt/homebrew/share/qemu/edk2-x86_64-code.fd", "/opt/homebrew/share/qemu/edk2-i386-vars.fd"),
    ("/usr/local/share/qemu/edk2-x86_64-code.fd", "/usr/local/share/qemu/edk2-i386-vars.fd"),
]


def resolve_ovmf(code_arg, vars_arg):
    code = code_arg or os.environ.get("OVMF_CODE")
    vsrc = vars_arg or os.environ.get("OVMF_VARS")
    if code and vsrc:
        return code, vsrc
    if code or vsrc:
        target = os.path.realpath(code or vsrc)
        for c, v in OVMF_PAIRS:
            if code and os.path.exists(c) and os.path.realpath(c) == target and os.path.exists(v):
                return code, v
            if vsrc and os.path.exists(v) and os.path.realpath(v) == target and os.path.exists(c):
                return c, vsrc
        raise FileNotFoundError(
            "partial OVMF override has no matching pair; pass both --ovmf-code and --ovmf-vars (or OVMF_CODE and OVMF_VARS)"
        )
    for c, v in OVMF_PAIRS:
        if os.path.exists(c) and os.path.exists(v):
            return c, v
    raise FileNotFoundError("OVMF firmware not found; pass --ovmf-code/--ovmf-vars or set OVMF_CODE/OVMF_VARS")

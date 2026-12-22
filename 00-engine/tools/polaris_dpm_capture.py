#!/usr/bin/env python3
"""Capture the Polaris SMU DPM state that Linux amdgpu built, for bare metal.

    sudo python3 tools/polaris_dpm_capture.py 0000:01:00.0         baremetal/drivers/amd_polaris10/boards/b0100.inc [sclk-levels]

Run on Linux with amdgpu driving the card (debugfs mounted). It reads, through
/sys/kernel/debug/dri/<pci>/amdgpu_regs_smc and amdgpu_regs:
  - the SMC firmware header (to check bare metal runs the same SMC image);
  - the SMC SRAM tables the driver uploads (smu7_copy_bytes_to_smc): VFT,
    MC arb DRAM timings, the DPM table from SystemFlags on (the PID
    controllers before it belong to the firmware), fan table, the driver-set
    soft registers and the PM fuses;
  - the SMC-indirect power registers smu7_enable_dpm_tasks programs;
  - the AVFS tables polaris10_populate_avfs_parameters uploads outside the
    DPM table (AvfsMeanNSigma, AvfsSclkOffsetTable), and from the VBIOS
    ASIC_ProfilingInfo v3.6 the PPSMC_MSG_SetGBDroopSettings argument and
    whether ApplyAvfsCksOffVoltage is sent (always on P20/P21 parts);
  - for PowerTune: the DIDT registers smu7_enable_didt_config left (SQ, DB,
    TD, TCP control, stall, tuning and weights) and the VBIOS PowerTune
    table's TDP (smu7_power_control_set_level);
  - the highest SCLK/MCLK DPM level from sysfs;
  - the PCI subsystem ids and an FNV-1a hash of the VBIOS identity strings
    (AMD part number, chip, bus, memory: atom_get_vbios_pn's), which M4
    also checks, so a capture is never used on another board model or VBIOS.
The optional sclk-levels limits the SCLK DPM levels M4 ramps through (for a
card that is not stable at its top level); default all of them.
The output is one board descriptor. The tables hold this chip's fused
voltages: they are only valid on this machine, for the card at that PCI
address. Captures stay local: list them in the git-ignored
drivers/amd_polaris10/boards/local.inc and build with -DPOL_DPM_LOCAL (see
polaris_dpm_board.inc).
"""
import glob
import os
import struct
import sys

HDR = 0x20000
# (name, first SMC address, end) - see SMU74_Firmware_Header / smu74_discrete.h
FW_FIELDS = ["SoftRegisters", "DpmTable", "FanTable", "mcArbDramTimingTable",
             "PmFuseTable", "VftTable"]
FW_INDEX = {"SoftRegisters": 12, "DpmTable": 13, "FanTable": 14,
            "mcArbDramTimingTable": 18, "PmFuseTable": 19, "VftTable": 22,
            "AvfsMeanNSigma": 26, "AvfsSclkOffsetTable": 27}
DPM_SYSTEMFLAGS = 108      # offsetof(SMU74_Discrete_DpmTable, SystemFlags)
DPM_SIZE = 1884
ARB_SIZE = 384
FAN_SIZE = 36
FUSE_SIZE = 176
SOFT_DRIVER_BYTES = 100    # soft registers up to the activity counters
AVFS_MNS_SIZE = 28         # AVFS_meanNsigma_t
AVFS_SCLK_SIZE = 16        # AVFS_Sclk_Offset_t
# ASICID_IS_P20 / ASICID_IS_P21 (amdgpu.h): parts that always apply the AVFS
# CKS-off voltages
P20_P21 = {0x67DF: {0xE3, 0xE4, 0xE5, 0xE7, 0xEF}, 0x6FDF: {0xE7, 0xEF, 0xFF},
           0x67EF: {0xE0, 0xE5}, 0x67FF: {0xCF, 0xEF, 0xFF}}


DIDT_REGS = [b + i for b in (0x00, 0x20, 0x40, 0x60)
             for i in (0x01, 0x02, 0x03, 0x04, 0x05, 0x10, 0x11, 0x12, 0x00)]


def vbios_tdp(dbg):
    """usTDP (W) of the PowerPlay table's PowerTune table."""
    b = open(f"{dbg}/amdgpu_vbios", "rb").read()
    rom = struct.unpack_from("<H", b, 0x48)[0]
    mdt = struct.unpack_from("<H", b, rom + 0x20)[0]
    pp = struct.unpack_from("<H", b, mdt + 4 + 2 * 15)[0]   # PowerPlayInfo
    pt = pp + struct.unpack_from("<H", b, pp + 57)[0]        # usPowerTuneTableOffset
    return struct.unpack_from("<H", b, pt + 1)[0]


def avfs_vbios(dbg, did, rev):
    """SetGBDroopSettings argument and ApplyAvfsCksOffVoltage, as
    polaris10_populate_avfs_parameters derives them."""
    b = open(f"{dbg}/amdgpu_vbios", "rb").read()
    rom = struct.unpack_from("<H", b, 0x48)[0]
    mdt = struct.unpack_from("<H", b, rom + 0x20)[0]
    t = struct.unpack_from("<H", b, mdt + 4 + 2 * 31)[0]     # ASIC_ProfilingInfo
    size, fr, cr = struct.unpack_from("<HBB", b, t)
    assert (fr, cr) == (3, 6), f"ASIC_ProfilingInfo v{fr}.{cr}, expected 3.6"
    e = t + size        # the v3.6 table ends with the enable bytes
    cksoff_vd, ckson_vd, fuse_cksoff, fuse_ckson = b[e - 8:e - 4]
    droop = ckson_vd | cksoff_vd << 1 | fuse_ckson << 2 | fuse_cksoff << 3
    cks_off = b[e - 2] == 1 or rev in P20_P21.get(did, ())
    return droop, int(cks_off)

IX_REGS = [
    ("CG_STATIC_SCREEN_PARAMETER", 0xC0200044),
    ("CG_DISPLAY_GAP_CNTL", 0xC0200060),
    ("CG_THERMAL_CTRL", 0xC0300004),
    ("CG_THERMAL_INT", 0xC030000C),
    ("CG_FDO_CTRL2", 0xC030006C),
    ("CG_TACH_CTRL", 0xC0300070),
] + [(f"CG_FREQ_TRAN_VOTING_{i}", 0xC02001A8 + 4 * i) for i in range(8)]


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    pci, out = sys.argv[1:3]
    dbg = f"/sys/kernel/debug/dri/{pci}"
    smc = os.open(f"{dbg}/amdgpu_regs_smc", os.O_RDONLY)

    def rd(a):
        return struct.unpack("<I", os.pread(smc, 4, a))[0]

    fw = {k: rd(HDR + 4 * i) for k, i in FW_INDEX.items()}
    digest0 = rd(HDR)
    regions = [
        ("VFT", fw["VftTable"], fw["mcArbDramTimingTable"]),
        ("MC_ARB", fw["mcArbDramTimingTable"], fw["mcArbDramTimingTable"] + ARB_SIZE),
        ("DPM", fw["DpmTable"] + DPM_SYSTEMFLAGS, fw["DpmTable"] + DPM_SIZE),
        ("FAN", fw["FanTable"], fw["FanTable"] + FAN_SIZE),
        ("SOFT", fw["SoftRegisters"], fw["SoftRegisters"] + SOFT_DRIVER_BYTES),
        ("FUSE", fw["PmFuseTable"], fw["PmFuseTable"] + FUSE_SIZE),
        ("AVFS_MNS", fw["AvfsMeanNSigma"], fw["AvfsMeanNSigma"] + AVFS_MNS_SIZE),
        ("AVFS_SCLK", fw["AvfsSclkOffsetTable"],
         fw["AvfsSclkOffsetTable"] + AVFS_SCLK_SIZE),
    ]
    card = next(c for c in glob.glob("/sys/class/drm/card*/device")
                if os.path.realpath(c).endswith(pci) and "-" not in c.split("/")[-2])
    sclk = len(open(f"{card}/pp_dpm_sclk").read().split("\n")) - 1
    mclk = len(open(f"{card}/pp_dpm_mclk").read().split("\n")) - 1
    did = int(open(f"{card}/device").read(), 16)
    rev = int(open(f"{card}/revision").read(), 16)
    droop, cks_off = avfs_vbios(dbg, did, rev)
    avs_on = rd(0x3F010) >> 16 & 1                          # FEATURE_STATUS.AVS_ON
    tdp = vbios_tdp(dbg)
    didt = os.open(f"{dbg}/amdgpu_regs_didt", os.O_RDONLY)
    didt_vals = [(i, struct.unpack("<I", os.pread(didt, 4, i * 4))[0]) for i in DIDT_REGS]

    sclk_max = int(sys.argv[3]) if len(sys.argv) == 4 else sclk
    subsys = (int(open(f"{card}/subsystem_device").read(), 16) << 16
              | int(open(f"{card}/subsystem_vendor").read(), 16))
    vb = open(f"{dbg}/amdgpu_vbios", "rb").read()
    romhash = 0x811c9dc5                # FNV-1a, as pol_post_all hashes it:
    p, left = struct.unpack_from("<H", vb, 0x6e)[0], vb[0x2f]
    while left and p < len(vb):         # the [0x2f] strings from u16 [0x6e]
        romhash = ((romhash ^ vb[p]) * 16777619) & 0xffffffff
        left -= vb[p] == 0
        p += 1
    bus = int(pci.split(':')[1], 16)
    devfn = int(pci.split(':')[2].split('.')[0], 16) * 8 + int(pci.split('.')[1])
    n = f"pol_dpm_b{bus:02x}{devfn:02x}"
    o = [f"; generated by tools/polaris_dpm_capture.py from {pci} - do not edit",
         "; DPM board descriptor (layout: POL_DB_* in polaris_dpm.inc)",
         f"{n}:",
         f"    dd {bus:#x}, {devfn:#x}  ; PCI bus, devfn",
         f"    dd {digest0:#010x}  ; SMC firmware digest",
         f"    dd {fw['SoftRegisters']:#x}, {fw['DpmTable']:#x}  ; soft registers, DPM table",
         f"    dd {sclk}, {mclk}  ; sclk, mclk levels",
         f"    dd {droop:#x}, {cks_off}, {avs_on}  ; SetGBDroopSettings argument, ApplyAvfsCksOffVoltage, AVFS on under Linux",
         f"    dd {tdp}  ; VBIOS PowerTune usTDP (W)",
         f"    dd {n}_ix - {n}, {n}_didt - {n}, {n}_regions - {n}",
         f"    dd {n}_end - {n}",
         f"    dd {subsys:#010x}, {romhash:#010x}, {sclk_max}  ; PCI subsystem, VBIOS FNV-1a, SCLK levels M4 may use",
         f"{n}_ix:                       ; SMC address, value"]
    for name, a in IX_REGS:
        o.append(f"    dd {a:#010x}, {rd(a):#010x}  ; {name}")
    o.append("    dd 0")
    o.append(f"{n}_didt:                          ; DIDT index, value (CTRL0 last)")
    for i, v in didt_vals:
        o.append(f"    dd {i:#04x}, {v:#010x}")
    o.append("    dd -1")
    o.append(f"{n}_regions:                       ; SMC address, dwords, data")
    for name, a, end in regions:
        assert a and end > a and (end - a) % 4 == 0, (name, a, end)
        words = [rd(x) for x in range(a, end, 4)]
        o.append(f"    dd {a:#x}, {len(words)}  ; {name}")
        for i in range(0, len(words), 8):
            o.append("    dd " + ", ".join(f"{w:#010x}" for w in words[i:i + 8]))
    o.append("    dd 0")
    o.append(f"{n}_end:")
    open(out, "w").write("\n".join(o) + "\n")
    print(f"{out}: SMC digest {digest0:#x}, sclk levels {sclk}, mclk levels {mclk}, "
          + ", ".join(f"{n} {e - a}B" for n, a, e in regions))


if __name__ == "__main__":
    main()

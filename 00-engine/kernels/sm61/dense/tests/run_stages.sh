#!/bin/sh
# Runs the stages on a real card, in order, and stops at the first failure.
# usage: run_stages.sh [card number]
cd "$(dirname "$0")/../build" 2>/dev/null || { echo "build the stages first: make stages"; exit 2; }

version=/proc/driver/nvidia/version
if [ ! -r $version ]; then
    echo "FAIL driver: the NVIDIA driver is not loaded (no $version)"; exit 1
fi
head -1 $version
if ! head -1 $version | grep -q ' 580\.'; then
    echo "FAIL driver: these programs are for version 580"; exit 1
fi
if grep -q 'Open Kernel Module' $version; then
    echo "FAIL driver: the open kernel modules do not support this card; install the proprietary ones"; exit 1
fi
if [ ! -e /dev/nvidiactl ]; then
    echo "FAIL driver: /dev/nvidiactl does not exist; run nvidia-smi once as root, it makes the device files"; exit 1
fi

uvm() { grep -q '^nvidia_uvm ' /proc/modules; }
uvm_seen=0
if uvm; then
    uvm_seen=1
    echo "NOTE nvidia_uvm is loaded. To prove that it is not needed: rmmod nvidia_uvm, then run this again."
else
    echo "nvidia_uvm is not loaded"
fi

for stage in stage1_card stage2_memory stage3_channel stage4_copy stage5_shader; do
    if ! ./$stage "$@"; then
        echo "stopped at $stage. Messages of the driver (dmesg may need root):"
        dmesg 2>/dev/null | grep -E 'NVRM|Xid' | tail -5
        exit 1
    fi
    if uvm && [ $uvm_seen = 0 ]; then
        uvm_seen=1
        echo "NOTE nvidia_uvm was loaded during $stage by another program"
    fi
done
if [ $uvm_seen = 0 ]; then
    echo "All stages passed without nvidia_uvm."
else
    echo "All stages passed, but nvidia_uvm was loaded."
fi

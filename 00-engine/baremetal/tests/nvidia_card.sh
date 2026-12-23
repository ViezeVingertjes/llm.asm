#!/bin/bash
# Test build/BOOTX64.EFI of TARGET=nvidia-gp102 with the real card, in a guest of this machine.
#
# usage: nvidia_card.sh EFI ROM LOG [SECONDS] [COMMAND...]     as root; the command is nvidia
#
# Needs an IOMMU, QEMU, OVMF, and the ROM of the card in a file. Takes the card from
# NVIDIA's driver, so nothing else may use it, and gives it back afterwards.
set -u
[ $# -ge 3 ] || { sed -n '2,7s/^# \?//p' "$0"; exit 2; }
efi=$1 rom=$(realpath "$2") log=$3 limit=${4:-60}
shift 3; [ $# -gt 0 ] && shift
[ $# -gt 0 ] || set -- nvidia
dev=/sys/bus/pci/devices
gpu=$(lspci -Dnd 10de:1b06 | awk '{ print $1; exit }')
[ -n "$gpu" ] || { echo "no GTX 1080 Ti"; exit 1; }
functions="$gpu ${gpu%.*}.1"
persistence=$(systemctl is-active nvidia-persistenced)
uvm=$([ -e /sys/module/nvidia_uvm ] && echo nvidia_uvm)

give_back() {
    trap '' INT TERM HUP
    for f in $functions; do
        # NVIDIA's driver may still have it, if it was in use: leave that alone
        [ "$(basename "$(readlink $dev/$f/driver)")" = vfio-pci ] && echo $f > $dev/$f/driver/unbind
        echo > $dev/$f/driver_override
    done
    modprobe -a nvidia nvidia_modeset nvidia_drm $uvm
    for f in $functions; do [ -e $dev/$f/driver ] || echo $f > /sys/bus/pci/drivers_probe; done
    for c in $consoles; do echo 1 > $c/bind; done
    [ "$persistence" = active ] && systemctl start nvidia-persistenced
    timeout 60 nvidia-smi --query-gpu=name,temperature.gpu --format=csv,noheader || { echo "the card did not come back: restart this machine"; exit 1; }
}

consoles=$(grep -l "frame buffer" /sys/class/vtconsole/*/name | xargs -r dirname)
trap give_back EXIT
# With these bash waits for the guest to end first
trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP
[ "$persistence" = active ] && systemctl stop nvidia-persistenced
for c in $consoles; do echo 0 > $c/bind; done
for m in nvidia_uvm nvidia_drm nvidia_modeset nvidia; do
    [ ! -e /sys/module/$m ] || rmmod $m || exit 1
done
modprobe vfio-pci || exit 1
for f in $functions; do
    [ -e $dev/$f/driver ] && echo $f > $dev/$f/driver/unbind
    echo vfio-pci > $dev/$f/driver_override
    echo $f > /sys/bus/pci/drivers_probe
done
bus=${gpu%.*}
python3 "$(dirname "$0")/nvidia_card.py" "$efi" "$rom" "$log" "$limit" "$bus" "$@"

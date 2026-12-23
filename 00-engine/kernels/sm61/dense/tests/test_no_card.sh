#!/bin/sh
# Every stage program is static, and says what is missing when there is no NVIDIA driver.
if [ -e /dev/nvidiactl ]; then echo "SKIP: this machine has /dev/nvidiactl"; exit 0; fi
for program in "$@"; do
    if readelf -lW "$program" | grep -q INTERP; then echo "FAIL $program is not static"; exit 1; fi
    text=$("$program"); code=$?
    echo "$text"
    case "$text" in
    "FAIL "*": open /dev/nvidiactl: errno 2") ;;
    *) echo "FAIL $program: unexpected text"; exit 1 ;;
    esac
    [ $code = 1 ] || { echo "FAIL $program: exit code $code"; exit 1; }
done
echo "PASS: all programs are static and fail cleanly"

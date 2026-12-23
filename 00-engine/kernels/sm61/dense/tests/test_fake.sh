#!/bin/sh
# The stage programs on the fake card: all pass, and each kind of failure names the call that failed.
build=$1
fake=$build/fake_card
bad=0

run() { # expected last line, exit code, fake options and program
    want=$1; code=$2; shift 2
    text=$("$fake" "$@" 2>/dev/null); got=$?
    last=$(echo "$text" | tail -1)
    if [ "$last" = "$want" ] && [ $got = "$code" ]; then
        echo "ok: $last"
    else
        echo "$text"; echo "NOT OK (exit $got), expected: $want"; bad=1
    fi
}

run "PASS 1 card" 0 $build/stage1_card
run "PASS 2 memory" 0 $build/stage2_memory
run "PASS 3 channel" 0 $build/stage3_channel
run "PASS 4 copy" 0 $build/stage4_copy
run "PASS 5 shader" 0 $build/stage5_shader

run "FAIL 1 card: no NVIDIA card with this number" 1 $build/stage1_card 1
run "FAIL 1 card: ioctl CARD_INFO: status 0x0 errno 1" 1 -f ioctl=c8 $build/stage1_card
run "FAIL 1 card: ioctl RM_CONTROL command 0x20800110 GPU_GET_NAME_STRING: status 0x1b errno 0" 1 -f control=20800110 $build/stage1_card
run "FAIL 2 memory: ioctl RM_ALLOC class 0x40 NV01_MEMORY_LOCAL_USER: status 0x56 errno 0" 1 -f alloc=40 $build/stage2_memory
run "FAIL 2 memory: ioctl RM_MAP_MEMORY_DMA (into the card's address space): status 0x0 errno 1" 1 -f ioctl=57 $build/stage2_memory
run "FAIL 3 channel: ioctl RM_ALLOC class 0xc06f PASCAL_CHANNEL_GPFIFO_A: status 0x56 errno 0" 1 -f alloc=c06f $build/stage3_channel
run "FAIL 3 channel: ioctl RM_CONTROL command 0xa06f0103 GPFIFO_SCHEDULE: status 0x1b errno 0" 1 -f control=a06f0103 $build/stage3_channel
run "FAIL 3 channel: no answer from the card in 8 seconds, and no error from the driver" 1 -f mute $build/stage3_channel
run "FAIL 3 channel: the driver stopped the channel, reason 31 (13 shader or method exception, 31 bad address, 32 bad pushbuffer, 69 bad class; nverror.h)" 1 -f notifier=0 $build/stage3_channel
# the driver needs over 4 seconds to report a hung engine
run "FAIL 3 channel: the driver stopped the channel, reason 31 (13 shader or method exception, 31 bad address, 32 bad pushbuffer, 69 bad class; nverror.h)" 1 -f notifier=5 $build/stage3_channel
run "FAIL 4 copy: ioctl RM_ALLOC class 0xc1b5 PASCAL_DMA_COPY_B: status 0x56 errno 0" 1 -f alloc=c1b5 $build/stage4_copy
run "FAIL 4 copy: every copy engine shares the graphics runlist; first capability byte (bit 0: shared): COPY0=0xd COPY1=0xd COPY2=0xd COPY3=0xd COPY4=0xd COPY5=0xd" 1 -f nocopy $build/stage4_copy
run "FAIL 4 copy: ioctl RM_CONTROL command 0x20802a03 CE_GET_CAPS_V2: status 0x1b errno 0" 1 -f control=20802a03 $build/stage4_copy
run "FAIL 5 shader: ioctl RM_ALLOC class 0xc1c0 PASCAL_COMPUTE_B: status 0x56 errno 0" 1 -f alloc=c1c0 $build/stage5_shader

[ $bad = 0 ] && echo "PASS: the stages on the fake card"
exit $bad

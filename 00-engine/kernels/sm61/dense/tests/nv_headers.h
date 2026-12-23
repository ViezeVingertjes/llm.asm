// NVIDIA's headers, and the low and high end of a bit field, which they write as high:low.
#pragma once
#include "nvtypes.h"
#include "nvos.h"
#include "nvgputypes.h"
#include "nvstatus.h"
#include "nv-ioctl.h"
#include "nv-ioctl-numbers.h"
#include "nv_escape.h"
#include "nv-unix-nvos-params-wrappers.h"
#include "alloc/alloc_channel.h"
#include "cl0000.h"
#include "cl0040.h"
#include "cl003e.h"
#include "cl0070.h"
#include "cl0080.h"
#include "cl2080.h"
#include "cl2080_notification.h"
#include "clb0b5sw.h"
#include "clc06f.h"
#include "clc1b5.h"
#include "clc1c0.h"
#include "clc1c0qmd.h"
#include "ctrl/ctrl0000/ctrl0000gpu.h"
#include "ctrl/ctrl0080/ctrl0080gpu.h"
#include "ctrl/ctrl2080/ctrl2080ce.h"
#include "ctrl/ctrl2080/ctrl2080fb.h"
#include "ctrl/ctrl2080/ctrl2080gpu.h"
#include "ctrl/ctrl2080/ctrl2080perf.h"
#include "ctrl/ctrla06f/ctrla06fgpfifo.h"

#define LOW(field) (0 ? field)
#define HIGH(field) (1 ? field)
#define MW(field) field

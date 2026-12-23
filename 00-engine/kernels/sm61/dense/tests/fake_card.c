// Runs a stage program with a fake driver and card, so that everything but the real ones is tested.
// ptrace takes the program's calls to /dev/nvidia*; the parameters are read through NVIDIA's own headers.
// The fake card works when the program reads the clock, which the driver's wait loop does.
// usage: fake_card [-f fault] program; faults: alloc=CLASS, control=COMMAND, ioctl=NUMBER, nocopy,
// mute (the card does nothing), notifier=SECONDS (mute, and a channel error after that time)
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "nv_headers.h"

#define GET(value, field) ((value) >> LOW(field) & (~0u >> (31 - (HIGH(field) - LOW(field)))))
#define QMD(field) (qmd[LOW(NVC1C0_QMDV02_01_##field) / 32] >> LOW(NVC1C0_QMDV02_01_##field) % 32 & \
    (~0u >> (31 - (HIGH(NVC1C0_QMDV02_01_##field) - LOW(NVC1C0_QMDV02_01_##field)))))

#define USERD_IN_PAGE 0xa00             // a channel's USERD is only aligned to 512 bytes
#define SHADER_ARGS 0x140
#define SHADER_VALUE 0x12345678         // the fake does not run machine code
#define GRAPHICS_COPY 2                 // COPY0 and COPY1 share the graphics runlist

typedef struct {
    NvU32 parent, class, engine, notifier;
    NvU64 size, cpu, gpu, ring;         // cpu: address in the program; gpu: address of the card's mapping
    unsigned char *own;                 // content while the program has no mapping
    NvU32 get, entries;
    int system, huge, bound, scheduled;
    NvU32 subchannel[8];
    NvU32 methods[8][0x1000];
} Object;

static pid_t child;
static Object *objects[4096];
static NvU32 object_count = 1;
static int fd_is[256];                  // 1 nvidiactl, 2 nvidia0
static struct { NvU32 object; NvU64 size; } fd_map[256];
static NvU32 fail_class, fail_control, fail_ioctl;
static int mute, no_copy, error_after = -1;

static void die(const char *format, ...) {
    va_list list;
    va_start(list, format);
    printf("FAKE CARD: ");
    vprintf(format, list);
    printf("\n");
    fflush(stdout);
    kill(child, SIGKILL);
    exit(3);
}

static void copy(int write, NvU64 address, void *data, size_t size) {
    struct iovec here = { data, size }, there = { (void *)address, size };
    ssize_t done = write ? process_vm_writev(child, &here, 1, &there, 1, 0)
                         : process_vm_readv(child, &here, 1, &there, 1, 0);
    if (done != (ssize_t)size)
        die("the program passed the bad address 0x%llx (%zu bytes)", address, size);
}

static Object *object(NvU32 handle) {
    NvU32 i = handle - 0xcaf00000;
    return i < object_count ? objects[i] : NULL;
}

// ---- the card ----

static int gpu_copy(int write, NvU64 address, void *data, size_t size) {
    for (NvU32 i = 1; i < object_count; i++) {
        Object *o = objects[i];
        if (!o->gpu || address < o->gpu || address + size > o->gpu + o->size)
            continue;
        if (o->cpu)
            copy(write, o->cpu + (address - o->gpu), data, size);
        else if (write)
            memcpy(o->own + (address - o->gpu), data, size);
        else
            memcpy(data, o->own + (address - o->gpu), size);
        return 1;
    }
    return 0;
}

static void channel_error(Object *channel, NvU32 code, const char *why) {
    NvNotification note = { .info32 = code, .status = 0xffff };
    printf("  fake card: channel error %u: %s\n", code, why);
    copy(1, object(channel->notifier)->cpu, (void *)&note, sizeof note);
    channel->scheduled = 0;
}

static NvU64 pair(const NvU32 *upper) { return (NvU64)upper[0] << 32 | upper[1]; }

static const char *launch(Object *channel, NvU32 *m) {
    NvU32 qmd[64], word, value = SHADER_VALUE;
    NvU64 region = pair(&m[NVC1C0_SET_PROGRAM_REGION_A / 4]), program, cbuf, out, release;
    if (!gpu_copy(0, (NvU64)m[NVC1C0_SEND_PCAS_A / 4] << 8, qmd, sizeof qmd))
        return "QMD address";
    if (!gpu_copy(0, pair(&m[NVC1C0_SET_SHADER_LOCAL_MEMORY_A / 4]), &word, 4))
        return "local memory address";
    program = region + QMD(PROGRAM_OFFSET);
    if (!gpu_copy(0, program, &word, 4))
        return "program address";
    cbuf = (NvU64)QMD(CONSTANT_BUFFER_ADDR_UPPER(0)) << 32 | QMD(CONSTANT_BUFFER_ADDR_LOWER(0));
    if (!gpu_copy(0, cbuf + SHADER_ARGS, &out, 8))
        return "constant buffer address";
    if (!gpu_copy(1, out, &value, 4))
        return "store to an address that is not mapped";
    if (QMD(SEMAPHORE_RELEASE_ENABLE0)) {
        release = (NvU64)QMD(RELEASE0_ADDRESS_UPPER) << 32 | QMD(RELEASE0_ADDRESS_LOWER);
        value = QMD(RELEASE0_PAYLOAD);
        if (!gpu_copy(1, release, &value, 4))
            return "release address of the QMD";
    }
    printf("  fake card: shader at region + 0x%x\n", QMD(PROGRAM_OFFSET));
    return NULL;
}

static const char *copy_data(NvU32 *m) {
    NvU32 size = m[NVC1B5_LINE_LENGTH_IN / 4];
    NvU64 from = pair(&m[NVC1B5_OFFSET_IN_UPPER / 4]), to = pair(&m[NVC1B5_OFFSET_OUT_UPPER / 4]);
    const char *error = NULL;
    void *data = malloc(size);
    if (!gpu_copy(0, from, data, size) || !gpu_copy(1, to, data, size))
        error = "copy from or to an address that is not mapped";
    free(data);
    return error;
}

static void method(Object *channel, int sub, NvU32 number, NvU32 value) {
    NvU32 *m = channel->methods[sub];
    NvU32 class = channel->subchannel[sub];
    const char *error = NULL;
    m[number / 4] = value;
    if (number == NVC06F_SET_OBJECT) {
        for (NvU32 i = 1; i < object_count; i++)
            if (objects[i]->class == value && object(objects[i]->parent) == channel)
                class = value;
        channel->subchannel[sub] = class;
        if (class != value)
            channel_error(channel, 69, "SET_OBJECT of a class that the channel does not have");
        if (value == PASCAL_DMA_COPY_B && sub != 4)
            channel_error(channel, 32, "copy class on another subchannel than 4");
    } else if (number == NVC06F_SEMAPHORED) {
        NvU64 address = (NvU64)GET(m[NVC06F_SEMAPHOREA / 4], NVC06F_SEMAPHOREA_OFFSET_UPPER) << 32 | m[NVC06F_SEMAPHOREB / 4];
        int objects_set = 0;
        for (int i = 0; i < 8; i++)
            objects_set |= channel->subchannel[i] != 0;
        if (!objects_set && GET(value, NVC06F_SEMAPHORED_RELEASE_WFI) == NVC06F_SEMAPHORED_RELEASE_WFI_EN)
            channel_error(channel, 32, "a release that waits for an engine, on a channel without an object");
        else if (!gpu_copy(1, address, &m[NVC06F_SEMAPHOREC / 4], 4))
            channel_error(channel, 31, "semaphore address");
    } else if (number >= 0x100) {
        if (class == PASCAL_COMPUTE_B && number == NVC1C0_SEND_SIGNALING_PCAS_B) {
            error = value == 3 ? launch(channel, m) : "PCAS_B";
            if (error)
                channel_error(channel, strstr(error, "address") ? 31 : 13, error);
        } else if (class == PASCAL_DMA_COPY_B && number == NVC1B5_LAUNCH_DMA) {
            if ((error = copy_data(m)))
                channel_error(channel, strstr(error, "address") ? 31 : 39, error);
        } else if (!class) {
            channel_error(channel, 32, "method on an empty subchannel");
        }
    } else if (number != NVC06F_NOP && number > NVC06F_SEMAPHOREC) {
        channel_error(channel, 32, "host method that the driver should not use");
    }
}

static void run_card(void) {
    if (mute)
        return;
    for (NvU32 i = 1; i < object_count; i++) {
        Object *c = objects[i];
        NvU32 put;
        if (c->class != PASCAL_CHANNEL_GPFIFO_A || !c->cpu || !c->scheduled)
            continue;
        copy(0, c->cpu + offsetof(Nvc06fControl, GPPut), &put, 4);
        if (put >= c->entries)
            die("GPPut 0x%x is outside the ring", put);
        while (c->get != put && c->scheduled) {
            NvU32 entry[2], data[0x2000];
            if (!gpu_copy(0, c->ring + c->get * 8, entry, 8))
                die("the ring is not mapped");
            NvU32 count = GET(entry[1], NVC06F_GP_ENTRY1_LENGTH);
            NvU64 address = (NvU64)GET(entry[1], NVC06F_GP_ENTRY1_GET_HI) << 32 | (entry[0] & ~3u);
            if (!count || count % 32 || address % 128 || count > 0x2000)
                die("segment 0x%llx of %u dwords: not a multiple of 128 bytes", address, count);
            if (!gpu_copy(0, address, data, count * 4)) {
                channel_error(c, 31, "pushbuffer address");
                break;
            }
            c->get = (c->get + 1) % c->entries;
            for (NvU32 n = 0; n < count && c->scheduled;) {
                NvU32 head = data[n++], number = GET(head, NVC06F_DMA_METHOD_ADDRESS) * 4;
                int sub = GET(head, NVC06F_DMA_METHOD_SUBCHANNEL);
                switch (GET(head, NVC06F_DMA_SEC_OP)) {
                case NVC06F_DMA_SEC_OP_IMMD_DATA_METHOD:
                    method(c, sub, number, GET(head, NVC06F_DMA_IMMD_DATA));
                    break;
                case NVC06F_DMA_SEC_OP_INC_METHOD:
                    if (n + GET(head, NVC06F_DMA_METHOD_COUNT) > count)
                        die("a method runs over the end of its segment");
                    for (NvU32 k = GET(head, NVC06F_DMA_METHOD_COUNT); k && c->scheduled; k--, number += 4)
                        method(c, sub, number, data[n++]);
                    break;
                default:
                    channel_error(c, 32, "pushbuffer header");
                }
            }
        }
    }
}

// ---- the driver ----

static NvU32 rm_alloc(NVOS21_PARAMETERS *p) {
    static const struct { NvU32 class, size; } known[] = {
        { NV01_ROOT_CLIENT, 0 }, { NV01_DEVICE_0, sizeof(NV0080_ALLOC_PARAMETERS) },
        { NV20_SUBDEVICE_0, sizeof(NV2080_ALLOC_PARAMETERS) },
        { NV01_MEMORY_VIRTUAL, sizeof(NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS) },
        { NV01_MEMORY_LOCAL_USER, sizeof(NV_MEMORY_ALLOCATION_PARAMS) },
        { NV01_MEMORY_SYSTEM, sizeof(NV_MEMORY_ALLOCATION_PARAMS) },
        { PASCAL_CHANNEL_GPFIFO_A, sizeof(NV_CHANNEL_ALLOC_PARAMS) },
        { PASCAL_COMPUTE_B, 0 }, { PASCAL_DMA_COPY_B, sizeof(NVB0B5_ALLOCATION_PARAMETERS) },
    };
    union {
        NV0080_ALLOC_PARAMETERS device;
        NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS space;          // only for its size
        NV_MEMORY_ALLOCATION_PARAMS memory;
        NV_CHANNEL_ALLOC_PARAMS channel;
        NVB0B5_ALLOCATION_PARAMETERS copy;
    } a;
    unsigned i;
    printf("  fake driver: alloc 0x%x\n", p->hClass);
    if (p->hClass == fail_class)
        return NV_ERR_NOT_SUPPORTED;
    for (i = 0; i < sizeof known / sizeof *known && known[i].class != p->hClass; i++)
        ;
    if (i == sizeof known / sizeof *known)
        return NV_ERR_INVALID_CLASS;
    if (p->paramsSize != known[i].size)
        return NV_ERR_INVALID_PARAM_STRUCT;
    memset(&a, 0, sizeof a);
    if (p->paramsSize)
        copy(0, (NvU64)p->pAllocParms, &a, p->paramsSize);

    Object *o = calloc(1, sizeof *o), *parent = object(p->hObjectParent);
    o->class = p->hClass;
    o->parent = p->hObjectParent;
    if (o->class != NV01_ROOT_CLIENT && (!object(p->hRoot) || !parent))
        return NV_ERR_INVALID_OBJECT_PARENT;
    switch (o->class) {
    case NV01_DEVICE_0:
        if (a.device.deviceId != 3)
            return NV_ERR_INVALID_ARGUMENT;
        break;
    case NV01_MEMORY_LOCAL_USER:
    case NV01_MEMORY_SYSTEM:
        o->system = o->class == NV01_MEMORY_SYSTEM;
        o->huge = GET(a.memory.attr, NVOS32_ATTR_PAGE_SIZE) == NVOS32_ATTR_PAGE_SIZE_HUGE;
        o->size = a.memory.size;
        if (parent->class != NV01_DEVICE_0 || !o->size || o->size % 4096)
            return NV_ERR_INVALID_ARGUMENT;
        o->own = calloc(1, o->size);
        break;
    case PASCAL_CHANNEL_GPFIFO_A: {
        Object *ring = NULL, *note = object(a.channel.hObjectError);
        for (NvU32 k = 1; k < object_count; k++)
            if (objects[k]->gpu && a.channel.gpFifoOffset >= objects[k]->gpu &&
                a.channel.gpFifoOffset + a.channel.gpFifoEntries * 8ull <= objects[k]->gpu + objects[k]->size)
                ring = objects[k];
        if (parent->class != NV01_DEVICE_0)
            return NV_ERR_INVALID_OBJECT_PARENT;
        if (!ring || !ring->system || a.channel.gpFifoOffset + ring->size > 1ull << 40)
            return NV_ERR_INVALID_ADDRESS;
        if (!note || !note->system || !note->cpu)
            die("the program cannot read this channel's error notifier");
        o->notifier = a.channel.hObjectError;
        o->engine = a.channel.engineType;
        o->ring = a.channel.gpFifoOffset;
        o->entries = a.channel.gpFifoEntries;
        o->size = 4096;
        break;
    }
    case PASCAL_COMPUTE_B:
        if (parent->class != PASCAL_CHANNEL_GPFIFO_A || parent->engine != NV2080_ENGINE_TYPE_GR0)
            return NV_ERR_INVALID_OBJECT_PARENT;
        break;
    case PASCAL_DMA_COPY_B:
        if (parent->class != PASCAL_CHANNEL_GPFIFO_A || a.copy.engineType != parent->engine ||
            a.copy.engineType < NV2080_ENGINE_TYPE_COPY(GRAPHICS_COPY))
            return NV_ERR_INVALID_ARGUMENT;
        break;
    }
    objects[object_count] = o;
    p->hObjectNew = 0xcaf00000 + object_count++;
    return NV_OK;
}

static NvU32 rm_control(NVOS54_PARAMETERS *p) {
    static union {
        NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS id;
        NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS name;
        NV2080_CTRL_FB_GET_INFO_V2_PARAMS fb;
        NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS classes;
        NV2080_CTRL_CE_GET_CAPS_V2_PARAMS ce;
        NV2080_CTRL_PERF_BOOST_PARAMS boost;
        NVA06F_CTRL_BIND_PARAMS bind;
        NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS schedule;
    } a;
    Object *o = object(p->hObject);
    NvU32 class = p->cmd >> 16, size;
    printf("  fake driver: control 0x%x\n", p->cmd);
    if (p->cmd == fail_control)
        return NV_ERR_INSUFFICIENT_PERMISSIONS;
    if (!o || (class == 0 ? o->class != NV01_ROOT_CLIENT : class == 0xa06f ? o->class != PASCAL_CHANNEL_GPFIFO_A : o->class != class))
        return NV_ERR_INVALID_OBJECT_HANDLE;
    switch (p->cmd) {
    case NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2: size = sizeof a.id; break;
    case NV2080_CTRL_CMD_GPU_GET_NAME_STRING: size = sizeof a.name; break;
    case NV2080_CTRL_CMD_FB_GET_INFO_V2: size = sizeof a.fb; break;
    case NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2: size = sizeof a.classes; break;
    case NV2080_CTRL_CMD_CE_GET_CAPS_V2: size = sizeof a.ce; break;
    case NV2080_CTRL_CMD_PERF_BOOST: size = sizeof a.boost; break;
    case NVA06F_CTRL_CMD_BIND: size = sizeof a.bind; break;
    case NVA06F_CTRL_CMD_GPFIFO_SCHEDULE: size = sizeof a.schedule; break;
    default: return NV_ERR_NOT_SUPPORTED;
    }
    if (p->paramsSize != size)
        return NV_ERR_INVALID_PARAM_STRUCT;
    copy(0, (NvU64)p->params, &a, size);
    switch (p->cmd) {
    case NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2:
        if (a.id.gpuId != 0x100)
            return NV_ERR_INVALID_ARGUMENT;
        a.id.deviceInstance = 3;
        break;
    case NV2080_CTRL_CMD_GPU_GET_NAME_STRING:
        strcpy((char *)a.name.gpuNameString.ascii, "Fake GeForce GTX 1080 Ti");
        break;
    case NV2080_CTRL_CMD_FB_GET_INFO_V2:
        for (NvU32 i = 0; i < a.fb.fbInfoListSize; i++)
            a.fb.fbInfoList[i].data = a.fb.fbInfoList[i].index == NV2080_CTRL_FB_INFO_INDEX_TOTAL_RAM_SIZE ? 11264 << 10 :
                                      a.fb.fbInfoList[i].index == NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE ? 11000 << 10 : 0;
        break;
    case NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2:
        a.classes.numClasses = 4;
        a.classes.classList[0] = NV01_MEMORY_SYSTEM;
        a.classes.classList[1] = PASCAL_DMA_COPY_B;
        a.classes.classList[2] = PASCAL_COMPUTE_B;
        a.classes.classList[3] = PASCAL_CHANNEL_GPFIFO_A;
        break;
    case NV2080_CTRL_CMD_CE_GET_CAPS_V2: {
        NvU32 engine = a.ce.ceEngineType - NV2080_ENGINE_TYPE_COPY0;
        if (engine > 5)
            return NV_ERR_NOT_SUPPORTED;
        a.ce.capsTbl[0] = 0x0c | (no_copy || engine < GRAPHICS_COPY);
        break;
    }
    case NVA06F_CTRL_CMD_BIND:
        if (a.bind.engineType != o->engine)
            return NV_ERR_INVALID_ARGUMENT;
        o->bound = 1;
        break;
    case NVA06F_CTRL_CMD_GPFIFO_SCHEDULE:
        if (!o->bound || !a.schedule.bEnable || a.schedule.bSkipSubmit || a.schedule.bSkipEnable)
            return NV_ERR_INVALID_STATE;
        o->scheduled = 1;
        break;
    }
    copy(1, (NvU64)p->params, &a, size);
    return NV_OK;
}

static NvU32 rm_map_cpu(nv_ioctl_nvos33_parameters_with_fd *p) {
    Object *o = object(p->params.hMemory);
    int channel = o && o->class == PASCAL_CHANNEL_GPFIFO_A;
    if (!o || !o->size || object(p->params.hDevice)->class != NV01_DEVICE_0)
        return NV_ERR_INVALID_OBJECT_HANDLE;
    if (p->fd < 0 || p->fd > 255 || fd_is[p->fd] != (o->system ? 1 : 2))
        return NV_ERR_INVALID_ARGUMENT;
    if (p->params.offset || p->params.length > (channel ? sizeof(Nvc06fControl) : o->size))
        return NV_ERR_INVALID_LIMIT;
    p->params.pLinearAddress = (NvP64)(0xe0000000ull + (channel ? USERD_IN_PAGE : 0));
    fd_map[p->fd].object = p->params.hMemory;
    fd_map[p->fd].size = (p->params.length + 4095) & ~4095ull;
    return NV_OK;
}

static NvU32 rm_map_card(NVOS46_PARAMETERS *p) {
    Object *o = object(p->hMemory), *space = object(p->hDma);
    NvU64 end = p->dmaOffset + p->length;
    int page = GET(p->flags, NVOS46_FLAGS_PAGE_SIZE);
    if (!o || !o->size || !space || space->class != NV01_MEMORY_VIRTUAL)
        return NV_ERR_INVALID_OBJECT_HANDLE;
    if (!GET(p->flags, NVOS46_FLAGS_DMA_OFFSET_FIXED) || p->offset || p->length != o->size || end > 1ull << 49)
        return NV_ERR_INVALID_ARGUMENT;
    if (page != (o->huge ? NVOS46_FLAGS_PAGE_SIZE_HUGE : NVOS46_FLAGS_PAGE_SIZE_4KB) || p->dmaOffset % (o->huge ? 2 << 20 : 4096))
        return NV_ERR_INVALID_ARGUMENT;
    if (o->system && !GET(p->flags, NVOS46_FLAGS_CACHE_SNOOP))
        return NV_ERR_INVALID_ARGUMENT;
    for (NvU32 i = 1; i < object_count; i++)
        if (objects[i]->gpu && p->dmaOffset < objects[i]->gpu + objects[i]->size && objects[i]->gpu < end)
            return NV_ERR_STATE_IN_USE;
    if (o->cpu && o->cpu != p->dmaOffset)
        die("CPU and card see the buffer at different addresses");
    o->gpu = p->dmaOffset;
    return NV_OK;
}

static long nvidia_ioctl(int fd, NvU32 request, NvU64 address) {
    union {
        nv_ioctl_card_info_t cards[64];
        nv_ioctl_register_fd_t fd;
        NVOS00_PARAMETERS release;
        NVOS21_PARAMETERS alloc;
        NVOS54_PARAMETERS control;
        nv_ioctl_nvos33_parameters_with_fd map;
        NVOS46_PARAMETERS dma;
    } p;
    if (_IOC_NR(request) == fail_ioctl)
        return -EPERM;
    if (_IOC_SIZE(request) > sizeof p || _IOC_DIR(request) != (_IOC_READ | _IOC_WRITE) || _IOC_TYPE(request) != NV_IOCTL_MAGIC)
        return -EINVAL;
    copy(0, address, &p, _IOC_SIZE(request));
    if (fd_is[fd] != (request == _IOWR(NV_IOCTL_MAGIC, NV_ESC_REGISTER_FD, nv_ioctl_register_fd_t) ? 2 : 1))
        die("ioctl 0x%x on the wrong file", request);
    switch (request) {
    case _IOWR(NV_IOCTL_MAGIC, NV_ESC_CARD_INFO, nv_ioctl_card_info_t[64]):
        p.cards[0].valid = 1;
        p.cards[0].pci_info.bus = 1;
        p.cards[0].gpu_id = 0x100;
        p.cards[0].minor_number = 0;
        break;
    case _IOWR(NV_IOCTL_MAGIC, NV_ESC_REGISTER_FD, nv_ioctl_register_fd_t):
        if (fd_is[p.fd.ctl_fd] != 1)
            return -EINVAL;
        break;
    case _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_FREE, NVOS00_PARAMETERS): {
        Object *o = object(p.release.hObjectOld);
        if (!o)
            die("free of an object that does not exist");
        o->size = o->gpu = o->class = 0;
        p.release.status = NV_OK;
        break;
    }
    case _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_ALLOC, NVOS21_PARAMETERS): p.alloc.status = rm_alloc(&p.alloc); break;
    case _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_CONTROL, NVOS54_PARAMETERS): p.control.status = rm_control(&p.control); break;
    case _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_MAP_MEMORY, nv_ioctl_nvos33_parameters_with_fd): p.map.params.status = rm_map_cpu(&p.map); break;
    case _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_MAP_MEMORY_DMA, NVOS46_PARAMETERS): p.dma.status = rm_map_card(&p.dma); break;
    default: die("ioctl 0x%x is not one the driver should use", request);
    }
    copy(1, address, &p, _IOC_SIZE(request));
    return 0;
}

// ---- the program ----

static void next_stop(int *status) {
    ptrace(PTRACE_SYSCALL, child, 0, 0);
    waitpid(child, status, 0);
    if (WIFEXITED(*status))
        exit(WEXITSTATUS(*status));
    if (WIFSIGNALED(*status) || WSTOPSIG(*status) != (SIGTRAP | 0x80))
        die("the program got signal %d", WIFSIGNALED(*status) ? WTERMSIG(*status) : WSTOPSIG(*status));
}

int main(int argc, char **argv) {
    int status, option;
    time_t first_look = 0;
    while ((option = getopt(argc, argv, "f:")) != -1) {
        if (sscanf(optarg, "alloc=%x", &fail_class) != 1 && sscanf(optarg, "control=%x", &fail_control) != 1 &&
            sscanf(optarg, "ioctl=%x", &fail_ioctl) != 1) {
            sscanf(optarg, "notifier=%d", &error_after);
            no_copy = !strcmp(optarg, "nocopy");
            mute = error_after >= 0 || !strcmp(optarg, "mute");
            if (!mute && !no_copy) {
                fprintf(stderr, "unknown fault %s\n", optarg);
                return 2;
            }
        }
    }
    setvbuf(stdout, NULL, _IONBF, 0);
    if (!(child = fork())) {
        ptrace(PTRACE_TRACEME, 0, 0, 0);
        execv(argv[optind], argv + optind);
        _exit(127);
    }
    waitpid(child, &status, 0);
    if (!WIFSTOPPED(status))
        die("cannot start %s", argv[optind]);
    ptrace(PTRACE_SETOPTIONS, child, 0, PTRACE_O_TRACESYSGOOD | PTRACE_O_EXITKILL);

    for (;;) {
        struct user_regs_struct r, entry;
        next_stop(&status);
        ptrace(PTRACE_GETREGS, child, 0, &r);
        entry = r;
        int replaced = 0, device = 0;
        long result = 0;
        NvU32 mapped = 0;
        if (r.orig_rax == SYS_openat) {
            char path[32] = "";
            copy(0, r.rsi, path, 16);
            device = !strcmp(path, "/dev/nvidiactl") ? 1 : !strcmp(path, "/dev/nvidia0") ? 2 : 0;
            if (!device)
                die("the program opens %s", path);
            copy(1, r.rsp - 256, "/dev/null", 10);
            r.rsi = r.rsp - 256;
        } else if (r.orig_rax == SYS_ioctl) {
            result = nvidia_ioctl(r.rdi, r.rsi, r.rdx);
            r.orig_rax = -1;
            replaced = 1;
        } else if (r.orig_rax == SYS_mmap) {
            mapped = fd_map[r.r8].object;
            if (!mapped || fd_map[r.r8].size != ((r.rsi + 4095) & ~4095ull) || r.r9)
                die("mmap without a matching RM_MAP_MEMORY");
            r.r10 |= MAP_ANONYMOUS;
            fd_map[r.r8].object = 0;
            r.r8 = -1;
        } else if (r.orig_rax == SYS_clock_gettime) {
            run_card();
        } else if (r.orig_rax == SYS_close) {
            fd_is[r.rdi] = 0;
        }
        ptrace(PTRACE_SETREGS, child, 0, &r);
        next_stop(&status);
        ptrace(PTRACE_GETREGS, child, 0, &r);
        if (replaced)
            r.rax = result;
        if (device && (long)r.rax >= 0)
            fd_is[r.rax] = device;
        if (mapped && (long)r.rax > 0) {
            Object *o = object(mapped);
            o->cpu = r.rax + (o->class == PASCAL_CHANNEL_GPFIFO_A ? USERD_IN_PAGE : 0);
        }
        r.rsi = entry.rsi;
        r.r8 = entry.r8;
        r.r10 = entry.r10;
        ptrace(PTRACE_SETREGS, child, 0, &r);
        if (error_after >= 0 && r.orig_rax == SYS_clock_gettime && !first_look)
            first_look = time(NULL);
        if (error_after >= 0 && first_look && time(NULL) - first_look >= error_after)
            for (NvU32 i = 1; i < object_count; i++)
                if (objects[i]->class == PASCAL_CHANNEL_GPFIFO_A && objects[i]->cpu && objects[i]->scheduled)
                    channel_error(objects[i], 31, "asked for");
    }
}

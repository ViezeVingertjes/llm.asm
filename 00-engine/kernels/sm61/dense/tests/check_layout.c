// Compares every number in layout.def, and a launch descriptor made by the driver, with NVIDIA's headers.
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include "nv_headers.h"

#define F(field, value) ((NvU64)(value) << LOW(field))
#define WORD(field) (LOW(field) / 32)
#define Q(word, field, value) q_part(word, LOW(NVC1C0_QMDV02_01_##field), value)

static NvU64 q_part(int word, int low, NvU64 value) {
    return low / 32 == word ? value << low % 32 : ~0ull;
}

extern const NvU64 layout_values[];
extern NvU32 g_gpu_poisoned;
long gpu_fill_qmd_base(void *qmd, NvU64 program, NvU64 size, NvU64 cbuf, NvU32 registers, NvU32 shared);

static int bad, count;

static void check(const char *name, NvU64 ours, NvU64 theirs) {
    count++;
    if (ours != theirs) {
        bad++;
        printf("DIFFERS %s: ours 0x%llx, NVIDIA 0x%llx\n", name, ours, theirs);
    }
}

static NvU32 seen[64];

static void qmd_field(const NvU32 *qmd, const char *name, int low, int high, NvU64 want) {
    NvU64 got = (qmd[low / 32] >> low % 32) & (~0u >> (31 - (high - low)));
    seen[low / 32] |= (~0u >> (31 - (high - low))) << low % 32;
    check(name, got, want);
}
#define FIELD(field, want) qmd_field(qmd, "QMD " #field, LOW(NVC1C0_QMDV02_01_##field), HIGH(NVC1C0_QMDV02_01_##field), want)

// The driver must refuse these arguments, leave the descriptor alone and stop all later launches.
static void refused(const char *name, NvU64 program, NvU32 shared) {
    NvU32 qmd[64] = { 0 };
    g_gpu_poisoned = 0;
    check(name, gpu_fill_qmd_base(qmd, program, 64, 0x1abcde12300, 16, shared) < 0 && g_gpu_poisoned && !qmd[4], 1);
    g_gpu_poisoned = 0;
}

int main(void) {
    int i = 0;
#define CHECK(ours, theirs) check(#ours, layout_values[i++], theirs);
#include "layout.def"

    NvU32 qmd[64];
    memset(qmd, 0xff, sizeof qmd);
    check("result of a good QMD", gpu_fill_qmd_base(qmd, 0x1012345600, 64, 0x1abcde12300, 16, 0x301), 0);
    FIELD(QMD_MAJOR_VERSION, 2);
    FIELD(QMD_VERSION, 1);
    FIELD(QMD_GROUP_ID, 0x3f);
    FIELD(SM_GLOBAL_CACHING_ENABLE, 1);
    FIELD(INVALIDATE_SHADER_DATA_CACHE, 1);
    FIELD(RELEASE_MEMBAR_TYPE, NVC1C0_QMDV02_01_RELEASE_MEMBAR_TYPE_FE_SYSMEMBAR);
    FIELD(CWD_MEMBAR_TYPE, NVC1C0_QMDV02_01_CWD_MEMBAR_TYPE_L1_MEMBAR);
    FIELD(API_VISIBLE_CALL_LIMIT, NVC1C0_QMDV02_01_API_VISIBLE_CALL_LIMIT_NO_CHECK);
    FIELD(SAMPLER_INDEX, NVC1C0_QMDV02_01_SAMPLER_INDEX_VIA_HEADER_INDEX);
    FIELD(PROGRAM_OFFSET, 0x12345600);
    FIELD(CTA_RASTER_WIDTH, 1);
    FIELD(CTA_RASTER_HEIGHT, 1);
    FIELD(CTA_RASTER_DEPTH, 1);
    FIELD(CTA_THREAD_DIMENSION0, 1);
    FIELD(CTA_THREAD_DIMENSION1, 1);
    FIELD(CTA_THREAD_DIMENSION2, 1);
    FIELD(SHARED_MEMORY_SIZE, 0x400);
    FIELD(CONSTANT_BUFFER_VALID(0), 1);
    FIELD(CONSTANT_BUFFER_ADDR_LOWER(0), 0xcde12300);
    FIELD(CONSTANT_BUFFER_ADDR_UPPER(0), 0x1ab);
    FIELD(CONSTANT_BUFFER_SIZE_SHIFTED4(0), 768 >> 4);
    FIELD(BARRIER_COUNT, 1);
    FIELD(REGISTER_COUNT, 16);
    FIELD(SHADER_LOCAL_MEMORY_CRS_SIZE, 0x800);
    for (i = 0; i < 64; i++)
        check("QMD bits outside these fields", qmd[i] & ~seen[i], 0);

    puts("four refusals follow");
    fflush(stdout);
    refused("program below the window", 0xfffffff00, 0);
    refused("program 4 GiB into the window", 0x1100000000, 0);
    refused("program across the 4 GiB limit", 0x10ffffffe0, 0);
    refused("shared memory above the field", 0x1012345600, 0x3ff01);
    check("largest shared memory", gpu_fill_qmd_base(qmd, 0x1012345600, 64, 0x1abcde12300, 16, 0x3ff00), 0);
    FIELD(SHARED_MEMORY_SIZE, 0x3ff00);

    printf("%s: %d values compared with NVIDIA's headers, %d differ\n", bad ? "FAIL" : "PASS", count, bad);
    return bad != 0;
}

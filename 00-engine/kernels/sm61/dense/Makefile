# Pascal SM61 (GTX 1080 Ti): the RM-only GPU driver and its stage programs. Built only with nasm + ld.
#   make stages                       the programs for tests/run_stages.sh
#   make test                         they link static and fail cleanly without a driver
#   make check-headers test-fake NVSRC=... NVCLASS=...   needs gcc and NVIDIA's public headers:
#     NVSRC    a copy of github.com/NVIDIA/open-gpu-kernel-modules, tag 580.x
#     NVCLASS  a directory with clc1c0.h and clc1c0qmd.h of github.com/NVIDIA/open-gpu-doc (classes/compute)

NASM      := nasm
LD        := ld
SM70      := ../../sm70/dense
BASE      := ../../sm86/dense
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I. -I.. -Itests -I$(SM70) -I$(BASE)
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack
STAGES    := stage1_card stage2_memory stage3_channel stage4_copy stage5_shader
CONSTS    := nvrm_consts_sm61.inc pb_sm61.inc $(SM70)/nvrm_consts.inc $(SM70)/nvrm_defs.inc $(SM70)/pb.inc

SDK       = $(NVSRC)/src/common/sdk/nvidia/inc
NVCFLAGS  = -O1 -Wall -I$(SDK) -I$(SDK)/class -I$(NVSRC)/src/nvidia/arch/nvalloc/unix/include \
            -I$(NVSRC)/kernel-open/common/inc -idirafter $(NVCLASS)

.PHONY: all stages test check-headers test-fake need-headers clean
.SECONDARY:

all: stages

stages: $(STAGES:%=$(BUILD)/%)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/nvrm.o: nvrm.asm $(CONSTS) $(SM70)/nvrm_rm.inc $(SM70)/nvrm_card.inc $(SM70)/nvrm_dma.inc $(BASE)/nvrm_print.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/%.o: tests/%.asm tests/stage.inc const_kernel.inc ../sass_sm61.inc $(CONSTS) | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/stage%: $(BUILD)/stage%.o $(BUILD)/nvrm.o
	$(LD) $(LDFLAGS) -o $@ $^

test: stages
	sh tests/test_no_card.sh $(STAGES:%=$(BUILD)/%)

need-headers:
	@test -f "$(NVSRC)/version.mk" && test -f "$(NVCLASS)/clc1c0qmd.h" || { echo "set NVSRC and NVCLASS, see the top of this Makefile"; exit 1; }

check-headers: need-headers $(BUILD)/nvrm.o
	$(NASM) $(NASMFLAGS) -o $(BUILD)/layout_values.o tests/layout_values.asm
	$(CC) $(NVCFLAGS) -no-pie -z noexecstack -Itests -o $(BUILD)/check_layout tests/check_layout.c $(BUILD)/layout_values.o $(BUILD)/nvrm.o
	$(BUILD)/check_layout

test-fake: need-headers stages
	$(CC) $(NVCFLAGS) -o $(BUILD)/fake_card tests/fake_card.c
	sh tests/test_fake.sh $(BUILD)

clean:
	rm -rf $(BUILD)

SHELL := /bin/bash
GPU_ISA ?= sm86
HTTP := ../../runtime/http-server
SHARED := ../../../shared
BUILD := build
# -DGPU_TARGET_* from ../Makefile: selects gpu_strings.inc names (RTX 3090 / RTX 4090 / RX 580).
TARGET_DEFINES ?=

ifeq ($(GPU_ISA),gfx803)
# AMD Polaris: the host code is the sm86 one (graph, GGUF, tokenizer); the
# SASS kernels.o is replaced by the gfx803 pack (built by ../Makefile
# TARGET=amd-polaris10) and host_device.asm by kernels/gfx803/host_device_gfx803.asm.
QWEN35 := ../../kernels/sm86/qwen35-moe
BASE := ../../kernels/sm86/dense
GFX803 := ../../kernels/gfx803
ISA_FLAGS := -DGPU_GFX803 -I$(GFX803)/
# Polaris boards run on CPUs without AVX too (Pentium G4400): SSE2 math
MATH_FLAGS := -DSSE2=1
KOBJ := $(BUILD)/kernels_gfx803.o
else
QWEN35 := ../../kernels/$(GPU_ISA)/qwen35-moe
BASE := ../../kernels/$(GPU_ISA)/dense
ISA_FLAGS :=
MATH_FLAGS := -DAVX1=1
KOBJ := $(BUILD)/kernels.o
endif
ASM := nasm -Werror -f elf64 -I./ -I$(QWEN35)/ -I$(BUILD)/ -I$(HTTP)/ -I$(BASE)/ -I$(SHARED)/ $(ISA_FLAGS)

.PHONY: all clean
all: $(BUILD)/qwen35_bm.bin

$(BUILD):
	mkdir -p $@

# the ISA the objects in $(BUILD) were built for: a switch rebuilds them
.PHONY: $(BUILD)/isa.force
$(BUILD)/isa.stamp: $(BUILD)/isa.force | $(BUILD)
	@printf '%s\n' '$(GPU_ISA)' > $@.tmp
	@cmp -s $@ $@.tmp 2>/dev/null && rm -f $@.tmp || mv -f $@.tmp $@

$(BUILD)/q8_imma.inc: $(QWEN35)/base_kernels/kernels_prefill_sm86.asm | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "3:" || $$4 == "5:" || $$4 == "5A2:" || $$4 == "5B:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print }' $< > $@

$(BUILD)/decode_quant.inc: $(QWEN35)/base_kernels/kernels_q4k_dp4a_sm86.asm | $(BUILD)
	awk '/^; KERNEL / { keep = ($$3 == "1:" || $$3 == "6:") } /^%macro EMIT_Q4K_DP4A_COMPUTE/ { macro = 1 } /^%macro EMIT_Q6K_DP4A_LD_A/ { keep = 1 } keep || macro { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print } /^%endmacro/ { macro = 0 }' $< > $@

# The dense pack's K-quant IMMA prefill GEMM core, its GGUF-block loaders and
# decode GEMVs, and its k_swiglu_quant_q8_batch.
$(BUILD)/kq_imma.inc: $(BASE)/q4k/kernels_kq_imma_sm86.inc $(BASE)/q4k/kernels_kq_gguf_sm86.inc $(BASE)/q4k/kernels_mv_gguf_sm86.inc | $(BUILD)
	cat $^ | awk '{ if ($$0 == "align 256") print "KERNEL_ALIGN"; else print }' > $@

$(BUILD)/swiglu_q8.inc: $(BASE)/kernels_prefill_sm86.asm | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "4:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print }' $< > $@

$(BUILD)/kernels.o: $(QWEN35)/kernels.asm $(wildcard $(QWEN35)/kernels_*.asm $(QWEN35)/*.inc) $(BUILD)/decode_quant.inc $(BUILD)/q8_imma.inc $(BUILD)/kq_imma.inc $(BUILD)/swiglu_q8.inc $(BUILD)/isa.stamp | $(BUILD)
	$(ASM) -o $@ $<

$(BUILD)/kernels_gfx803.asm: ../build/gfx803_kernels.inc ../build/gfx803_kernels.bin bm_qwen35_main.asm $(QWEN35)/host_graph.asm ../../tools/gfx803_engine_kernels.py | $(BUILD)
	python3 ../../tools/gfx803_engine_kernels.py ../build/gfx803_kernels.inc ../build/gfx803_kernels.bin bm_qwen35_main.asm $(QWEN35)/host_graph.asm $@

$(BUILD)/kernels_gfx803.o: $(BUILD)/kernels_gfx803.asm $(BUILD)/isa.stamp
	$(ASM) -o $@ $<

# Bare-metal CPU init only requires AVX/XSAVE, not FMA3: math.o with AVX1=1
# (SSE2=1 on gfx803, whose CPU init accepts SSE-only CPUs).
$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc $(SHARED)/sse2_compat.inc Makefile $(BUILD)/isa.stamp | $(BUILD)
	$(ASM) $(MATH_FLAGS) -o $@ $<

# host_tokenizer.asm splits GGUF prompts; this payload has no Linux syscalls.
$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc Makefile $(BUILD)/isa.stamp | $(BUILD)
	$(ASM) -DBARE_METAL -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	(cd $(SHARED) && nasm -Werror -f elf64 -o $(CURDIR)/$@ pretok.asm)

# Rewritten only when TARGET_DEFINES change, so switching TARGET rebuilds the bridge.
.PHONY: $(BUILD)/target.flags.force
$(BUILD)/target.flags: $(BUILD)/target.flags.force | $(BUILD)
	@printf '%s\n' '$(TARGET_DEFINES)' > $@.tmp
	@cmp -s $@ $@.tmp 2>/dev/null && rm -f $@.tmp || mv -f $@.tmp $@

$(BUILD)/bm_qwen35_main.o: bm_qwen35_main.asm json_gate.inc ../gpu_strings.inc $(BUILD)/target.flags $(wildcard $(QWEN35)/host_*.asm $(QWEN35)/gguf_*.asm $(QWEN35)/*.inc $(GFX803)/host_*.asm) $(BASE)/nvrm_consts.inc $(BUILD)/isa.stamp | $(BUILD)
	$(ASM) $(TARGET_DEFINES) -o $@ $<

$(BUILD)/qwen35_bm.elf: bm_qwen35.ld $(BUILD)/bm_qwen35_main.o $(KOBJ) $(BUILD)/math.o $(BUILD)/tokenizer.o $(BUILD)/pretok.o
	ld -static -nostdlib -z noexecstack -T bm_qwen35.ld -o $@ $(BUILD)/bm_qwen35_main.o $(KOBJ) $(BUILD)/math.o $(BUILD)/tokenizer.o $(BUILD)/pretok.o
	nm $@ | grep -E " (__bss_end|bm_qwen35_entry)"

$(BUILD)/qwen35_bm.bin: $(BUILD)/qwen35_bm.elf
	objcopy -O binary $< $@
	ls -lh $@

clean:
	rm -rf $(BUILD)

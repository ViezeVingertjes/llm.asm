# Pascal kernels of the Qwen3.5 / Qwen3.5-MoE engine.
#   make kernels         after a change in kernels.cu; needs nvcc of CUDA 11.4 to 12.x
#   make test            on a machine with an sm_61 card and NVIDIA's driver
# kernels.inc is in the repository, so the engine itself builds with NASM alone.

NVCC   ?= nvcc
# -maxrregcount: kernels with __launch_bounds__ keep more than 56 registers, but nvcc orders the
# instructions of the batched ones better with it (up to a fifth faster). Measured without effect or
# slower: -O2, -Xptxas -O4, -use_fast_math, and exact division or denormals.
FLAGS  := -ftz=true -prec-div=false -prec-sqrt=false -maxrregcount=56

.PHONY: all kernels
all: build/qwen35

# Not a rule for kernels.inc: git keeps no file times, and most machines have no nvcc
kernels:
	NVCC="$(NVCC)" python3 -B ../tools/cu2inc.py kernels.cu kernels.inc $(FLAGS)

build/kernels.cubin: kernels.cu
	mkdir -p build
	$(NVCC) -cubin -arch=sm_61 -O3 $(FLAGS) -o $@ $<

NASM   ?= nasm
S86    := ../../sm86/qwen35-moe
SHARED := ../../../../shared
ASM    := $(NASM) $(ASMFLAGS) -Werror -f elf64 -I./ -I$(S86)/ -I../dense/ -I../ -I../../sm70/dense/ -I../../sm86/dense/ -I$(SHARED)/
OBJS   := $(addprefix build/,main.o nvrm.o math.o syscalls.o tokenizer.o pretok.o)

build/qwen35: $(OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^
build/main.o: main.asm
	mkdir -p build
	$(ASM) -MD $(@:.o=.d) -MQ $@ -MP -o $@ $<
build/nvrm.o: ../dense/nvrm.asm
	mkdir -p build
	$(ASM) -MD $(@:.o=.d) -MQ $@ -MP -o $@ $<
-include build/main.d build/nvrm.d
build/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc
	mkdir -p build
	(cd $(SHARED) && $(NASM) -Werror -f elf64 -o $(CURDIR)/$@ pretok.asm)
build/%.o: $(SHARED)/%.asm
	mkdir -p build
	$(ASM) -o $@ $<

.PHONY: test
test: build/kernels.cubin kernels.inc
	python3 -B tests/test_kernels.py build/kernels.cubin kernels.inc

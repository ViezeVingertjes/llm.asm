# Checks of the SM61 macros and kernels. No GPU needed.
#   make test CUDA_BIN=dir     dir holds nvdisasm and ptxas of CUDA 11.4 to 12.x (13 dropped sm_61)
# Without CUDA_BIN only the NASM checks run; the others are skipped.

NASM     := nasm
CUDA_BIN ?=

.PHONY: test
test:
	NASM="$(NASM)" NVDISASM="$(if $(CUDA_BIN),$(abspath $(CUDA_BIN))/nvdisasm)" PTXAS="$(if $(CUDA_BIN),$(abspath $(CUDA_BIN))/ptxas)" \
		python3 -B test_sass_sm61.py -v

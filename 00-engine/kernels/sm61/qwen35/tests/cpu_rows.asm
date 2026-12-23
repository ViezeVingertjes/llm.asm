; cpu_rows.inc as a shared library, for test_cpu_rows.py
bits 64
default rel
global cpu_sums_32, cpu_sums_16, cpu_rows_q4k, cpu_rows_q6k, cpu_silu_mul
%include "cpu_rows.inc"

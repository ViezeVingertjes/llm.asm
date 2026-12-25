# Qwen3.5-MoE on one GTX 1080 Ti

Measured on 23 and 24 December 2026. The card has 11 GB, the models are 21.7 GB: part of the experts is in video memory, the CPU computes the others.

**35B models at Q4_K_M write about 75 to 100 tokens per second with a draft model and 75 to 81 without one, on Linux and on bare metal.** llama.cpp (CUDA) reached 44 with the same Ornith file on the same machine. Long prompts are the weak point: 160 to 230 tokens per second.

**Since 25 December bare metal writes about 120 tokens per second in a chat that wrote about 100 before.** Two voltage sensors of this card are broken, which kept 9 of its 28 SMs at about 700 MHz; the kernel now works around that (`nv_sensors.inc`, see [`PORTING_GPU.md`](../../../PORTING_GPU.md)). Both speeds were read from the screen, not measured as the tables were. **All tables below are from before that**, those of Linux and llama.cpp too, and were not repeated.

## Machine

| Part | |
| --- | --- |
| Card | GTX 1080 Ti (GP102, `10de:1b06`), 11,264 MiB GDDR5X, PCIe 3.0 x16, power limit 250 W |
| Under load, Linux | P0, 1,873 to 1,898 MHz core, 5,508 MHz memory, 155 to 208 W, 69 °C in one sample |
| CPU | Xeon E5-2670 v3, 12 cores, AVX2 |
| System memory | 30 GB usable DDR4, about 30 GB/s measured. The CPU has 4 memory channels, the board connects 2 |
| Linux | NVIDIA driver 580.196.07 |
| Bare metal | `TARGET=nvidia-gp102` with `nv-kernel.o` of the FreeBSD driver 580.196.11 |

## Models

| Model | File | Draft model (DFlash2) | Experts per layer in video memory, of 256 |
| --- | --- | --- | --- |
| Ornith-1.5-35B-A3B | Q4_K_M, 21.7 GB | d2t98k, Q4_0 | 128 without a draft, 121 with one (124 and 118 before `c349b3f`) |
| Sage-A1.5 (35B-A3B) | Q4_K_M, 21.7 GB | Qwen3.6-35B-A3B d2t114k, converted with `tools/draft_q40.py` | 114 with a draft |

Both use the `qwen35moe` engine unchanged. The keys and values are FP16.

## Writing, short prompts

Tokens per second. Greedy on Linux; in a guest, greedy and temperature 0.6 in turn.

**Ornith, Linux, 400 tokens per answer**

| Text | Without draft | With draft | |
| --- | ---: | ---: | ---: |
| C code | 76 | 98 | +29 % |
| Python | 78 | 90 | +15 % |
| English explanation | 79 | 82 | +4 % |
| Story | 81 | 80 | -1 % |
| Dutch, three texts | 81 | 77 to 79 | -2 to -5 % |

The draft model helps where the text is easy to guess, so with code. The engine pauses it when it does not pay.

**Ornith, bare metal in a guest with the card passed through, 128 tokens per answer** (pieces per second over HTTP)

| Prompt | Without draft | With draft |
| --- | ---: | ---: |
| C program for a CSV file | 77 | 91 |
| Python palindrome check | 78 | 100 |
| How a heat pump works | 80 | 101 |
| Quicksort in C | 75 | 98 |

**Sage, Linux, up to 256 tokens per answer**

| Prompt | Without draft | Ornith's draft | Its own draft |
| --- | ---: | ---: | ---: |
| C program for a CSV file | 78 | 85, 73 | 66, 84 |
| How a heat pump works | 77 | 93, 93 | 79, 100 |
| Python, merge intervals | not measured | 82 | 103 |

Two numbers are two rounds, in opposite order. The first run of a prompt is slower, and a USB drive was being written meanwhile, so the speeds do not settle which draft is better. The number of tokens per draft in the second round does point to its own: 2.58, 3.23 and 3.59 against 2.34, 2.66 and 3.19.

## Long conversations

Tokens per second with the draft model, Ornith on Linux, before and after `2c67cf1`; two questions where there are two numbers.

| Text before the question | Before | After |
| --- | ---: | ---: |
| none | 89 | 89 |
| 8,000 characters | 68 / 64 | 82 / 77 |
| 16,000 characters | 58 / 55 | 74 / 73 |
| 52,000 characters | 50 | 75 |

**Bare metal on the machine itself, booted from USB, over HTTP.** One run per row.

| Model | Prompt, tokens | Writing, tok/s | First word after | Reading, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Ornith | 27 | 96 | | |
| Ornith | 1,680 | 86 | 10.2 s | 164 |
| Ornith | 2,574 | 88 | 14.0 s | 184 |
| Ornith | 4,494 | 77 | 22.9 s | 196 |
| Sage | 27 | 88 | | |
| Sage | 2,565 | 100 | 12.7 s | 202 |
| Sage | 5,395 | 87 | 23.8 s | 227 |
| Sage, new chat after the long one | 20 | 95 | | |

An app was drawing on the screen during the Ornith runs. Reading is the prompt length divided by the time to the first word, so it includes that word. No longer prompt was measured on the machine itself.

In a chat with Sage at its own keyboard the screen showed 100.1 tok/s with 6,291 tokens in the context: the average of the answer so far, without reading the prompt. This is from a photo of the screen. How fast an answer is depends on how well the draft model guesses its text.

## Against llama.cpp

Same card, CPU and memory. The settings of llama.cpp were tuned for this machine: CUDA build with an expert cache of 1,200 MiB, `--n-cpu-moe 26`, 12 threads, flash attention, Q8_0 keys and values, 64K context.

| Ornith Q4_K_M, short prompts | Writing, tok/s |
| --- | ---: |
| llama.cpp | 43.5 to 44.2 |
| this engine, no draft | 75 to 81 |
| this engine, with draft | 77 to 98 |

- Without a draft that is about 1.7 to 1.8 times as fast. The prompts were not the same, and llama.cpp reserved a larger context, which leaves it less room for experts.
- **llama.cpp reads long prompts faster.** It reached 725 tok/s on this card, with a smaller file of the same model (17.3 GB) and batches of 2,048. This engine stays at 160 to 230; its first version read 512 tokens at 187 tok/s in `--bench`. The two were not compared with one file.

Other models in llama.cpp on this card, for reference; this engine does not run them:

| Model | Writing, tok/s | Reading, tok/s |
| --- | ---: | ---: |
| Mellum2.1-12B-A2.5B IQ4_XS, all in video memory | 95 | 1,741 |
| Ornith-1.5-35B-A3B, a 17.3 GB mixed file | 46 | 725 |
| Ternary-Bonsai-2.5-27B | 22.1, with MTP 26.6 | 293 to 295 |

## What limits the speed

| Tokens in one pass | Whole pass | of which the CPU's experts |
| ---: | ---: | ---: |
| 1 | 13.4 ms | 2 ms |
| 2 | 17.9 ms | 4 ms |
| 4 | 30.0 ms | 10 ms |

- System memory limits the CPU's part. With 9 instead of 12 cores the engine loses 3 %. The turbo clock (3.1 instead of 2.3 GHz) changes nothing.
- Bare metal is as fast as Linux. Drawing the screen costs at most 0.03 ms per token.
- More experts in video memory or a better draft model would help. Other cache settings and more uploads gave 1 to 2 % at most.

## Starting from USB

| Drive | Read speed | Time for the model |
| --- | ---: | ---: |
| started by the firmware at USB 3 | 137 MiB/s | about 2.5 minutes |
| started by the firmware at USB 2 | 37 MiB/s | about 9.5 minutes |

From a restart to the first answer over the network took 196 s with Sage, firmware included. The chat's own system prompt is about 1,700 tokens. It is read while the user types, and the first word of the first answer then comes after 0.2 s instead of 5.5 s (in a guest).

## Correctness

- All 90 kernel tests pass on the card.
- Greedy text can differ from run to run where two tokens are about equally likely. Fed the same text, the logits differ no more with a draft model than they do without one for another chunk size or another number of experts on the card. Between the attention kernels for short and long conversations the KL divergence was at most 0.0004.
- Against llama.cpp, two of three greedy answers were equal over all 40 compared tokens, the third for 25. That was the first version (`b99fe7e`); it was not repeated.

## Limits of this report

- One card in one machine. Most values are single runs. Runs of the same code differ by a few percent, and by more on the first run of a prompt.
- Commits: the tables of short prompts are from `14dc458` and `302b2e3`, those of long conversations from `2c67cf1`, Sage on the machine itself from `a76d75b`.
- Not measured: the tables with the workaround for the voltage sensors, a long full load with it, power on bare metal, a full 32K context on bare metal, and the quality of the models.
- The bare-metal image contains NVIDIA's code: do not pass it on.

## Reproduction

```sh
make
build/qwen35 -m MODEL.gguf --bench                 # without a draft model
build/qwen35 -m MODEL.gguf --draft DRAFT.gguf      # chat; add --max-seq 16384 for long ones
```

Bare metal: [`PORTING_GPU.md`](../../../PORTING_GPU.md), section Pascal.

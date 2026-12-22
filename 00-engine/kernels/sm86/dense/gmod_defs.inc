; Offsets in g_gmod up to the parts each engine adds, and weight classes
%define GMOD_VRAM_WEIGHTS   0
%define GMOD_VRAM_EMB       8
%define GMOD_VRAM_LAYERS    16
%define GMOD_VRAM_FNORM     24
%define GMOD_VRAM_CODE      32
%define GMOD_VRAM_ACTS      40
%define GMOD_VRAM_ROPE_COS  48
%define GMOD_VRAM_ROPE_SIN  56
%define GMOD_VRAM_KCACHE    64
%define GMOD_VRAM_VCACHE    72
%define GMOD_SYS_CTRL       80      ; low-VA sysmem (state, sem, pushbufs, prompt_ids, QMDs, chains)
%define GMOD_STATE_VA       88      ; +0x00000: {tok, pos, out_tok, pad, B, start_pos, B_pad}; SM120: +12 splits - 1, +28 chunk
%define GMOD_SEM_VA         96      ; +0x00100: u64 sem_done
%define GMOD_PB_PREFILL_VA  104     ; +0x00200
%define GMOD_PB_DECODE_VA   112     ; +0x00300
%define GMOD_QMDS_VA        120     ; slot i starts at base + i * 1024
%define GMOD_PB_PREF_DW     128     ; u32 dwords in pb_prefill
%define GMOD_PB_DEC_DW      132     ; u32 dwords in pb_decode
%define GMOD_PB_BP_DW       136     ; u32 dwords in pb_bp (batched prefill, no logits)
%define GMOD_PB_BPL_DW      140     ; u32 dwords in pb_bpl (batched prefill + logits)
%define GMOD_SEQ_COUNTER    144     ; u64 monotonic semaphore seq
; Activation buffer VAs (inside vram_acts)
%define GMOD_VA_X           152
%define GMOD_VA_XB          160
%define GMOD_VA_Q           168
%define GMOD_VA_K           176
%define GMOD_VA_V           184
%define GMOD_VA_ATT_OUT     192
%define GMOD_VA_GATE        200
%define GMOD_VA_UP          208
%define GMOD_VA_LOGITS      216
%define GMOD_STAGE_VA       224     ; 16 MiB sysmem staging for DMA upload / logits readback
%define GMOD_NUM_QMDS_PREF  232     ; u32
%define GMOD_NUM_QMDS_DEC   236     ; u32
%define GMOD_ATT_SCALE      240     ; f32 (1/sqrt(head_dim))
%define GMOD_GQA_RECIP      244     ; u32 ceil(65536 / query heads per KV head)
%define GMOD_INV_DIM        248     ; f32 (1/dim)
%define GMOD_INV_HDIM       252     ; f32 (1/head_dim)
%define GMOD_KV_HEAD_STRIDE 256     ; u32 (max_seq * head_dim * 4)
%define GMOD_LAYER_KV_BYTES 264     ; u64 (n_kv_heads * max_seq * head_dim * 4)
%define GMOD_TAIL_FLAG_VA   272     ; +0x00180: u64 tail completion flag for DEPENDENT_QMD0 chain
%define GMOD_CHAIN_PREF_VA  280     ; packed 256B chained QMDs for single-tok prefill
%define GMOD_CHAIN_DEC_VA   288     ; packed 256B chained QMDs for single-tok decode
; Batched Tensor Core (IMMA.16832) Prefill buffers & graphs:
%define GMOD_VRAM_PREFILL   296
%define GMOD_VA_PX          304
%define GMOD_VA_PQKV        312
%define GMOD_VA_PATT        320
%define GMOD_VA_PGU         328
%define GMOD_VA_PX_Q8       336
%define GMOD_VA_PX_SC       344
%define GMOD_PROMPT_IDS_VA  352     ; +0x01000: u32[512] prompt token IDs
%define GMOD_PB_BP_VA       360     ; +0x00400: batched prefill pb (no logits)
%define GMOD_PB_BPL_VA      368     ; +0x00500: batched prefill pb (+ logits/argmax)
%define GMOD_CHAIN_BP_VA    376     ; packed batched prefill chain (no logits)
%define GMOD_CHAIN_BPL_VA   384     ; packed batched prefill chain (+ logits)
%define GMOD_NUM_QMDS_BP    392     ; u32 (e.g. 281)
%define GMOD_NUM_QMDS_BPL   396     ; u32 (e.g. 286)

%define QCLASS_Q8           0
%define QCLASS_Q4K          1
%define QCLASS_Q6K          2

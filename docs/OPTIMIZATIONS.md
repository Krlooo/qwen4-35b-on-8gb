# Optimizations: every change, and why

This is the full list of what we changed (in the engine patch and in the launch config), why, what it measured, and
what we tried and threw away. Numbers come from [BENCHMARKS.md](BENCHMARKS.md); "before → after" pairs were measured
back to back on the same setup.

**Does it change the output?**
- **No**: exact same math, only faster or better scheduled.
- **No\***: speculative decoding. The big model verifies every drafted token, so by design you get what the model
  alone would produce. It was **not** checked bit for bit, and the engine's own GPU/CPU expert split can change
  floating-point sums slightly, which is true with or without these features.
- **Approx.**: a speed trade that can change outputs slightly (the engine's own help says only the "off" setting is
  byte-identical).
- **Yes**: a different model behaviour, on purpose.

## In the engine patch (`patches/polystrata-rtx5050.patch`)

### AVX-VNNI CPU kernels
- **What**: new AVX-VNNI dot-product kernels for Q4_K / Q6_K, IQ4_XS and multi-token NVFP4, added to upstream's
  `engine/src/quant/x86/dot_avxvnni.cpp` (+541 lines).
- **Why**: with 8 GB of VRAM most experts run **on the CPU**. The 13900H has AVX-VNNI (int8 dot products built for AI)
  but not AVX-512, and the upstream kernels did not use it on Windows. MSVC has no `-mavxvnni` switch, so the
  kernels use the VEX intrinsics (`_mm256_dpwssd_avx_epi32`) directly.
- **Measured**: together with the PLE cache below, AD-Q4_K_M went **21.05 → 27.46 tok/s**; CPU expert time
  38.7 → 31.3 ms per token.
- **Output**: No (integer math). No bit-exact test yet.
- **Other CPUs**: chosen at runtime by CPU detection; CPUs without AVX-VNNI (most AMD before Zen 5, older Intel)
  use the upstream AVX2 kernels automatically. There is no switch to force it off.

### PLE cache: 1 MB → 64 MB, with Windows prefetch
- **What**: Qwen4 has large per-layer embedding (PLE) tables that the engine reads straight from disk
  (`--ple-direct`). We enlarged the in-RAM cache for them and prefetch upcoming rows (`qwen4.cpp`).
- **Why**: the profile showed the GPU waiting on the SSD for PLE rows.
- **Measured**: PLE SSD wait 543.7 → 199.1 ms (part of the 21.05 → 27.46 gain above).
- **Output**: No.

### MTP-1207 draft head + Tree-MTP
- **What**: Qwen quietly updated the model's multi-token-prediction (MTP) head on Hugging Face ("Update MTP weights
  (1207)", 2026-12-08). We extract just that head from the official BF16 weights
  ([`tools/build_mtp_1207_gguf.py`](../tools/build_mtp_1207_gguf.py)), store its experts as Q4_0
  ([`tools/q8_to_q4_mtp.py`](../tools/q8_to_q4_mtp.py)), and load it with `--draft-model`. The build is reproducible:
  running both scripts against the pinned commit gives byte-identical files (Q4_0 SHA-256
  `ceaac3174b2701e4b8f65280e9224cc1b1e144b6c56fb25ffd96987945a1b5ea`), the same file published in Releases. Tree-MTP drafts the top-2
  candidates at each step instead of a single chain.
- **Why**: the MTP head guesses the next few tokens cheaply, and the big model checks them all in one pass. Better
  guesses mean more tokens per pass.
- **Measured**: acceptance went from 69% to 86% with the 1207 head; Tree-MTP added +5.2%.
  Q4_0 beat Q8_0 for the head on 8 GB (less VRAM, more room for experts).
- **Output**: No\*. Toggle the tree with `STRATA_TREE_MTP=0`, window with `STRATA_MTP_WINDOW` (2 to 8, default 4).

### EcoSpec and 2x priority for the MTP layer
- **What**: EcoSpec (cost-aware tree drafting): Tree-MTP only adds a runner-up branch when its probability clears a
  minimum, so the verifier does not waste work on unlikely drafts. Separately, the MTP layer's experts get double
  weight when the engine chooses what stays in VRAM.
- **Measured**: final step to **23.54 tok/s (T=1)** and **18.50 tok/s (T=3)** in the low-RAM session.
- **Output**: No\*.

### Loop4-HC v3.0 (T=3) CUDA port
- **What**: [0xBakeer's Loop4-HC v3.0](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B) runs the 16 core
  layers (L12 to L27) three times per token through a 35 MB adapter. We ported it to the engine
  (`qwen4_loop.hpp`, `qwen4.cu`).
- **Why**: more compute per token on the same weights, for better answers, with no bigger download.
- **Cost**: speed drops (27.46 → 14.72 at first). The next three items win most of that back.
- **Output**: **Yes**, by design. Our port was not compared against the reference implementation; treat T=3 as
  experimental. Use the `fast` profile (T=1) if you want the plain model.

### 3x VRAM/RAM priority for looped layers
- **What**: layers that run 3 times count 3x when the engine ranks which experts deserve VRAM and RAM.
- **Measured**: T=3 14.72 → 18.22.
- **Output**: No.

### Loop-Epoch Pinning
- **What**: an expert read from the SSD during loop pass 0 or 1 is protected for 20 layers instead of 4.
- **Why**: a loop pass is 16 layers long, so with 4-layer protection the expert was evicted just before pass 1 needed
  it again, and read from the SSD a second time.
- **Measured**: T=3 17.08 → 18.04 (+5.6%); CPU expert time 44.3 → 39.6 ms per token.
- **Output**: No. Off with `STRATA_LOOP_PIN=0`.

### 2-layer NVMe lookahead (inspired by MiniMax MFlashKV)
- **What**: start reading the experts for layers L+1 **and** L+2 from the SSD while layer L computes (upstream read
  only L+1). At T=3 a loop-aware 1-layer version is used instead.
- **Why**: [MiniMax's MFlashKV](https://www.minimax.io/blog/mflashkv-open) keeps the KV cache on NVMe at the same
  speed as HBM by choosing the blocks it needs two layers ahead and reading them asynchronously. We applied that
  idea to **MoE experts** instead of the KV cache: this is inspired by the paper, not an implementation of it.
- **Measured**: T=1 16.50 → **19.26** (+16.7%); T=3 loop-aware 15.25 → 16.89. The 2-layer version at T=3 was slower
  (13.19 to 13.66) because extra speculative reads evicted hot experts, so the engine picks per mode.
- **Output**: No. Off with `STRATA_POOL_LOOKAHEAD2=0`.

### Pi-LoRA support (`--lora`)
- **What**: loads a PEFT LoRA adapter. We use
  [AtomicChat's Pi-LoRA](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA) (rank 8, layer 39 q/v projections),
  trained to make Qwen4 better at driving the Pi coding agent.
- **Measured**: speed cost is negligible (13.21 → 13.30, within noise).
- **Output**: **Yes**, by design. It was trained on the base model; we have not measured its effect on the
  abliterated model or with the loop. Remove the two `--lora` lines from the config to run without it.

### Cross-Pass Exact Prefetch: compiled in, **disabled by this recipe**
- **What**: record the experts used in loop pass 0 and prefetch exactly those for passes 1 and 2.
- **Status**: never validly measured (the only run happened under memory pressure). The patch turns it on by default,
  so `recipe.py` sets `STRATA_CROSS_PASS_PREFETCH=0` until it is benchmarked.

## In the launch config

| Setting | Why | Effect |
|---|---|---|
| `--threads 10` | 6 P-cores x 2 threads would be 12, but 12 and 14 threads were slower; 10 was best for T=1 (llama.cpp) and T=3 (our engine) | llama.cpp 14.94 (t6) → 21.19 (t10); T=3 14.00 (t8) → 17.44 (t10) |
| `--max-context 131072` | the KV cache is small with BasinKV, but every MiB of RAM not used is expert pool; 128K covers coding sessions | frees about 1.5 GiB for experts vs 400K |
| `--basinkv --basinkv-kv-quant wht_int4 --basinkv-index sphere --basinkv-resident 1024` | compressed KV cache with a small resident window | 26.25 → 41.18 together with `--defer-rank 2` and `--draft-vocab` (IQ4_XS). **Lossy**: KV is stored at 4 bits |
| `--defer-rank 2` | Expert Deferral: a CPU expert that missed the cache and ranks 2nd or lower is computed while the GPU runs the next layer, and merged there | part of the 26.25 → 39.69 step. **Approx.**: `-1` is the only byte-identical setting; set it to `-1` for exact outputs |
| `--vram-pool --vram-reserve-mib 256` | use almost all VRAM for hot experts, keep 256 MiB for the driver | |
| `--ple-direct` | read PLE tables from the SSD instead of loading them into RAM | saves about 10 GB of RAM |
| `--expert-profile` | remembers which experts are hot across restarts; the repo ships a warm profile | first-run speed |
| `--conversation-cache-mib 4096` | keeps the KV of the last conversation in RAM | follow-up turns skip re-reading the history |
| vision on CPU, elastic (`gpu: false`) | the image encoder takes no VRAM and unloads after 120 s idle | |

## Tried and dropped

| Experiment | Result | Why dropped |
|---|---|---|
| Pinning threads to P-cores (`SetThreadAffinityMask`) | 39.3 → 30.6 | slower; reverted |
| `cudaDeviceScheduleSpin` | 33.20 vs 41.18 | slower |
| IQ4_XS multi-token AVX2 kernel | 31 ms/token on CPU | register spills under MSVC |
| `--cold-lut` | RAM full (297 MiB free) | unusable on 32 GB |
| `--tail-skip 6` | 35.66 | slower **and** changes outputs |
| `--cache-bias 0.20 / 0.35` | 30.5 / 37.2 | slower and changes outputs |
| `--skip-weight 0.99 --window 1` | 41.03 | skips experts: changes outputs, not usable |
| looser MTP acceptance thresholds | 15.38, acceptance 65.9% | worse |
| MTP window 8, `--draft-head-q4` on MTP | 16.47 / 10.40 | worse |
| `STRATA_FREEZE_EXPERTS=1` (no dynamic VRAM swaps) | VRAM hit rate 62.1% → 32.3%, 15.35 tok/s | dynamic swaps matter |
| `--ram-experts-mib 8192` | 14.25 | starves the OS and page cache |
| AD-Q4_K_M with the external DFlash2 drafter | 19.81 to 21.08 | the embedded/1207 MTP head is better for this quant |
| NVFP4-Strata quant | 26.75 | no MTP head, not uncensored, slower than the final stack |
| D-MTP drafter | downloaded | never integrated |
| PolyStrata poly.10-hotfix | crash (0xC0000005) | no Qwen4 support |
| CUDA driver 573.x | crash | PolyStrata needs a CUDA 13 driver |

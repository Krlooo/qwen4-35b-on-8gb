# Benchmarks

Everything on this page was measured on **one machine** (see [Reference machine](#reference-machine)).
Read the [method notes](#method) before comparing numbers: they swing a lot with free RAM.

## Reference machine

| Part | Model |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU, 8151 MiB VRAM, 75 W max, PCIe Gen4 x16 |
| CPU | Intel Core i9-13900H (6 P-cores + 8 E-cores, 20 threads, AVX-VNNI) |
| RAM | 32 GB (2 x 16 GB) DDR4-3200 |
| Disk | NVMe SSD (PCIe), about 950 GB |
| OS / driver | Windows 11, NVIDIA driver 621.47, CUDA 13.0 |

## Current profiles

Decode speed (tokens generated per second), single user. Best single run of each stack during
development, with other apps open on the laptop; the rows come from [the whole journey](#the-whole-journey) below.

| Profile | Model | Decode tok/s | Context during the run | Date |
|---|---|---:|---:|---|
| `max-speed` | UD-IQ4_XS | **41.18** | 409,600 (as shipped) | 2026-12-08 |
| `fast` | AD-Q4_K_M | **23.54** | 4,096 test context (shipped: 131,072) | 2026-12-08 |
| `quality` | AD-Q4_K_M, T=3 | **18.50** | 4,096 test context (shipped: 131,072) | 2026-12-08 |
| `easy` | UD-IQ4_XS | **21.19** | 409,600 (as shipped) | 2026-12-05 |

## Reproducible: 3-run medians with `recipe.py bench`

Measured with `python recipe.py bench` (3 runs x 128 new tokens, 19-token prompt, each run a fresh engine start,
configs exactly as shipped) on 2026-12-09, with other work running on the laptop.

| Profile | Model | Runs (tok/s) | **Median** | Free RAM | VRAM expert hits | CPU experts | Drafts accepted |
|---|---|---|---:|---:|---:|---:|---:|
| `max-speed` | UD-IQ4_XS | 34.15 / 31.84 / 31.50 | **31.84** | 16.1 to 17.2 GiB | 57 to 61% | 29 to 36 ms/tok | 55 to 70% |
| `fast` | AD-Q4_K_M | 15.41 / 14.45 / 15.72 | **15.41** | 15.5 to 16.9 GiB | 51 to 52% | 53 to 57 ms/tok | 61 to 79% |
| `quality` | AD-Q4_K_M, T=3 | 14.91 / 14.50 / 13.69 | **14.50** | 15.7 to 16.7 GiB | 62% | 55 to 57 ms/tok | 74 to 83% |

### Why the medians are lower than the best runs

Today's medians are 23 to 35% below the development runs. Neither set was taken on an idle laptop, and we have not
isolated a single cause, but the data narrows it down:

- **Not free RAM.** The 23.54 `fast` run had only 4.5 to 6 GiB free; today's 15.41 median had about 16 GiB free.
- **Context size, for `fast` and `quality`.** The development runs used a 4,096 test context; the bench uses the
  shipped 131,072. A bigger KV cache leaves less VRAM for the expert pool (51% VRAM expert hits today for `fast`).
  The shipped figure is the one in the medians table.
- **Machine load and heat, for all profiles.** `max-speed` ran at the same 409,600 context both times and still
  dropped from 41.18 to 31.84. The engine's counters point at the CPU: CPU expert time per token was about 55 ms
  today against 31 to 39 ms in the development runs, with other work running in parallel and the GPU at 80 to 83 C
  during requests.

**Close other apps, browsers and IDEs included, before running it.**

What we ruled out:
- **Power plan** (not the cause): same vendor performance mode as during development, AC power, Windows plan at 100% CPU.
- **cuBLAS version**: `recipe.py` ships cuBLAS 13.0.2 from NVIDIA's wheel; development used the CUDA Toolkit's
  13.0.0. An alternating A/B on `max-speed` gave 31.08 / 26.44 (wheel) vs 29.99 / 28.89 (toolkit) tok/s: no
  consistent difference. Speed did fall from run to run, which points at heat.
- **Our release build**: an alternating A/B of the development binary and the Releases binary gave 11.49 / 9.15 vs
  11.29 / 13.18 tok/s (`fast`): the same within noise.

**Heat is the biggest variable.** That last A/B ran right after a long compile, with the GPU at 77 to 80 C at idle:
the same binary and config that gave a 15.41 tok/s median an hour earlier gave 9 to 13. On a laptop, let it cool
down, keep the vents clear (a cooling pad helps) and benchmark from a cold start.

## The whole journey

How we got from "does a 35B model even load on 8 GB?" to the profiles above. Every row is a measured single run.

### Day 1: llama.cpp (UD-IQ4_XS, 409,600 context)

| Change | tok/s |
|---|---:|
| `-cmoe -t 6` (all experts on CPU) | 14.94 |
| `-ncmoe 36 -t 10` (some experts in VRAM, spills) | 14.64 |
| `-ncmoe 35 -t 12` | 16.22 |
| **`-cmoe -t 10`** (experts on CPU, attention on GPU, 10 threads) | **21.19** |
| `-cmoe -t 12` / `-t 14` | 14.77 / 14.82 |

Lesson: on a 13900H, 10 threads beat both 6 and 14. More threads land on the slow E-cores and contend for memory bandwidth.

### Day 2: PolyStrata (UD-IQ4_XS)

| Setup | tok/s |
|---|---:|
| poly.11, 262K context, live session at 166K tokens of history | 22.9 to 23.6 (peak 25.2) |
| poly.11, 409,600 context, live session at 138K tokens, between tool calls | 31.1 (live `/metrics`) |
| poly.12 + DFlash2 drafter, `--draft-head-q4 --ple-direct --vram-reserve-mib 256` | 26.25 |
| + `--defer-rank 2 --basinkv-kv-quant wht_int4` | 39.69 |
| + `--basinkv-index sphere --basinkv-resident 1024 --draft-vocab 65536` | **41.18** (best measured) |

Expert swap budget: `--expert-swaps 0` 31.0, `256` 34.6, default `64` 41.18.

### Day 3 to 4: switching to Q4_K_M and building our own engine (AD-Q4_K_M)

We moved to AtomicChat's AD-Q4_K_M for its quality (see [QUALITY.md](QUALITY.md)), which is about 15% bigger
than IQ4_XS and slower on stock engines, then attacked the gap with engine changes.

| Setup (AD-Q4_K_M) | Context | tok/s |
|---|---:|---:|
| stock poly.12 + external DFlash2 | 409,600 | 19.81 |
| stock poly.12 + embedded MTP | 409,600 | 23.13 |
| **+ AVX-VNNI CPU kernels + 64 MB PLE cache** (our patch), native MTP, T=1 | 131,072 | **27.46** |
| Loop4-HC T=3 (first port) | 131,072 | 14.72 |
| + 3x VRAM/RAM priority for the looped layers | 131,072 | 18.22 |

### Day 4 evening: low-RAM session, 4,096 test context

Only 4.5 to 6 GiB of RAM was free in this session, and the test context was 4,096. Compare rows
**within** this table only.

| Step | T=1 | T=3 |
|---|---:|---:|
| original MTP head | 17.10 | 13.21 |
| + Tree-MTP (top-2 tree drafts) | 17.99 | |
| MTP-1207 Q8_0 / + Tree-MTP | 16.18 / 17.06 | |
| MTP-1207 Q4_0 + Tree-MTP + Pi-LoRA | 18.39 | 14.64 |
| baseline for the prefetch work (1-layer lookahead) | 16.50 | 15.25 |
| + 2-layer NVMe lookahead (MiniMax-inspired) at T=1 / loop-aware 1-layer at T=3 | 19.26 | 16.89 |
| `--threads 8 / 10 / 12` (T=3) | | 14.00 / **17.44** / 14.25 |
| + EcoSpec + 2x MTP-layer priority | **23.54** | **18.50** |
| Loop-Epoch Pinning off / on (T=3) | | 17.08 / 18.04 |

## Method

- **Engine benchmarks**: `strata-poly --tokens <19-token chat prompt> --max-new 128` (some runs 64), one run each,
  expert profile already warm. `python recipe.py bench` reproduces this exactly and runs it 3 times.
- **llama.cpp**: `llama-completion`, prompt "Hi", `-n 64`.
- **Live numbers** come from the server's `/metrics` during real use in a coding agent. They are labelled as such.
- **Prefill** was not benchmarked properly. The one real figure: 165,532 tokens in 628 s (about 261 tok/s) on poly.11.
- **What is not here**: concurrency, long-generation decay, prefill at 128K. Contributions welcome.

### Why numbers move so much

The model is 36 GB and the machine has 8 GB of VRAM and 32 GB of RAM, so most experts live in a RAM pool or are read
from the SSD on demand. **Free RAM is the pool.** Chrome with 40 tabs can cost you 30%. Before benchmarking, close
heavy apps and check free RAM (the bench command prints it before every run).

## Share yours

Run `python recipe.py bench --profile fast` and open an issue with the log, your GPU, CPU, RAM (size and speed) and SSD.

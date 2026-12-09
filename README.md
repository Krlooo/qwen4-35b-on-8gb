<div align="center">

# qwen4-35b-on-8gb

**Qwen4-35B-A3B (Q4_K_M, uncensored) on a laptop with an 8 GB GPU.**
15 to 23 tok/s with Q4_K_M, 32 to 41 tok/s with IQ4_XS. No cloud.

![GPU](https://img.shields.io/badge/GPU-RTX_5050_Laptop_8GB-76B900?logo=nvidia&logoColor=white)
![RAM](https://img.shields.io/badge/RAM-32GB-blue)
![Model](https://img.shields.io/badge/model-Qwen4--35B--A3B_Q4__K__M-7B61FF)
![Uncensored](https://img.shields.io/badge/weights-uncensored-orange)
![OS](https://img.shields.io/badge/OS-Windows_%7C_Linux_(untested)-lightgrey)
![License](https://img.shields.io/badge/license-MIT-green)

[Quick start](#quick-start) · [Profiles](#profiles) · [What we achieved](#what-we-achieved) · [How it works](#how-it-works) · [Every download](#every-download) · [Docs](#docs)

</div>

---

A 35-billion-parameter model is about 36 GB on disk. A laptop RTX 5050 has 8 GB of VRAM. This repo is the recipe we
used to make it fit and run fast anyway, step by step and with every number we measured, so you can reproduce it
in three commands on the same kind of machine.

## Highlights

- **Q4_K_M quality**, about 4.9 bits per weight, uncensored ([AtomicChat AD build](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)).
- **Qwen's new MTP head (1207)** for speculative decoding: draft acceptance rose from 69% to 86%.
- **Experts streamed from the NVMe SSD** with a 2-layer lookahead prefetch, inspired by [MiniMax's MFlashKV paper](https://www.minimax.io/blog/mflashkv-open).
  The engine itself uses 8 GB of VRAM and about 10 GB of RAM.
- **Loop4-HC v3.0** ([0xBakeer](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)): core layers run 3 times per token, for "think harder" answers from the same weights.
- **Pi-LoRA** ([AtomicChat](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA)), tuned for the Pi coding agent.
- **AVX-VNNI CPU kernels** for the i9's AI instructions. CPU expert time dropped from 38.7 to 31.3 ms per token for experts that miss VRAM.
- **OpenAI-compatible API** on `http://127.0.0.1:8080/v1`, with image input (vision on the CPU, 0 VRAM).

## Tested on

| | |
|---|---|
| GPU | NVIDIA RTX 5050 Laptop, 8 GB VRAM |
| CPU | Intel Core i9-13900H (6P + 8E cores, AVX-VNNI) |
| RAM | 32 GB DDR4-3200 |
| Disk | NVMe SSD, about 45 GB free for the `quality` profile |
| OS | Windows 11, NVIDIA driver 621.47 |

Similar machines should work: any NVIDIA GPU with 8 GB+ VRAM, 32 GB of RAM and an NVMe SSD. CPUs without AVX-VNNI
fall back to the standard kernels and run a bit slower.

## Quick start

You need [Python 3.9+](https://www.python.org/downloads/) (Windows: `winget install Python.Python.3.12`) and Git.
No pip packages.

```bash
git clone https://github.com/Krlooo/qwen4-35b-on-8gb
cd qwen4-35b-on-8gb
python recipe.py setup      # checks your machine, downloads ~40 GB (resumable), writes the configs
python recipe.py run        # starts the server on http://127.0.0.1:8080/v1
```

Test it:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello!"}]}'
```

Any OpenAI-compatible client works: point it at `http://127.0.0.1:8080/v1` with model `qwen4-35b-a3b` and any API key.

## Profiles

Pick one with `--profile` on both `setup` and `run`.

| Profile | Model | Engine | Context | Decode | Changes outputs? | Needs |
|---|---|---|---:|---:|---|---|
| Profile | Model | Engine | Context | Median | Best run | Changes outputs? | Needs |
|---|---|---|---:|---:|---:|---|---|
| **`quality`** (default) | AD-Q4_K_M + Loop4-HC T=3 + Pi-LoRA | patched PolyStrata + MTP-1207 | 128K | **14.5** | 18.5 | yes: loop + LoRA, on purpose | Windows binary in Releases, or [build it](docs/BUILD.md) |
| **`fast`** | AD-Q4_K_M + Pi-LoRA | patched PolyStrata + MTP-1207 | 128K | **15.4** | 23.5 | LoRA only | same |
| **`max-speed`** | UD-IQ4_XS | stock PolyStrata poly.12 + DFlash2 | 400K | **31.8** | 41.2 | no | official binaries only |
| **`easy`** | UD-IQ4_XS | stock llama.cpp | 400K | | 21.2 | no | official binaries only |

Decode tok/s on the reference machine. **Median** = `python recipe.py bench` (3 runs x 128 tokens, about 16 GiB of
RAM free) on 2026-12-09. **Best run** = best single run during development. The best runs were on an idle laptop; the medians were taken
while the same laptop was busy with other work (about 26 GB of RAM in use before the model loaded) and running hot.
The gap shows up on the unmodified `max-speed` engine too, so it comes from the machine's load, not from the recipe.
**Close other apps before running it.** See [BENCHMARKS.md](docs/BENCHMARKS.md).

Benchmark your own machine (stop the server first):

```bash
python recipe.py bench --profile fast
```

## What we achieved

| Step | Setup | Decode tok/s |
|---|---|---:|
| Day 1 | llama.cpp, UD-IQ4_XS, experts on CPU, 6 threads | 14.9 |
| | same, **10 threads** | 21.2 |
| Day 2 | PolyStrata + DFlash2 drafter + BasinKV tuning (UD-IQ4_XS) | **41.2** |
| Day 3 | switch to **Q4_K_M** for quality, stock engine + embedded MTP | 23.1 |
| | + our AVX-VNNI kernels and PLE cache | **27.5** |
| Day 4 | + MTP-1207, Tree-MTP, MiniMax-style lookahead, EcoSpec, Loop-Epoch Pinning (low-RAM session) | 16.5 → **23.5** (T=1) |
| | Loop4-HC T=3 in the same session | 13.2 → **18.5** (T=3) |

The full story, with every experiment that failed: [BENCHMARKS.md](docs/BENCHMARKS.md) and [OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md).

## How it works

Qwen4-35B-A3B is a mixture of experts: each token only uses about 3B of its 35B parameters. So the weights are
spread by how often they are needed:

```mermaid
flowchart LR
    SSD["NVMe SSD<br/>full model, memory-mapped"] -- "prefetch 2 layers ahead" --> RAM["RAM pool<br/>warm experts"]
    RAM -- "live swaps" --> VRAM["8 GB VRAM<br/>attention, KV cache, MTP head,<br/>hot experts"]
    RAM -. "misses run on CPU<br/>AVX-VNNI, 10 threads" .-> CPU["i9-13900H"]
```

- **GPU**: attention, router, compressed KV cache, the MTP draft head and the most used experts.
- **RAM**: a pool of warm experts. Experts that miss VRAM run here on the CPU.
- **SSD**: everything else, read just before it is needed.
- **Speculative decoding**: the MTP-1207 head drafts several tokens, and the big model checks them all in one pass.

Details: [MEMORY.md](docs/MEMORY.md).

## Quality

The default profiles use **Q4_K_M** (about 4.9 bits per weight vs 16 in the original BF16). We chose it over the
faster IQ4_XS on purpose, to keep quality loss minimal. We have **not** measured perplexity or KL divergence on these
exact files yet, and we will not quote numbers we did not measure. The protocol to do it is in [QUALITY.md](docs/QUALITY.md).

Things that change outputs on purpose: Loop4-HC (`quality`) and Pi-LoRA (`quality`, `fast`). Smaller numeric effects
come from the 4-bit KV cache and expert deferral; all are listed with how to turn them off.

## Every download

All pinned to the exact revision we tested. `setup` fetches only what your profile needs.

| Component | Used by | Size | Source | License |
|---|---|---:|---|---|
| Qwen4-35B-A3B Uncensored **AD-Q4_K_M** | quality, fast | 38.6 GB | [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | Apache-2.0 |
| Qwen4-35B-A3B abliterated **UD-IQ4_XS** | max-speed, easy | 32.0 GB | [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) | Apache-2.0 |
| **MTP-1207** draft head (Q4_0) | quality, fast | 0.5 GB | built from [Qwen/Qwen4-35B-A3B @ c93e56b](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/c93e56b88723044caa5fb44d752795e41f7a0cc8) with [`tools/`](tools/); prebuilt in Releases | Apache-2.0 |
| **Loop4-HC v3.0** adapter | quality | 35 MB | [0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B) | Apache-2.0 |
| **Pi-LoRA** | quality, fast | 0.4 MB | [AtomicChat/Qwen4-35B-A3B-Pi-LoRA](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA) | Apache-2.0 |
| **DFlash2** drafter | max-speed | 0.8 GB | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Apache-2.0 |
| Vision projector mmproj-F16 | quality, fast, max-speed | 0.9 GB | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | Apache-2.0 |
| **PolyStrata** v0.2.20-poly.12 | max-speed, vision | 92 MB | [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.12) | MIT |
| PolyStrata **+ our patch** (RTX 50, Windows) | quality, fast | | [this repo's Releases](../../releases), source: [patches/](patches/) | MIT |
| **Strata** server 0.1.75.0 (OpenAI API) | quality, fast, max-speed | 64 MB | [Niko1221/Strata](https://github.com/Niko1221/Strata/releases/tag/v0.2.28) | MIT |
| **llama.cpp** b13019 (CUDA 12.4) | easy | 0.8 GB | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13019) | MIT |

## Repository layout

```
recipe.py                 setup / run / bench (standard library only)
configs/                  launch configs per profile (templates)
patches/                  our PolyStrata engine patch, on upstream d7b01bb
profiles/                 warm expert-usage profile, so the first run is fast
tokenizer/                Qwen4 tokenizer files for the Strata server
tools/                    scripts that build the MTP-1207 head from the official weights
docs/                     benchmarks, optimizations, memory, quality, build, troubleshooting
```

## Docs

| | |
|---|---|
| [BENCHMARKS.md](docs/BENCHMARKS.md) | every measurement, method, and why numbers move |
| [OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md) | every change we made, why, its measured gain, and what we dropped |
| [MEMORY.md](docs/MEMORY.md) | how a 36 GB model runs on 8 GB of VRAM: GPU, RAM, SSD |
| [QUALITY.md](docs/QUALITY.md) | Q4_K_M vs IQ4_XS, and how to measure the loss |
| [BUILD.md](docs/BUILD.md) | building the patched engine (Windows, Linux, other GPUs) |
| [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | the problems we hit and how we fixed them |

## Status and honesty notes

- Tested on **one** Windows machine. Linux support is written but **untested**.
- The best-run numbers were single runs; the medians are 3-run benchmarks that anyone can reproduce with `recipe.py bench`.
- "Changes outputs" is stated per feature in [OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md). Speculative decoding is
  verified by the main model by design, but was not checked bit for bit.
- The weights are uncensored community builds. The model will not refuse requests; you are responsible for how you
  use it.

## Credits

Built on the work of [PolyStrata](https://github.com/simplexai-labs/PolyStrata) and [Strata](https://github.com/Niko1221/Strata),
[llama.cpp](https://github.com/ggml-org/llama.cpp), the [Qwen team](https://huggingface.co/Qwen),
[AtomicChat](https://huggingface.co/AtomicChat), [SC117](https://huggingface.co/SC117),
[0xBakeer](https://huggingface.co/0xBakeer), [RadixArk](https://huggingface.co/RadixArk), [Unsloth](https://huggingface.co/unsloth)
and [MiniMax](https://www.minimax.io/blog/mflashkv-open) for the lookahead idea.

## License

Scripts and docs: MIT. The engine patch modifies MIT-licensed PolyStrata. Model weights keep their own licenses
(Apache-2.0); they are downloaded from their original repositories, not redistributed here. See [LICENSE](LICENSE).

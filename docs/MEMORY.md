# Memory: how a 36 GB model runs with 8 GB of VRAM

Qwen4-35B-A3B is a **mixture of experts** (MoE). It has 35B parameters in total, but each token only uses about 3B
of them: the router in every layer picks a handful of experts out of 256. That is the whole trick. You need all the
weights **somewhere**, but only a small, changing part of them **fast**.

So the model is spread over three tiers, fastest to slowest:

```mermaid
flowchart LR
    subgraph GPU["GPU: RTX 5050, 8 GB VRAM"]
        A["Attention, router, shared experts<br/>KV cache (BasinKV, 4-bit)<br/>MTP draft head"]
        H["Hot experts<br/>(VRAM pool, swapped live)"]
    end
    subgraph RAM["System RAM: 32 GB"]
        P["Warm experts<br/>(RAM pool, ~6 GiB)"]
        C["PLE cache 64 MB<br/>conversation KV cache"]
    end
    subgraph SSD["NVMe SSD"]
        G["Full GGUF, memory-mapped<br/>cold experts + PLE tables"]
    end
    G -- "2-layer lookahead prefetch" --> P
    P -- "dynamic swaps" --> H
    P -. "experts that miss VRAM run here<br/>(AVX-VNNI kernels, 10 threads)" .-> CPU["CPU: i9-13900H"]
    G -- "--ple-direct" --> C
```

## Where things live

| Tier | What | Size on the reference machine |
|---|---|---|
| VRAM | attention, router, shared experts, KV cache, MTP head, hot-expert pool | about 7.4 GiB in use (measured, `quality` profile) |
| RAM | warm-expert pool, PLE cache, conversation cache, engine | the engine process used 7 to 10.6 GB |
| SSD | everything else, read on demand through mmap | AD-Q4_K_M: 16.9 GiB of experts live outside VRAM; about 6.2 GiB of them fit the RAM pool, the rest are streamed |

What the server's `/metrics` showed during a real request (`quality` profile, first request after start):

| Metric | Value |
|---|---|
| VRAM in use | 7.4 of 8.0 GiB (the expert pool fills the card on purpose) |
| Expert hits served from VRAM | 62.4% |
| SSD reads while generating | 1.2 to 1.5 GB/s, sustained |
| CPU load | about 70% (experts that miss VRAM run on the CPU) |
| MTP drafts accepted | 254 of 295 (86%) |

## What makes the SSD tier fast enough

- **Expert profile** (`--expert-profile`): the engine counts which experts each layer really uses and keeps the
  popular ones in VRAM. The repo ships a warm profile, so the first run starts from good placement.
- **Dynamic swaps**: hot experts move into VRAM while you generate. Freezing them dropped the VRAM hit rate from
  62% to 32% and cost 15% speed.
- **2-layer lookahead** (inspired by [MiniMax MFlashKV](https://www.minimax.io/blog/mflashkv-open)): while layer L
  runs, the experts for L+1 and L+2 are already being read from the SSD, so the disk latency hides behind compute.
  MiniMax does this for the KV cache; we do it for MoE experts.
- **Loop-Epoch Pinning**: in loop mode (T=3) an expert read from SSD stays in RAM for the whole loop instead of being
  evicted and read again.
- **PLE tables straight from disk** (`--ple-direct`): Qwen4's per-layer embedding tables are about 10 GB. They are
  read from the SSD with a 64 MB cache instead of filling RAM.

## Practical rules

- **Free RAM is speed.** The RAM pool shrinks when other apps use memory. The same config measured 27.5 tok/s with
  plenty of free RAM and 17 tok/s with 5 GiB free. Close browsers and other heavy apps for best results.
- **Use an NVMe SSD.** A SATA SSD or HDD will be dramatically slower.
- **Context costs RAM, not VRAM.** BasinKV keeps a small resident KV window in VRAM; the rest is compressed. The
  `quality` and `fast` profiles use 128K context to leave more RAM for experts; `max-speed` uses 400K.
- **The conversation cache lives in RAM only.** Restarting the server means the next request re-reads the whole
  conversation history (prefill). See [TROUBLESHOOTING.md](TROUBLESHOOTING.md#slow-follow-up-turns).

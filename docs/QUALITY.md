# Quality: what Q4_K_M costs you

## Which weights

Both quants are **uncensored** community builds of Qwen4-35B-A3B. That is what this recipe was built and tested with.

| | AD-Q4_K_M (`quality`, `fast`) | UD-IQ4_XS (`max-speed`, `easy`) |
|---|---|---|
| Source | [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) |
| Uncensoring | AtomicChat's "AD" recompute | abliteration |
| Format | `Q4_K_M`: mostly Q4_K blocks, Q6_K on the most sensitive tensors | `IQ4_XS`, Unsloth-style dynamic mix |
| Nominal bits per weight | ~4.9 bpw (llama.cpp's figure for Q4_K_M) | ~4.25 bpw (llama.cpp's figure for IQ4_XS) |
| File size | 38.6 GB, single file (includes PLE tables and the MTP head) | 32.0 GB, two shards |
| MTP head inside | yes | yes |

The original model is BF16: 16 bits per weight. A 4-bit quant keeps about a quarter of the bits. K-quants spend
more bits where it matters (attention, some FFN tensors) and use per-block scales. That is why Q4_K_M is the usual
"barely noticeable" point and IQ4_XS is a step below it.

The official (censored) weights should work with the same flags, but we have not tested them. Uncensored models do
not refuse requests; what you do with them is your responsibility.

## Why we chose Q4_K_M even though IQ4_XS is faster

IQ4_XS on the stock engine reached 41 tok/s; Q4_K_M reaches about 23. We kept Q4_K_M as the main profile because the
goal was **no visible quality loss**, and K-quant blocks are also what the new AVX-VNNI CPU kernels accelerate best.
If you only care about speed, use `max-speed`.

## Measured loss

> **Not measured yet on these files.** We will not quote numbers we did not measure. Help is welcome:
> the protocol is below.

What to measure, from cheapest to most rigorous:

1. **Perplexity vs Q8_0** (minutes): Q8_0 is very close to the original, so the gap between Q4_K_M and Q8_0 is a
   good proxy for what 4-bit costs.
2. **KL divergence vs BF16** (hours on 32 GB of RAM, the 70 GB BF16 model is read through mmap): compares the full
   next-token distribution token by token; reports mean KLD and "same top token" percentage. This is the number
   serious quant publishers use.

Both use `llama-perplexity` from llama.cpp (installed by `python recipe.py setup --profile easy`):

```bash
# 1) Perplexity on wikitext-2 (lower is better)
llama-perplexity -m models/AD-Q4_K_M/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf -f wiki.test.raw -ngl 99 -cmoe -t 10 -c 2048

# 2) KL divergence: save the reference logits once from BF16, then compare each quant against them
llama-perplexity -m Qwen4-35B-A3B-BF16.gguf -f wiki.test.raw -c 2048 --kl-divergence-base bf16.logits
llama-perplexity -m models/AD-Q4_K_M/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf --kl-divergence-base bf16.logits --kl-divergence -ngl 99 -cmoe -t 10
```

Compare quants from the **same** source (an abliterated model and the original are different models, so their
perplexities differ for reasons other than quantization).

## What else changes outputs in this recipe

Quantization is not the only factor. See [OPTIMIZATIONS.md](OPTIMIZATIONS.md) for the full list. In short:

| Feature | Profiles | Effect |
|---|---|---|
| Loop4-HC T=3 | `quality` | runs core layers 3x; meant to improve answers; our port is not checked against the reference |
| Pi-LoRA | `quality`, `fast` | fine-tune for the Pi coding agent; trained on the base model, not measured on the uncensored one |
| 4-bit KV cache (`wht_int4`) | all strata profiles | long-context recall may degrade slightly; upstream reports passing needle-in-a-haystack checks up to 256K |
| Expert deferral (`--defer-rank 2`) | all strata profiles | small numeric differences; `-1` disables it |
| Speculative decoding (MTP, DFlash2) | all strata profiles | verified by the big model; same results by design |

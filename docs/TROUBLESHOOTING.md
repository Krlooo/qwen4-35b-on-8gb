# Troubleshooting

Problems we actually hit while building this recipe, and their fixes.

## The engine crashes on start (0xC0000005 or "CUDA driver version is insufficient")

PolyStrata is built for **CUDA 13.0**. Driver 573.x (CUDA up to 12.8) crashed on every start. Install a current
NVIDIA driver (we use 621.47, notebook DCH). On Windows, the installer needs admin rights: run it yourself, not from a
script or an agent.

`python recipe.py setup` warns when the driver is older than 580.

## "cublas64_13.dll was not found" or exit code 0xC0000135

PolyStrata needs cuBLAS 13, which the NVIDIA driver does not include. `python recipe.py setup` installs it into
`engines/cuda/` and `python recipe.py run` puts it on `PATH`. If you start `strata-poly` by hand, add `engines/cuda`
to `PATH` (Linux: `LD_LIBRARY_PATH`) first.

## "Smart App Control" or "Windows blocked ... a program that is not signed"

Windows 11 Smart App Control can refuse to run unsigned binaries such as `strata-poly.exe` or `strata-vision.exe`.
Turn it off in *Windows Security > App & browser control > Smart App Control settings*, or build the engine yourself
([BUILD.md](BUILD.md)).

## The server exits with code 2 right after start

The Strata server adds `--vision` to any config that has a `vision` section, and `strata-poly` does not accept that
flag (pictures go through `strata-vision` instead). `recipe.py setup` patches one line of `engines/strata/serve/server.py`
for this. If setup printed "expected line not found", your Strata server version differs from 0.1.75.0: remove the
`vision` section from `runtime/<profile>.json` to start without image support.

## Port 8080 is already in use

Another server (llama.cpp, Ollama, LM Studio, an earlier run) is listening. Stop it, or choose another port:
`python recipe.py run --port 8081`.

## Very slow, or slower than the benchmarks

1. **Free RAM.** This is the first thing to check. The expert pool lives in RAM; with 5 GiB free instead of 15 the
   same config ran at 17 instead of 27 tok/s. Close browsers, games, Docker, WSL.
2. **SSD.** Run it from an NVMe SSD, not a SATA SSD, an HDD or a USB drive.
3. **Power mode.** Plug the laptop in and use the "Best performance" power mode; on battery the GPU and CPU
   are throttled hard.
4. **Heat.** A hot laptop can lose 30 to 40% here: the same config ran at 15.4 tok/s cold and 9 to 13 after a
   long compile. Keep the vents clear, use a cooling pad, and benchmark from a cold start.
5. **First run.** The first minutes are slower while the OS page cache warms up and the expert profile adapts.

## Slow follow-up turns

The conversation cache keeps the KV of your last conversation **in RAM only**:

- After a **restart**, the next request re-reads the whole history (prefill runs at about 260 tok/s, so a 150K-token
  conversation takes about 10 minutes).
- With **Qwen4's chat template**, `preserve_thinking: false` (the default in many clients) drops the earlier
  `<think>` blocks from the prompt. The prompt then no longer matches the cache from that point on, so it is
  re-processed every turn. In our case a re-prefill took 460 s. Fix: make your client send
  `chat_template_kwargs: {"preserve_thinking": true}`.

## Out of memory when loading

- Close other apps and try again: loading maps 36 GB and needs headroom.
- Lower the context in `runtime/<profile>.json` (`--max-context 65536`).
- Raise `--vram-reserve-mib` (for example to 512) if the GPU also drives your display at high resolution.

## Images are not understood

Vision runs on the CPU through `strata-vision` with `mmproj-F16.gguf`, and unloads after 120 s idle. The first image
after a pause takes a few extra seconds to load. Check that `models/mmproj/mmproj-F16.gguf` exists.

## Linux

Linux support is **untested** on our side. `easy` and `max-speed` use official Linux builds; `quality` and `fast`
need the engine built from source ([BUILD.md](BUILD.md)). Please open an issue with what you find.

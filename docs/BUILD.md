# Building the patched engine

The `quality` and `fast` profiles run PolyStrata with [our patch](../patches/polystrata-rtx5050.patch)
(16 files, +2463/-81 lines) on top of upstream commit
[`d7b01bb`](https://github.com/simplexai-labs/PolyStrata/commit/d7b01bbf337f03a2e5c20bdeffaea25ace897a28).

On Windows with an RTX 50-series card, `python recipe.py setup` downloads a prebuilt binary from this repo's releases
and you can skip this page. Build it yourself if you are on Linux, have another GPU generation, or simply prefer to.

## Windows

Requirements:
- [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/downloads/) with "Desktop development with C++"
- [CUDA Toolkit 13.0](https://developer.nvidia.com/cuda-downloads)
- [CMake](https://cmake.org/download/) 3.28+ and [Ninja](https://github.com/ninja-build/ninja/releases)
- Git

Open **"x64 Native Tools Command Prompt for VS 2022"** and run:

```bat
git clone https://github.com/simplexai-labs/PolyStrata.git
cd PolyStrata
git checkout d7b01bbf337f03a2e5c20bdeffaea25ace897a28
git apply ..\qwen4-35b-on-8gb\patches\polystrata-rtx5050.patch

cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded ^
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build build --target strata-poly -j 10

mkdir ..\qwen4-35b-on-8gb\engines\strata-poly-rtx5050
copy build\strata-poly.exe ..\qwen4-35b-on-8gb\engines\strata-poly-rtx5050\
```

Then run `python recipe.py setup` again: it sees the binary and skips the download.

`CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded` links the C++ runtime statically, like the official PolyStrata builds,
so the binary also starts on PCs without the Visual C++ Redistributable.

The binary imports `cublas64_13.dll`, which is not part of the NVIDIA driver. `recipe.py setup` puts it (and
`cublasLt64_13.dll`) in `engines/cuda/` from NVIDIA's official `nvidia-cublas` 13.0.2.14 wheel, the same source
PolyStrata's installer uses, and `recipe.py run` adds that folder to `PATH`. You do not need the CUDA Toolkit to
*run* the engine, only to build it.

## Linux (untested)

The same patch and flags should work with GCC and CUDA 13.0; CMake builds the AVX-VNNI kernels when the
compiler accepts `-mavxvnni` (GCC 11+). We have **not** built or run it on Linux yet: reports welcome.

```bash
git clone https://github.com/simplexai-labs/PolyStrata.git && cd PolyStrata
git checkout d7b01bbf337f03a2e5c20bdeffaea25ace897a28
git apply ../qwen4-35b-on-8gb/patches/polystrata-rtx5050.patch
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build build --target strata-poly -j"$(nproc)"
mkdir -p ../qwen4-35b-on-8gb/engines/strata-poly-rtx5050
cp build/strata-poly ../qwen4-35b-on-8gb/engines/strata-poly-rtx5050/
```

## Other NVIDIA GPUs

Change `CMAKE_CUDA_ARCHITECTURES`: `120` RTX 50-series, `89` RTX 40-series, `86` RTX 30-series. You can pass several,
for example `"86;89;120"`. Cards with less than 8 GB of VRAM are not expected to work with these configs.

## Engine switches added by the patch

All are environment variables read at startup. `1` = on, `0` = off. (The AVX-VNNI kernels have no switch: they
are picked by CPU detection.)

| Variable | Default | What it controls |
|---|---|---|
| `STRATA_TREE_MTP` | 1 | top-2 tree drafting for the MTP head |
| `STRATA_MTP_WINDOW` | 4 | MTP draft length (2 to 8) |
| `STRATA_TREE_DRAFT` | 1 | tree drafting for DFlash2 (only with a DFlash2 drafter) |
| `STRATA_POOL_LOOKAHEAD2` | 1 | 2-layer SSD lookahead (T=1) |
| `STRATA_LOOP_PIN` | 1 | Loop-Epoch Pinning (T=3) |
| `STRATA_CROSS_PASS_PREFETCH` | 1 in the patch, **0 in `recipe.py`** | experimental, not validated |

Upstream also has `STRATA_FREEZE_EXPERTS=1` (no dynamic swaps; with `--window 1` it makes runs bit-repeatable for
testing).

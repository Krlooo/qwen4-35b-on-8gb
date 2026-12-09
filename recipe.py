#!/usr/bin/env python3
"""qwen4-35b-on-8gb: set up, run and benchmark Qwen4-35B-A3B on an 8 GB laptop GPU.

    python recipe.py setup  [--profile quality|fast|max-speed|easy|all] [--build-mtp]
    python recipe.py run    [--profile ...] [--host 127.0.0.1] [--port 8080]
    python recipe.py bench  [--profile ...] [--runs 3] [--max-new 128]

Standard library only. Works on Windows and Linux (x86-64, NVIDIA GPU).
"""
import argparse
import ctypes
import json
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IS_WIN = os.name == "nt"
PLAT = "windows" if IS_WIN else "linux"
EXE = ".exe" if IS_WIN else ""

# This repo's GitHub release: patched engine build (Windows) and the MTP-1207 GGUF.
RECIPE_REPO = "Krlooo/qwen4-35b-on-8gb"
RECIPE_TAG = "v0.1.0"
RECIPE_RELEASE = f"https://github.com/{RECIPE_REPO}/releases/download/{RECIPE_TAG}"

HF = "https://huggingface.co"
# Hugging Face revisions pinned when the recipe was tested (2026-12-09).
REV = {
    "ad": "95e7771c7eddf10c46201b6f425bf03d353b175c",       # AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
    "ud": "a12118c9f9bdc8eb20f02122acd881a3762b2abe",       # SC117/Qwen4-35B-A3B-abliterated-UD-GGUF
    "mmproj": "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c",   # unsloth/Qwen4-35B-A3B-GGUF
    "loop": "4799cbc439b405d1bed9a0762da4fbe05c8da6c2",     # 0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B
    "lora": "ae51b31112e4eb683e09bea57301e7ea4116f939",     # AtomicChat/Qwen4-35B-A3B-Pi-LoRA
    "dflash2": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",  # RadixArk/Qwen4-35B-A3B-Dflash2
}

GH_LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b13019"
GH_POLY = "https://github.com/simplexai-labs/PolyStrata/releases/download/v0.2.20-poly.12"
GH_STRATA = "https://github.com/Niko1221/Strata/releases/download/v0.2.28"
PYPI_CUBLAS = "https://files.pythonhosted.org/packages"

# Archives: (url, saved as, bytes) per platform. Extracted into ENGINE_DIRS.
ARCHIVES = {
    "llama": {
        "windows": [(f"{GH_LLAMA}/llama-b13019-bin-win-cuda-12.4-x64.zip", "llama.zip", 375832832),
                    (f"{GH_LLAMA}/cudart-llama-bin-win-cuda-12.4-x64.zip", "llama-cudart.zip", 391443627)],
        "linux": [(f"{GH_LLAMA}/llama-b13019-bin-ubuntu-cuda-12.8-x64.tar.gz", "llama.tar.gz", 229945710),
                  (f"{GH_LLAMA}/cudart-llama-b13019-bin-ubuntu-cuda-12.8-x64.tar.gz", "llama-cudart.tar.gz", 594379584)],
    },
    "strata-server": {
        "windows": [(f"{GH_STRATA}/strata-control-0.1.75.0-windows-x86_64.zip", "strata-control.zip", 63507393)],
        "linux": [(f"{GH_STRATA}/strata-control-0.1.75.0-linux-x86_64.tar.gz", "strata-control.tar.gz", 96526237)],
    },
    "poly12": {
        "windows": [(f"{GH_POLY}/strata-poly-windows-x64-7c16e2d38bef8f3b.zip", "polystrata-poly12.zip", 91904813)],
        "linux": [(f"{GH_POLY}/strata-poly-linux-x64-cuda13-7c16e2d38bef8f3b.tar.gz", "polystrata-poly12.tar.gz", 92154259)],
    },
    "poly-rtx5050": {
        "windows": [(f"{RECIPE_RELEASE}/strata-poly-rtx5050-windows-x64.zip", "strata-poly-rtx5050.zip", 43628523)],
        "linux": [],  # no prebuilt Linux binary yet: build it from source (docs/BUILD.md)
    },
    # PolyStrata binaries import cuBLAS 13 but do not ship it. Same source as PolyStrata's own installer:
    # NVIDIA's official wheel on PyPI (only the two libraries are extracted, no pip needed).
    "cuda-libs": {
        "windows": [(f"{PYPI_CUBLAS}/f3/91/bda39230b7a4c102bb724c21b50823efc63544490a885fea0b604911c0ab/"
                     "nvidia_cublas-13.0.2.14-py3-none-win_amd64.whl", "nvidia_cublas-13.0.2.14-win_amd64.whl", 401887280)],
        "linux": [(f"{PYPI_CUBLAS}/28/d4/30e630055d8e0f7058cc0d39e562c965d692f4735537d3f02f45d579a280/"
                   "nvidia_cublas-13.0.2.14-py3-none-manylinux_2_27_x86_64.whl", "nvidia_cublas-13.0.2.14-manylinux_x86_64.whl", 420882912)],
    },
}
CUDA_LIBS = ["cublas64_13.dll", "cublasLt64_13.dll"] if IS_WIN else ["libcublas.so.13", "libcublasLt.so.13"]
ENGINE_DIRS = {  # directory and the file that marks a finished install
    "llama": ("engines/llama", "llama-server" + EXE),
    "strata-server": ("engines/strata", "serve/server.py"),
    "poly12": ("engines/polystrata-poly12", "strata-poly" + EXE),
    "poly-rtx5050": ("engines/strata-poly-rtx5050", "strata-poly" + EXE),
    "cuda-libs": ("engines/cuda", CUDA_LIBS[1]),
}

# Model files: (url, path under ROOT, bytes; 0 = unknown).
MODELS = {
    "ad": [(f"{HF}/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/{REV['ad']}/recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf",
            "models/AD-Q4_K_M/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf", 38576714432)],
    "ud": [(f"{HF}/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/{REV['ud']}/UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf",
            "models/UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf", 20516282464),
           (f"{HF}/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/{REV['ud']}/UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf",
            "models/UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf", 11520258240)],
    "mmproj": [(f"{HF}/unsloth/Qwen4-35B-A3B-GGUF/resolve/{REV['mmproj']}/mmproj-F16.gguf",
                "models/mmproj/mmproj-F16.gguf", 899283200)],
    "loop": [(f"{HF}/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B/resolve/{REV['loop']}/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors",
              "models/loop4hc-v30/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors", 34822816),
             (f"{HF}/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B/resolve/{REV['loop']}/loop4hc_v30_qwen4_35b_zero_lora_bf16.json",
              "models/loop4hc-v30/loop4hc_v30_qwen4_35b_zero_lora_bf16.json", 579)],
    "lora": [(f"{HF}/AtomicChat/Qwen4-35B-A3B-Pi-LoRA/resolve/{REV['lora']}/adapter_model.safetensors",
              "models/pi-lora/adapter_model.safetensors", 410152),
             (f"{HF}/AtomicChat/Qwen4-35B-A3B-Pi-LoRA/resolve/{REV['lora']}/adapter_config.json",
              "models/pi-lora/adapter_config.json", 1169)],
    "mtp": [(f"{RECIPE_RELEASE}/qwen4-mtp-1207-q4_0.gguf", "models/mtp-1207/qwen4-mtp-1207-q4_0.gguf", 512517088)],
    "dflash2": [(f"{HF}/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/{REV['dflash2']}/model.safetensors",
                 "models/dflash2-qwen4/model.safetensors", 790326352),
                (f"{HF}/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/{REV['dflash2']}/config.json",
                 "models/dflash2-qwen4/config.json", 2072)],
}

PROFILES = {
    "quality":   {"engines": ["strata-server", "cuda-libs", "poly12", "poly-rtx5050"], "models": ["ad", "lora", "mtp", "mmproj", "loop"]},
    "fast":      {"engines": ["strata-server", "cuda-libs", "poly12", "poly-rtx5050"], "models": ["ad", "lora", "mtp", "mmproj"]},
    "max-speed": {"engines": ["strata-server", "cuda-libs", "poly12"], "models": ["ud", "dflash2", "mmproj"]},
    "easy":      {"engines": ["llama"], "models": ["ud"]},
}

# Our llama.cpp launch (measured 21.19 tok/s at 409,600 context on the reference machine).
LLAMA_ARGS = ["-c", "409600", "-np", "1", "-ngl", "99", "-cmoe", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0",
              "-lm", "mmap", "-lzm", "on", "-t", "10", "-tb", "10", "-b", "2048", "-ub", "512", "--jinja",
              "--alias", "qwen4-35b-a3b"]

# Benchmark prompt: the chat-templated 19-token prompt used for every number in docs/BENCHMARKS.md.
BENCH_TOKENS = "248045,872,198,7985,264,13027,729,311,1525,1128,17673,304,3580,248046,198,248045,77091,198,248068"

# Engine switches that are compiled in but not validated yet (see docs/OPTIMIZATIONS.md).
ENGINE_ENV = {"STRATA_CROSS_PASS_PREFETCH": "0"}


# --- small helpers --------------------------------------------------------------------------------
def say(msg):  print(f"\n==> {msg}", flush=True)
def ok(msg):   print(f"    [ok] {msg}", flush=True)
def warn(msg): print(f"    [!]  {msg}", flush=True)


def die(msg):
    print(f"\n[x] {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def gib(n):
    return f"{n / 2**30:.1f} GiB"


def memory():
    """(total, available) RAM in bytes."""
    if IS_WIN:
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = MS()
        ms.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return ms.ullTotalPhys, ms.ullAvailPhys
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        info[k] = int(v.split()[0]) * 1024
    return info["MemTotal"], info.get("MemAvailable", info["MemFree"])


def port_in_use(host, port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def find_file(base: Path, name: str):
    for p in base.rglob(Path(name).name):
        if p.as_posix().endswith(name):
            return p
    return None


# --- setup ----------------------------------------------------------------------------------------
def needed(profile, build_mtp):
    names = list(PROFILES) if profile == "all" else [profile]
    engines, models = [], []
    for n in names:
        engines += [e for e in PROFILES[n]["engines"] if e not in engines]
        models += [m for m in PROFILES[n]["models"] if m not in models]
    if build_mtp and "mtp" in models:
        models.remove("mtp")
    return engines, models


def check_machine(engines, models):
    say("Checking this machine")
    if platform.machine().lower() not in ("amd64", "x86_64"):
        die(f"Unsupported CPU architecture: {platform.machine()} (x86-64 only).")
    if not shutil.which("nvidia-smi"):
        die("nvidia-smi not found. Install the NVIDIA driver first.")
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    name, driver, vram = [x.strip() for x in out.splitlines()[0].split(",")]
    ok(f"GPU: {name}, {vram} MiB, driver {driver}")
    if int(vram) < 7900:
        warn("Less than 8 GB of VRAM: these configs are tuned for 8 GB and may not load.")
    if "poly12" in engines and int(driver.split(".")[0]) < 580:
        warn(f"PolyStrata targets CUDA 13.0. Driver {driver} is too old (573.x crashed in our tests); "
             "install a current driver (tested: 621.47 on Windows).")
    total, _ = memory()
    (ok if total >= 31 * 2**30 else warn)(f"RAM: {gib(total)}" + ("" if total >= 31 * 2**30 else " (recipe assumes 32 GB)"))

    todo = sum(size for m in models for _, rel, size in MODELS[m] if not (ROOT / rel).exists())
    todo += sum(size for e in engines for _, _, size in ARCHIVES[e][PLAT] if not (ROOT / ENGINE_DIRS[e][0]).exists())
    free = shutil.disk_usage(ROOT).free
    if free < todo + 2 * 2**30:
        die(f"Not enough free disk: {gib(free)} free, about {gib(todo + 2 * 2**30)} needed. "
            "Use an NVMe SSD: experts are streamed from it.")
    ok(f"Disk: {gib(free)} free, about {gib(todo)} to download")


def download(url, dest: Path, size: int):
    if dest.exists() and (size == 0 or dest.stat().st_size == size):
        ok(f"{dest.relative_to(ROOT).as_posix()} (already here)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"    downloading {dest.relative_to(ROOT).as_posix()}", flush=True)
    if shutil.which("curl"):
        r = subprocess.run(["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", str(part), url])
        if r.returncode != 0:
            die(f"Download failed (curl exit {r.returncode}): {url}\n    Run setup again to resume.")
    else:
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "qwen4-35b-on-8gb"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(part, "ab" if resp.status == 206 else "wb") as f:
            shutil.copyfileobj(resp, f, 8 * 2**20)
    if size and part.stat().st_size != size:
        die(f"Size mismatch for {dest.name}: got {part.stat().st_size}, expected {size}. Delete {part} and retry.")
    part.replace(dest)
    ok(dest.relative_to(ROOT).as_posix())


def extract(archive: Path, into: Path):
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(into)
    else:
        with tarfile.open(archive) as t:
            if hasattr(tarfile, "data_filter"):
                t.extractall(into, filter="data")
            else:
                t.extractall(into)


def install_engine(engine):
    rel_dir, marker = ENGINE_DIRS[engine]
    target = ROOT / rel_dir
    if (target / marker).exists():
        ok(f"{rel_dir} (ready)")
        return
    archives = ARCHIVES[engine][PLAT]
    if not archives:
        die(f"No prebuilt {engine} for {PLAT}. Build it with docs/BUILD.md and copy strata-poly{EXE} into {rel_dir}/.")
    if any(RECIPE_REPO.startswith("OWNER/") and RECIPE_RELEASE in a[0] for a in archives):
        die(f"This copy has no release configured for {engine}. Build it with docs/BUILD.md and copy "
            f"strata-poly{EXE} into {rel_dir}/, then run setup again.")
    for url, name, size in archives:
        download(url, ROOT / "downloads" / name, size)
    if engine == "cuda-libs":
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ROOT / "downloads" / archives[0][1]) as whl:
            for member in whl.namelist():
                if Path(member).name in CUDA_LIBS or member.endswith("licenses/License.txt"):
                    out = target / ("NVIDIA-cuBLAS-License.txt" if member.endswith("License.txt") else Path(member).name)
                    with whl.open(member) as src_f, open(out, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f, 8 * 2**20)
        if not all((target / lib).exists() for lib in CUDA_LIBS):
            die("cuBLAS libraries not found inside the NVIDIA wheel.")
        (ROOT / "downloads" / archives[0][1]).unlink()
        ok(f"{rel_dir} installed (cuBLAS 13.0.2)")
        return
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp = Path(tmp)
        for _, name, _ in archives:
            extract(ROOT / "downloads" / name, tmp)
        found = find_file(tmp, marker)
        if not found:
            die(f"{marker} not found inside the {engine} archive.")
        src = found.parent
        for _ in Path(marker).parts[:-1]:
            src = src.parent
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, target)
        if engine == "llama":  # the CUDA runtime archive may extract outside the binaries' folder
            for lib in tmp.rglob("*.dll" if IS_WIN else "*.so*"):
                if lib.is_file() and not (target / lib.name).exists():
                    shutil.copy2(lib, target / lib.name)
    if not IS_WIN:
        for f in target.rglob("*"):
            if f.is_file() and (f.suffix == "" or f.name.startswith("llama-")):
                f.chmod(f.stat().st_mode | 0o111)
    for _, name, _ in archives:  # installed: the archive is no longer needed
        (ROOT / "downloads" / name).unlink()
    ok(f"{rel_dir} installed")


def patch_strata_server():
    """strata-poly reads pictures through strata-vision; the server must not pass it --vision."""
    server = ROOT / "engines/strata/serve/server.py"
    text = server.read_text(encoding="utf-8")
    old = 'if isinstance(cfg.get("vision"), dict) and "--vision" not in args:'
    new = ('if isinstance(cfg.get("vision"), dict) and "--vision" not in args and '
           '"strata-poly" not in str(exe or cfg.get("exe") or "").lower():')
    if new in text:
        ok("server.py already patched")
    elif old in text:
        server.write_text(text.replace(old, new), encoding="utf-8", newline="")
        ok("server.py patched (strata-poly gets no --vision flag)")
    else:
        warn("server.py: expected line not found; vision patch skipped (different Strata version?)")


def build_mtp():
    say("Building MTP-1207 from the official Qwen weights")
    q4 = ROOT / "models/mtp-1207/qwen4-mtp-1207-q4_0.gguf"
    if q4.exists():
        ok("qwen4-mtp-1207-q4_0.gguf (already here)")
        return
    try:
        import numpy  # noqa: F401
    except ImportError:
        die("numpy is required for --build-mtp: python -m pip install numpy")
    q8 = q4.with_name("qwen4-mtp-1207-q8_0.gguf")
    for cmd in ([sys.executable, str(ROOT / "tools/build_mtp_1207_gguf.py"), "--out", str(q8)],
                [sys.executable, str(ROOT / "tools/q8_to_q4_mtp.py"), "--src", str(q8), "--dst", str(q4)]):
        if subprocess.run(cmd).returncode != 0:
            die("MTP build failed")
    ok("qwen4-mtp-1207-q4_0.gguf built")


def render_configs():
    say("Writing launch configs")
    runtime = ROOT / "runtime"
    runtime.mkdir(exist_ok=True)
    prof = runtime / "qwen4-experts.prof"
    if not prof.exists():
        shutil.copy(ROOT / "profiles/qwen4-experts.prof", prof)

    def fill(v):
        if isinstance(v, str) and "{{" in v:
            v = v.replace("{{ROOT}}", ROOT.as_posix()).replace("{{EXE}}", EXE)
            return str(Path(v))
        if isinstance(v, list):
            return [fill(x) for x in v]
        if isinstance(v, dict):
            return {k: fill(x) for k, x in v.items()}
        return v

    for tpl in sorted((ROOT / "configs").glob("*.template.json")):
        cfg = fill(json.loads(tpl.read_text(encoding="utf-8")))
        (runtime / tpl.name.replace(".template", "")).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    ok("runtime/*.json")


def cmd_setup(a):
    engines, models = needed(a.profile, a.build_mtp)
    print(f"qwen4-35b-on-8gb setup on {PLAT}, profile '{a.profile}'")
    if not a.skip_checks:
        check_machine(engines, models)
    say("Engines")
    for e in engines:
        install_engine(e)
    if "strata-server" in engines:
        patch_strata_server()
    say("Models (resumable: if anything stops, run setup again)")
    for m in models:
        if m == "mtp" and RECIPE_REPO.startswith("OWNER/") and not (ROOT / MODELS["mtp"][0][1]).exists():
            die("This copy has no release for the MTP-1207 GGUF. Run: python recipe.py setup --build-mtp")
        for url, rel, size in MODELS[m]:
            download(url, ROOT / rel, size)
    if a.build_mtp and any("mtp" in PROFILES[p]["models"] for p in (PROFILES if a.profile == "all" else [a.profile])):
        build_mtp()
    render_configs()
    first = "quality" if a.profile == "all" else a.profile
    print(f"\nDone. Start the server with:\n    python recipe.py run --profile {first}\n")


# --- run ------------------------------------------------------------------------------------------
def strata_python():
    base = ROOT / "engines/strata"
    for rel in ("python/python.exe", "python/bin/python3", "python/bin/python"):
        if (base / rel).exists():
            return base / rel
    die("Bundled Python not found in engines/strata. Run setup first.")


def engine_env():
    env = dict(os.environ)
    env.update({"PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"})
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    for k, v in ENGINE_ENV.items():
        env.setdefault(k, v)
    cuda = str(ROOT / "engines/cuda")  # cuBLAS 13 for PolyStrata, ahead of any system CUDA
    if IS_WIN:
        env["PATH"] = os.pathsep.join([cuda, env.get("PATH", "")])
    else:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [cuda, str(ROOT / "engines/llama"), env.get("LD_LIBRARY_PATH")]))
    return env


def cmd_run(a):
    if port_in_use(a.host, a.port):
        die(f"Port {a.port} is already in use. Stop the other server or pass --port.")
    if a.profile == "easy":
        exe = ROOT / ENGINE_DIRS["llama"][0] / ("llama-server" + EXE)
        model = ROOT / MODELS["ud"][0][1]
        if not exe.exists() or not model.exists():
            die("llama.cpp or the model is missing. Run: python recipe.py setup --profile easy")
        cmd = [str(exe), "-m", str(model), *LLAMA_ARGS, "--host", a.host, "--port", str(a.port)]
        cwd = exe.parent
    else:
        cfg = ROOT / "runtime" / f"{a.profile}.json"
        exe = Path(json.loads(cfg.read_text(encoding="utf-8"))["exe"]) if cfg.exists() else None
        if not exe or not exe.exists():
            die(f"Profile '{a.profile}' is not set up. Run: python recipe.py setup --profile {a.profile}")
        cmd = [str(strata_python()), "-m", "serve.server", "--engine", "strata", "--config", str(cfg),
               "--host", a.host, "--port", str(a.port)]
        cwd = ROOT / "engines/strata"
    print(f"Starting profile '{a.profile}' on http://{a.host}:{a.port}/v1  (model id: qwen4-35b-a3b)\n"
          "First load takes a while: the model is memory-mapped and experts are profiled. Ctrl+C to stop.\n", flush=True)
    try:
        sys.exit(subprocess.run(cmd, cwd=cwd, env=engine_env()).returncode)
    except KeyboardInterrupt:
        pass
    except OSError as e:
        die(f"Could not start {cmd[0]}: {e}\n    Re-run setup; on Windows also check Smart App Control "
            "(see docs/TROUBLESHOOTING.md).")


# --- bench ----------------------------------------------------------------------------------------
def cmd_bench(a):
    if a.profile == "easy":
        exe = ROOT / ENGINE_DIRS["llama"][0] / ("llama-bench" + EXE)
        print(f"For llama.cpp use its own tool:\n    {exe} -m {ROOT / MODELS['ud'][0][1]} -ngl 99 -cmoe -fa 1 -t 10 -p 512 -n 128")
        return
    if port_in_use("127.0.0.1", 8080):
        die("A server is running on port 8080. Stop it first: benchmarks need all the RAM and VRAM.")
    cfg = json.loads((ROOT / "runtime" / f"{a.profile}.json").read_text(encoding="utf-8"))
    args, skip = [], 0
    for i, x in enumerate(cfg["args"]):  # same launch as the server, minus the serving-only flags
        if skip:
            skip -= 1
            continue
        if x == "--serve":
            continue
        if x in ("--conversation-cache-mib", "--prompt-batch", "--stage-next"):
            skip = 1
            continue
        args.append(x)
    cmd = [cfg["exe"], *args, "--tokens", BENCH_TOKENS, "--max-new", str(a.max_new)]
    log = ROOT / "runtime" / f"bench-{a.profile}-{time.strftime('%Y%m%d-%H%M%S')}.log"
    speeds = []
    print(f"Benchmark '{a.profile}': {a.runs} runs x {a.max_new} new tokens, 19-token prompt\nlog: {log}\n")
    with open(log, "w", encoding="utf-8") as f:
        f.write(" ".join(cmd) + "\n")
        for r in range(1, a.runs + 1):
            _, avail = memory()
            try:
                res = subprocess.run(cmd, cwd=cfg["cwd"], env=engine_env(), capture_output=True, text=True,
                                     encoding="utf-8", errors="replace")
            except OSError as e:
                die(f"Could not start {cmd[0]}: {e}")
            out = res.stdout + res.stderr
            f.write(f"\n--- run {r} (free RAM before: {gib(avail)}, exit {res.returncode})\n{out}")
            found = re.findall(r"([\d.]+)\s*tok/s", out)
            tps = float(found[-1]) if found else None
            if tps:
                speeds.append(tps)
            print(f"  run {r}: {tps if tps else '?'} tok/s   (free RAM before: {gib(avail)}, exit {res.returncode})")
    if speeds:
        print(f"\nmedian {statistics.median(speeds):.2f} tok/s  (min {min(speeds):.2f}, max {max(speeds):.2f})")
    else:
        print("\nNo tok/s figure found in the engine output; see the log.")
    print("Please share your numbers: open an issue with your GPU, CPU, RAM, SSD and this log.")


def main():
    if not IS_WIN and sys.platform != "linux":
        die("Only Windows and Linux are supported.")
    p = argparse.ArgumentParser(description="Qwen4-35B-A3B on an 8 GB laptop GPU")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup", help="check the machine, download and configure")
    s.add_argument("--profile", choices=[*PROFILES, "all"], default="quality")
    s.add_argument("--build-mtp", action="store_true", help="build the MTP-1207 head from the Qwen weights (needs numpy)")
    s.add_argument("--skip-checks", action="store_true")
    r = sub.add_parser("run", help="start the OpenAI-compatible server")
    r.add_argument("--profile", choices=list(PROFILES), default="quality")
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, default=8080)
    b = sub.add_parser("bench", help="reproducible decode benchmark (server must be stopped)")
    b.add_argument("--profile", choices=list(PROFILES), default="quality")
    b.add_argument("--runs", type=int, default=3)
    b.add_argument("--max-new", type=int, default=128)
    a = p.parse_args()
    {"setup": cmd_setup, "run": cmd_run, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()

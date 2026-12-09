"""Build the Qwen4-35B-A3B MTP head (commit "Update MTP weights (1207)") as a GGUF for strata-poly.

Downloads only the MTP tensors from the official Qwen/Qwen4-35B-A3B safetensors shards
(HTTP range reads, ~1.7 GB), maps them to llama.cpp/strata tensor names (blk.40.*),
and writes them with Q8_0 matrices. Run q8_to_q4_mtp.py afterwards for the Q4_0 variant
used by the recipe.

Usage: python build_mtp_1207_gguf.py --out models/mtp-1207/qwen4-mtp-1207-q8_0.gguf
"""
import argparse
import json
import os
import struct
import sys
import urllib.request
import numpy as np

OUT_PATH = None  # set from --out
# Pinned to the "Update MTP weights (1207)" commit (2026-12-08) so the recipe is reproducible.
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
BASE_URL = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REVISION}/"
SHARDS = [
    "model-00031-of-00033.safetensors",
    "model-00032-of-00033.safetensors",
    "model-00033-of-00033.safetensors",
]

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

def http_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "qwen4-35b-on-8gb/1.0"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    if len(data) != (end - start + 1):
        raise RuntimeError(f"Short range read: got {len(data)}, expected {end - start + 1}")
    return data

def bf16_bytes_to_f32(raw: bytes, shape) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    return f32.reshape(shape)

def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    # round-to-nearest-even to bf16
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    u16 = ((u32 + rounding) >> 16).astype(np.uint16)
    return u16.tobytes()

def quantize_q8_0(arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    assert a.shape[-1] % 32 == 0, f"Last dim {a.shape[-1]} not divisible by 32"
    blocks = a.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = amax / 127.0
    inv_d = np.where(d > 0, 1.0 / d, 0.0).astype(np.float32)
    q = np.clip(np.round(blocks * inv_d[:, None]), -127, 127).astype(np.int8)
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    q_u8 = q.view(np.uint8).reshape(-1, 32)
    out = np.concatenate([d_f16, q_u8], axis=1)
    return out.tobytes()

def fetch_all_mtp_tensors() -> dict:
    tensors = {}
    for fn in SHARDS:
        url = BASE_URL + fn
        hlen = struct.unpack("<Q", http_range(url, 0, 7))[0]
        hdr = json.loads(http_range(url, 8, 8 + hlen - 1).decode("utf-8"))
        base_off = 8 + hlen
        mtp_items = [(k, v) for k, v in hdr.items() if k != "__metadata__" and "mtp" in k.lower()]
        mtp_items.sort(key=lambda kv: kv[1]["data_offsets"][0])
        for k, v in mtp_items:
            o0, o1 = v["data_offsets"]
            sz = o1 - o0
            print(f"Downloading {k} ({sz / 1e6:.1f} MB)...", flush=True)
            # Download in 32 MB chunks for reliability
            chunks = []
            pos = o0
            while pos < o1:
                end = min(o1, pos + 32 * 1024 * 1024)
                chunks.append(http_range(url, base_off + pos, base_off + end - 1))
                pos = end
            raw = b"".join(chunks)
            tensors[k] = bf16_bytes_to_f32(raw, v["shape"])
    return tensors

def write_gguf(path: str, entries: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Minimal GGUF v3 header with 1 metadata KV (general.architecture = qwen4exp)
    kvs = [("general.architecture", "qwen4exp")]
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, len(entries), len(kvs))
    for k, v in kvs:
        kb, vb = k.encode("utf-8"), v.encode("utf-8")
        header += struct.pack("<Q", len(kb)) + kb
        header += struct.pack("<IQ", 8, len(vb)) + vb  # GGUF_TYPE_STRING = 8

    # Compute aligned tensor offsets
    offset = 0
    tensor_metas = []
    for name, dims_gguf, gtype, data in entries:
        nb = name.encode("utf-8")
        tensor_metas.append((nb, dims_gguf, gtype, offset, data))
        offset += len(data)
        pad = (32 - (offset % 32)) % 32
        offset += pad

    for nb, dims_gguf, gtype, off, _ in tensor_metas:
        header += struct.pack("<Q", len(nb)) + nb
        header += struct.pack("<I", len(dims_gguf))
        for d in dims_gguf:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", gtype, off)

    hdr_pad = (32 - (len(header) % 32)) % 32
    header += b"\x00" * hdr_pad

    with open(path, "wb") as f:
        f.write(header)
        for _, _, _, _, data in tensor_metas:
            f.write(data)
            pad = (32 - (len(data) % 32)) % 32
            if pad:
                f.write(b"\x00" * pad)

def main():
    global OUT_PATH
    ap = argparse.ArgumentParser(description="Build the Qwen4 MTP-1207 head as a Q8_0 GGUF")
    ap.add_argument("--out", required=True, help="output .gguf path")
    OUT_PATH = ap.parse_args().out
    t = fetch_all_mtp_tensors()
    entries = []

    def add_f32(name, arr, add_one=False):
        a = np.ascontiguousarray(arr + 1.0 if add_one else arr, dtype=np.float32)
        dims = tuple(reversed(a.shape))
        entries.append((name, dims, GGML_TYPE_F32, a.tobytes()))

    def add_bf16(name, arr):
        dims = tuple(reversed(arr.shape))
        entries.append((name, dims, GGML_TYPE_BF16, f32_to_bf16_bytes(arr)))

    def add_q8(name, arr):
        dims = tuple(reversed(arr.shape))
        entries.append((name, dims, GGML_TYPE_Q8_0, quantize_q8_0(arr)))

    # 1. Norms (+1.0 for Qwen4 GGUF convention)
    add_f32("blk.40.nextn.enorm.weight", t["mtp.pre_fc_norm_embedding.weight"], True)
    add_f32("blk.40.nextn.hnorm.weight", t["mtp.pre_fc_norm_hidden.weight"], True)
    add_f32("blk.40.nextn.hc_head_norm.weight", t["mtp.hyper_connection_mixer.hc_norm.weight"], True)
    add_f32("blk.40.hc_attn_norm.weight", t["mtp.layers.0.attn_hyper_connection.hc_norm.weight"], True)
    add_f32("blk.40.hc_ffn_norm.weight", t["mtp.layers.0.mlp_hyper_connection.hc_norm.weight"], True)
    add_f32("blk.40.attn_q_norm.weight", t["mtp.layers.0.self_attn.q_norm.weight"], True)
    add_f32("blk.40.attn_k_norm.weight", t["mtp.layers.0.self_attn.k_norm.weight"], True)
    add_f32("blk.40.indexer.q_norm.weight", t["mtp.layers.0.self_attn.indexer.q_layernorm.weight"], True)
    add_f32("blk.40.indexer.k_norm.weight", t["mtp.layers.0.self_attn.indexer.k_layernorm.weight"], True)

    # 2. MTP input & HC head projections (Q8_0)
    eh_proj = np.concatenate([t["mtp.fc_embedding.weight"], t["mtp.fc_hidden.weight"]], axis=1)
    add_q8("blk.40.nextn.eh_proj.weight", eh_proj)
    add_q8("blk.40.nextn.hc_head_down.weight", t["mtp.hyper_connection_mixer.input_mix_weight_down.weight"])
    add_q8("blk.40.nextn.hc_head_up.weight", t["mtp.hyper_connection_mixer.input_mix_weight_up.weight"])

    # 3. HC attn & ffn (Q8_0, fused down_inject)
    hc_attn_di = np.concatenate([
        t["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"],
        t["mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"],
    ], axis=0)
    add_q8("blk.40.hc_attn_down_inject.weight", hc_attn_di)
    add_q8("blk.40.hc_attn_up.weight", t["mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"])

    hc_ffn_di = np.concatenate([
        t["mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"],
        t["mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"],
    ], axis=0)
    add_q8("blk.40.hc_ffn_down_inject.weight", hc_ffn_di)
    add_q8("blk.40.hc_ffn_up.weight", t["mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"])

    # 4. Attention + QSA indexer
    add_q8("blk.40.attn_q.weight", t["mtp.layers.0.self_attn.q_proj.weight"])
    add_q8("blk.40.attn_k.weight", t["mtp.layers.0.self_attn.k_proj.weight"])
    add_q8("blk.40.attn_v.weight", t["mtp.layers.0.self_attn.v_proj.weight"])
    add_q8("blk.40.attn_output.weight", t["mtp.layers.0.self_attn.o_proj.weight"])
    idx_qk = t["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"]
    add_bf16("blk.40.indexer.q_proj.weight", idx_qk[:512, :])
    add_bf16("blk.40.indexer.k_proj.weight", idx_qk[512:, :])

    # 5. MoE router + shared expert + routed experts
    add_f32("blk.40.ffn_gate_inp.weight", t["mtp.layers.0.mlp.gate.weight"], False)
    add_f32("blk.40.ffn_gate_inp_shexp.weight", t["mtp.layers.0.mlp.shared_expert_gate.weight"].reshape(-1), False)
    add_q8("blk.40.ffn_gate_shexp.weight", t["mtp.layers.0.mlp.shared_expert.gate_proj.weight"])
    add_q8("blk.40.ffn_up_shexp.weight", t["mtp.layers.0.mlp.shared_expert.up_proj.weight"])
    add_q8("blk.40.ffn_down_shexp.weight", t["mtp.layers.0.mlp.shared_expert.down_proj.weight"])

    gu = t["mtp.layers.0.mlp.experts.gate_up_proj"]  # [256, 1024, 2048]
    print("Quantizing 256 routed MTP experts to Q8_0...", flush=True)
    add_q8("blk.40.ffn_gate_exps.weight", gu[:, :512, :])
    add_q8("blk.40.ffn_up_exps.weight", gu[:, 512:, :])
    add_q8("blk.40.ffn_down_exps.weight", t["mtp.layers.0.mlp.experts.down_proj"])

    print(f"Writing {len(entries)} tensors to {OUT_PATH}...", flush=True)
    write_gguf(OUT_PATH, entries)
    print(f"DONE! Size: {os.path.getsize(OUT_PATH) / 1e6:.1f} MB", flush=True)

if __name__ == "__main__":
    main()

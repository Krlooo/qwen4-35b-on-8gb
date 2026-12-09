"""Requantize the 256 routed experts of the MTP-1207 GGUF from Q8_0 to Q4_0 (GGML reference rounding).

Everything else (norms, attention, router, shared expert) stays as built. The Q4_0 file is
~490 MB instead of ~870 MB and gave higher decode speed on an 8 GB card in our tests.

Usage: python q8_to_q4_mtp.py --src qwen4-mtp-1207-q8_0.gguf --dst qwen4-mtp-1207-q4_0.gguf
"""
import argparse
import os
import struct
import numpy as np

SRC = DST = None  # set from --src / --dst

GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
EXPERT_NAMES = {
    "blk.40.ffn_gate_exps.weight",
    "blk.40.ffn_up_exps.weight",
    "blk.40.ffn_down_exps.weight",
}

def q8_to_q4_0(raw: bytes) -> bytes:
    # Q8_0 block = 34 bytes (2B f16 scale + 32B int8)
    # Q4_0 block = 18 bytes (2B f16 scale + 16B packed nibbles: lo=0..15, hi=16..31, offset +8)
    n_blocks = len(raw) // 34
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    d8 = arr[:, :2].copy().view(np.float16).astype(np.float32)  # [N, 1]
    q8 = arr[:, 2:].view(np.int8).astype(np.float32)            # [N, 32]
    vals = q8 * d8

    # Exact GGML Q4_0 quantization (max signed value determines d = max_v / -8.0)
    idx = np.argmax(np.abs(vals), axis=1)
    max_v = vals[np.arange(n_blocks), idx]
    d4 = max_v / -8.0
    id4 = np.where(d4 != 0.0, 1.0 / d4, 0.0).astype(np.float32)

    q = np.floor(vals * id4[:, None] + 8.5).astype(np.int32)
    q = np.clip(q, 0, 15).astype(np.uint8)
    lo = q[:, :16]
    hi = q[:, 16:]
    packed = (lo | (hi << 4)).astype(np.uint8)
    d4_f16 = d4.astype(np.float16).view(np.uint8).reshape(n_blocks, 2)
    out = np.concatenate([d4_f16, packed], axis=1)
    return out.tobytes()

def main():
    global SRC, DST
    ap = argparse.ArgumentParser(description="Requantize the MTP routed experts Q8_0 -> Q4_0")
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    SRC, DST = a.src, a.dst
    with open(SRC, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF"
        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8")
        kvs = []
        for _ in range(nkv):
            k = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            assert vt == 8
            v = rstr()
            kvs.append((k, v))
        metas = []
        for _ in range(nt):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            typ, off = struct.unpack("<IQ", f.read(12))
            metas.append((name, dims, typ, off))
        base = (f.tell() + 31) & ~31
        f.seek(0, os.SEEK_END)
        fsize = f.tell()

        entries = []
        for i, (name, dims, typ, off) in enumerate(metas):
            ne = int(np.prod(dims))
            if typ == 0:
                nbytes = ne * 4
            elif typ == 30:
                nbytes = ne * 2
            elif typ == GGML_TYPE_Q8_0:
                nbytes = (ne // 32) * 34
            else:
                raise RuntimeError(f"Unexpected type {typ} for {name}")
            f.seek(base + off)
            raw = f.read(nbytes)
            if name in EXPERT_NAMES and typ == GGML_TYPE_Q8_0:
                print(f"Requantizing {name} Q8_0 -> Q4_0 ({nbytes/1e6:.1f} MB)...", flush=True)
                raw = q8_to_q4_0(raw)
                typ = GGML_TYPE_Q4_0
            entries.append((name, dims, typ, raw))

    # Write GGUF v3
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, len(entries), len(kvs))
    for k, v in kvs:
        kb, vb = k.encode("utf-8"), v.encode("utf-8")
        header += struct.pack("<Q", len(kb)) + kb
        header += struct.pack("<IQ", 8, len(vb)) + vb
    offset = 0
    tmetas = []
    for name, dims, typ, data in entries:
        nb = name.encode("utf-8")
        tmetas.append((nb, dims, typ, offset, data))
        offset += len(data)
        offset += (32 - (offset % 32)) % 32
    for nb, dims, typ, off, _ in tmetas:
        header += struct.pack("<Q", len(nb)) + nb
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", typ, off)
    header += b"\x00" * ((32 - (len(header) % 32)) % 32)
    with open(DST, "wb") as f:
        f.write(header)
        for _, _, _, _, data in tmetas:
            f.write(data)
            pad = (32 - (len(data) % 32)) % 32
            if pad:
                f.write(b"\x00" * pad)
    print(f"DONE: {DST} ({os.path.getsize(DST)/1e6:.1f} MB)", flush=True)

if __name__ == "__main__":
    main()

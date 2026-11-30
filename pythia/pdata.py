"""Pythia-deduped training data by exact position (2026-11-25). Sequence i of step t = bytes (t*1024+i)*4098 of the
concatenated preshuffled file (20 shards of 30e9 bytes + document-00020), 2049 uint16 tokens each. HTTP Range reads only."""
import numpy as np, subprocess, math
SEQ = 2049; SB = SEQ * 2; SH = 30_000_000_000; B = 1024
URL = "https://huggingface.co/datasets/EleutherAI/pile-deduped-pythia-preshuffled/resolve/main/document-{:05d}-of-00020.bin"
def _get(shard, a, b):
    out = subprocess.run(["curl", "-sfL", "--retry", "5", "-r", f"{a}-{b}", URL.format(shard)], capture_output=True, check=True).stdout
    assert len(out) == b - a + 1, (shard, a, b, len(out))
    return out
def read_bytes(off, n):
    buf = b""
    while n > 0:
        s, o = divmod(off, SH); k = min(n, SH - o)
        buf += _get(s, o, o + k - 1); off += k; n -= k
    return buf
def seqs(step, i0=0, n=B):
    """n consecutive sequences of the batch consumed at optimizer step `step` (0-based), as int64 array [n, 2049]"""
    raw = read_bytes((step * B + i0) * SB, n * SB)
    return np.frombuffer(raw, dtype=np.uint16).astype(np.int64).reshape(n, SEQ)

"""2026-11-25: does epoch 2 repeat epoch 1 in the same order? Keys = first 32 tokens of every sequence in steps 1000-1002.
If the order repeats, some step 98000+1000..99400+1000 starts (sequence 0) with one of those sequences."""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pdata import seqs
x = 1000
keys = {tuple(r[:32]): (x + i // 1024, i % 1024) for i, r in enumerate(seqs(x, 0, 3072))}
def first(st): return st, tuple(seqs(st, 0, 1)[0][:32])
with ThreadPoolExecutor(16) as ex:
    hits = [(st, keys[k]) for st, k in ex.map(first, range(98000 + x, 99400 + x)) if k in keys]
print("hits:", hits if hits else "none in steps %d-%d" % (98000 + x, 99400 + x))

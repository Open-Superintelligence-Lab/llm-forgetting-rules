"""Write the settings lines of one missing-run set from TASKS.md.

    python3 tools/make_set.py 1 > rounds/003-wd-new-widths/settings.jsonl
    python3 tools/make_set.py --list

Each set tests one thing the formula marked ★ claims. Model shapes per width are the ones the 375 frozen
runs use most; everything else is fixed at the table's usual values (batch 64, sequence 64, warmup 20,
cosine schedule to 0).
"""
import json
import sys

SHAPE = {64: (3, 2, 128), 128: (4, 4, 256), 256: (6, 4, 512), 384: (8, 6, 768), 512: (8, 8, 1024),
         768: (10, 12, 1536), 1024: (12, 16, 2048)}
WINDOW = {"A": (0.2, 0.45), "B": (0.45, 0.7), "C": (0.7, 0.9)}
PEAKS = (0.004, 0.008, 0.016)


def run(width, peak, wd=0.0, steps=1024, window="A", layers=None, heads=None, hidden=None):
    L, H, F = SHAPE[width]
    layers, heads, hidden = layers or L, heads or H, hidden or F
    lo, hi = WINDOW[window]
    tag = f"w{width}L{layers}_T{steps}_p{peak}_wd{wd}_{window}"
    st = {"model_family": "llm", "width": width, "layers": layers, "heads": heads, "hidden": hidden,
          "batch": 64, "seq": 64, "steps": steps, "tokens": 64 * 64 * steps, "sched": "cos", "peak": peak,
          "mlr": peak, "wd": wd, "min_lr_frac": 0.0, "warmup": 20, "window": window, "fwlo": lo, "fwhi": hi,
          "fmarg": 0, "gsplice": 0}
    return {"tag": tag, "settings": st}


SETS = {
    1: ("weight decay at widths 128 and 256 (18 runs)",
        [run(w, p, wd) for w in (128, 256) for wd in (0.1, 0.3, 1.0) for p in PEAKS]),
    2: ("small weight decay at width 64 (6 runs)",
        [run(64, p, wd) for wd in (0.01, 0.03) for p in PEAKS]),
    3: ("a third window, facts at 70% to 90% of the steps (9 runs)",
        [run(w, p, window="C") for w in (64, 128, 256) for p in PEAKS]),
    4: ("weight decay 0.3 at 512 and 2,048 steps, width 64 (6 runs)",
        [run(64, p, 0.3, steps=T) for T in (512, 2048) for p in PEAKS]),
    5: ("weight decay and the late window at widths 512 to 1,024 (5 runs)",
        [run(w, 0.008, 0.3) for w in (512, 768, 1024)] + [run(w, 0.008, window="B") for w in (768, 1024)]),
    6: ("depth apart from width: 512 wide with 3 layers, 128 wide with 12 layers (6 runs)",
        [run(512, p, layers=3) for p in PEAKS] + [run(128, p, layers=12) for p in PEAKS]),
}


def main(argv):
    if argv == ["--list"] or not argv:
        for k, (name, runs) in SETS.items():
            print(f"{k}  {name}")
        return
    for r in SETS[int(argv[0])][1]:
        print(json.dumps(r))


if __name__ == "__main__":
    main(sys.argv[1:])

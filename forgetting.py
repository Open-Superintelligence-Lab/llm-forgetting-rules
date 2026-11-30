"""Shared code: load the runs, hide what a formula may not read, rebuild a learning-rate schedule.

    from forgetting import rows, visible, target, lr_after
    R = rows()                         # the 375 frozen runs in data/llm.jsonl.gz
    R = rows("data/contributed/x.jsonl")   # any file in the same row format (CONTRIBUTING.md)

Target: kept[-1], the share of the planted fact bits still there at the last step.
A formula sees only the setting columns in SETTINGS (chosen before training).
"""
import glob
import gzip
import importlib.util
import json
import math
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "llm.jsonl.gz")
FLOOR = 0.0126   # RMSE between two runs with the same settings; a score below this is noise

# Columns known before training. Everything else (tag, kept, b0, C, rms_w, wnorm, ...) is hidden.
SETTINGS = {"model_family", "width", "layers", "heads", "hidden", "params", "nonemb_params", "batch", "seq",
            "steps", "tokens", "sched", "peak", "mlr", "wd", "min_lr_frac", "warmup", "decay", "momentum",
            "lr", "window", "fwlo", "fwhi", "fmarg", "gsplice"}

# Ways to split the runs for a held-out score. Score 1 (the leaderboard) uses "width".
HOLDOUTS = {
    "width": lambda r: r["width"],
    "layers": lambda r: r["layers"],
    "steps": lambda r: r["steps"],
    "peak": lambda r: r["peak"],
    "schedule": lambda r: r.get("sname", r["sched"]),
    "wd": lambda r: r["wd"],
    "window": lambda r: r["window"] if r["window"] != "const" else "A",
}


def read_jsonl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def rows(*paths):
    """Rows of the given files (default: the 375 frozen runs). Globs are expanded."""
    files = [f for p in (paths or [DATA]) for f in sorted(glob.glob(p))]
    out = []
    for f in files:
        for r in read_jsonl(f):
            r.setdefault("model_family", "llm")
            out.append(r)
    return out


def visible(r):
    return {k: v for k, v in r.items() if k in SETTINGS}


def target(r):
    return r["kept"][-1]


def load_formula(path):
    spec = importlib.util.spec_from_file_location("formula_" + os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lr_at(s, steps, peak, warmup, sched, min_lr_frac, decay=0.5):
    """Learning rate at step s (0-based), the same rule as the training code that made the runs."""
    if s < warmup:
        return peak * (s + 1) / warmup
    if sched == "wsd":
        d0 = steps - int(round(decay * steps))
        return peak if s < d0 else peak * (1 - (1 - min_lr_frac) * (s - d0 + 1) / (steps - d0))
    if sched == "const":
        return peak
    if sched != "cos":
        raise ValueError(f"schedule {sched!r}: write the lr list by hand")
    p = (s - warmup) / max(1, steps - warmup)
    return peak * (min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p)))


def lr_after(st):
    """The `lr` column: learning rate at every step after the fact window, from step int(fwhi*steps) to the end.
    Matches the stored column of all 349 frozen runs with a cos, wsd or const schedule to 1e-6."""
    T = st["steps"]
    return [lr_at(s, T, st["peak"], st["warmup"], st["sched"], st["min_lr_frac"], st.get("decay", 0.5))
            for s in range(int(st["fwhi"] * T), T)]


def rmse(errs):
    errs = list(errs)
    return math.sqrt(sum(e * e for e in errs) / len(errs)) if errs else float("nan")

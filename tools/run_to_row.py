"""Turn the output of a training run into result rows in the format of data/llm.jsonl.gz.

    python3 tools/run_to_row.py <testbed>/experiments/runs/round.jsonl --author your-github-handle \
        > data/contributed/<handle>-<topic>.jsonl

Input: the jsonl file the training command in TASKS.md writes (one record per run, with
facts_eval.gstep.bits and facts_eval.bits_by_k; train it with gstep=1). Output: one row per run with the
settings, `lr` (learning rate at every step after the facts, rebuilt from the settings) and `kept`
(share of fact bits kept at every step after the facts):

    kept_i = 1 - (b_i - b0) / (C - b0)

b_i = mean fact bits at reading i, b0 = the reading at the window end, C = mean bits of facts seen 1, 2 or
4 times. The last value of `kept` is what the formulas predict.

Settings the training record does not hold are read from --set key=value (for example --set window=A).
Check the output: `lr` must have steps - int(fwhi * steps) values, and kept[-1] must be between -0.1 and 1.1.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forgetting import lr_after  # noqa: E402

# training-config name -> row column
CFG = {"d_model": "width", "n_layers": "layers", "n_heads": "heads", "dense_hidden": "hidden", "batch": "batch",
       "seq_len": "seq", "sched": "sched", "lr": "peak", "mlr": "mlr", "mwd": "wd", "min_lr_frac": "min_lr_frac",
       "warmup": "warmup", "decay": "decay", "fwlo": "fwlo", "fwhi": "fwhi"}


def to_row(rec, extra, author):
    cfg = rec.get("cfg_all") or rec.get("cfg") or {}
    row = {"tag": rec["tag"], "steps": rec.get("steps") or cfg.get("steps")}
    for k, col in CFG.items():
        if k in cfg:
            row[col] = cfg[k]
    row.update(extra)
    hi = row.get("fwhi", 0)
    row.setdefault("window", next((w for w, h in (("A", 0.45), ("B", 0.7), ("C", 0.9)) if abs(hi - h) < 1e-9), "other"))
    row.setdefault("fmarg", 0)
    row.setdefault("gsplice", 0)
    fe = rec["facts_eval"]
    b = [sum(x) / len(x) for x in fe["gstep"]["bits"]]
    k = fe["bits_by_k"]
    C = sum(k[i] for i in ("1", "2", "4")) / 3
    row["lr"] = lr_after(row)
    kept = [1 - (bi - b[0]) / (C - b[0]) for bi in b]
    if len(kept) == len(row["lr"]) + 1:
        kept = kept[1:]   # bits[0] is the window end itself
    row["kept"] = [round(v, 5) for v in kept]
    row["b0"], row["C"] = round(b[0], 5), round(C, 5)
    row["author"] = author
    for key in ("val_loss", "device", "train_seconds"):
        if key in rec:
            row[key] = rec[key]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--author", required=True, help="your GitHub handle")
    ap.add_argument("--set", nargs="*", default=[], help="extra columns, key=value")
    a = ap.parse_args()
    extra = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        extra[k] = v
    for line in open(a.runs):
        rec = json.loads(line)
        if "facts_eval" in rec and "gstep" in rec["facts_eval"]:
            print(json.dumps(to_row(rec, extra, a.author)))


if __name__ == "__main__":
    main()

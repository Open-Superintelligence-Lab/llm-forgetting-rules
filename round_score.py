"""Score a prediction round.

    python3 round_score.py rounds/002-forgetting
    python3 round_score.py rounds/003-my-round "data/contributed/<handle>-<topic>.jsonl"

Reads predictions.jsonl ({"tag", "settings", "pred": {formula: value}}) and the measured values, either from
results.jsonl in the round folder ({"tag", "actual"}) or from result rows (kept[-1] of each row whose tag is
in the round). Prints RMSE and mean bias (predicted - measured) per formula over the runs that have results.
"""
import glob
import json
import math
import os
import sys


def read(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def main(d, rows_glob=None):
    preds = {r["tag"]: r["pred"] for r in read(os.path.join(d, "predictions.jsonl"))}
    if rows_glob:
        actual = {r["tag"]: r["kept"][-1] for f in sorted(glob.glob(rows_glob)) for r in read(f)}
    else:
        actual = {r["tag"]: r["actual"] for r in read(os.path.join(d, "results.jsonl"))}
    tags = [t for t in preds if t in actual]
    print(f"{len(tags)} of {len(preds)} predicted runs have results")
    for t in tags:
        print(f"  {t:44s} measured {actual[t]:.4f}  " + "  ".join(f"{n} {v:.4f}" for n, v in sorted(preds[t].items())))
    for n in sorted({n for t in tags for n in preds[t]}):
        e = [preds[t][n] - actual[t] for t in tags if n in preds[t]]
        print(f"{n:12s} RMSE {math.sqrt(sum(x * x for x in e) / len(e)):.4f}  bias {sum(e) / len(e):+.4f}  n={len(e)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

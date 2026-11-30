"""Score a forgetting formula. Same rules for everyone.

    python3 score.py formulas/end_z2_wd.py                     # score 1: leave one model width out
    python3 score.py formulas/end_z2_wd.py --holdout wd        # another split: width layers steps peak schedule wd window
    python3 score.py formulas/end_z2_wd.py --test "data/contributed/*.jsonl"   # score 2: fit on the 375 runs, predict new runs
    python3 score.py formulas/my_idea.py --record --author your-github-handle  # add the result to scores.jsonl

A formula file defines:

    CONSTANTS = 10                       # how many numbers fit() learns from data
    def fit(rows, y): ... return params  # learn the constants from training rows and their targets
    def predict(params, row): ...        # one float: the share of facts kept at the end of the run

Score 1 (held-out): the runs are split into groups by model width (7 groups). Each group is left out in
turn: fit() sees the other six, predict() is scored on the left-out one. Score 1 is the mean of the seven
RMSEs, in units of the share kept (0.0411 = 4.11 percentage points). Lower is better.

Score 2 (new runs): fit() sees all 375 frozen runs, predict() is scored on rows that were not in the fit,
such as the runs a pull request adds. This is how new runs test a formula.

Rules: each extra constant must lower score 1 by at least 0.005 against every formula with fewer constants,
and a difference below FLOOR (0.0126) is measurement noise. fit() and predict() only see SETTINGS columns
(forgetting.py): the run name, the target and anything measured during the run are removed first.
"""
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)   # overflow in exp for bad trial constants; scores are unaffected
import argparse
import datetime
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forgetting import FLOOR, HOLDOUTS, ROOT, load_formula, rmse, rows, target, visible  # noqa: E402


def heldout(formula, R, key="width"):
    """Leave one group out at a time. Returns score, per-group RMSE, in-sample RMSE."""
    g = HOLDOUTS[key]
    data = [(visible(r), target(r), g(r)) for r in R]
    per = {}
    for grp in sorted({d[2] for d in data}, key=str):
        train = [d for d in data if d[2] != grp]
        p = formula.fit([d[0] for d in train], [d[1] for d in train])
        per[grp] = rmse(float(formula.predict(p, d[0])) - d[1] for d in data if d[2] == grp)
    p = formula.fit([d[0] for d in data], [d[1] for d in data])
    ins = rmse(float(formula.predict(p, d[0])) - d[1] for d in data)
    return sum(per.values()) / len(per), per, ins


def new_runs(formula, R, test):
    """Fit on R, predict each test row. Returns RMSE and a list of (tag, measured, predicted)."""
    p = formula.fit([visible(r) for r in R], [target(r) for r in R])
    out = [(t.get("tag", "?"), target(t), float(formula.predict(p, visible(t)))) for t in test]
    return rmse(b - a for _, a, b in out), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("formula")
    ap.add_argument("--holdout", default="width", choices=sorted(HOLDOUTS))
    ap.add_argument("--test", default=None, help="glob of row files to predict (score 2)")
    ap.add_argument("--record", action="store_true", help="append score 1 to scores.jsonl")
    ap.add_argument("--author", default="anonymous")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    f = load_formula(a.formula)
    R = rows()
    k = getattr(f, "CONSTANTS", None)
    print(f"formula   {a.formula}  constants={k}  ({len(R)} frozen runs)")
    if a.test:
        T = rows(a.test)
        if not T:
            raise SystemExit(f"no rows match {a.test}")
        err, out = new_runs(f, R, T)
        print(f"score 2   {err:.4f}  RMSE on {len(T)} new runs ({100 * err:.1f} points)")
        for tag, y, p in out:
            print(f"  {tag:48s} measured {y:.4f}  predicted {p:.4f}  error {p - y:+.4f}")
        return
    s, per, ins = heldout(f, R, a.holdout)
    print(f"score 1   {s:.4f}  mean held-out RMSE over {len(per)} groups by {a.holdout} ({100 * s:.2f} points; floor {FLOOR})")
    worst = max(per, key=per.get)
    print(f"worst     {per[worst]:.4f}  at {a.holdout}={worst}")
    print(f"in-sample {ins:.4f}  (not the score)")
    print("per group " + "  ".join(f"{g}:{v:.4f}" for g, v in per.items()))
    if a.record:
        if a.holdout != "width":
            raise SystemExit("--record keeps score 1 only (--holdout width)")
        rec = {"date": datetime.date.today().isoformat(), "name": a.name or os.path.basename(a.formula),
               "author": a.author, "formula": os.path.relpath(os.path.abspath(a.formula), ROOT),
               "sha": hashlib.sha256(open(a.formula, "rb").read()).hexdigest()[:12], "constants": k,
               "score": s, "worst": per[worst], "worst_group": str(worst), "in_sample": ins, "n_rows": len(R)}
        with open(os.path.join(ROOT, "scores.jsonl"), "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print("recorded  scores.jsonl  (rebuild the table: python3 leaderboard.py)")


if __name__ == "__main__":
    main()

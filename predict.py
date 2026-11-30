"""Write predictions before the runs exist (a prediction round).

    python3 predict.py rounds/003-my-round/settings.jsonl formulas/end_z2_wd.py formulas/end_z2.py \
        > rounds/003-my-round/predictions.jsonl

settings.jsonl has one line per planned run: {"tag": "...", "settings": {"width": 512, ...}}. If a
settings line has no "lr" list, it is built from steps, peak, warmup, sched, min_lr_frac, fwhi (and decay
for wsd) with forgetting.lr_after(). Each formula is fit on all 375 frozen runs, then predicts every planned
run. Commit predictions.jsonl BEFORE training; the commit time is the proof that the prediction came first.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forgetting import load_formula, lr_after, rows, target, visible  # noqa: E402


def main(settings, formulas):
    R = rows()
    X, y = [visible(r) for r in R], [target(r) for r in R]
    fitted = []
    for path in formulas:
        f = load_formula(path)
        fitted.append((os.path.basename(path)[:-3], f, f.fit(X, y)))
    for line in open(settings):
        if not line.strip():
            continue
        run = json.loads(line)
        st = dict(run["settings"])
        st.setdefault("lr", lr_after(st))
        pred = {name: round(float(f.predict(p, visible(st))), 6) for name, f, p in fitted}
        print(json.dumps({"tag": run["tag"], "settings": st, "pred": pred}))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2:])

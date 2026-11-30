"""Test A fit (2026-11-25). Retained excess R(c) for seen batch t at checkpoint c:
gap(c) = mean ctrl loss - mean seen loss; E(c) = gap(c) - gap(t-1000) (removes the batches' built-in difficulty gap);
R(c) = E(c)/E(t). Fit R = 1/(1+(r x)^q) with x = S (sum lr/peak since seen) or x = steps since seen;
leave-one-t-out: fit on the other t's, predict the held-out t."""
import json, math, numpy as np, sys
from scipy.optimize import least_squares
P, MN, W, N = 6e-4, 6e-5, 1430, 143000
def lr(it): return P * it / W if it < W else MN + (P - MN) / 2 * (1 + math.cos(math.pi * (it - W) / (N - W)))
CUM = np.concatenate([[0], np.cumsum([lr(i) / P for i in range(N)])])
def S(t, c): return CUM[c] - CUM[t]          # steps t..c-1 after the seen step t-1
rows = {r["step"]: r for r in map(json.loads, open(sys.argv[1] if len(sys.argv) > 1 else "lossA.jsonl"))}
T = [10000, 30000, 50000, 70000, 90000]
def gap(c, t): return np.mean(rows[c]["ctrl"][:256]) - np.mean(rows[c][f"seen_{t}"])
data = []                                     # (t, c, steps, S, R, E_t)
for t in T:
    if t - 1000 not in rows or t not in rows: continue
    g0 = gap(t - 1000, t); Et = gap(t, t) - g0
    for c in sorted(k for k in rows if k > t and f"seen_{t}" in rows[k]):
        data.append((t, c, c - t, S(t, c), (gap(c, t) - g0) / Et, Et))
D = np.array(data)
def f(p, x): return 1 / (1 + (np.exp(p[0]) * x) ** p[1])
def fit(x, y):
    return least_squares(lambda p: f(p, x) - y, [math.log(1 / np.median(x)), 1.0], bounds=([-30, 0.05], [30, 5])).x
out = {}
for name, col in [("S", 3), ("steps", 2)]:
    pred = np.full(len(D), np.nan)
    for t in set(D[:, 0]):
        m = D[:, 0] == t
        if (~m).sum() < 3: continue
        pred[m] = f(fit(D[~m, col], D[~m, 4]), D[m, col])
    ok = ~np.isnan(pred); y = D[ok, 4]
    r2 = 1 - np.sum((pred[ok] - y) ** 2) / np.sum((y - y.mean()) ** 2)
    last = [abs(pred[i] - D[i, 4]) for t in set(D[:, 0]) for i in [np.where(D[:, 0] == t)[0][-1]]]
    p = fit(D[:, col], D[:, 4])
    out[name] = dict(heldout_R2=round(r2, 3), mean_final_abs_err=round(float(np.nanmean(last)), 3), r=float(np.exp(p[0])), q=round(float(p[1]), 3))
print(json.dumps(out, indent=1))
for t in T:
    m = D[:, 0] == t
    if m.any(): print(int(t), "E_t=%.4f" % D[m, 5][0], " ".join("%dk:%.2f" % (c / 1000, R) for c, R in zip(D[m, 1], D[m, 4])))
json.dump(dict(fit=out, data=D.tolist()), open(sys.argv[2] if len(sys.argv) > 2 else "fitA_out.json", "w"))

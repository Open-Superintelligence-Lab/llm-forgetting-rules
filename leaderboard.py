"""Rebuild the leaderboard table in RESULTS.md from scores.jsonl.

    python3 leaderboard.py

Keeps the best score per formula file version (sha), sorted by score 1. A star marks the formula to beat:
the best score among formulas whose extra constants each lower score 1 by at least 0.005 against every
formula with fewer constants.
"""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
PER_CONSTANT = 0.005
START, END = "<!-- leaderboard:start -->", "<!-- leaderboard:end -->"


def to_beat(rows):
    ok = [r for r in rows if all(g["score"] - r["score"] >= PER_CONSTANT * (r["constants"] - g["constants"])
                                 for g in rows if g["constants"] < r["constants"])]
    return min(ok, key=lambda r: r["score"])


def table():
    best = {}
    for line in open(os.path.join(ROOT, "scores.jsonl")):
        if line.strip():
            r = json.loads(line)
            if r["sha"] not in best or r["score"] < best[r["sha"]]["score"]:
                best[r["sha"]] = r
    rows = sorted(best.values(), key=lambda r: r["score"])
    star = to_beat(rows)
    out = ["| # | Formula | Constants | Score 1 (points) | Worst width | In-sample | Author | Date |",
           "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        out.append(f"| {i} | {'★ ' if r is star else ''}[{r['name']}]({r['formula']}) | {r['constants']} | "
                   f"{r['score']:.4f} ({100 * r['score']:.1f}) | {r['worst']:.4f} ({r['worst_group']}) | "
                   f"{r['in_sample']:.4f} | {r['author']} | {r['date']} |")
    return "\n".join(out)


def main():
    path = os.path.join(ROOT, "RESULTS.md")
    text = open(path).read()
    a, b = text.index(START) + len(START), text.index(END)
    open(path, "w").write(text[:a] + "\n" + table() + "\n" + text[b:])
    print(table())


if __name__ == "__main__":
    main()

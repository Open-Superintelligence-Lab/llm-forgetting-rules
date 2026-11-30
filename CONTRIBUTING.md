# Contributing

Anyone can add a formula, add runs, or check a claim. Each contribution is one pull request.

## Steps

1. Fork this repo and clone your fork.
2. Pick a task in [TASKS.md](TASKS.md) (or its GitHub issue) and say in the issue that you are on it.
   Your own idea is fine too: open an issue first so others know.
3. Do the work and add the result files described below.
4. Open a pull request. Put the score lines that `score.py` or `round_score.py` printed in the description.

## A new formula

```bash
cp formulas/template.py formulas/my_idea.py      # edit CONSTANTS, fit(), predict()
python3 score.py formulas/my_idea.py             # score 1
python3 score.py formulas/my_idea.py --record --author your-github-handle --name "short name"
python3 leaderboard.py                           # rebuilds the table in RESULTS.md
```

Commit `formulas/my_idea.py`, the new line in `scores.jsonl` and `RESULTS.md`.

How it is scored: **score 1**, the mean RMSE over the 7 model widths when each width is left out of the fit,
in share of facts kept (0.0411 = 4.11 percentage points). Lower is better. Rules:

- `fit()` and `predict()` see only the setting columns in `forgetting.SETTINGS`. The run name, `kept` and
  anything measured during the run are removed before your code sees a row.
- Each constant beyond the formula you compare with must lower score 1 by at least 0.005. A formula with
  fewer constants that is within 0.005 of the best takes the star.
- Differences below 0.0126 (the error between two runs with the same settings) are noise.
- No new constants hidden in code: every number learned from the data counts in `CONSTANTS`.

We rerun `score.py` on your file. The pull request is merged if the score reproduces, whether or not it beats
the star. Report the other splits too if they matter for your idea:
`python3 score.py formulas/my_idea.py --holdout window` (also `wd`, `peak`, `steps`, `layers`, `schedule`).

## New runs

Runs are trained with the testbed at github.com/vukrosic/training-law-finder, commit 0f9dcba. The six
missing-run sets in [TASKS.md](TASKS.md) are ready to use:

```bash
mkdir rounds/003-yourhandle-set1
python3 tools/make_set.py 1 > rounds/003-yourhandle-set1/settings.jsonl
python3 predict.py rounds/003-yourhandle-set1/settings.jsonl formulas/end_z2_wd.py formulas/end_z2.py \
    > rounds/003-yourhandle-set1/predictions.jsonl
git add rounds/003-yourhandle-set1 && git commit -m "set 1 predictions before training" && git push
python3 tools/train_cmd.py rounds/003-yourhandle-set1/settings.jsonl   # run each line in the testbed folder
python3 tools/run_to_row.py <testbed>/experiments/runs/round.jsonl --author yourhandle \
    > data/contributed/yourhandle-set1.jsonl
python3 round_score.py rounds/003-yourhandle-set1 "data/contributed/yourhandle-set1.jsonl"
python3 score.py formulas/end_z2_wd.py --test "data/contributed/yourhandle-set1.jsonl"
```

Push the predictions **before** you train. The commit time is the proof that the prediction came first.
Runs without a prior prediction are still welcome; say so in the pull request.

How it is scored: **score 2**, the RMSE of the starred formula (fitted on the 375 frozen runs) on your new
runs. A large error is a result, not a failure: it shows where the formula breaks. Run setups the testbed
cannot make (other optimizers, repeated facts, real text) go in the same row format, with a `note` field that
says what differs.

### Row format

One JSON object per line in `data/contributed/<handle>-<topic>.jsonl`, the same columns as
`data/llm.jsonl.gz`:

```json
{"tag": "w128L4_T1024_p0.008_wd0.3_A", "author": "yourhandle",
 "model_family": "llm", "width": 128, "layers": 4, "heads": 4, "hidden": 256, "batch": 64, "seq": 64,
 "steps": 1024, "sched": "cos", "peak": 0.008, "mlr": 0.008, "wd": 0.3, "min_lr_frac": 0.0, "warmup": 20,
 "window": "A", "fwlo": 0.2, "fwhi": 0.45, "fmarg": 0, "gsplice": 0,
 "lr": [0.00477, 0.00476, "... one value per step from int(fwhi*steps) to steps-1"],
 "kept": [0.998, 0.991, "... share of fact bits kept at each reading; kept[-1] is the target"],
 "b0": 4.43, "C": 44.3}
```

`kept_i = 1 - (b_i - b0) / (C - b0)`: b_i is the mean fact bits at reading i, b0 the reading at the end of
the fact window, C the mean bits of facts seen 1, 2 or 4 times. `tools/run_to_row.py` writes all of this.
Check: `len(lr) == steps - int(fwhi * steps)`, and `kept[-1]` is between -0.1 and 1.1.

## Checks and bugs

If a number in the paper or this repo does not reproduce, open a bug issue with the command and its output.

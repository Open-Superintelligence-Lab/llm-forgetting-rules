# Tasks

Open questions about the forgetting formula, grouped by the hardware they need. Each task has a GitHub issue
with the same number. Say in the issue that you are on it, then follow [CONTRIBUTING.md](CONTRIBUTING.md).
"Points" are percentage points of facts kept. The formula to beat (★ in [RESULTS.md](RESULTS.md)) is
[formulas/end_z2_wd.py](formulas/end_z2_wd.py), score 1 = 0.0411.

## What is already checked

`python3 checks/next_steps_checks.py` prints all of this in a few seconds.

Held-out error in points, one group left out at a time:

| Held-out slice | Ten constants (end_z2) | Nine constants (no depth term) | Ten constants times the bound (end_z2_wd ★) |
|---|---|---|---|
| width | 4.41 | 4.42 | 4.11 |
| layers | 4.31 | 4.37 | 4.17 |
| steps | 5.15 | 5.06 | 5.70 |
| peak learning rate | 4.15 | 4.18 | 3.69 |
| schedule | 2.76 | 2.76 | 2.81 |
| weight decay | 12.12 | 11.97 | 12.90 |
| window position | 8.46 | 8.19 | 8.98 |

| Group held out | Runs | end_z2 | end_z2_wd ★ |
|---|---|---|---|
| weight decay 0 | 265 | 33.8 | 41.1 |
| weight decay 0.1 / 0.3 / 1.0 | 48 / 38 / 24 | 2.2 / 6.1 / 6.3 | 2.2 / 4.4 / 3.9 |
| early window (20% to 45% of steps) | 276 | 6.9 | 6.9 |
| late window (45% to 70%) | 99 | 10.0 | 11.1 |

These come from the checks script, which refits the ten constants itself. `score.py` on
`formulas/end_z2.py` gives the same numbers except on the weight decay split (13.91 points; weight decay 0
group 41.0, weight decay 0.3 and 1.0 groups 6.1 and 6.3), where its fit lands in another optimum.

- Inside the runs (36,193 readings): fitted on end points the error is 8.0 points; fitted on all readings
  5.7, but then the error at the end rises from 3.8 to 5.9.
- Schedule picker: when only the schedule differs, the formula and the plain rule "pick the lowest S" both
  pick the best run in 107 of 107 groups. When peak and schedule both differ (34 groups): formula fitted
  without that width 21/34, formula with the paper's constants 31/34, lowest S 30/34, random 9/34.
  With width 64 held out the formula picks the best run in 4 of 17 groups.
- Depth cannot be judged from this table: width 768 only has 10 layers, width 1,024 only has 12.
- Width-768 run with weight decay 0.3 and batch 96 ([rounds/002-forgetting](rounds/002-forgetting)): 10.4%
  measured, 28.9% predicted by end_z2, 17.5% by end_z2_wd.
- Pythia (`python3 pythia/fitA.py pythia/lossA14.jsonl`): S beats steps in Pythia-160M (R² 0.879 against
  0.708) but in Pythia-1.4B both fail (0.549 against 0.476). Measured from the peak of the advantage instead
  of the sighting, 1.4B gives 0.72 against 0.61; that choice was made after seeing the data.

## Laptop CPU, no training (minutes)

Label `good first issue`.

### 1. Beat the ★ formula

- **Question:** can a formula predict the share kept for an unseen model width better than 4.11 points?
- **Why:** score 1 is the error you should expect when you use the formula on a model size you did not train.
- **Command:** `cp formulas/template.py formulas/my_idea.py` then `python3 score.py formulas/my_idea.py`
- **Done:** score 1 below 0.0411 under the constants rule (each extra constant earns 0.005), recorded with
  `--record` and `leaderboard.py`.

### 2. A late-learning-rate term that earns its constant

- **Question:** does learning rate spent late after the facts forget less than the same amount spent early?
- **Why:** adding one constant times ln(share of S in the last half of the steps after the facts) gives 3.6
  points; seven other ways of writing "late" give 3.6 to 3.7. The best is 0.00498 below the ★, just under
  the 0.005 a constant must earn. [formulas/end_z3.py](formulas/end_z3.py) has this and one more term.
- **Command:** `python3 score.py formulas/end_z3.py` (0.0366 with 12 constants), then write a one-term version.
- **Done:** a single late term that lowers score 1 by ≥0.005 against end_z2_wd, or a short write-up of why
  every form stalls at 0.005.

### 3. Weight decay 0 held out: 33.8 points

- **Question:** can any formula predict runs without weight decay from runs with it? (33.8 points for
  end_z2 in the checks script, 41.0 with `formulas/end_z2.py`, 41.1 for ★.)
- **Why:** holding out weight decay 0 removes 265 of 375 runs and every width except 64 and 384, so the
  split tests width more than weight decay. A split that isolates weight decay would make the score mean
  what it says.
- **Command:** `python3 score.py formulas/end_z2_wd.py --holdout wd`
- **Done:** either a formula with the weight-decay-0 group under 15 points, or a new split in
  `forgetting.HOLDOUTS` (for example weight decay held out within width 64 only) with its numbers for
  end_z2 and end_z2_wd.

### 4. Late window held out: 10.0 points

- **Question:** what term for the position of the fact window predicts the late window from the early one?
- **Why:** window position is the weakest slice. The formula has no term for when the facts were shown.
- **Command:** `python3 score.py formulas/end_z2_wd.py --holdout window`
- **Done:** the late-window group (B) under 6.9 points, the early-window level, without score 1 rising by
  more than 0.005.

### 5. Why weight decay costs more than the bound

- **Question:** what does weight decay remove beyond the Bordt et al. (2025) bound ∏(1 − lr·wd)?
- **Why:** with the bound in, the formula's weight decay term falls from 0.85 to 0.41, not to 0. The
  width-768 run with weight decay 0.3 keeps 10.4% where end_z2_wd says 17.5%.
- **Command:** `python3 score.py formulas/end_z2_wd.py --test "data/contributed/vukrosic-round002.jsonl"`
- **Done:** a term or mechanism that predicts the width-768 run within 5 points with constants fitted on
  the 375 runs only, without score 1 rising by more than 0.005.

### 6. One formula for the whole curve

- **Question:** can one set of constants fit both the end point and the readings inside the run?
- **Why:** the formula is fitted on end points. Inside the run it is off by 8.0 points, worst where 30% to
  70% of the facts are kept (8.8). Fitting all readings costs 2.1 points at the end.
- **Command:** `python3 checks/next_steps_checks.py` (part 2). `kept` in each row holds every reading.
- **Done:** a formula with in-run error at most 6.0 points and end error at most 4.4, both from one fit;
  add the check to `checks/`.

### 7. A simpler formula

- **Question:** can nine or fewer constants do the job of ten?
- **Why:** removing the depth term changes the held-out error by 0.3 points or less on all seven slices.
- **Command:** `python3 score.py formulas/my_simpler.py`
- **Done:** a formula with at most 9 constants and score 1 at most 0.0461 (★ + 0.005), which takes the star.

### 8. The peak learning rate at width 64

- **Question:** why does a higher peak keep fewer facts at width 64 while the formula predicts more?
- **Why:** with width 64 held out the schedule picker finds the best run in 4 of 17 groups; for widths 128
  to 1,024 it finds 17 of 17.
- **Command:** `python3 checks/next_steps_checks.py` (part 3) and
  `python3 score.py formulas/end_z2_wd.py --holdout peak`
- **Done:** a term that gets width 64 held out to at least 12 of 17 groups, or an analysis that shows the
  width-64 runs differ in a setting the formula does not have.

### 9. Where the formula beats "lowest S"

- **Question:** in which settings does the formula pick a different schedule than the plain rule "lowest S"?
- **Why:** both pick 107 of 107 when only the schedule differs, so the picker result does not show that the
  formula adds anything over S alone.
- **Command:** `python3 checks/next_steps_checks.py` (part 3), then `python3 predict.py` on candidate
  settings.
- **Done:** a settings file of runs where the two rules disagree by at least 2 predicted points, ready for a
  prediction round (task 23).

### 10. Peak normalisation changes with model size

- **Question:** does r grow with the peak learning rate as models get wider, r ∝ peak^β?
- **Why:** in the companion analysis β is 0.13 at 0.25M parameters, 0.55 at 12.6M and about 1 at 22M, where
  the plain Σlr fits better than Σlr/peak (R² 0.949 against 0.895). If β keeps growing, the clock is Σlr, not
  Σlr/peak, for large models.
- **Command:** fit ln r per width with a free peak slope, starting from
  [formulas/end_z2.py](formulas/end_z2.py); `python3 score.py formulas/my_beta.py --holdout peak`
- **Done:** a table of β per width from `data/llm.jsonl.gz` with fit errors, and a formula with β(width)
  whose peak-held-out error beats end_z2_wd (3.69 points) under the constants rule.

### 11. Pythia-1.4B: an advantage that grows before it fades

- **Question:** what curve shape fits a seen batch whose advantage first grows for several thousand steps,
  then fades with S?
- **Why:** 1/(1 + (rS)^q) starts at its maximum, so it cannot fit 1.4B (R² 0.549). Larger models may all
  behave like 1.4B.
- **Command:** `python3 pythia/fitA.py pythia/lossA14.jsonl` and `python3 pythia/peakA.py pythia/lossA14.jsonl`
- **Done:** one curve shape, written down before fitting, with leave-one-t-out R² at least 0.75 on 1.4B and
  0.85 on 160M, and S beating steps on both.

## Laptop CPU, small training runs (2 to 15 minutes per run on CPU)

Label `good first issue`. Setup and commands for every run task: [CONTRIBUTING.md](CONTRIBUTING.md#new-runs).
Commit the predictions before you train.

### 12. Set 1: weight decay at widths 128 and 256 (18 runs)

- **Question:** does the bound predict weight decay at widths the fit never saw with weight decay?
- **Why:** the table has weight decay only at widths 64 and 384.
- **Command:** `python3 tools/make_set.py 1 > rounds/003-yourhandle-set1/settings.jsonl`, then CONTRIBUTING.
- **Done:** 18 rows in `data/contributed/`, predictions committed first, `round_score.py` output in the PR.

### 13. Set 2: small weight decay at width 64 (6 runs)

- **Question:** how much of the weight decay cost is outside the bound when the bound is close to 1?
- **Why:** the table has no weight decay below 0.1.
- **Command:** `python3 tools/make_set.py 2`
- **Done:** 6 rows, predictions first, round score in the PR.

### 14. Set 3: a third window position, 70% to 90% of the steps (9 runs)

- **Question:** does a window term fitted on two positions predict a third?
- **Why:** with only two positions a window term cannot be tested (task 4). end_z2_wd predicts 98% to 99%
  kept here, because almost no learning rate is left after the window.
- **Command:** `python3 tools/make_set.py 3`
- **Done:** 9 rows, predictions first, round score in the PR. If a run stops with "too many bios per step",
  note it in the issue.

### 15. Set 4: weight decay 0.3 at 512 and 2,048 steps (6 runs)

- **Question:** does the weight decay cost scale with run length the way S and the bound say?
- **Why:** weight decay 0.3 and 1.0 exist only at 1,024 steps.
- **Command:** `python3 tools/make_set.py 4`
- **Done:** 6 rows, predictions first, round score in the PR.

### 16. Batch size, sequence length and warmup

- **Question:** does the formula hold when batch, sequence length or warmup change?
- **Why:** every frozen run has batch 64 and sequence length 64. The known miss used batch 96.
- **Command:** edit `batch`, `seq` or `warmup` in lines from `tools/make_set.py 1`, then the run steps in
  CONTRIBUTING.
- **Done:** at least 9 rows (3 values of one setting × 3 peaks at one width), predictions first.

### 17. Plain SGD after the facts

- **Question:** does S still set what is kept when the optimizer after the facts is SGD with momentum?
- **Why:** every run uses Muon. The testbed switches all weights to SGD after the window with
  `gsgd=<lr> gsgdm=0.9`.
- **Command:** the line from `tools/train_cmd.py` plus `gsgd=... gsgdm=0.9`; add `"note": "sgd after window"`
  to each row.
- **Done:** at least 6 rows at width 64 or 128 and a fit of 1/(1 + (rS)^q) on them in the PR.

## One GPU (16 GB, such as a free Kaggle or Colab T4; 15 minutes to 2 hours per run)

Label `gpu`.

### 18. Set 5: weight decay and the late window at widths 512 to 1,024 (5 runs)

- **Question:** do the weight decay and late-window errors grow with width?
- **Why:** the largest widths have neither weight decay nor the late window.
- **Command:** `python3 tools/make_set.py 5`
- **Done:** 5 rows, predictions first, round score in the PR.

### 19. Set 6: depth apart from width (6 runs)

- **Question:** does depth matter once width is fixed?
- **Why:** in the table the wide models are always the deep ones, so the depth term cannot be judged.
- **Command:** `python3 tools/make_set.py 6` (the 128-wide 12-layer runs also fit on a laptop CPU)
- **Done:** 6 rows, predictions first, and the depth term's held-out error with and without them.

### 20. Repeated facts

- **Question:** if the facts are shown again later in the run, does S since the last sighting set what is kept?
- **Why:** real data repeats facts. The paper only tests one window.
- **Command:** needs a change to the testbed's fact schedule (env/train.py); describe the change in the PR.
- **Done:** at least 6 runs with two windows and a comparison of S since the first and the last window.

### 21. Pythia-410M and Pythia-1B, Test A

- **Question:** at which size does the advantage of a seen batch start to grow before it fades?
- **Why:** 160M follows S (R² 0.88), 1.4B does not (0.55). Two sizes in between show where it changes.
- **Command:** `PYTHIA_MODEL=EleutherAI/pythia-410m-deduped python3 pythia/evalA.py 36000`, then
  `python3 pythia/fitA.py work/lossA.jsonl` ([pythia/README.md](pythia/README.md))
- **Done:** `pythia/lossA410.jsonl` and/or `pythia/lossA1b.jsonl` with the fit output in the PR.

### 22. Real text and real facts, or facts added by fine-tuning

- **Question:** does the clock hold for facts in real text, or facts taught to an already trained model?
- **Why:** all facts here are made up and shown during pre-training.
- **Command:** your own setup; keep the measure `kept = 1 - (b_end - b0) / (C - b0)` and the `lr` column.
- **Done:** rows in the row format with a `note` describing the setup, and score 2 of the ★ formula on them.

### 23. The schedule picker on new runs

- **Question:** does the formula's choice of schedule hold up on runs trained after the choice?
- **Why:** the picker result (107/107) is in-sample. A choice written down first is a real test.
- **Command:** the settings file from task 9 or your own groups; `python3 predict.py`, commit, train.
- **Done:** at least 3 groups, the formula's pick committed before training, and the measured best run.

## Several GPUs (models from 200M to 1B parameters)

Label `gpu`.

### 24. More predictions at 200M to 1B parameters

- **Question:** does the formula hold above 126M parameters, including with weight decay?
- **Why:** there is one prediction above the fit range (503M, off by 0.02 points) and every large run has
  weight decay 0 except the miss.
- **Command:** settings lines like `rounds/002-forgetting/settings.jsonl` with new widths or weight decay
  0.1; `python3 predict.py`, commit, train.
- **Done:** at least 3 runs from 200M to 1B parameters with predictions committed first.

### 25. Pythia-2.8B and larger, Test A

- **Question:** do larger Pythia models keep the rise-then-fade shape of 1.4B?
- **Why:** if the shape is stable, a fix for task 11 applies to models people use.
- **Command:** `PYTHIA_MODEL=EleutherAI/pythia-2.8b-deduped python3 pythia/evalA.py <seconds> k n` on n GPUs
- **Done:** loss file and fit output in the PR.

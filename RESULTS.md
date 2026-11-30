# Results

## Leaderboard (score 1)

Mean error over the 7 model widths when each width is left out of the fit, in share of facts kept
(0.0411 = 4.11 percentage points). Lower is better. ★ = the formula to beat: each constant beyond a simpler
formula must lower score 1 by at least 0.005. Differences below 0.0126 are noise. Add a row:
[CONTRIBUTING.md](CONTRIBUTING.md#a-new-formula).

<!-- leaderboard:start -->
| # | Formula | Constants | Score 1 (points) | Worst width | In-sample | Author | Date |
|---|---|---|---|---|---|---|---|
| 1 | [end_z3.py](formulas/end_z3.py) | 12 | 0.0366 (3.7) | 0.0488 (384) | 0.0300 | vukrosic | 2026-11-30 |
| 2 | ★ [end_z2_wd.py](formulas/end_z2_wd.py) | 10 | 0.0411 (4.1) | 0.0515 (384) | 0.0353 | vukrosic | 2026-11-30 |
| 3 | [a_hA.py](formulas/a_hA.py) | 13 | 0.0433 (4.3) | 0.0557 (64) | 0.0330 | vukrosic | 2026-11-30 |
| 4 | [end_z2.py](formulas/end_z2.py) | 10 | 0.0441 (4.4) | 0.0625 (384) | 0.0375 | vukrosic | 2026-11-30 |
| 5 | [hA.py](formulas/hA.py) | 12 | 0.0451 (4.5) | 0.0602 (64) | 0.0353 | vukrosic | 2026-11-30 |
| 6 | [lr_clock.py](formulas/lr_clock.py) | 2 | 0.1507 (15.1) | 0.2384 (384) | 0.1364 | vukrosic | 2026-11-30 |
| 7 | [mean.py](formulas/mean.py) | 1 | 0.2177 (21.8) | 0.3237 (512) | 0.1894 | vukrosic | 2026-11-30 |
| 8 | [cum_wd.py](formulas/cum_wd.py) | 0 | 0.8012 (80.1) | 0.8876 (768) | 0.7790 | vukrosic | 2026-11-30 |
<!-- leaderboard:end -->

## Other held-out splits (points)

`python3 score.py <formula> --holdout <split>`

| Held-out slice | end_z2 (10) | end_z2_wd ★ (10) | end_z3 (12) |
|---|---|---|---|
| width | 4.41 | 4.11 | 3.66 |
| layers | 4.31 | 4.17 | 3.54 |
| steps | 5.15 | 5.70 | 4.99 |
| peak learning rate | 4.15 | 3.69 | 3.24 |
| schedule | 2.76 | 2.81 | 3.05 |
| weight decay | 13.91 | 12.90 | 11.32 |
| window position | 8.46 | 8.98 | 8.90 |

## Predictions made before training (score 2)

`python3 round_score.py rounds/002-forgetting`

| Run | Parameters | Measured | end_z2 | end_z2_wd ★ | Predicted first? |
|---|---|---|---|---|---|
| width 2,048, 12 layers, batch 32, peak 0.008 | 503M | 24.2% | 24.1% | 23.0% | yes (end_z2) |
| width 768, 10 layers, batch 96, weight decay 0.3 | 59M | 10.4% | 28.9% | 17.5% | no, known miss |

The end_z2_wd column was fitted after both runs.

## Pythia (seen batch against a control batch)

`python3 pythia/fitA.py pythia/lossA.jsonl` and `pythia/lossA14.jsonl`. Leave-one-batch-out R² of
1/(1 + (rx)^q):

| Model | x = S (learning rate since seen, over peak) | x = steps since seen | q |
|---|---|---|---|
| Pythia-160M-deduped | 0.879 | 0.708 | 1.80 |
| Pythia-1.4B-deduped | 0.549 | 0.476 | 3.65 |

## Contributed runs

None yet. Add yours: [CONTRIBUTING.md](CONTRIBUTING.md#new-runs).

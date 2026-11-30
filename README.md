# Rules for How Language Models Forget Facts During Training

Data, formulas, scorer and paper for the rule that a language model forgets facts with the learning rate
spent after it last saw them, not with the number of steps. Open tasks for anyone to pick up are in
[TASKS.md](TASKS.md); the current best formulas are in [RESULTS.md](RESULTS.md).

**Paper:** [paper/PAPER.pdf](paper/PAPER.pdf) · **DOI:** [10.5281/zenodo.24575889](https://doi.org/10.5281/zenodo.24575889)

## Result

We trained 375 small-scale transformers (0.12M to 126M parameters, Muon optimizer) and planted made-up facts
in one window of each run. The share of facts still known at the end depends on S, the learning rate summed
over the steps after the facts, not on the number of steps: a cosine schedule to 0 keeps 29% where a constant
learning rate keeps 2%. One formula, kept = 1/(1 + (rS)^q), with r set by ten constants from the run
settings, predicts the share kept for a model width it never saw to within 4.4 percentage points; multiplied
by the published weight decay bound of Bordt et al. (2025), 4.1 points, with no new constant. The error does
not grow over a 1,000-fold range of model size. Its one test above that range was committed before training:
a 503M-parameter model, 24.1% predicted, 24.2% measured. In Pythia-160M the same clock (S against steps)
explains when a seen batch stops being easier (held-out R² 0.88 against 0.71). It fails in Pythia-1.4B (R²
0.55), where the advantage first grows for several thousand steps. A width-768 run with weight decay 0.3
keeps 10.4% where the formula says 28.9%.

![Figure 1](paper/figures/fig3_one_curve.png)

**Figure 1.** One formula for all 375 runs. (a) Share of facts kept at the end against r·S; the line is the
formula. (b) Measured against predicted, each run predicted by constants fitted without its model width.

## Quick start (laptop CPU, under a minute, no GPU, no download)

```bash
git clone https://github.com/Open-Superintelligence-Lab/llm-forgetting-rules
cd llm-forgetting-rules
pip install -r requirements.txt
```

```bash
python3 score.py formulas/end_z2_wd.py
```

Prints `score 1   0.0411`: the mean error, over the 7 model widths, when each width is left out of the fit
(4.11 percentage points).

```bash
python3 checks/next_steps_checks.py
```

Prints every check in [TASKS.md](TASKS.md#what-is-already-checked): held-out error by slice, the error
inside the runs, the schedule picker.

```bash
python3 round_score.py rounds/002-forgetting
```

Prints the 503M prediction made before training (0.2414 against 0.2416 measured) and the known miss.

```bash
python3 pythia/fitA.py pythia/lossA.jsonl
```

Prints the Pythia-160M fit (S: R² 0.879, steps: 0.708). `pythia/lossA14.jsonl` gives the 1.4B fit.

To write your own formula: `cp formulas/template.py formulas/my_idea.py`, edit `fit` and `predict`, then
`python3 score.py formulas/my_idea.py`. How to send it in: [CONTRIBUTING.md](CONTRIBUTING.md).

## Files

| File | What |
|---|---|
| [data/llm.jsonl.gz](data/llm.jsonl.gz) | the 375 runs: settings, learning rate at every step after the facts (`lr`), share kept at every step (`kept`) |
| [forgetting.py](forgetting.py) | loads runs, hides columns a formula may not read, rebuilds a schedule (`lr_after`) |
| [score.py](score.py) | score 1 (leave one width out) and score 2 (predict new runs) |
| [formulas/](formulas/) | every formula in the paper; `template.py` to start your own |
| [leaderboard.py](leaderboard.py), [scores.jsonl](scores.jsonl) | rebuilds the table in RESULTS.md |
| [predict.py](predict.py), [round_score.py](round_score.py), [rounds/](rounds/) | predictions written before training, and their scores |
| [checks/next_steps_checks.py](checks/next_steps_checks.py) | the checks behind the weak spots in TASKS.md |
| [tools/make_set.py](tools/make_set.py) | settings lines for the six missing-run sets |
| [tools/train_cmd.py](tools/train_cmd.py) | the training command for a settings line |
| [tools/run_to_row.py](tools/run_to_row.py) | turns a training output into result rows |
| [tools/fetch_full_table.py](tools/fetch_full_table.py) | downloads the full run table (17 MB, Hugging Face, no login) |
| [pythia/](pythia/) | the Pythia test: data reader, eval (GPU), fits, measured losses |
| [paper/](paper/) | LaTeX, figures, `paper_numbers.py` (every number in the text), `make_figs.py`, `build.sh` |
| [TASKS.md](TASKS.md), [CONTRIBUTING.md](CONTRIBUTING.md), [RESULTS.md](RESULTS.md) | open tasks, how to send results, leaderboard |

Rebuild the paper numbers and figures: `python3 paper/paper_numbers.py && python3 paper/make_figs.py`
(about 10 seconds). Everything at once: `sh reproduce.sh`. PDF: `sh paper/build.sh` (needs LaTeX).

## Talk

Questions and results: open an issue, or the Discord: https://discord.gg/6AbXGpKTwN

## Cite

```bibtex
@misc{rosic2026forgetting,
  author    = {Rosi{\'c}, Vuk},
  title     = {Rules for How Language Models Forget Facts During Training},
  year      = {2026},
  month     = nov,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24575889},
  url       = {https://doi.org/10.5281/zenodo.24575889}
}
```

Code and data: MIT license ([LICENSE](LICENSE)).

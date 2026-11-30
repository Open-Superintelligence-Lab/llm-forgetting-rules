#!/bin/sh
# Every number and figure in the paper from the public table. No training, no GPU. About 10 seconds on a laptop CPU.
set -e
cd "$(dirname "$0")"
python3 score.py formulas/end_z2.py
python3 score.py formulas/end_z2_wd.py
python3 checks/next_steps_checks.py
python3 round_score.py rounds/002-forgetting
python3 pythia/fitA.py pythia/lossA.jsonl
python3 pythia/fitA.py pythia/lossA14.jsonl
python3 paper/paper_numbers.py
python3 paper/make_figs.py

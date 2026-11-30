# Pythia test (Test A)

Does a batch that Pythia-deduped has seen stay easier in proportion to S (learning rate since it was seen,
over the peak) or to the number of steps? The batches and their order are public, so the exact sequences
of any step can be read back.

| File | What |
|---|---|
| `pdata.py` | reads the sequences of any training step from the public preshuffled Pile (HTTP range reads, no full download) |
| `evalA.py` | loss of each checkpoint on 5 seen batches (steps 10k to 90k) and a control batch (step 98,500). Needs a CUDA GPU |
| `fitA.py` | fits R = 1/(1 + (rx)^q) with x = S or steps, leave one seen batch out, prints R² |
| `peakA.py` | the same fit measured from the peak of the advantage (chosen after seeing the data) |
| `epoch_check.py` | checks that epoch 2 does not repeat epoch 1 in the same order |
| `lossA.jsonl` | measured losses, Pythia-160M-deduped |
| `lossA14.jsonl` | measured losses, Pythia-1.4B-deduped |

Fit (laptop CPU, seconds):

```bash
python3 pythia/fitA.py pythia/lossA.jsonl      # 160M: S R² 0.879, steps 0.708
python3 pythia/fitA.py pythia/lossA14.jsonl    # 1.4B: S R² 0.549, steps 0.476
```

Measure a new model (GPU, `pip install torch transformers`):

```bash
cd pythia
PYTHIA_MODEL=EleutherAI/pythia-410m-deduped PYTHIA_WORK=$PWD/work python3 evalA.py 36000
python3 fitA.py work/lossA.jsonl
```

`36000` is the time budget in seconds; the script resumes where it stopped. Add `k n` to run shard k of n on
n GPUs. Pythia-160M takes about one minute per checkpoint on a 16 GB GPU (37 checkpoints). Each checkpoint
is downloaded, scored and deleted, so disk use stays at one checkpoint.

"""Print the training command for each line of a settings file.

    python3 tools/train_cmd.py rounds/003-my-round/settings.jsonl

The runs are trained with the testbed in github.com/vukrosic/training-law-finder at commit 0f9dcba
(folder families/llm/testbed-facts-v1). Set it up once:

    git clone https://github.com/vukrosic/training-law-finder && cd training-law-finder && git checkout 0f9dcba
    cd families/llm/testbed-facts-v1
    sh data/download.sh && python3 -I tools/prep_vocab.py 1024     # 1-6 min, about 1.3 GB memory

then run the printed commands from that folder. Every run in data/llm.jsonl.gz used the fixed parts:
1,024-token vocabulary, Muon on hidden matrices, 64 facts shown 1 to 128 times, clipping at 1.0, decay 0.5
for wsd. `sched` must be cos, wsd or const; `warmup` is in steps.

Check: the frozen run xg_w64_T512_L3_p1.6e-2_wd01_mf0 retrained this way gave kept 0.08508 against 0.08506
in the table (137 s on Apple mps, 171 s on CPU, 0.35 GB memory on CPU).
"""
import json
import sys

KEYS = {"width": "d_model", "layers": "n_layers", "heads": "n_heads", "hidden": "dense_hidden", "batch": "batch",
        "seq": "seq_len", "sched": "sched", "peak": "lr", "mlr": "mlr", "wd": "mwd", "min_lr_frac": "min_lr_frac",
        "warmup": "warmup", "fwlo": "fwlo", "fwhi": "fwhi"}


def command(tag, st, out="experiments/runs/round.jsonl"):
    if st.get("sched") not in ("cos", "wsd", "const"):
        raise SystemExit(f"{tag}: sched must be cos, wsd or const")
    st = dict(st)
    st.setdefault("mlr", st["peak"])
    sets = " ".join(f"{KEYS[k]}={st[k]}" for k in KEYS)
    return (f"python3 -I env/train.py --method dense --data fineweb_v1024 --device auto --threads 1 "
            f"--tag {tag} --steps {st['steps']} --set vocab=1024 opt=muon {sets} decay=0.5 "
            f"facts=64 fkmax=128 gstep=1 wlog=32 clip=1.0 --out {out}")


def main(path):
    for line in open(path):
        if line.strip():
            run = json.loads(line)
            print(command(run["tag"], run["settings"]))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])

"""Test A eval (2026-11-25): per-sequence mean token loss of Pythia-deduped checkpoints on fixed sequence sets.
Sets: seen_t = first 256 sequences of the batch consumed at step t-1 (last batch before checkpoint t), t in T;
ctrl = 512 sequences of batch 98500 (unseen at every checkpoint <= 98k; epoch 1 ends near 98.7k).
Usage: python evalA.py BUDGET_SECONDS [k n]  (walks PLAN; one checkpoint at a time: download, eval, delete).
  PYTHIA_MODEL  model id (default EleutherAI/pythia-160m-deduped; EleutherAI/pythia-1.4b-deduped for the 1.4B test)
  PYTHIA_WORK   work folder for sequence sets and checkpoint downloads (default ./work)
  PYTHIA_OUT    output file (default lossA.jsonl in the work folder)
  k n           optional: process shard k of n (to split checkpoints across GPUs)
Needs a CUDA GPU (fp16). 160m: about 1 minute per checkpoint on a 16 GB GPU; 37 checkpoints."""
import sys, os, json, time, shutil, numpy as np, torch
from pdata import seqs
T = [10000, 30000, 50000, 70000, 90000]
MODEL = os.environ.get("PYTHIA_MODEL", "EleutherAI/pythia-160m-deduped")
WORK = os.environ.get("PYTHIA_WORK", os.path.abspath("work"))
D = os.path.join(WORK, "data"); OUT = os.environ.get("PYTHIA_OUT", os.path.join(WORK, "lossA.jsonl"))
os.makedirs(D, exist_ok=True)
def sets():
    S = {}
    for t in T:
        p = f"{D}/seen_{t}.npy"
        if not os.path.exists(p): np.save(p, seqs(t - 1, 0, 256))
        S[f"seen_{t}"] = np.load(p)
    p = f"{D}/ctrl.npy"
    if not os.path.exists(p): np.save(p, seqs(98500, 0, 512))
    S["ctrl"] = np.load(p)[:256]
    return S
# 2026-11-25: epoch 2 is a different shuffle (epoch_check.py), so Test A stays at checkpoints <= 98k (epoch 1).
DELTA = [0, 1000, 2000, 4000, 8000, 16000, 32000, 64000]
PLAN = {}
for t in T:
    for c in [t - 1000] + [t + d for d in DELTA]:
        if c <= 98000: PLAN.setdefault(c, []).append(f"seen_{t}")
for c in PLAN: PLAN[c].append("ctrl")
@torch.no_grad()
def per_seq_loss(model, X, bs=8, ch=256):
    out = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            h = model.gpt_neox(x[:, :-1]).last_hidden_state
            tot = torch.zeros(len(x), device="cuda")
            for j in range(0, h.shape[1], ch):
                lg = model.get_output_embeddings()(h[:, j:j + ch]).float()
                tot += torch.nn.functional.cross_entropy(lg.transpose(1, 2), x[:, 1 + j:1 + j + ch], reduction="none").sum(1)
        out.append((tot / h.shape[1]).cpu())
    return torch.cat(out).numpy()
if __name__ == "__main__":
    from transformers import GPTNeoXForCausalLM
    S = sets()
    done = {json.loads(l)["step"] for l in open(OUT)} if os.path.exists(OUT) else set()
    budget = float(sys.argv[1]); T0 = time.time()
    k, n = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)   # 2026-11-25: shard k of n, parallel processes
    for st in sorted(PLAN)[k::n]:
        if st in done: continue
        if time.time() - T0 > budget: print("budget used"); break
        t0 = time.time(); cache = os.path.join(WORK, f"hf_step{st}")
        m = GPTNeoXForCausalLM.from_pretrained(MODEL, revision=f"step{st}", cache_dir=cache).cuda().eval()
        t1 = time.time()
        row = {"step": st, **{k: [round(float(v), 5) for v in per_seq_loss(m, S[k])] for k in PLAN[st]}}
        open(OUT, "a").write(json.dumps(row) + "\n")
        del m; torch.cuda.empty_cache(); shutil.rmtree(cache)
        print(st, "dl %.0fs eval %.0fs" % (t1 - t0, time.time() - t1), {k: round(float(np.mean(v)), 4) for k, v in row.items() if k != "step"}, flush=True)

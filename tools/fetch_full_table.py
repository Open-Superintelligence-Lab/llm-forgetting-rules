"""Download the full run table (17 MB, public, no login) from Hugging Face into data/full/ once.

    python3 tools/fetch_full_table.py

The 375 runs in data/llm.jsonl.gz are a frozen subset of it. Only `checks/next_steps_checks.py --pairs`
needs the full table (it finds pairs of runs with the same settings to measure the noise floor).
"""
import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF = "https://huggingface.co/datasets/vukrosic/training-laws-research/resolve/main/"
RUNS = os.path.join(ROOT, "data", "full", "runs.jsonl.gz")


def fetch(path=RUNS):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"downloading {os.path.basename(path)} from Hugging Face (once) ...")
        urllib.request.urlretrieve(HF + os.path.basename(path), path + ".part")
        os.replace(path + ".part", path)
    return path


if __name__ == "__main__":
    print(fetch())

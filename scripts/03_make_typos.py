"""Step 3: generate the typo test sets ONCE and save them to disk.

Professor's comment: both models must be tested on the same typo variants.
So every typo file is written here, with fixed seeds, and 05_evaluate.py reads
these files for BOTH the word model and the BPE model. Nothing is regenerated
at evaluation time.

A separate dev typo set (different seed) is made for model selection only.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import TYPOS, load_config, read_split, save_json, typo_path  # noqa: E402
from src.typos import add_typos  # noqa: E402


def make(df: pd.DataFrame, rate: float, seed: int) -> pd.DataFrame:
    noisy = [add_typos(t, rate, seed, eid) for t, eid in zip(df["text"], df["example_id"])]
    out = df[["example_id", "label"]].copy()
    out.insert(1, "text", [n for n, _ in noisy])
    out["original_text"] = df["text"].values
    out["n_edits"] = [k for _, k in noisy]
    return out


def main():
    cfg = load_config()["typos"]
    TYPOS.mkdir(parents=True, exist_ok=True)
    manifest = []

    dev = read_split("dev")
    path = typo_path("dev", cfg["dev_rate"], cfg["dev_seed"])
    make(dev, cfg["dev_rate"], cfg["dev_seed"]).to_csv(path, index=False)
    manifest.append({"split": "dev", "rate": cfg["dev_rate"], "seed": cfg["dev_seed"], "file": path.name})

    test = read_split("test")
    for rate in cfg["rates"]:
        for seed in cfg["test_seeds"]:
            path = typo_path("test", rate, seed)
            df = make(test, rate, seed)
            df.to_csv(path, index=False)
            manifest.append({"split": "test", "rate": rate, "seed": seed, "file": path.name,
                             "mean_edits_per_message": round(df["n_edits"].mean(), 2)})
            print(f"wrote {path.name}")

    save_json(manifest, TYPOS / "manifest.json")
    ex = make(test.head(3), 0.10, 0)
    for o, n in zip(ex["original_text"], ex["text"]):
        print(f"  {o!r}\n  -> {n!r}")


if __name__ == "__main__":
    main()

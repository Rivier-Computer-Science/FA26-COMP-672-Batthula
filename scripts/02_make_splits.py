"""Step 2: build train / dev / test splits with leakage controls.

Rules (also written in the README):
  * Test = the official BANKING77 test set, unchanged.
  * Dev  = a stratified sample (dev_fraction) of the official train set.
  * Train = the rest of the official train set.
  * A train message is dropped if its normalized text also appears in dev or
    test, so no message is shared across splits.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import RAW, SPLITS, load_config, normalize_for_dedup, save_json  # noqa: E402


def main():
    cfg = load_config()
    raw_train = pd.read_csv(RAW / "train.csv").rename(columns={"category": "label"})
    raw_test = pd.read_csv(RAW / "test.csv").rename(columns={"category": "label"})

    raw_train["example_id"] = [f"train_{i:05d}" for i in range(len(raw_train))]
    raw_test["example_id"] = [f"test_{i:05d}" for i in range(len(raw_test))]

    train, dev = train_test_split(
        raw_train,
        test_size=cfg["data"]["dev_fraction"],
        stratify=raw_train["label"],
        random_state=cfg["seed"],
    )
    dev = dev.copy()
    dev["example_id"] = dev["example_id"].str.replace("train_", "dev_", regex=False)

    held_out = set(dev["text"].map(normalize_for_dedup)) | set(raw_test["text"].map(normalize_for_dedup))
    keep = ~train["text"].map(normalize_for_dedup).isin(held_out)
    n_dropped = int((~keep).sum())
    train = train[keep]

    # Within-dev vs test duplicates: drop from dev (test stays official).
    test_norm = set(raw_test["text"].map(normalize_for_dedup))
    dev_keep = ~dev["text"].map(normalize_for_dedup).isin(test_norm)
    n_dev_dropped = int((~dev_keep).sum())
    dev = dev[dev_keep]

    SPLITS.mkdir(parents=True, exist_ok=True)
    cols = ["example_id", "text", "label"]
    for name, df in [("train", train), ("dev", dev), ("test", raw_test)]:
        df.sort_values("example_id")[cols].to_csv(SPLITS / f"{name}.csv", index=False)

    summary = {
        "train": len(train), "dev": len(dev), "test": len(raw_test),
        "train_dropped_as_duplicates": n_dropped,
        "dev_dropped_as_duplicates": n_dev_dropped,
        "n_labels": int(raw_train["label"].nunique()),
        "seed": cfg["seed"],
    }
    save_json(summary, SPLITS / "split_summary.json")
    print(summary)


if __name__ == "__main__":
    main()

"""Shared paths, config loading, text normalization and file helpers."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
SPLITS = DATA / "splits"
TYPOS = DATA / "typos"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"


def load_config(path: str | Path = ROOT / "configs" / "default.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def normalize_for_dedup(text: str) -> str:
    """Aggressive normalization used ONLY to detect duplicate messages across splits."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def read_split(name: str) -> pd.DataFrame:
    """Columns: example_id, text, label."""
    return pd.read_csv(SPLITS / f"{name}.csv")


def typo_path(split: str, rate: float, seed: int) -> Path:
    return TYPOS / f"{split}_rate{rate:.2f}_seed{seed}.csv"


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

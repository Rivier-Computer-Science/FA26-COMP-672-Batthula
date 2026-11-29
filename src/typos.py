"""Controlled synthetic typos built from edit operations (J&M Ch 2.9).

Each letter is edited with probability `rate`. The edit is one of the minimum
edit distance operations (insert, delete, substitute) or an adjacent swap
(transposition). Randomness is seeded per message, so the same
(seed, example_id) always produces the same noisy text, no matter the order
in which messages are processed.

This is a controlled perturbation, NOT a model of real human typing errors.
"""
from __future__ import annotations

import hashlib
import string

import numpy as np

OPS = ("insert", "delete", "substitute", "swap")
LETTERS = string.ascii_lowercase


def _rng_for(seed: int, example_id: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{example_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def add_typos(text: str, rate: float, seed: int, example_id: str) -> tuple[str, int]:
    """Return (noisy_text, number_of_edits). Only alphabetic characters are edited,
    so spaces and word boundaries are preserved."""
    if rate <= 0 or not text:
        return text, 0
    rng = _rng_for(seed, example_id)
    chars = list(text)
    out: list[str] = []
    n_edits = 0
    i = 0
    while i < len(chars):
        c = chars[i]
        if c.isalpha() and rng.random() < rate:
            op = OPS[rng.integers(len(OPS))]
            n_edits += 1
            if op == "insert":
                out.extend([c, LETTERS[rng.integers(26)]])
            elif op == "delete":
                pass
            elif op == "substitute":
                choices = [x for x in LETTERS if x != c.lower()]
                out.append(choices[rng.integers(len(choices))])
            elif op == "swap" and i + 1 < len(chars) and chars[i + 1].isalpha():
                out.extend([chars[i + 1], c])
                i += 1
            else:  # swap impossible at a word end: fall back to substitute
                choices = [x for x in LETTERS if x != c.lower()]
                out.append(choices[rng.integers(len(choices))])
        else:
            out.append(c)
        i += 1
    return "".join(out), n_edits

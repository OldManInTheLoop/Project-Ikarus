"""Compare two kv_books output files, including logits outside the winning ID."""
import hashlib
import sys
from pathlib import Path

import numpy as np

SLOTS, STEPS, VOCAB, HIDDEN = 8, 240, 248320, 2048
shape = (STEPS, SLOTS, VOCAB + HIDDEN)
size = 4 * STEPS * SLOTS * (VOCAB + HIDDEN)


def load(name):
    path = Path(name)
    if path.stat().st_size != size:
        raise ValueError(f"{name}: expected {size} bytes")
    with path.open("rb") as source:
        print(path.name, size, hashlib.file_digest(source, "sha256").hexdigest())
    return np.memmap(path, dtype="<u4", mode="r", shape=shape)


def compare(a, b):
    wrong = np.zeros(3, dtype=np.int64)
    first = None
    for step, (lhs, rhs) in enumerate(zip(a, b, strict=True)):
        for data in (lhs, rhs):
            if not np.isfinite(data.view("<f4")).all():
                raise ValueError(f"nonfinite output at step {step}")
        diff = lhs != rhs
        if first is None and diff.any():
            row, col = np.unravel_index(diff.argmax(), diff.shape)
            first = (step, int(row), int(col), int(lhs[row, col]), int(rhs[row, col]))
        wrong[0] += diff[:, :VOCAB].sum(dtype=np.int64)
        wrong[1] += diff[:, VOCAB:].sum(dtype=np.int64)
        ids = [x[:, :VOCAB].view("<f4").argmax(axis=1) for x in (lhs, rhs)]
        wrong[2] += np.count_nonzero(ids[0] != ids[1])
    for part, n, count in zip(("logits", "hidden", "top1"), (VOCAB, HIDDEN, 1), wrong):
        print(f"{part}: {count} mismatches / {SLOTS*STEPS*n}")
    if first is not None:
        raise ValueError(f"first step, slot, column, words: {first}")


if __name__ == "__main__":
    compare(load(sys.argv[1]), load(sys.argv[2]))

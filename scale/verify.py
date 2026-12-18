"""Check a local checkpoint collection against the JSON run records."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def verify(records, weights, expected=60):
    count = 0
    for path in sorted(records.glob("*.json")):
        d = json.loads(path.read_text())
        local = weights / (path.stem + ".npz")
        if not local.exists():
            raise FileNotFoundError(f"Missing checkpoint: {local}")
        if hashlib.sha256(local.read_bytes()).hexdigest() != d["sha256"]:
            raise ValueError(f"Checksum mismatch: {local}")
        with np.load(local, allow_pickle=False) as archive:
            if not all(np.isfinite(a).all() for a in archive.values()):
                raise ValueError(f"Nonfinite parameters: {local}")
        count += 1
    if expected is not None and count != expected:
        raise ValueError(f"Expected {expected} weights, checked {count}")
    print(f"Checked {count} finite model checkpoints and their SHA-256 digests.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path("data/scale"))
    p.add_argument("--records", type=Path, default=Path("results/scale"))
    p.add_argument("--expected", type=int, default=60)
    args = p.parse_args()
    verify(args.records, args.weights, args.expected)

"""Copy a few TEST-split images per class to data/samples/<class>/ (for simulation, the simulated
camera and the benchmark on a Raspberry Pi that does not hold the full dataset).

    python tools/make_samples.py --per-class 3
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.dataset import read_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=3)
    args = ap.parse_args()
    out = config.path("samples_dir")
    rows = read_manifest("test")
    rng = np.random.default_rng(7)
    by = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r)
    n = 0
    for label, items in sorted(by.items()):
        d = out / label
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for k in rng.permutation(len(items))[: args.per_class]:
            src = items[k]["abs_path"]
            shutil.copyfile(src, d / src.name)
            n += 1
    (out / "README.txt").write_text("Images copied from the held-out TEST split by tools/make_samples.py.\n"
                                    "Folder name = true class. Used by simulation, the simulated camera and the benchmark.\n")
    print(f"Copied {n} test images to {out}")


if __name__ == "__main__":
    main()

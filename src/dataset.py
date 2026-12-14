"""Dataset discovery, leakage-aware grouping, deterministic splitting and loading.

Nothing here assumes a particular folder layout. Supported layouts:

* ``<root>/<class>/<image>``                      (no predefined split)
* ``<root>/<split>/<class>/<image>``              (predefined train/val/test split)
* any extra nesting above the class folders (e.g. ``dataset/some name/<class>/...``)

The class of an image is the name of its parent folder. Split folders are recognised by
name (train/val/validation/test ...).

Usage::

    python -m src.dataset --make-splits     # requires reports/audit/duplicate_pairs.csv from the audit
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import config
from .imaging import ImageReadError, preprocess_for_model, read_image

log = logging.getLogger(__name__)

SPLIT_ALIASES = {
    "train": "train", "training": "train",
    "val": "val", "valid": "val", "validation": "val", "dev": "val",
    "test": "test", "testing": "test",
}
SPLITS = ("train", "val", "test")


class DatasetError(RuntimeError):
    pass


@dataclass
class ImageRecord:
    path: Path
    label: str
    existing_split: str | None = None
    capture_id: str = ""
    timestamp: datetime | None = None
    group: int = -1
    extra: dict = field(default_factory=dict)

    def rel(self) -> str:
        try:
            return self.path.relative_to(config.PROJECT_ROOT).as_posix()
        except ValueError:
            return self.path.as_posix()


# --------------------------------------------------------------------------- discovery
def _candidate_roots() -> list[Path]:
    cfg = config.get_config()
    roots = [config.resolve_path(cfg["paths"]["dataset_dir"])]
    roots += [config.PROJECT_ROOT / "dataset", config.PROJECT_ROOT / "data" / "raw"]
    return roots


def find_dataset_root(explicit: str | Path | None = None) -> Path:
    candidates = [config.resolve_path(explicit)] if explicit else _candidate_roots()
    exts = set(config.get_config()["dataset"]["image_extensions"])
    for c in candidates:
        if c.is_dir() and any(p.suffix.lower() in exts for p in c.rglob("*") if p.is_file()):
            return c
    raise DatasetError(
        "No dataset with images found. Looked in: " + ", ".join(str(c) for c in candidates)
        + ". Set paths.dataset_dir in config/config.yaml or DATASET_DIR in .env.")


def discover(root: str | Path | None = None) -> tuple[Path, list[ImageRecord], list[Path]]:
    """Return (root, image records, non-image files). Class = parent folder name."""
    root = find_dataset_root(root)
    exts = set(config.get_config()["dataset"]["image_extensions"])
    records, other = [], []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in exts:
            other.append(p)
            continue
        rel_parts = p.relative_to(root).parts
        if len(rel_parts) < 2:
            other.append(p)  # image directly in root: no class folder
            continue
        label = rel_parts[-2]
        split = None
        for part in rel_parts[:-2]:
            if part.lower() in SPLIT_ALIASES:
                split = SPLIT_ALIASES[part.lower()]
        if label.lower() in SPLIT_ALIASES:
            other.append(p)  # image directly in a split folder: no class
            continue
        rec = ImageRecord(path=p, label=label, existing_split=split)
        rec.capture_id, rec.timestamp = capture_identity(p.name)
        records.append(rec)
    if not records:
        raise DatasetError(f"No class-labelled images found under {root}")
    return root, records, other


_SUFFIX_PATTERNS = [
    re.compile(r"\s*-\s*copy(\s*\(\d+\))?", re.I),
    re.compile(r"\s*\(custom\)", re.I),
    re.compile(r"\s*\(\d+\)"),
]
_TS = re.compile(r"(20\d{6})_(\d{6})(?:_(\d{1,2}))?")


def capture_identity(filename: str) -> tuple[str, datetime | None]:
    """Normalise a filename to a 'capture id' so obvious copies share an id.

    ``IMG_20211011_153027 - Copy (Custom).jpg`` and ``20211011_153027 (Custom) (Custom).jpg``
    both become ``20211011_153027``. Android burst suffixes (``_1``) are removed too.
    """
    stem = Path(filename).stem
    s = stem
    for pat in _SUFFIX_PATTERNS:
        s = pat.sub("", s)
    s = s.strip().lower()
    m = _TS.search(s)
    if m:
        ts = None
        try:
            ts = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            pass
        return f"{m.group(1)}_{m.group(2)}", ts
    return s, None


# --------------------------------------------------------------------------- hashing
def phash(gray: np.ndarray) -> np.uint64:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    med = np.median(dct.flatten()[1:])
    bits = (dct > med).flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def dihedral_phashes(bgr: np.ndarray) -> np.ndarray:
    """pHash of the 8 rotations/flips of an image (to catch rotated/flipped augmented copies)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)  # square first so rotations align
    out = []
    for flip in (False, True):
        base = np.fliplr(g) if flip else g
        for k in range(4):
            out.append(phash(np.ascontiguousarray(np.rot90(base, k))))
    return np.array(out, dtype=np.uint64)


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between uint64 hash vectors a (N,) and b (M,)."""
    x = np.bitwise_xor(a[:, None], b[None, :])
    return np.bitwise_count(x).astype(np.uint8)


# --------------------------------------------------------------------------- grouping
class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def assign_groups(records: list[ImageRecord], pairs: list[tuple[str, str]], burst_gap_s: float = 0) -> dict:
    """Union images sharing a capture id, flagged duplicate pairs, and (optionally) bursts."""
    idx = {r.rel(): i for i, r in enumerate(records)}
    uf = UnionFind(len(records))
    by_capture = defaultdict(list)
    for i, r in enumerate(records):
        by_capture[(r.label, r.capture_id)].append(i)
    n_capture_links = 0
    for members in by_capture.values():
        for j in members[1:]:
            uf.union(members[0], j)
            n_capture_links += 1
    n_pair_links = 0
    for a, b in pairs:
        if a in idx and b in idx:
            uf.union(idx[a], idx[b])
            n_pair_links += 1
    n_burst_links = 0
    if burst_gap_s > 0:
        by_class = defaultdict(list)
        for i, r in enumerate(records):
            if r.timestamp:
                by_class[r.label].append(i)
        for members in by_class.values():
            members.sort(key=lambda i: records[i].timestamp)
            for a, b in zip(members, members[1:]):
                if (records[b].timestamp - records[a].timestamp).total_seconds() <= burst_gap_s:
                    uf.union(a, b)
                    n_burst_links += 1
    roots = {}
    for i, r in enumerate(records):
        r.group = roots.setdefault(uf.find(i), len(roots))
    sizes = Counter(r.group for r in records)
    group_labels = defaultdict(set)
    for r in records:
        group_labels[r.group].add(r.label)
    return {
        "n_groups": len(roots),
        "capture_links": n_capture_links,
        "pair_links": n_pair_links,
        "burst_links": n_burst_links,
        "largest_group": max(sizes.values()),
        "groups_with_multiple_images": sum(1 for s in sizes.values() if s > 1),
        "images_in_multi_groups": sum(s for s in sizes.values() if s > 1),
        "cross_class_groups": [sorted(v) for v in group_labels.values() if len(v) > 1],
    }


def split_groups(records: list[ImageRecord], ratios: dict, seed: int) -> dict[str, list[ImageRecord]]:
    """Stratified, group-aware, deterministic split. A group never spans two splits."""
    group_members = defaultdict(list)
    for r in records:
        group_members[r.group].append(r)
    # A group is stratified under its majority class.
    by_class = defaultdict(list)
    for g, members in group_members.items():
        label = Counter(m.label for m in members).most_common(1)[0][0]
        by_class[label].append(g)
    rng = np.random.default_rng(seed)
    out = {s: [] for s in SPLITS}
    for label in sorted(by_class):
        groups = sorted(by_class[label])
        rng.shuffle(groups)
        # place big groups first so the ratios can still be met
        groups.sort(key=lambda g: -len(group_members[g]))
        total = sum(len(group_members[g]) for g in groups)
        target = {s: ratios[s] * total for s in SPLITS}
        count = {s: 0 for s in SPLITS}
        for g in groups:
            n = len(group_members[g])
            s = max(SPLITS, key=lambda s: (target[s] - count[s]) / max(target[s], 1e-9))
            count[s] += n
            out[s].extend(group_members[g])
    for s in SPLITS:
        out[s].sort(key=lambda r: r.rel())
    return out


# --------------------------------------------------------------------------- manifests
def read_duplicate_pairs(pairs_file: Path) -> list[tuple[str, str]]:
    if not pairs_file.is_file():
        raise DatasetError(
            f"{pairs_file} not found. Run the dataset audit first: python tools/audit_dataset.py")
    with open(pairs_file, newline="", encoding="utf-8") as fh:
        return [(row["a"], row["b"]) for row in csv.DictReader(fh) if row.get("use_for_grouping", "1") == "1"]


def read_exclusions(path_: Path) -> set[str]:
    if not path_.is_file():
        return set()
    with open(path_, newline="", encoding="utf-8") as fh:
        return {row["path"] for row in csv.DictReader(fh)}


def make_splits() -> dict:
    cfg = config.get_config()
    dcfg = cfg["dataset"]
    root, records, _ = discover()
    audit_dir = config.path("reports_dir") / "audit"
    excluded = read_exclusions(audit_dir / "excluded_images.csv")
    kept = [r for r in records if r.rel() not in excluded]
    pairs = read_duplicate_pairs(audit_dir / "duplicate_pairs.csv")
    ginfo = assign_groups(kept, pairs, dcfg.get("burst_max_gap_seconds", 0) or 0)
    if all(r.existing_split for r in kept) and {r.existing_split for r in kept} >= {"train", "test"}:
        log.warning("Dataset has predefined splits; they are respected (no re-splitting).")
        splits = {s: [r for r in kept if r.existing_split == s] for s in SPLITS}
    else:
        splits = split_groups(kept, dcfg["split_ratios"], dcfg["seed"])

    classes = sorted({r.label for r in kept})
    class_to_idx = {c: i for i, c in enumerate(classes)}
    splits_dir = config.path("splits_dir")
    splits_dir.mkdir(parents=True, exist_ok=True)
    for s, recs in splits.items():
        with open(splits_dir / f"{s}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["path", "label", "class_index", "group"])
            for r in recs:
                w.writerow([r.rel(), r.label, class_to_idx[r.label], r.group])
    # leakage check: no group in two splits
    group_split = defaultdict(set)
    for s, recs in splits.items():
        for r in recs:
            group_split[r.group].add(s)
    leaks = [g for g, ss in group_split.items() if len(ss) > 1]
    if leaks:
        raise DatasetError(f"Split leakage: {len(leaks)} groups appear in more than one split")
    save_labels(classes)
    summary = {
        "dataset_root": str(root),
        "seed": dcfg["seed"],
        "ratios": dcfg["split_ratios"],
        "classes": classes,
        "excluded_images": len(excluded),
        "grouping": ginfo,
        "counts": {s: dict(sorted(Counter(r.label for r in recs).items())) for s, recs in splits.items()},
        "totals": {s: len(recs) for s, recs in splits.items()},
        "groups_per_split": {s: len({r.group for r in recs}) for s, recs in splits.items()},
        "leaking_groups": 0,
    }
    (splits_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def save_labels(classes: list[str]) -> Path:
    labels_file = config.path("labels_file")
    labels_file.parent.mkdir(parents=True, exist_ok=True)
    labels_file.write_text(json.dumps({"classes": classes}, indent=2), encoding="utf-8")
    return labels_file


def load_labels(labels_file: str | Path | None = None) -> list[str]:
    p = Path(labels_file) if labels_file else config.path("labels_file")
    if not p.is_file():
        raise DatasetError(f"Label file missing: {p}. Train a model or copy models/labels.json.")
    try:
        classes = json.loads(p.read_text(encoding="utf-8"))["classes"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise DatasetError(f"Label file {p} is malformed: {e}") from e
    if not classes or len(set(classes)) != len(classes):
        raise DatasetError(f"Label file {p} must contain a list of unique class names.")
    return classes


def read_manifest(split: str) -> list[dict]:
    p = config.path("splits_dir") / f"{split}.csv"
    if not p.is_file():
        raise DatasetError(f"Split manifest {p} missing. Run: python -m src.dataset --make-splits")
    with open(p, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["abs_path"] = config.resolve_path(r["path"])
        r["class_index"] = int(r["class_index"])
    return rows


def load_arrays(rows: list[dict], image_size: int, workers: int = 8) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Decode + preprocess images (same function as inference). Unreadable images are
    reported and skipped - never silently."""
    def work(r):
        try:
            return preprocess_for_model(read_image(r["abs_path"]), image_size).astype(np.uint8), None
        except ImageReadError as e:
            return None, str(e)

    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(work, rows))
    xs, ys, paths = [], [], []
    for r, (x, err) in zip(rows, results):
        if err:
            log.error("Skipping unreadable image %s: %s", r["path"], err)
            continue
        xs.append(x)
        ys.append(r["class_index"])
        paths.append(r["path"])
    if not xs:
        raise DatasetError("No readable images in the requested split.")
    return np.stack(xs), np.array(ys, dtype=np.int64), paths


def main() -> None:
    from .logging_setup import setup_logging
    setup_logging("dataset")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-splits", action="store_true")
    args = ap.parse_args()
    if args.make_splits:
        summary = make_splits()
        print(json.dumps({k: summary[k] for k in ("totals", "counts", "groups_per_split", "grouping")}, indent=2))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

"""Dataset audit. Must be run (successfully) before splitting/training.

    python tools/audit_dataset.py [--dataset PATH] [--no-embeddings]

Produces
  reports/dataset_audit.md               human-readable audit
  reports/dataset_distribution.png       class counts
  reports/audit/contact_sheet.jpg        sample images per class
  reports/audit/duplicate_pairs.csv      exact / perceptual / embedding near-duplicate pairs
  reports/audit/dup_pairs_*.jpg          visual evidence for duplicate detection thresholds
  reports/audit/excluded_images.csv      images excluded from training, with the reason
  reports/audit/audit_summary.json       machine-readable summary
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src import config  # noqa: E402
from src.dataset import (assign_groups, capture_identity, dihedral_phashes, discover,  # noqa: E402
                         hamming_matrix)
from src.imaging import ImageReadError, read_image  # noqa: E402
from src.logging_setup import setup_logging  # noqa: E402

log = setup_logging("audit")


def inspect_file(rec) -> dict:
    info = {"rel": rec.rel(), "label": rec.label, "split": rec.existing_split, "ok": True, "error": None}
    raw = rec.path.read_bytes()
    info["bytes"] = len(raw)
    info["md5"] = hashlib.md5(raw).hexdigest()
    try:
        with Image.open(rec.path) as im:
            info["format"] = im.format
            info["mode"] = im.mode
            im.verify()
    except Exception as e:  # PIL raises many types for broken files
        info.update(ok=False, error=f"PIL: {e}", format=info.get("format", "unknown"))
        return info
    try:
        bgr = read_image(rec.path)
    except ImageReadError as e:
        info.update(ok=False, error=str(e))
        return info
    h, w = bgr.shape[:2]
    info["width"], info["height"] = w, h
    info["mean_brightness"] = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean())
    info["phashes"] = dihedral_phashes(bgr)
    return info


def compute_embeddings(infos: list[dict], records) -> np.ndarray:
    import tensorflow as tf
    from src.imaging import preprocess_for_model
    model = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False,
                                              weights="imagenet", pooling="avg")
    feats = []
    batch = []
    ok_recs = [r for r, i in zip(records, infos) if i["ok"]]
    for k, r in enumerate(ok_recs):
        batch.append(preprocess_for_model(read_image(r.path), 224))
        if len(batch) == 64 or k == len(ok_recs) - 1:
            x = tf.keras.applications.mobilenet_v2.preprocess_input(np.stack(batch))
            feats.append(model.predict(x, verbose=0))
            batch = []
    f = np.concatenate(feats).astype(np.float32)
    return f / np.linalg.norm(f, axis=1, keepdims=True).clip(1e-8)


def pair_sheet(pairs, title_fn, out_path: Path, max_pairs: int = 24):
    tiles = []
    for p in pairs[:max_pairs]:
        a = cv2.resize(read_image(config.resolve_path(p["a"])), (150, 150))
        b = cv2.resize(read_image(config.resolve_path(p["b"])), (150, 150))
        row = np.hstack([a, np.full((150, 4, 3), 255, np.uint8), b])
        bar = np.full((22, row.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, title_fn(p)[:48], (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        tiles.append(np.vstack([bar, row]))
    if not tiles:
        return False
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out_path), np.vstack(rows))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--no-embeddings", action="store_true", help="skip CNN-embedding near-duplicate search")
    args = ap.parse_args()
    t0 = time.time()
    dcfg = config.get_config()["dataset"]
    reports = config.path("reports_dir")
    audit_dir = reports / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    root, records, other_files = discover(args.dataset)
    log.info("Dataset root: %s  (%d images, %d non-image files)", root, len(records), len(other_files))
    infos = [inspect_file(r) for r in records]
    classes = sorted({r.label for r in records})
    counts = Counter(r.label for r in records)
    corrupt = [i for i in infos if not i["ok"]]
    ok = [i for i in infos if i["ok"]]
    ok_recs = [r for r, i in zip(records, infos) if i["ok"]]
    dims = Counter((i["width"], i["height"]) for i in ok)
    formats = Counter(i.get("format") for i in infos)
    ext_counts = Counter(r.path.suffix.lower() for r in records)
    splits_present = Counter(r.existing_split for r in records)

    # ---- exact duplicates
    by_md5 = defaultdict(list)
    for i in ok:
        by_md5[i["md5"]].append(i)
    exact_groups = [g for g in by_md5.values() if len(g) > 1]
    pairs = []
    for g in exact_groups:
        for other in g[1:]:
            pairs.append({"a": g[0]["rel"], "b": other["rel"], "method": "md5", "score": 0.0})

    # ---- perceptual hash (rotation/flip invariant)
    H = np.stack([i["phashes"] for i in ok])  # (N, 8)
    ident = H[:, 0]
    D = np.min(np.stack([hamming_matrix(ident, H[:, k]) for k in range(8)]), axis=0)
    np.fill_diagonal(D, 255)
    thr = dcfg["phash_max_hamming"]
    iu = np.argwhere(np.triu(D <= thr + 4, 1))  # keep a margin band for the evidence sheets
    phash_rows = []
    for a, b in iu:
        phash_rows.append({"a": ok[a]["rel"], "b": ok[b]["rel"], "method": "phash", "score": int(D[a, b])})
    # nearest-neighbour distance distribution
    nn_phash = D.min(axis=1)

    # ---- CNN embedding similarity
    emb_rows, nn_cos = [], None
    if not args.no_embeddings:
        log.info("Computing MobileNetV2 (ImageNet) embeddings for near-duplicate search ...")
        E = compute_embeddings(infos, records)
        S = E @ E.T
        np.fill_diagonal(S, -1)
        nn_cos = S.max(axis=1)
        ethr = dcfg["embedding_min_cosine"]
        for a, b in np.argwhere(np.triu(S >= ethr - 0.03, 1)):
            emb_rows.append({"a": ok[a]["rel"], "b": ok[b]["rel"], "method": "embedding", "score": round(float(S[a, b]), 4)})

    label_of = {i["rel"]: i["label"] for i in infos}
    all_pairs = pairs + phash_rows + emb_rows
    for p in all_pairs:
        p["same_class"] = int(label_of[p["a"]] == label_of[p["b"]])
        if p["method"] == "md5":
            use = True
        elif p["method"] == "phash":
            use = p["score"] <= thr
        else:
            use = p["score"] >= dcfg["embedding_min_cosine"]
        p["use_for_grouping"] = int(use)
    with open(audit_dir / "duplicate_pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["a", "b", "method", "score", "same_class", "use_for_grouping"])
        w.writeheader()
        w.writerows(all_pairs)

    # ---- evidence sheets (to justify thresholds visually)
    ph_used = sorted([p for p in phash_rows if p["use_for_grouping"]], key=lambda p: -p["score"])
    ph_border = sorted([p for p in phash_rows if not p["use_for_grouping"]], key=lambda p: p["score"])
    pair_sheet(ph_used, lambda p: f"phash d={p['score']} {Path(p['a']).parent.name}", audit_dir / "dup_pairs_phash_used_weakest.jpg")
    pair_sheet(ph_border, lambda p: f"phash d={p['score']} (NOT grouped)", audit_dir / "dup_pairs_phash_borderline.jpg")
    if emb_rows:
        em_used = sorted([p for p in emb_rows if p["use_for_grouping"]], key=lambda p: p["score"])
        em_border = sorted([p for p in emb_rows if not p["use_for_grouping"]], key=lambda p: -p["score"])
        pair_sheet(em_used, lambda p: f"cos={p['score']:.3f} {Path(p['a']).parent.name}", audit_dir / "dup_pairs_embedding_used_weakest.jpg")
        pair_sheet(em_border, lambda p: f"cos={p['score']:.3f} (NOT grouped)", audit_dir / "dup_pairs_embedding_borderline.jpg")

    # ---- filename-derived capture ids
    cap_groups = defaultdict(list)
    for r in records:
        cap_groups[(r.label, r.capture_id)].append(r.path.name)
    cap_multi = {k: v for k, v in cap_groups.items() if len(v) > 1}
    copy_named = [r.rel() for r in records if "copy" in r.path.name.lower() or r.path.name.lower().count("(custom)") > 1]

    # ---- timestamps (burst analysis)
    gaps = defaultdict(list)
    for c in classes:
        ts = sorted(r.timestamp for r in records if r.label == c and r.timestamp)
        gaps[c] = [(b - a).total_seconds() for a, b in zip(ts, ts[1:])]
    no_ts = sum(1 for r in records if r.timestamp is None)
    timestamp_date_range = {c: [str(min(r.timestamp for r in records if r.label == c and r.timestamp).date()),
                                str(max(r.timestamp for r in records if r.label == c and r.timestamp).date())]
                            for c in classes if any(r.timestamp for r in records if r.label == c)}

    # ---- grouping effect (what the split step will do)
    good_recs = ok_recs
    used_pairs = [(p["a"], p["b"]) for p in all_pairs if p["use_for_grouping"]]
    ginfo = assign_groups(good_recs, used_pairs, dcfg.get("burst_max_gap_seconds", 0) or 0)
    group_sizes = Counter(r.group for r in good_recs)
    sweep = []
    if emb_rows:
        base = [(p["a"], p["b"]) for p in all_pairs if p["method"] != "embedding" and p["use_for_grouping"]]
        for t in (0.97, 0.95, 0.93, 0.91, 0.90, 0.89, 0.88):
            if t < dcfg["embedding_min_cosine"] - 0.03:
                continue
            band = [p for p in emb_rows if p["score"] >= t]
            gi = assign_groups(list(good_recs), base + [(p["a"], p["b"]) for p in band])
            sweep.append({"threshold": t, "groups": gi["n_groups"], "largest_group": gi["largest_group"],
                          "cross_class_pairs": sum(1 for p in band if not p["same_class"]),
                          "cross_class_groups": len(gi["cross_class_groups"])})
        # restore the groups for the configured thresholds
        assign_groups(good_recs, used_pairs, dcfg.get("burst_max_gap_seconds", 0) or 0)
    lower_band_cross = sum(1 for p in emb_rows if not p["same_class"])
    method_counts = Counter(p["method"] for p in all_pairs if p["use_for_grouping"])
    cross_class_pairs = [p for p in all_pairs if p["use_for_grouping"] and not p["same_class"]]

    # ---- exclusions: only corrupt files and cross-class exact duplicates (label conflict)
    excluded = [{"path": i["rel"], "reason": f"unreadable: {i['error']}"} for i in corrupt]
    for g in exact_groups:
        if len({x["label"] for x in g}) > 1:
            excluded += [{"path": x["rel"], "reason": "identical file present in several classes (label conflict)"} for x in g]
    with open(audit_dir / "excluded_images.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "reason"])
        w.writeheader()
        w.writerows(excluded)

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(classes, [counts[c] for c in classes], color="#4a7c3a")
    ax.set_ylabel("images")
    ax.set_title(f"Images per class (total {len(records)})")
    for k, c in enumerate(classes):
        ax.text(k, counts[c], str(counts[c]), ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(reports / "dataset_distribution.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2 if nn_cos is not None else 1, figsize=(11, 4))
    axes = np.atleast_1d(axes)
    axes[0].hist(nn_phash, bins=range(0, 34), color="#666")
    axes[0].axvline(thr + 0.5, color="r", ls="--", label=f"grouping threshold <= {thr}")
    axes[0].set_title("Nearest-neighbour pHash distance (rot/flip invariant)")
    axes[0].legend()
    if nn_cos is not None:
        axes[1].hist(nn_cos, bins=60, color="#666")
        axes[1].axvline(dcfg["embedding_min_cosine"], color="r", ls="--", label=f"grouping threshold >= {dcfg['embedding_min_cosine']}")
        axes[1].set_title("Nearest-neighbour CNN-embedding cosine")
        axes[1].legend()
    plt.tight_layout()
    plt.savefig(audit_dir / "near_duplicate_distributions.png", dpi=110)
    plt.close(fig)

    # contact sheet
    rng = np.random.default_rng(dcfg["seed"])
    rows_img = []
    for c in classes:
        recs_c = [r for r in ok_recs if r.label == c]
        pick = rng.choice(len(recs_c), size=min(6, len(recs_c)), replace=False)
        tiles = [cv2.resize(read_image(recs_c[k].path), (140, 140)) for k in pick]
        while len(tiles) < 6:
            tiles.append(np.full((140, 140, 3), 255, np.uint8))
        label = np.full((140, 170, 3), 255, np.uint8)
        cv2.putText(label, c[:16], (4, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        rows_img.append(np.hstack([label] + tiles))
    cv2.imwrite(str(audit_dir / "contact_sheet.jpg"), np.vstack(rows_img))

    # ---- summary + markdown
    imbalance = max(counts.values()) / max(1, min(counts.values()))
    summary = {
        "dataset_root": str(root),
        "classes": classes,
        "counts": dict(sorted(counts.items())),
        "total_images": len(records),
        "non_image_files": [str(p) for p in other_files],
        "extensions": dict(ext_counts),
        "formats": {str(k): v for k, v in formats.items()},
        "dimensions": {f"{w}x{h}": n for (w, h), n in dims.most_common()},
        "corrupt": [{"path": i["rel"], "error": i["error"]} for i in corrupt],
        "existing_splits": {str(k): v for k, v in splits_present.items()},
        "imbalance_ratio_max_min": round(imbalance, 3),
        "exact_duplicate_groups": len(exact_groups),
        "exact_duplicate_extra_files": sum(len(g) - 1 for g in exact_groups),
        "filename_capture_groups": len(cap_multi),
        "copy_named_files": len(copy_named),
        "grouping_pairs_by_method": dict(method_counts),
        "cross_class_near_duplicate_pairs": len(cross_class_pairs),
        "grouping": ginfo,
        "group_size_histogram": dict(sorted(Counter(group_sizes.values()).items())),
        "files_without_timestamp": no_ts,
        "timestamp_date_range": timestamp_date_range,
        "median_gap_seconds": {c: (float(np.median(g)) if g else None) for c, g in gaps.items()},
        "fraction_gaps_le_5s": {c: (round(float(np.mean(np.array(g) <= 5)), 3) if g else None) for c, g in gaps.items()},
        "phash_threshold": thr,
        "embedding_threshold": None if args.no_embeddings else dcfg["embedding_min_cosine"],
        "excluded": len(excluded),
        "embedding_threshold_sweep": sweep,
        "cross_class_pairs_in_scanned_band": lower_band_cross,
        "status": "COMPLETED",
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (audit_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    write_markdown(summary, reports, cap_multi, copy_named, cross_class_pairs, exact_groups, mean_brightness={
        c: float(np.mean([i["mean_brightness"] for i in ok if i["label"] == c])) for c in classes})
    log.info("Audit complete in %.1fs -> %s", time.time() - t0, reports / "dataset_audit.md")
    print(json.dumps({k: summary[k] for k in ("counts", "dimensions", "corrupt", "exact_duplicate_groups",
                                              "grouping_pairs_by_method", "grouping", "excluded")}, indent=2, default=str))


def write_markdown(s, reports, cap_multi, copy_named, cross_class_pairs, exact_groups, mean_brightness):
    L = []
    a = L.append
    a("# Dataset Audit Report\n")
    a(f"Generated by `tools/audit_dataset.py`. Status: **{s['status']}** ({s['runtime_seconds']} s)\n")
    a(f"- Dataset root: `{s['dataset_root']}`")
    a(f"- Total images: **{s['total_images']}**; classes: **{len(s['classes'])}**")
    a(f"- File extensions: {s['extensions']}; decoded formats: {s['formats']}")
    a(f"- Non-image files: {len(s['non_image_files'])}")
    a(f"- Existing train/val/test folders: {'none (flat class folders)' if list(s['existing_splits'].keys()) == ['None'] else s['existing_splits']}")
    a(f"- Metadata files (CSV/JSON annotations): {'none found' if not s['non_image_files'] else s['non_image_files']}\n")
    a("## Classes\n")
    a("| Class | Images | Mean brightness |\n|---|---:|---:|")
    for c in s["classes"]:
        a(f"| {c} | {s['counts'][c]} | {mean_brightness[c]:.1f} |")
    a(f"\nImbalance ratio (max/min): **{s['imbalance_ratio_max_min']}** - "
      + ("balanced; class weights are not required." if s["imbalance_ratio_max_min"] <= 1.5 else "imbalanced; class weights will be used."))
    a("\n![distribution](dataset_distribution.png)\n")
    a("## Image dimensions\n")
    a("| W x H | count |\n|---|---:|")
    dims = list(s["dimensions"].items())
    for k, v in dims[:3]:
        a(f"| {k} | {v} |")
    if len(dims) > 3:
        a(f"| {len(dims) - 3} other sizes (irregular crops, e.g. {', '.join(k for k, _ in dims[3:6])}) | {sum(v for _, v in dims[3:])} |")
    a(f"\nFull list in `audit/audit_summary.json`.")
    a("\nImages are small and pre-resized by the dataset authors (the `(Custom)` filename suffix). "
      "Aspect ratios differ (portrait, landscape, square); the pipeline resizes all to 224x224 without "
      "preserving aspect ratio, identically in training and inference.\n")
    a("## Corrupt / unreadable images\n")
    a("None." if not s["corrupt"] else "\n".join(f"- `{c['path']}`: {c['error']}" for c in s["corrupt"]))
    a("\n## Duplicates and leakage risk\n")
    a(f"- Exact byte-identical duplicate groups (MD5): **{s['exact_duplicate_groups']}** "
      f"({s['exact_duplicate_extra_files']} redundant files)")
    for g in exact_groups[:20]:
        a(f"  - " + ", ".join(f"`{x['rel'].split('/')[-2]}/{x['rel'].split('/')[-1]}`" for x in g))
    if len(exact_groups) > 20:
        a(f"  - ... {len(exact_groups) - 20} more (see `audit/duplicate_pairs.csv`, method=md5)")
    a(f"- Files whose names indicate copies (`- Copy`, double `(Custom)`): **{len(copy_named)}**")
    a(f"- Filename capture-id collisions (same timestamp in the same class, e.g. `X (Custom).jpg` vs "
      f"`X (Custom) (Custom).jpg`): **{len(cap_multi)}** groups")
    for k, v in list(cap_multi.items())[:8]:
        a(f"  - {k[0]} / `{k[1]}`: " + ", ".join(f"`{n}`" for n in v))
    a(f"- Near-duplicate pairs used for grouping, by method: {s['grouping_pairs_by_method']} "
      f"(pHash distance <= {s['phash_threshold']} over all 8 rotations/flips; "
      f"MobileNetV2-ImageNet embedding cosine >= {s['embedding_threshold']})")
    a(f"- Near-duplicate pairs **across different classes**: **{s['cross_class_near_duplicate_pairs']}**")
    for p in cross_class_pairs[:10]:
        a(f"  - `{p['a']}` <-> `{p['b']}` ({p['method']} {p['score']})")
    a("\nEvidence images for the thresholds: `audit/dup_pairs_*_used_weakest.jpg` (weakest pairs that ARE grouped) and "
      "`audit/dup_pairs_*_borderline.jpg` (strongest pairs that are NOT grouped). Distributions: "
      "`audit/near_duplicate_distributions.png`.\n")
    if s["embedding_threshold_sweep"]:
        a("### How the near-duplicate thresholds were chosen\n")
        a("Perceptual hashing proved unreliable on this dataset: because every photo is a single leaf on a plain "
          "background, pHash distances of 2-8 already occur between images of *different classes*. Only pHash "
          "distance 0 is used. CNN-embedding similarity separates much better. Visual inspection of random pairs "
          "(`audit/dup_pairs_embedding_*.jpg`) showed that pairs with cosine >= ~0.91 are the same physical leaf "
          "(burst shots / re-saves / slight re-positioning), 0.88-0.91 is mostly the same leaf, and below 0.88 "
          "cross-class pairs start to appear. Grouping is deliberately conservative (grouping two different leaves "
          "only costs split granularity; missing a duplicate causes leakage).\n")
        a("| cosine threshold | groups | largest group | cross-class pairs >= threshold | cross-class groups |\n|---:|---:|---:|---:|---:|")
        for row in s["embedding_threshold_sweep"]:
            a(f"| {row['threshold']} | {row['groups']} | {row['largest_group']} | {row['cross_class_pairs']} | {row['cross_class_groups']} |")
        a(f"\nSelected: **{s['embedding_threshold']}**. Cross-class pairs in the whole scanned band (>= threshold - 0.03): "
          f"{s['cross_class_pairs_in_scanned_band']}.\n")
    g = s["grouping"]
    a("### Resulting leakage groups\n")
    a(f"All images connected by any of the links above are placed in the same group; a group is never split "
      f"between train/val/test.\n")
    a(f"- groups: **{g['n_groups']}** for {sum(s['counts'].values()) - len(s['corrupt'])} readable images")
    a(f"- groups with >1 image: {g['groups_with_multiple_images']} (covering {g['images_in_multi_groups']} images); largest group: {g['largest_group']}")
    a(f"- group-size histogram: {s['group_size_histogram']}")
    a(f"- groups containing more than one class: {len(g['cross_class_groups'])} {g['cross_class_groups'][:5]}")
    a("\n## Capture sessions (timestamps in filenames)\n")
    a(f"Files without a parseable timestamp: {s['files_without_timestamp']}\n")
    a("| Class | date range | median gap between consecutive photos (s) | share of gaps <= 5 s |\n|---|---|---:|---:|")
    for c in s["classes"]:
        dr = s["timestamp_date_range"].get(c, ["?", "?"])
        a(f"| {c} | {dr[0]} .. {dr[1]} | {s['median_gap_seconds'][c]} | {s['fraction_gaps_le_5s'][c]} |")
    a("\nEach class was photographed in its own session(s) on different dates. Photos taken seconds apart are "
      "often the same leaf re-positioned. The audit relies on content similarity (pHash + embeddings) to catch "
      "these rather than grouping purely by time, because a class-wide time grouping would collapse whole classes "
      "into one group and make a stratified split impossible.\n")
    a("**Class/session confound (limitation):** because every class comes from different capture sessions "
      "(different dates, backgrounds, lighting), a CNN can partially learn session cues (background colour, "
      "illumination) rather than disease morphology. Test accuracy on this dataset is therefore likely to be "
      "optimistic relative to new webcam images; deployment-condition testing is required.\n")
    a("## Exclusions\n")
    a(f"Excluded images: **{s['excluded']}** (only unreadable files and byte-identical files with conflicting labels "
      "are excluded; duplicates are *grouped*, not deleted). List: `audit/excluded_images.csv`.\n")
    a("## Samples\n\n![contact sheet](audit/contact_sheet.jpg)\n")
    (reports / "dataset_audit.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

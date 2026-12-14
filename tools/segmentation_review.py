"""Segmentation / affected-area review on dataset images (uses TRUE labels; no CNN involved).

    python tools/segmentation_review.py --split val --per-class 6
    python tools/segmentation_review.py --split test --all       # final reporting run

Writes reports/segmentation/<split>_overlays.jpg and <split>_stats.json/.md. The overlay
sheet is the visual evidence of whether segmentation works on representative images.
Tuning was done on train/val; the test split is only used for the final numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.dataset import read_manifest  # noqa: E402
from src.imaging import read_image  # noqa: E402
from src.segmentation import overlay, segment_leaf  # noqa: E402
from src.severity import estimate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--per-class", type=int, default=6, help="images per class in the overlay sheet")
    ap.add_argument("--all", action="store_true", help="compute statistics on every image of the split")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = config.path("reports_dir") / "segmentation"
    out.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(args.split)
    by = defaultdict(list)
    for r in rows:
        by[r["label"]].append(r)
    rng = np.random.default_rng(args.seed)
    stats = {}
    sheet_rows = []
    for label in sorted(by):
        items = by[label]
        order = rng.permutation(len(items))
        chosen = order if args.all else order[: max(args.per_class, 30)]
        pcts, fails, reasons, tiles = [], 0, defaultdict(int), []
        for n, k in enumerate(chosen):
            img = read_image(items[k]["abs_path"])
            seg = segment_leaf(img)
            sev = estimate(seg, label, uncertain=False)
            if not seg.ok:
                fails += 1
                reasons[seg.reason.split(" - ")[0]] += 1
            if sev.available:
                pcts.append(sev.affected_area_percent)
            if n < args.per_class:
                vis = overlay(seg, sev.affected_mask)
                vis = cv2.resize(vis, (180, 180))
                txt = f"{sev.affected_area_percent:.0f}%" if sev.available else ("SEG FAIL" if not seg.ok else "n/a")
                cv2.putText(vis, txt, (4, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 3)
                cv2.putText(vis, txt, (4, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
                orig = cv2.resize(img, (180, 180))
                tiles.append(np.hstack([orig, vis]))
        stats[label] = {
            "n": int(len(chosen)), "segmentation_failures": fails, "failure_rate": round(fails / len(chosen), 3),
            "failure_reasons": dict(reasons), "severity_available": len(pcts),
            "affected_pct_median": round(float(np.median(pcts)), 1) if pcts else None,
            "affected_pct_iqr": [round(float(np.percentile(pcts, 25)), 1), round(float(np.percentile(pcts, 75)), 1)] if pcts else None,
        }
        lab_tile = np.full((180, 150, 3), 255, np.uint8)
        cv2.putText(lab_tile, label[:15], (4, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        while len(tiles) < args.per_class:
            tiles.append(np.full((180, 360, 3), 255, np.uint8))
        sheet_rows.append(np.hstack([lab_tile] + tiles[: args.per_class]))
        print(label, stats[label])
    cv2.imwrite(str(out / f"{args.split}_overlays.jpg"), np.vstack(sheet_rows))
    (out / f"{args.split}_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    md = [f"# Segmentation / affected-area review - split `{args.split}`\n",
          "Uses the TRUE class label to pick the applicability rule (no CNN involved). Affected % is the "
          "image-processing estimate of visible discolouration; there is no ground truth to compare with.\n",
          "| Class | images | seg. failures | failure rate | severity available | median affected % | IQR |",
          "|---|---:|---:|---:|---:|---:|---|"]
    for c, s in stats.items():
        md.append(f"| {c} | {s['n']} | {s['segmentation_failures']} | {s['failure_rate']:.1%} | {s['severity_available']} | "
                  f"{s['affected_pct_median'] if s['affected_pct_median'] is not None else 'n/a'} | {s['affected_pct_iqr'] or 'n/a'} |")
    md.append(f"\nOverlay sheet: `{args.split}_overlays.jpg` (left: original; right: leaf outline in green, "
              "estimated affected pixels in magenta).")
    (out / f"{args.split}_review.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

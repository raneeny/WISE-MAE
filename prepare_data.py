"""
Generate slide_labels.csv and 80/20 pretrain/downstream split
==============================================================
Scans LUAD and LUSC patch folders, assigns labels:
    LUAD = 0
    LUSC = 1

Then splits slides:
    80% → pretrain_slides.txt   (used for MAE / GCMAE pretraining)
    20% → downstream_slides.txt (used for CLAM evaluation)

This matches WISE-MAE paper Section 4.2:
    "we use approximately 80% of slides for MAE pretraining...
     the remaining 20% used for downstream evaluation"

Usage:
    python prepare_data.py \\
        --luad_dir /patches/exp1_wavelet/LUAD \\
        --lusc_dir /patches/exp1_wavelet/LUSC \\
        --output_dir ./data_splits

Outputs:
    data_splits/slide_labels.csv       ← all slides with labels
    data_splits/pretrain_slides.txt    ← 80% slide IDs for MAE training
    data_splits/downstream_slides.txt  ← 20% slide IDs for CLAM
    data_splits/split_summary.txt      ← human-readable summary
"""

import os
import csv
import argparse
import random
from pathlib import Path
from collections import defaultdict


def get_slide_ids(patch_dir: str) -> list:
    """
    Extract unique slide IDs from patch filenames.
    Filename pattern: <slide_id>_patch_NNN.png
    """
    slide_ids = set()
    for p in Path(patch_dir).rglob("*.png"):
        parts = p.stem.rsplit("_patch_", 1)
        if len(parts) == 2:
            slide_ids.add(parts[0])
    return sorted(slide_ids)


def prepare_data(args):
    print(f"\n{'='*60}")
    print(f"Data Preparation")
    print(f"LUAD dir : {args.luad_dir}  (label=0)")
    print(f"LUSC dir : {args.lusc_dir}  (label=1)")
    print(f"Output   : {args.output_dir}")
    print(f"Split    : {int(args.pretrain_ratio*100)}% pretrain / "
          f"{int((1-args.pretrain_ratio)*100)}% downstream")
    print(f"Seed     : {args.seed}")
    print(f"{'='*60}\n")

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Collect slide IDs ────────────────────────────────────────────────────
    luad_ids = get_slide_ids(args.luad_dir)
    lusc_ids = get_slide_ids(args.lusc_dir)

    print(f"LUAD slides found: {len(luad_ids)}")
    print(f"LUSC slides found: {len(lusc_ids)}")

    if len(luad_ids) == 0:
        raise ValueError(f"No patches found in {args.luad_dir}. "
                         "Check the path and that extraction has been run.")
    if len(lusc_ids) == 0:
        raise ValueError(f"No patches found in {args.lusc_dir}. "
                         "Check the path and that extraction has been run.")

    # ── Build labels dict ────────────────────────────────────────────────────
    all_slides = {}
    for sid in luad_ids:
        all_slides[sid] = 0   # LUAD = 0
    for sid in lusc_ids:
        all_slides[sid] = 1   # LUSC = 1

    # ── Save slide_labels.csv (all slides) ───────────────────────────────────
    labels_path = os.path.join(args.output_dir, "slide_labels.csv")
    with open(labels_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slide_id", "label"])
        for sid, label in sorted(all_slides.items()):
            writer.writerow([sid, label])
    print(f"\n✓ slide_labels.csv saved: {labels_path}")
    print(f"  Total slides: {len(all_slides)}  "
          f"(LUAD={len(luad_ids)}, LUSC={len(lusc_ids)})")

    # ── 80/20 split — stratified by class ───────────────────────────────────
    # Split within each class to keep class balance in both sets
    rng = random.Random(args.seed)

    luad_shuffled = luad_ids.copy()
    lusc_shuffled = lusc_ids.copy()
    rng.shuffle(luad_shuffled)
    rng.shuffle(lusc_shuffled)

    luad_pretrain_n = int(len(luad_shuffled) * args.pretrain_ratio)
    lusc_pretrain_n = int(len(lusc_shuffled) * args.pretrain_ratio)

    luad_pretrain    = luad_shuffled[:luad_pretrain_n]
    luad_downstream  = luad_shuffled[luad_pretrain_n:]
    lusc_pretrain    = lusc_shuffled[:lusc_pretrain_n]
    lusc_downstream  = lusc_shuffled[lusc_pretrain_n:]

    pretrain_slides    = sorted(luad_pretrain + lusc_pretrain)
    downstream_slides  = sorted(luad_downstream + lusc_downstream)

    # ── Save split files ─────────────────────────────────────────────────────
    pretrain_path = os.path.join(args.output_dir, "pretrain_slides.txt")
    with open(pretrain_path, "w") as f:
        f.write("\n".join(pretrain_slides))
    print(f"\n✓ pretrain_slides.txt saved: {pretrain_path}")
    print(f"  Pretrain slides: {len(pretrain_slides)}  "
          f"(LUAD={len(luad_pretrain)}, LUSC={len(lusc_pretrain)})")

    downstream_path = os.path.join(args.output_dir, "downstream_slides.txt")
    with open(downstream_path, "w") as f:
        f.write("\n".join(downstream_slides))
    print(f"\n✓ downstream_slides.txt saved: {downstream_path}")
    print(f"  Downstream slides: {len(downstream_slides)}  "
          f"(LUAD={len(luad_downstream)}, LUSC={len(lusc_downstream)})")

    # ── Also save a downstream_labels.csv (labels for downstream only) ───────
    downstream_labels_path = os.path.join(args.output_dir, "downstream_labels.csv")
    with open(downstream_labels_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slide_id", "label"])
        for sid in sorted(downstream_slides):
            writer.writerow([sid, all_slides[sid]])
    print(f"\n✓ downstream_labels.csv saved: {downstream_labels_path}")

    # ── Human-readable summary ───────────────────────────────────────────────
    summary = f"""DATA SPLIT SUMMARY
==================
Generated by: prepare_data.py
Seed: {args.seed}
Pretrain ratio: {args.pretrain_ratio} ({int(args.pretrain_ratio*100)}%)

TOTAL SLIDES
  LUAD (label=0): {len(luad_ids)}
  LUSC (label=1): {len(lusc_ids)}
  Total         : {len(all_slides)}

PRETRAIN SET ({len(pretrain_slides)} slides) → used for MAE / GCMAE
  LUAD: {len(luad_pretrain)}
  LUSC: {len(lusc_pretrain)}

DOWNSTREAM SET ({len(downstream_slides)} slides) → used for CLAM
  LUAD: {len(luad_downstream)}
  LUSC: {len(lusc_downstream)}

FILES
  slide_labels.csv        → all slides + labels
  pretrain_slides.txt     → slide IDs for MAE pretraining
  downstream_slides.txt   → slide IDs for CLAM
  downstream_labels.csv   → labels for downstream slides only

NOTE: MAE pretraining uses NO labels.
      CLAM evaluation uses downstream_labels.csv only.
"""
    summary_path = os.path.join(args.output_dir, "split_summary.txt")
    with open(summary_path, "w") as f:
        f.write(summary)
    print(f"\n✓ split_summary.txt saved: {summary_path}")
    print(f"\n{summary}")

    return {
        "pretrain_slides":   pretrain_slides,
        "downstream_slides": downstream_slides,
        "all_slides":        all_slides,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate slide labels CSV and 80/20 pretrain/downstream split"
    )
    parser.add_argument("--luad_dir", type=str, required=True,
                        help="Patch directory for LUAD (any strategy folder works, "
                             "slide IDs are the same across strategies)")
    parser.add_argument("--lusc_dir", type=str, required=True,
                        help="Patch directory for LUSC")
    parser.add_argument("--output_dir", type=str, default="./data_splits",
                        help="Where to save the CSV and split files")
    parser.add_argument("--pretrain_ratio", type=float, default=0.8,
                        help="Fraction of slides for MAE pretraining (default 0.8)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()
    prepare_data(args)


if __name__ == "__main__":
    main()

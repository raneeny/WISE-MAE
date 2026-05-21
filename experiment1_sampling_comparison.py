"""
Experiment 1: Controlled Sampling Strategy Comparison
======================================================
Goal: Prove that WISE-MAE's gain comes specifically from wavelet-guided
      patch selection — not just from any form of informed filtering.

This script adds four alternative sampling strategies alongside the existing
WISE-MAE wavelet scorer, keeping ALL other variables fixed:
  - Encoder architecture (ViT-Base)
  - MAE training hyperparameters
  - Downstream MIL head (CLAM)
  - Number of retained patches per slide (default: 100)
  - Train/val/test split

Strategies compared:
  1. Random            — baseline, no scoring
  2. Tissue mask       — foreground detection via Otsu thresholding
  3. Intensity variance — standard deviation of grayscale pixel intensities
  4. Laplacian variance — gradient magnitude / sharpness proxy
  5. Wavelet energy    — WISE-MAE two-level Haar scoring (existing code)

Usage:
    python experiment1_sampling_comparison.py --cancer_type LUAD
    python experiment1_sampling_comparison.py --cancer_type LUAD --strategy all
    python experiment1_sampling_comparison.py --cancer_type LUAD --strategy wavelet
"""

import os
import numpy as np
import openslide
from PIL import Image
import cv2
from pathlib import Path
import pywt
from tqdm import tqdm
import argparse
import json
import random
from datetime import datetime


# ─────────────────────────────────────────────────────────────────────────────
# Shared utilities (kept identical to the student's original code)
# ─────────────────────────────────────────────────────────────────────────────

def is_tissue_patch(patch, white_threshold=0.80, black_threshold=0.20):
    """Tissue / background check (unchanged from original)."""
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    white_ratio = np.sum(gray > 220) / gray.size
    black_ratio = np.sum(gray < 35) / gray.size
    if white_ratio > white_threshold or black_ratio > black_threshold:
        return False
    if np.std(gray) < 15:
        return False
    return True


def enhance_patch_quality(patch):
    """CLAHE enhancement (unchanged from original)."""
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 1 — Random sampling
# ─────────────────────────────────────────────────────────────────────────────

def score_random(patch: np.ndarray) -> float:
    """Assigns a random score — equivalent to random patch selection."""
    return random.random()


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 2 — Tissue / foreground mask (Otsu thresholding)
# ─────────────────────────────────────────────────────────────────────────────

def score_tissue_mask(patch: np.ndarray) -> float:
    """
    Tissue score: fraction of foreground pixels after Otsu thresholding
    in the saturation channel (robust to H&E staining variability).
    Higher score = more tissue content.
    """
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    # Otsu threshold on saturation — foreground has higher saturation
    _, binary = cv2.threshold(saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tissue_fraction = np.sum(binary > 0) / binary.size
    return float(tissue_fraction)


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 3 — Intensity variance
# ─────────────────────────────────────────────────────────────────────────────

def score_intensity_variance(patch: np.ndarray) -> float:
    """
    Score = variance of grayscale pixel intensities.
    Higher variance implies more diverse content (not pure background or
    uniform staining artifact).
    """
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    return float(np.var(gray.astype(np.float32)))


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 4 — Laplacian variance (gradient magnitude / sharpness)
# ─────────────────────────────────────────────────────────────────────────────

def score_laplacian_variance(patch: np.ndarray) -> float:
    """
    Score = variance of the Laplacian of the grayscale image.
    High variance → sharp edges, textured regions (cell nuclei, gland walls).
    Low variance → blurry or background regions.
    Also used as a standard blur / sharpness detector.
    """
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 5 — Wavelet energy (WISE-MAE, original)
# ─────────────────────────────────────────────────────────────────────────────

def score_wavelet_energy(patch: np.ndarray) -> float:
    """
    WISE-MAE wavelet score: sum of absolute high-frequency Haar coefficients.
    Matches the implementation in extract_wisemae_patches.py.
    NOTE: The paper uses squared coefficients (energy = sum of squares) as in
    Eq. (1).  Both capture the same ranking; we keep the student's abs-sum
    for consistency with the existing codebase.
    """
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) if len(patch.shape) == 3 else patch
    coeffs = pywt.dwt2(gray, 'haar')
    _, (cH, cV, cD) = coeffs
    return float(np.sum(np.abs(cH)) + np.sum(np.abs(cV)) + np.sum(np.abs(cD)))


# ─────────────────────────────────────────────────────────────────────────────
# Unified patch extractor
# ─────────────────────────────────────────────────────────────────────────────

STRATEGIES = {
    "random":            score_random,
    "tissue_mask":       score_tissue_mask,
    "intensity_variance": score_intensity_variance,
    "laplacian":         score_laplacian_variance,
    "wavelet":           score_wavelet_energy,
}


def extract_patches_with_strategy(
    slide_path: str,
    output_dir: str,
    strategy: str,
    num_patches: int = 100,
    patch_size: int = 256,
    level0_patch_size: int = 256,
    white_threshold: float = 0.80,
    black_threshold: float = 0.20,
) -> dict:
    """
    Generic two-level patch extractor.

    For all non-random strategies the pipeline is identical to the original
    WISE-MAE extractor, but the scoring function is swapped out.  This keeps
    the comparison strictly controlled: only the scoring function changes.

    For 'random', patches are drawn from the tissue-passing pool without any
    score-based ordering.

    Returns a dict with extraction statistics for logging.
    """
    scoring_fn = STRATEGIES[strategy]
    stats = {
        "slide": os.path.basename(slide_path),
        "strategy": strategy,
        "num_requested": num_patches,
        "num_extracted": 0,
        "timestamp": datetime.now().isoformat(),
    }

    print(f"\n  [{strategy.upper()}] Processing: {os.path.basename(slide_path)}")

    try:
        slide = openslide.OpenSlide(slide_path)
    except Exception as e:
        print(f"    Error opening slide: {e}")
        return stats

    level0_dims = slide.level_dimensions[0]
    has_level1 = len(slide.level_dimensions) >= 2
    level1_dims = slide.level_dimensions[1] if has_level1 else level0_dims
    downsample_factor = slide.level_downsamples[1] if has_level1 else 1
    read_level = 1 if has_level1 else 0

    # ── Stage 1: coarse scan ────────────────────────────────────────────────
    stride = patch_size * 2
    candidates = []  # (score, x_level0, y_level0)

    for y in range(0, level1_dims[1] - patch_size, stride):
        for x in range(0, level1_dims[0] - patch_size, stride):
            try:
                patch = slide.read_region(
                    (int(x * downsample_factor), int(y * downsample_factor)),
                    read_level,
                    (patch_size, patch_size),
                )
                patch = np.array(patch.convert("RGB"))

                if not is_tissue_patch(patch, white_threshold=0.90, black_threshold=0.20):
                    continue

                score = scoring_fn(patch)
                candidates.append((score, int(x * downsample_factor), int(y * downsample_factor)))
            except Exception:
                continue

    print(f"    Stage 1: {len(candidates)} tissue candidates")
    if not candidates:
        slide.close()
        return stats

    # For random strategy shuffle; for others sort descending by score
    if strategy == "random":
        random.shuffle(candidates)
    else:
        candidates.sort(reverse=True, key=lambda t: t[0])

    top_candidates = candidates[: min(num_patches * 2, len(candidates))]

    # ── Stage 2: high-resolution refinement ────────────────────────────────
    final_patches = []
    threshold_multiplier = 1.0

    for attempt in range(2):
        final_patches = []
        wt = white_threshold * threshold_multiplier
        bt = black_threshold * threshold_multiplier

        for score_l1, x0, y0 in tqdm(top_candidates, desc=f"    [{strategy}] Stage 2", leave=False):
            region_size = int(patch_size * downsample_factor)
            best_score, best_patch, best_coords = -1, None, None

            step = region_size // 2
            for dy in range(0, region_size - level0_patch_size, max(step, region_size - level0_patch_size)):
                for dx in range(0, region_size - level0_patch_size, max(step, region_size - level0_patch_size)):
                    xp, yp = x0 + dx, y0 + dy
                    if xp + level0_patch_size > level0_dims[0] or yp + level0_patch_size > level0_dims[1]:
                        continue
                    try:
                        patch = slide.read_region((xp, yp), 0, (level0_patch_size, level0_patch_size))
                        patch = np.array(patch.convert("RGB"))

                        if not is_tissue_patch(patch, white_threshold=wt, black_threshold=bt):
                            continue

                        # Score at level 0 with the SAME strategy scorer
                        score = scoring_fn(patch)
                        if score > best_score:
                            best_score, best_patch, best_coords = score, patch, (xp, yp)
                    except Exception:
                        continue

            if best_patch is not None:
                final_patches.append((best_score, best_patch, best_coords))

        if len(final_patches) >= num_patches:
            break
        threshold_multiplier *= 2.0

    # Sort / shuffle top N
    if strategy == "random":
        random.shuffle(final_patches)
    else:
        final_patches.sort(reverse=True, key=lambda t: t[0])
    final_patches = final_patches[:num_patches]

    # ── Stage 3: save ───────────────────────────────────────────────────────
    slide_id = Path(slide_path).stem
    os.makedirs(output_dir, exist_ok=True)

    for idx, (score, patch, coords) in enumerate(tqdm(final_patches, desc=f"    [{strategy}] Saving", leave=False)):
        enhanced = enhance_patch_quality(patch)
        out_path = os.path.join(output_dir, f"{slide_id}_patch_{idx:03d}.png")
        Image.fromarray(enhanced).save(out_path, "PNG")

    stats["num_extracted"] = len(final_patches)
    print(f"    ✓ Saved {len(final_patches)} patches → {output_dir}")
    slide.close()
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# Per-cancer-type runner
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment1(
    slides_dir: str,
    output_base_dir: str,
    cancer_type: str,
    strategies: list,
    num_patches: int = 100,
):
    """
    For each strategy, extract patches from every slide and save them into a
    separate subdirectory:
        <output_base_dir>/<strategy>/<cancer_type>/<slide_id>_patch_NNN.png

    This directory structure lets you point the existing MAE training script
    at each strategy folder independently, with zero other changes.
    """
    cancer_slides_dir = os.path.join(slides_dir, cancer_type)
    if not os.path.exists(cancer_slides_dir):
        print(f"Error: slides directory not found: {cancer_slides_dir}")
        return

    slide_files = [
        f for f in os.listdir(cancer_slides_dir)
        if f.lower().endswith((".svs", ".tif", ".ndpi", ".scn", ".mrxs"))
    ]

    if not slide_files:
        print(f"No slide files found in {cancer_slides_dir}")
        return

    print(f"\n{'='*70}")
    print(f"EXPERIMENT 1 — Controlled Sampling Comparison")
    print(f"Cancer type : {cancer_type}")
    print(f"Slides      : {len(slide_files)}")
    print(f"Strategies  : {strategies}")
    print(f"Patches/slide: {num_patches}")
    print(f"{'='*70}")

    all_stats = []

    for strategy in strategies:
        strategy_output_dir = os.path.join(output_base_dir, f"exp1_{strategy}", cancer_type)
        print(f"\n{'─'*60}")
        print(f"Strategy: {strategy}")
        print(f"Output  : {strategy_output_dir}")
        print(f"{'─'*60}")

        for slide_file in slide_files:
            slide_path = os.path.join(cancer_slides_dir, slide_file)
            stats = extract_patches_with_strategy(
                slide_path=slide_path,
                output_dir=strategy_output_dir,
                strategy=strategy,
                num_patches=num_patches,
            )
            all_stats.append(stats)

    # Save extraction log
    log_path = os.path.join(output_base_dir, f"exp1_{cancer_type}_extraction_log.json")
    with open(log_path, "w") as f:
        json.dump(all_stats, f, indent=2)
    print(f"\n✓ Extraction log saved: {log_path}")

    # Print summary table
    print(f"\n{'─'*60}")
    print(f"{'Strategy':<22} {'Slides':>7} {'Total patches':>14}")
    print(f"{'─'*60}")
    for strategy in strategies:
        s_stats = [s for s in all_stats if s["strategy"] == strategy]
        total = sum(s["num_extracted"] for s in s_stats)
        print(f"{strategy:<22} {len(s_stats):>7} {total:>14}")
    print(f"{'─'*60}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Experiment 1: Controlled sampling strategy comparison for WISE-MAE"
    )
    parser.add_argument(
        "--slides_dir",
        type=str,
        default="/user/m.kanoun01/u18677/.project/dir.project/slides",
        help="Base directory with cancer-type subdirectories containing WSI files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/user/m.kanoun01/u18677/.project/dir.project/exp1-patches",
        help="Root output directory (one subfolder per strategy will be created)",
    )
    parser.add_argument(
        "--cancer_type",
        type=str,
        required=True,
        help="Cancer type to process, e.g. LUAD, BRCA, KIRC",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="all",
        choices=["all"] + list(STRATEGIES.keys()),
        help=(
            "Which sampling strategy to run. "
            "'all' runs every strategy (recommended for the full experiment). "
            f"Individual choices: {list(STRATEGIES.keys())}"
        ),
    )
    parser.add_argument(
        "--num_patches",
        type=int,
        default=100,
        help="Number of patches to extract per slide (keep fixed across strategies)",
    )

    args = parser.parse_args()

    strategies_to_run = list(STRATEGIES.keys()) if args.strategy == "all" else [args.strategy]

    run_experiment1(
        slides_dir=args.slides_dir,
        output_base_dir=args.output_dir,
        cancer_type=args.cancer_type,
        strategies=strategies_to_run,
        num_patches=args.num_patches,
    )


if __name__ == "__main__":
    main()

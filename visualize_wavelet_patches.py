"""
Wavelet Patch Visualization
============================
Samples high vs low wavelet energy patches from extracted patch folders
and saves a publication-quality figure showing:
  - Top row: highest wavelet energy patches (informative tissue)
  - Bottom row: lowest wavelet energy patches (background/uninformative)

This directly validates the "wavelet assumption" criticism from reviewers
by visually demonstrating that high-energy patches contain diagnostically
relevant tissue while low-energy patches are background or uninformative.

Usage:
    # Single cancer type
    python visualize_wavelet_patches.py \\
        --patch_dir ./exp1_patches/exp1_wavelet/LUAD \\
        --output_dir ./figures \\
        --cancer_type LUAD

    # Both LUAD and LUSC side by side
    python visualize_wavelet_patches.py \\
        --patch_dir ./exp1_patches/exp1_wavelet/LUAD \\
        --patch_dir2 ./exp1_patches/exp1_wavelet/LUSC \\
        --output_dir ./figures \\
        --cancer_type LUAD \\
        --cancer_type2 LUSC

Output:
    figures/wavelet_visualization_LUAD.png
    figures/wavelet_visualization_LUAD_LUSC.png  (if both provided)
"""

import os
import argparse
import random
import numpy as np
import cv2
import pywt
from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Wavelet scoring (same function as extract_wisemae_patches.py)
# ─────────────────────────────────────────────────────────────────────────────

def compute_wavelet_score(patch: np.ndarray) -> float:
    """
    Haar wavelet energy score — identical to the one used during
    patch extraction so the visualization reflects actual selection.
    """
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) if len(patch.shape) == 3 else patch
    _, (cH, cV, cD) = pywt.dwt2(gray, 'haar')
    return float(np.sum(np.abs(cH)) + np.sum(np.abs(cV)) + np.sum(np.abs(cD)))


# ─────────────────────────────────────────────────────────────────────────────
# Load and score patches
# ─────────────────────────────────────────────────────────────────────────────

def load_and_score_patches(patch_dir: str,
                            max_patches: int = 2000,
                            seed: int = 42) -> list:
    """
    Load up to max_patches PNGs from patch_dir, compute wavelet score for each.
    Returns list of (score, patch_array, filename) sorted by score descending.
    """
    paths = sorted(Path(patch_dir).rglob("*.png"))

    if len(paths) == 0:
        raise ValueError(f"No PNG patches found in {patch_dir}")

    # Sample if too many (for speed)
    if len(paths) > max_patches:
        rng = random.Random(seed)
        paths = rng.sample(paths, max_patches)

    print(f"  Scoring {len(paths)} patches from {patch_dir}...")

    scored = []
    for path in tqdm(paths, desc="  Computing wavelet scores", leave=False):
        try:
            patch = np.array(Image.open(path).convert("RGB"))
            score = compute_wavelet_score(patch)
            scored.append((score, patch, path.name))
        except Exception as e:
            continue

    scored.sort(reverse=True, key=lambda x: x[0])
    print(f"  Score range: {scored[-1][0]:.0f} — {scored[0][0]:.0f}")
    return scored


# ─────────────────────────────────────────────────────────────────────────────
# Draw wavelet heatmap overlay on a patch
# ─────────────────────────────────────────────────────────────────────────────

def make_wavelet_overlay(patch: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    Creates a side-by-side of original patch + wavelet energy heatmap.
    The heatmap shows which sub-regions contributed most to the score.
    """
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    _, (cH, cV, cD) = pywt.dwt2(gray, 'haar')

    # Combine high-frequency bands into energy map
    energy = np.abs(cH) + np.abs(cV) + np.abs(cD)

    # Resize to match patch size
    energy_resized = cv2.resize(energy, (patch.shape[1], patch.shape[0]),
                                interpolation=cv2.INTER_LINEAR)

    # Normalise to 0-255
    e_min, e_max = energy_resized.min(), energy_resized.max()
    if e_max > e_min:
        energy_norm = ((energy_resized - e_min) / (e_max - e_min) * 255).astype(np.uint8)
    else:
        energy_norm = np.zeros_like(energy_resized, dtype=np.uint8)

    # Apply colormap
    heatmap = cv2.applyColorMap(energy_norm, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Blend with original
    overlay = (alpha * heatmap + (1 - alpha) * patch).astype(np.uint8)
    return overlay


# ─────────────────────────────────────────────────────────────────────────────
# Main figure: top N vs bottom N patches
# ─────────────────────────────────────────────────────────────────────────────

def make_visualization(scored: list,
                       cancer_type: str,
                       output_path: str,
                       n_patches: int = 8,
                       show_overlay: bool = True,
                       patch_size: int = 224):
    """
    Creates publication-quality figure with:
      Row 1: top n_patches (highest wavelet energy)
      Row 2: bottom n_patches (lowest wavelet energy)
      Optional Row 3/4: wavelet overlay for top/bottom
    """
    top_patches    = scored[:n_patches]
    bottom_patches = scored[-n_patches:]

    n_rows = 4 if show_overlay else 2
    fig = plt.figure(figsize=(n_patches * 2.2, n_rows * 2.5 + 1.5))

    # Title
    fig.suptitle(
        f"Wavelet Energy Patch Selection — {cancer_type}\n"
        f"Top {n_patches} (high energy) vs Bottom {n_patches} (low energy)",
        fontsize=14, fontweight='bold', y=0.98
    )

    gs = GridSpec(n_rows, n_patches,
                  figure=fig,
                  hspace=0.05 if show_overlay else 0.1,
                  wspace=0.04,
                  top=0.88, bottom=0.08)

    def add_patch_to_grid(row, col, patch, score, title_row=None):
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(patch)
        ax.axis('off')

        # Score label under each patch
        ax.set_xlabel(f"{score:.0f}", fontsize=7,
                      labelpad=2, color='white',
                      bbox=dict(boxstyle='round,pad=0.2',
                                facecolor='#2c2c2c', alpha=0.8))

        # Row label on first column
        if col == 0 and title_row is not None:
            ax.set_ylabel(title_row, fontsize=9, fontweight='bold',
                          rotation=90, labelpad=6,
                          color='white',
                          bbox=dict(boxstyle='round,pad=0.3',
                                    facecolor='#1a6b1a' if 'High' in title_row else '#8b1a1a',
                                    alpha=0.85))

    # ── Row 0: Top patches ───────────────────────────────
    for col, (score, patch, fname) in enumerate(top_patches):
        add_patch_to_grid(0, col, patch, score,
                          title_row="High Energy" if col == 0 else None)

    # ── Row 1: Bottom patches ────────────────────────────
    for col, (score, patch, fname) in enumerate(bottom_patches):
        add_patch_to_grid(1, col, patch, score,
                          title_row="Low Energy" if col == 0 else None)

    if show_overlay:
        # ── Row 2: Top patches with wavelet overlay ──────
        for col, (score, patch, fname) in enumerate(top_patches):
            overlay = make_wavelet_overlay(patch)
            add_patch_to_grid(2, col, overlay, score,
                              title_row="High (overlay)" if col == 0 else None)

        # ── Row 3: Bottom patches with wavelet overlay ───
        for col, (score, patch, fname) in enumerate(bottom_patches):
            overlay = make_wavelet_overlay(patch)
            add_patch_to_grid(3, col, overlay, score,
                              title_row="Low (overlay)" if col == 0 else None)

    # ── Color bar legend ─────────────────────────────────
    high_patch = mpatches.Patch(color='#1a6b1a', label='High wavelet energy — informative tissue')
    low_patch  = mpatches.Patch(color='#8b1a1a', label='Low wavelet energy — background / uninformative')
    fig.legend(handles=[high_patch, low_patch],
               loc='lower center', ncol=2,
               fontsize=9, framealpha=0.9,
               bbox_to_anchor=(0.5, 0.01))

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches='tight',
                facecolor='#1a1a1a', edgecolor='none')
    plt.close()
    print(f"  Saved: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Combined LUAD + LUSC figure
# ─────────────────────────────────────────────────────────────────────────────

def make_combined_visualization(scored1: list, scored2: list,
                                cancer1: str, cancer2: str,
                                output_path: str,
                                n_patches: int = 6):
    """
    Side-by-side figure for two cancer types.
    Left half: cancer1 (LUAD), Right half: cancer2 (LUSC)
    Each half shows top N and bottom N patches.
    This is the figure for the paper.
    """
    top1    = scored1[:n_patches]
    bottom1 = scored1[-n_patches:]
    top2    = scored2[:n_patches]
    bottom2 = scored2[-n_patches:]

    # Layout: 2 rows x (n_patches*2 + 1 gap) cols
    total_cols = n_patches * 2 + 2   # gap column between cancer types
    fig = plt.figure(figsize=(total_cols * 1.9, 6.5))

    fig.suptitle(
        "Wavelet Energy Patch Selection — High vs Low Energy Patches\n"
        f"Left: {cancer1}    Right: {cancer2}",
        fontsize=13, fontweight='bold', y=1.01
    )

    gs = GridSpec(2, total_cols, figure=fig,
                  hspace=0.08, wspace=0.04,
                  top=0.90, bottom=0.10)

    def add_patch(row, col, patch, score, label=None, label_color='#1a6b1a'):
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(patch)
        ax.axis('off')
        ax.set_xlabel(f"{score:.0f}", fontsize=6.5, labelpad=1,
                      color='white',
                      bbox=dict(boxstyle='round,pad=0.15',
                                facecolor='#2c2c2c', alpha=0.8))
        if label and col in [0, n_patches + 2]:
            ax.set_ylabel(label, fontsize=8.5, fontweight='bold',
                          rotation=90, labelpad=5, color='white',
                          bbox=dict(boxstyle='round,pad=0.25',
                                    facecolor=label_color, alpha=0.85))

    # Cancer type column labels
    mid1 = n_patches // 2
    mid2 = n_patches + 2 + n_patches // 2

    # ── LUAD top patches (columns 0 to n_patches-1) ──────
    for i, (score, patch, _) in enumerate(top1):
        add_patch(0, i, patch, score,
                  label="High Energy" if i == 0 else None,
                  label_color='#1a6b1a')

    # ── LUAD bottom patches ───────────────────────────────
    for i, (score, patch, _) in enumerate(bottom1):
        add_patch(1, i, patch, score,
                  label="Low Energy" if i == 0 else None,
                  label_color='#8b1a1a')

    # Gap column — cancer type divider
    for row in range(2):
        ax = fig.add_subplot(gs[row, n_patches])
        ax.axis('off')
    for row in range(2):
        ax = fig.add_subplot(gs[row, n_patches + 1])
        ax.axis('off')
        if row == 0:
            ax.text(0.5, 0.5, '│', transform=ax.transAxes,
                    ha='center', va='center', fontsize=20, color='gray')

    # ── LUSC top patches (columns n_patches+2 to end) ─────
    for i, (score, patch, _) in enumerate(top2):
        add_patch(0, n_patches + 2 + i, patch, score,
                  label="High Energy" if i == 0 else None,
                  label_color='#1a6b1a')

    # ── LUSC bottom patches ───────────────────────────────
    for i, (score, patch, _) in enumerate(bottom2):
        add_patch(1, n_patches + 2 + i, patch, score,
                  label="Low Energy" if i == 0 else None,
                  label_color='#8b1a1a')

    # ── Cancer type headers ───────────────────────────────
    fig.text(0.25, 0.96, cancer1, ha='center', fontsize=11,
             fontweight='bold', color='#4a90d9',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a2a3a', alpha=0.8))
    fig.text(0.75, 0.96, cancer2, ha='center', fontsize=11,
             fontweight='bold', color='#d9844a',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#3a2a1a', alpha=0.8))

    # ── Legend ────────────────────────────────────────────
    high_patch = mpatches.Patch(color='#1a6b1a',
                                label='High wavelet energy — tissue-rich, diagnostically relevant')
    low_patch  = mpatches.Patch(color='#8b1a1a',
                                label='Low wavelet energy — background, fat, or uninformative regions')
    fig.legend(handles=[high_patch, low_patch],
               loc='lower center', ncol=2, fontsize=9,
               framealpha=0.9, bbox_to_anchor=(0.5, 0.01))

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches='tight',
                facecolor='#1a1a1a', edgecolor='none')
    plt.close()
    print(f"  Saved: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Visualize high vs low wavelet energy patches"
    )
    parser.add_argument("--patch_dir",   type=str, required=True,
                        help="Patch directory for cancer type 1 (e.g. exp1_wavelet/LUAD)")
    parser.add_argument("--patch_dir2",  type=str, default=None,
                        help="Patch directory for cancer type 2 (e.g. exp1_wavelet/LUSC) — optional")
    parser.add_argument("--cancer_type", type=str, default="LUAD",
                        help="Name for cancer type 1 (used in figure title)")
    parser.add_argument("--cancer_type2",type=str, default="LUSC",
                        help="Name for cancer type 2")
    parser.add_argument("--output_dir",  type=str, default="./figures")
    parser.add_argument("--n_patches",   type=int, default=8,
                        help="Number of patches to show per row (default 8, use 6 for combined figure)")
    parser.add_argument("--max_patches", type=int, default=2000,
                        help="Max patches to score (for speed)")
    parser.add_argument("--no_overlay",  action="store_true",
                        help="Skip wavelet heatmap overlay rows")
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Wavelet Patch Visualization")
    print(f"{'='*60}\n")

    # Score patches for cancer type 1
    print(f"Loading {args.cancer_type} patches...")
    scored1 = load_and_score_patches(args.patch_dir,
                                     max_patches=args.max_patches,
                                     seed=args.seed)

    # Single cancer type figure
    out1 = os.path.join(args.output_dir,
                        f"wavelet_viz_{args.cancer_type}.png")
    print(f"\nGenerating single figure: {args.cancer_type}")
    make_visualization(
        scored1,
        cancer_type  = args.cancer_type,
        output_path  = out1,
        n_patches    = args.n_patches,
        show_overlay = not args.no_overlay,
    )

    # Combined figure if second directory provided
    if args.patch_dir2:
        print(f"\nLoading {args.cancer_type2} patches...")
        scored2 = load_and_score_patches(args.patch_dir2,
                                         max_patches=args.max_patches,
                                         seed=args.seed)

        out2 = os.path.join(args.output_dir,
                            f"wavelet_viz_{args.cancer_type}_{args.cancer_type2}_combined.png")
        print(f"\nGenerating combined figure: {args.cancer_type} + {args.cancer_type2}")
        make_combined_visualization(
            scored1, scored2,
            cancer1     = args.cancer_type,
            cancer2     = args.cancer_type2,
            output_path = out2,
            n_patches   = min(args.n_patches, 6),
        )

    print(f"\nDone. Figures saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()

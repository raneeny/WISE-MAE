# WISE-MAE: Wavelet-Informed Sampling for Encoding Masked AutoEncoder

> **Learning from the Right Patches: A Two-Stage Wavelet-Driven Masked Autoencoder for Histopathology Representation Learning**
>
> Raneen Younis, Louay Hamdi, Lukas Chavez, Zahra Ahmadi
>
> *Pattern Recognition, 2025 (under review)*

---

## Overview

WISE-MAE is a lightweight, self-supervised framework for histopathology representation learning. Instead of random patch sampling, it uses a two-stage wavelet-guided strategy that mimics how pathologists examine whole-slide images (WSIs): first scanning at low magnification to locate informative regions, then zooming in for detailed analysis.

![WISE-MAE Framework](figures/wavelet_viz_LUAD_LUSC_combined.pdf)

---

## Key Idea

Standard MAE pretraining samples patches randomly, which often includes background, fat, and uninformative regions. WISE-MAE replaces this with:

1. **Stage 1** — Wavelet energy scoring at low magnification (10×) to rank patches by structural richness
2. **Stage 2** — High-resolution extraction (40×) from the top-ranked regions
3. **Pretraining** — ViT-Base MAE on selected patches
4. **Downstream** — Frozen encoder + CLAM attention MIL classifier

---

## Requirements

```bash
conda create -n wisemae python=3.10
conda activate wisemae
pip install torch torchvision
pip install openslide-python PyWavelets opencv-python-headless
pip install pillow tqdm scikit-learn matplotlib
```

---

## Repository Structure

```
WISE-MAE/
├── extract_wisemae_patches.py          # Original WISE-MAE patch extraction
├── experiment1_sampling_comparison.py  # Controlled sampling ablation (5 strategies)
├── prepare_data.py                     # Generate slide labels + 80/20 split
├── train_mae_fast.py                   # Fast MAE pretraining (RAM cache + AMP)
├── train_wisemae_contrastive.py        # WISE-MAE + contrastive variant
├── eval_clam_v2.py                     # CLAM downstream evaluation
├── visualize_wavelet_patches.py        # Wavelet patch visualization
├── measure_efficiency.py              # Efficiency analysis
├── data_splits/
│   ├── slide_labels.csv               # All slides with labels
│   ├── pretrain_slides.txt            # 80% for MAE pretraining
│   ├── downstream_slides.txt          # 20% for CLAM evaluation
│   └── downstream_labels.csv         # Labels for downstream slides
├── figures/
│   └── wavelet_viz_LUAD_LUSC_combined.pdf
└── logs/
```

---

## Usage

### Step 1 — Extract Patches

```bash
# Extract patches using all 5 sampling strategies
python experiment1_sampling_comparison.py \
    --slides_dir /path/to/slides \
    --output_dir ./exp1_patches \
    --cancer_type LUAD \
    --strategy all \
    --num_patches 100

# Repeat for LUSC
python experiment1_sampling_comparison.py \
    --slides_dir /path/to/slides \
    --output_dir ./exp1_patches \
    --cancer_type LUSC \
    --strategy all \
    --num_patches 100
```

### Step 2 — Prepare Data Splits

```bash
python prepare_data.py \
    --luad_dir ./exp1_patches/exp1_wavelet/LUAD \
    --lusc_dir ./exp1_patches/exp1_wavelet/LUSC \
    --output_dir ./data_splits \
    --pretrain_ratio 0.8 \
    --seed 42
```

### Step 3 — MAE Pretraining

```bash
# Train on wavelet-selected patches
python train_mae_fast.py \
    --patch_dirs ./exp1_patches/exp1_wavelet/LUAD \
                 ./exp1_patches/exp1_wavelet/LUSC \
    --pretrain_slides ./data_splits/pretrain_slides.txt \
    --run_name wavelet \
    --output_dir ./mae_checkpoints \
    --epochs 300 \
    --batch_size 128
```

### Step 4 — WISE-MAE + Contrastive (optional)

```bash
python train_wisemae_contrastive.py \
    --patch_dirs ./exp1_patches/exp1_wavelet/LUAD \
                 ./exp1_patches/exp1_wavelet/LUSC \
    --pretrain_slides ./data_splits/pretrain_slides.txt \
    --run_name wisemae_contrastive \
    --output_dir ./wisemae_con_checkpoints \
    --epochs 300 \
    --lambda_con 0.1 \
    --tau 0.07
```

### Step 5 — Downstream Evaluation (CLAM)

```bash
python eval_clam_v2.py \
    --patch_dirs ./exp1_patches/exp1_wavelet/LUAD \
                 ./exp1_patches/exp1_wavelet/LUSC \
    --slide_labels ./data_splits/downstream_labels.csv \
    --downstream_slides ./data_splits/downstream_slides.txt \
    --encoder_ckpt ./mae_checkpoints/wavelet/best_encoder.pth \
    --run_name mae_wavelet \
    --output_dir ./clam_results

# Print results table
python eval_clam_v2.py --summary --output_dir ./clam_results
```

### Step 6 — Wavelet Visualization

```bash
python visualize_wavelet_patches.py \
    --patch_dir  ./exp1_patches/exp1_wavelet/LUAD \
    --patch_dir2 ./exp1_patches/exp1_wavelet/LUSC \
    --cancer_type  LUAD \
    --cancer_type2 LUSC \
    --output_dir ./figures \
    --n_patches 6
```

---

## SLURM (HPC Cluster)

```bash
# Submit all jobs automatically (parallel training)
chmod +x submit_fast_mae_3.sh
./submit_fast_mae_3.sh

# After MAE training finishes, run evaluation
sbatch job7_clam_final.sh
```

---

## Datasets

| Dataset | Task | Slides | Source |
|---|---|---|---|
| TCGA-NSCLC | LUAD vs LUSC | 993 | [TCGA](https://portal.gdc.cancer.gov/) |
| TCGA-RCC | KIRC vs KIRP vs KICH | 884 | [TCGA](https://portal.gdc.cancer.gov/) |
| CAMELYON16 | Metastasis detection | 400 | [CAMELYON16](https://camelyon16.grand-challenge.org/) |

---

## Results

### Sampling Strategy Ablation (TCGA-NSCLC)

| Strategy | Accuracy | AUROC | F1 |
|---|---|---|---|
| Random sampling + MAE | — | — | — |
| Tissue mask + MAE | — | — | — |
| Intensity variance + MAE | — | — | — |
| Laplacian variance + MAE | — | — | — |
| **Wavelet (WISE-MAE) + MAE** | — | — | — |
| **Wavelet + Contrastive** | — | — | — |

*Results will be updated upon completion of experiments.*

### Main Results

See Table 1 in the paper for full comparison against state-of-the-art methods on TCGA-NSCLC, TCGA-RCC, and CAMELYON16.

---

## Hyperparameters

| Component | Parameter | Value |
|---|---|---|
| MAE | Encoder | ViT-Base (12 blocks, D=768) |
| MAE | Patch size | 16×16 |
| MAE | Masking ratio | 75% |
| MAE | Epochs | 300 |
| MAE | Optimizer | AdamW (lr=1e-4, wd=0.05) |
| Contrastive | λ | 0.1 |
| Contrastive | τ | 0.07 |
| Contrastive | Memory bank | 8192 |
| Contrastive | Momentum t | 0.5 |
| CLAM | Optimizer | Adam (lr=2e-4, wd=1e-5) |
| CLAM | Encoder | Frozen ViT-Base (85.65M params) |
| CLAM | Trainable params | 263.8K |

---

## Citation

```bibtex
@article{younis2025wisemae,
  title={Learning from the Right Patches: A Two-Stage Wavelet-Driven 
         Masked Autoencoder for Histopathology Representation Learning},
  author={Younis, Raneen and Hamdi, Louay and Chavez, Lukas and Ahmadi, Zahra},
  journal={Pattern Recognition},
  year={2025}
}
```

---

## Acknowledgements

This work is supported by the CAIMed Research Center, Hannover Medical School.
Compute resources provided by KISSKI HPC cluster, GWDG.

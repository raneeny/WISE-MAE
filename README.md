# WISE-MAE: Wavelet-Informed Sampling for Encoding Masked AutoEncoder

> **Learning from the Right Patches: A Two-Stage Wavelet-Driven Masked Autoencoder for Histopathology Representation Learning**
>
> Raneen Younis, Louay Hamdi, Lukas Chavez, Zahra Ahmadi
>
---

## Overview

WISE-MAE is a lightweight, self-supervised framework for histopathology representation learning. Instead of random patch sampling, it uses a two-stage wavelet-guided strategy that mimics how pathologists examine whole-slide images (WSIs): first scanning at low magnification to locate informative regions, then zooming in for detailed analysis.

![WISE-MAE Framework][framework.pdf](https://github.com/user-attachments/files/28093367/framework.pdf)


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
├── visualize_wavelet_patches.py        # Wavelet patch visualization
├── measure_efficiency.py              # Efficiency analysis
├── data_splits/
├── figures/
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



## Citation

```bibtex
@article{younis2025wisemae,
  title={Learning from the Right Patches: A Two-Stage Wavelet-Driven 
         Masked Autoencoder for Histopathology Representation Learning},
  author={Younis, Raneen and Hamdi, Louay and Chavez, Lukas and Ahmadi, Zahra},
  journal={},
  year={2025}
}
```

---

## Acknowledgements

This work is supported by the CAIMed Research Center, Hannover Medical School.
Compute resources provided by KISSKI HPC cluster, GWDG.

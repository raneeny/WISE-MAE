"""
WISE-MAE + Contrastive
======================
Full implementation of WISE-MAE with the contrastive variant.
Matches WISE-MAE paper Section 3.3, Eq. 5 and 6:

    L = L_MSE + λ·L_con

Where:
    L_MSE = MSE on masked patches (standard MAE reconstruction)
    L_con = InfoNCE contrastive loss (Eq. 5)
    λ     = contrastive weight (default 0.1)

The contrastive loss uses a memory bank (same as GCMAE design)
to store momentum-updated features for negative sampling.
This is your WISE-MAE+Contrastive model from Table 1.

The only difference from plain WISE-MAE (train_mae_v2.py):
    - Adds memory bank
    - Adds InfoNCE loss on top of MSE
    - Everything else identical (encoder, decoder, masking, optimizer)

Usage:
    python train_wisemae_contrastive.py \\
        --patch_dirs ./exp1_patches/exp1_wavelet/LUAD \\
                     ./exp1_patches/exp1_wavelet/LUSC \\
        --pretrain_slides ./data_splits/pretrain_slides.txt \\
        --run_name wisemae_contrastive \\
        --output_dir ./wisemae_contrastive_checkpoints
"""

import os
import json
import argparse
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_mae_v2 import (
    ViTEncoder, MAEDecoder,
    get_2d_sincos_pos_embed,
    load_slide_list,
)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset (same as MAE — wavelet patches already extracted)
# ─────────────────────────────────────────────────────────────────────────────

class PatchDataset(Dataset):
    def __init__(self, patch_dirs, pretrain_slides=None, img_size=224):
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        all_paths = []
        for d in patch_dirs:
            all_paths.extend(sorted(Path(d).rglob("*.png")))

        if pretrain_slides is not None:
            filtered = []
            for p in all_paths:
                parts = p.stem.rsplit("_patch_", 1)
                if len(parts) == 2 and parts[0] in pretrain_slides:
                    filtered.append(p)
            self.paths = filtered
        else:
            self.paths = all_paths

        if len(self.paths) == 0:
            raise ValueError("No patches found. Check paths and pretrain_slides.txt.")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return self.transform(Image.open(self.paths[idx]).convert("RGB"))


# ─────────────────────────────────────────────────────────────────────────────
# Memory Bank
# Stores momentum-updated patch representations for negative sampling.
# Same design as GCMAE (Eq. 5 of GCMAE paper = Eq. 5 of your contrastive variant)
# V_B = (0.5 * V_current + 0.5 * V_prev) / ||...||
# ─────────────────────────────────────────────────────────────────────────────

class MemoryBank(nn.Module):
    def __init__(self, size=8192, dim=768, momentum=0.5):
        super().__init__()
        self.size     = size
        self.momentum = momentum
        self.register_buffer("bank", F.normalize(torch.randn(size, dim), dim=1))
        self.register_buffer("ptr",  torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def update(self, features: torch.Tensor) -> torch.Tensor:
        """
        Momentum-update and enqueue features.
        features: (B, D) current encoder output
        Returns: (B, D) stored representations (used as k+)
        """
        B   = features.shape[0]
        ptr = int(self.ptr)
        end = (ptr + B) % self.size

        # Get previous representations at these positions
        if ptr + B <= self.size:
            prev = self.bank[ptr: ptr + B]
        else:
            prev = torch.cat([self.bank[ptr:], self.bank[:end]], dim=0)

        # Momentum update (Eq. 5)
        updated = F.normalize(self.momentum * features +
                              (1 - self.momentum) * prev, dim=1)

        # Write back to bank
        if ptr + B <= self.size:
            self.bank[ptr: ptr + B] = updated
        else:
            self.bank[ptr:] = updated[:self.size - ptr]
            self.bank[:end] = updated[self.size - ptr:]

        self.ptr[0] = end
        return updated

    def get_negatives(self, n: int) -> torch.Tensor:
        idx = torch.randperm(self.size, device=self.bank.device)[:n]
        return self.bank[idx]


# ─────────────────────────────────────────────────────────────────────────────
# InfoNCE Loss  (your paper Eq. 5)
# L_con = -log[ exp(sim(z_i, z+_i)/τ) / Σ exp(sim(z_i, z-_j)/τ) ]
# ─────────────────────────────────────────────────────────────────────────────

def info_nce_loss(q: torch.Tensor, k_pos: torch.Tensor,
                  k_neg: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """
    q     : (B, D) — current encoder features (query)
    k_pos : (B, D) — momentum-updated positive keys from memory bank
    k_neg : (K, D) — negative keys sampled from memory bank
    tau   : temperature parameter
    """
    q     = F.normalize(q,     dim=1)
    k_pos = F.normalize(k_pos, dim=1)
    k_neg = F.normalize(k_neg, dim=1)

    # Positive similarity: (B, 1)
    pos_logit = (q * k_pos).sum(dim=1, keepdim=True) / tau

    # Negative similarities: (B, K)
    neg_logits = (q @ k_neg.T) / tau

    # Concatenate: (B, 1+K)
    logits = torch.cat([pos_logit, neg_logits], dim=1)

    # Label 0 = positive is always at index 0
    labels = torch.zeros(q.shape[0], dtype=torch.long, device=q.device)

    return F.cross_entropy(logits, labels)


# ─────────────────────────────────────────────────────────────────────────────
# WISE-MAE + Contrastive  (your paper Eq. 6)
# L = L_MSE + λ·L_con
# ─────────────────────────────────────────────────────────────────────────────

class WISEMAEContrastive(nn.Module):
    def __init__(self, img_size=224, patch_size=16, mask_ratio=0.75,
                 bank_size=8192, momentum=0.5, tau=0.07, lambda_con=0.1):
        super().__init__()
        self.lambda_con = lambda_con
        self.tau        = tau
        num_patches     = (img_size // patch_size) ** 2   # 196

        # ── Encoder: ViT-Base (identical to plain WISE-MAE) ─────────────────
        self.encoder = ViTEncoder(
            img_size=img_size, patch_size=patch_size, mask_ratio=mask_ratio
        )

        # ── Decoder: 4 transformer blocks (identical to plain WISE-MAE) ─────
        self.decoder = MAEDecoder(num_patches=num_patches)

        # ── Memory bank for contrastive learning ─────────────────────────────
        self.memory_bank = MemoryBank(size=bank_size, dim=768, momentum=momentum)

    # ── MSE reconstruction loss (Eq. 4 / standard MAE loss) ─────────────────
    def mse_loss(self, imgs, pred, mask):
        target = self.encoder.patchify(imgs)
        loss   = ((pred - target) ** 2).mean(dim=-1)    # per patch
        return (loss * mask).sum() / mask.sum()          # masked patches only

    def forward(self, imgs):
        # ── Encode with masking ──────────────────────────────────────────────
        latent, mask, ids_restore = self.encoder(imgs, apply_mask=True)

        # ── Patch-level representation for contrastive loss ──────────────────
        # Use mean of visible patch tokens (exclude CLS at index 0)
        v_patch = latent[:, 1:, :].mean(dim=1)          # (B, 768)

        # ── Decode and compute MSE ────────────────────────────────────────────
        pred     = self.decoder(latent, ids_restore)
        loss_mse = self.mse_loss(imgs, pred, mask)

        # ── Contrastive loss via memory bank ─────────────────────────────────
        # k+ = momentum-updated version of current features
        k_pos = self.memory_bank.update(v_patch.detach())

        # Sample negatives from the bank
        k_neg    = self.memory_bank.get_negatives(
            min(self.memory_bank.size, 8192)
        )
        loss_con = info_nce_loss(v_patch, k_pos, k_neg, tau=self.tau)

        # ── Combined loss (Eq. 6) ─────────────────────────────────────────────
        loss = loss_mse + self.lambda_con * loss_con

        return loss, loss_mse.item(), loss_con.item()


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"WISE-MAE + Contrastive Pretraining")
    print(f"Run        : {args.run_name}")
    print(f"Patch dirs : {args.patch_dirs}")
    print(f"Split file : {args.pretrain_slides}")
    print(f"Device     : {device}  |  Epochs: {args.epochs}")
    print(f"λ_con={args.lambda_con}  τ={args.tau}  "
          f"momentum={args.momentum}  bank={args.bank_size}")
    print(f"{'='*60}\n")

    # ── Load 80% pretrain split ───────────────────────────────────────────────
    pretrain_slides = None
    if args.pretrain_slides:
        pretrain_slides = load_slide_list(args.pretrain_slides)
        print(f"Pretrain slides: {len(pretrain_slides)}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = PatchDataset(args.patch_dirs,
                           pretrain_slides=pretrain_slides,
                           img_size=args.img_size)
    print(f"Total patches: {len(dataset)}")

    val_n    = max(1, int(len(dataset) * 0.1))
    train_ds, val_ds = random_split(
        dataset, [len(dataset) - val_n, val_n],
        generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.num_workers,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              pin_memory=True)
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}\n")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = WISEMAEContrastive(
        img_size    = args.img_size,
        patch_size  = 16,
        mask_ratio  = args.mask_ratio,
        bank_size   = args.bank_size,
        momentum    = args.momentum,
        tau         = args.tau,
        lambda_con  = args.lambda_con,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    # ── Optimiser (same as plain WISE-MAE) ────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = args.lr,
        weight_decay = args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    run_dir = os.path.join(args.output_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    best_val_loss = float("inf")
    history       = []

    for epoch in range(1, args.epochs + 1):

        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        tr_total, tr_mse, tr_con = [], [], []

        for imgs in tqdm(train_loader,
                         desc=f"Epoch {epoch:3d}/{args.epochs} [train]",
                         leave=False):
            imgs = imgs.to(device)
            optimizer.zero_grad()
            loss, mse, con = model(imgs)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_total.append(loss.item())
            tr_mse.append(mse)
            tr_con.append(con)

        scheduler.step()

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_losses = []
        with torch.no_grad():
            for imgs in val_loader:
                loss, _, _ = model(imgs.to(device))
                val_losses.append(loss.item())

        tr_loss  = np.mean(tr_total)
        val_loss = np.mean(val_losses)
        lr_now   = scheduler.get_last_lr()[0]

        history.append({
            "epoch":      epoch,
            "train_loss": round(tr_loss,              5),
            "train_mse":  round(float(np.mean(tr_mse)), 5),
            "train_con":  round(float(np.mean(tr_con)), 5),
            "val_loss":   round(val_loss,             5),
        })

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"loss={tr_loss:.4f}  "
              f"mse={np.mean(tr_mse):.4f}  "
              f"con={np.mean(tr_con):.4f} | "
              f"val={val_loss:.4f} | "
              f"lr={lr_now:.2e}")

        # ── Save best encoder ─────────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Save encoder only — decoder and memory bank discarded after pretraining
            torch.save(model.encoder.state_dict(),
                       os.path.join(run_dir, "best_encoder.pth"))
            print(f"  ✓ Saved best encoder (val={val_loss:.4f})")

        if epoch % 50 == 0:
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optimizer":   optimizer.state_dict(),
                "val_loss":    val_loss,
            }, os.path.join(run_dir, f"checkpoint_ep{epoch}.pth"))

    with open(os.path.join(run_dir, "training_log.json"), "w") as f:
        json.dump({
            "run_name":      args.run_name,
            "best_val_loss": best_val_loss,
            "args":          vars(args),
            "history":       history,
        }, f, indent=2)

    print(f"\n✓ Training complete.")
    print(f"  Best val loss : {best_val_loss:.4f}")
    print(f"  Encoder saved : {run_dir}/best_encoder.pth")
    print(f"  (Pass this to eval_clam_v2.py with --run_name {args.run_name})")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="WISE-MAE + Contrastive pretraining"
    )
    # Data
    parser.add_argument("--patch_dirs",      type=str, nargs="+", required=True,
                        help="Wavelet patch dirs, e.g. exp1_wavelet/LUAD exp1_wavelet/LUSC")
    parser.add_argument("--pretrain_slides", type=str, default=None,
                        help="pretrain_slides.txt from prepare_data.py (80% split)")
    parser.add_argument("--output_dir",      type=str, default="./wisemae_con_checkpoints")
    parser.add_argument("--run_name",        type=str, default="wisemae_contrastive")

    # MAE hyperparameters (same as plain WISE-MAE, paper Section 4.2)
    parser.add_argument("--epochs",          type=int,   default=300)
    parser.add_argument("--lr",              type=float, default=1e-4)
    parser.add_argument("--weight_decay",    type=float, default=0.05)
    parser.add_argument("--mask_ratio",      type=float, default=0.75)
    parser.add_argument("--batch_size",      type=int,   default=64)
    parser.add_argument("--img_size",        type=int,   default=224)
    parser.add_argument("--num_workers",     type=int,   default=4)

    # Contrastive hyperparameters (paper Eq. 5-6)
    parser.add_argument("--lambda_con",      type=float, default=0.1,
                        help="Weight for contrastive loss (λ in Eq. 6)")
    parser.add_argument("--tau",             type=float, default=0.07,
                        help="Temperature for InfoNCE (τ in Eq. 5)")
    parser.add_argument("--momentum",        type=float, default=0.5,
                        help="Memory bank momentum update weight")
    parser.add_argument("--bank_size",       type=int,   default=8192,
                        help="Memory bank size (number of stored features)")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

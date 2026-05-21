"""
WISE-MAE Training Script
========================
Trains ViT-Base MAE on LUAD + LUSC patches combined.
Respects the 80/20 split — only trains on pretrain_slides.txt.

Paper Section 4.2:
  - 80% of slides used for MAE pretraining
  - ViT-Base, patch 16x16, 75% masking, 300 epochs
  - AdamW lr=1e-4, weight_decay=0.05, cosine decay

Usage:
    python train_mae.py \\
        --patch_dirs /patches/exp1_wavelet/LUAD /patches/exp1_wavelet/LUSC \\
        --pretrain_slides ./data_splits/pretrain_slides.txt \\
        --run_name wavelet \\
        --output_dir ./mae_checkpoints
"""

import os
import json
import argparse
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset, random_split, Subset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class PatchDataset(Dataset):
    def __init__(self, patch_dirs, pretrain_slides=None, img_size=224):
        """
        patch_dirs      : list of directories to scan for PNG patches
        pretrain_slides : set of slide IDs to include (80% split).
                          If None, all patches are used.
        """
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
            # Keep only patches whose slide ID is in the pretrain set
            filtered = []
            for p in all_paths:
                parts = p.stem.rsplit("_patch_", 1)
                if len(parts) == 2 and parts[0] in pretrain_slides:
                    filtered.append(p)
            self.paths = filtered
        else:
            self.paths = all_paths

        if len(self.paths) == 0:
            raise ValueError(
                "No patches found after applying split filter.\n"
                "Check that pretrain_slides.txt slide IDs match patch filenames."
            )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return self.transform(Image.open(self.paths[idx]).convert("RGB"))


def load_slide_list(path):
    """Load a text file of slide IDs (one per line) into a set."""
    with open(path) as f:
        return set(line.strip() for line in f if line.strip())


# ─────────────────────────────────────────────────────────────────────────────
# Positional encoding
# ─────────────────────────────────────────────────────────────────────────────

def get_2d_sincos_pos_embed(embed_dim, grid_size):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid   = np.stack(np.meshgrid(grid_w, grid_h), axis=0).reshape(2, -1)
    omega  = np.arange(embed_dim // 4, dtype=np.float32) / (embed_dim / 4.0)
    omega  = 1.0 / (10000 ** omega)
    out_h  = np.einsum("m,d->md", grid[0], omega)
    out_w  = np.einsum("m,d->md", grid[1], omega)
    return np.concatenate([np.sin(out_h), np.cos(out_h),
                           np.sin(out_w), np.cos(out_w)], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# Transformer block
# ─────────────────────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_dim    = int(dim * mlp_ratio)
        self.mlp   = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim)
        )

    def forward(self, x):
        h, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# ViT-Base Encoder
# ─────────────────────────────────────────────────────────────────────────────

class ViTEncoder(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3,
                 embed_dim=768, depth=12, num_heads=12, mask_ratio=0.75):
        super().__init__()
        self.patch_size  = patch_size
        self.embed_dim   = embed_dim
        self.mask_ratio  = mask_ratio
        self.num_patches = (img_size // patch_size) ** 2

        self.patch_embed = nn.Linear(patch_size * patch_size * in_channels, embed_dim)
        self.cls_token   = nn.Parameter(torch.zeros(1, 1, embed_dim))

        pos = get_2d_sincos_pos_embed(embed_dim, img_size // patch_size)
        self.register_buffer("pos_embed",
                             torch.zeros(1, self.num_patches + 1, embed_dim))
        self.pos_embed[:, 1:] = torch.from_numpy(pos).float()

        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def patchify(self, imgs):
        p = self.patch_size
        B, C, H, W = imgs.shape
        h, w = H // p, W // p
        x = imgs.reshape(B, C, h, p, w, p).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, h * w, p * p * C)

    def random_masking(self, x):
        B, N, D  = x.shape
        len_keep = int(N * (1 - self.mask_ratio))
        noise    = torch.rand(B, N, device=x.device)
        ids_shuf = torch.argsort(noise, dim=1)
        ids_rest = torch.argsort(ids_shuf, dim=1)
        ids_keep = ids_shuf[:, :len_keep]
        x_vis    = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
        mask     = torch.ones(B, N, device=x.device)
        mask[:, :len_keep] = 0
        mask     = torch.gather(mask, 1, ids_rest)
        return x_vis, mask, ids_rest

    def forward(self, imgs, apply_mask=True):
        x = self.patch_embed(self.patchify(imgs)) + self.pos_embed[:, 1:]
        if apply_mask:
            x, mask, ids_restore = self.random_masking(x)
        else:
            mask, ids_restore = None, None
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(x.shape[0], -1, -1)
        x   = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x), mask, ids_restore


# ─────────────────────────────────────────────────────────────────────────────
# Decoder — 4 transformer blocks
# ─────────────────────────────────────────────────────────────────────────────

class MAEDecoder(nn.Module):
    def __init__(self, num_patches=196, encoder_dim=768, decoder_dim=512,
                 depth=4, num_heads=16, patch_size=16, in_channels=3):
        super().__init__()
        self.num_patches = num_patches
        self.proj        = nn.Linear(encoder_dim, decoder_dim)
        self.mask_token  = nn.Parameter(torch.zeros(1, 1, decoder_dim))

        pos = get_2d_sincos_pos_embed(decoder_dim, int(num_patches ** 0.5))
        self.register_buffer("pos_embed",
                             torch.zeros(1, num_patches + 1, decoder_dim))
        self.pos_embed[:, 1:] = torch.from_numpy(pos).float()

        self.blocks = nn.ModuleList(
            [TransformerBlock(decoder_dim, num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(decoder_dim)
        self.pred = nn.Linear(decoder_dim, patch_size * patch_size * in_channels)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, latent, ids_restore):
        x      = self.proj(latent)
        B      = x.shape[0]
        n_mask = self.num_patches - (x.shape[1] - 1)
        m_tok  = self.mask_token.expand(B, n_mask, -1)
        x_full = torch.cat([x[:, 1:], m_tok], dim=1)
        x_full = torch.gather(
            x_full, 1,
            ids_restore.unsqueeze(-1).expand(-1, -1, x_full.shape[-1])
        )
        x_full = torch.cat([x[:, :1], x_full], dim=1) + self.pos_embed
        for blk in self.blocks:
            x_full = blk(x_full)
        return self.pred(self.norm(x_full)[:, 1:])


# ─────────────────────────────────────────────────────────────────────────────
# Full MAE
# ─────────────────────────────────────────────────────────────────────────────

class WISEMAE(nn.Module):
    def __init__(self, img_size=224, patch_size=16, mask_ratio=0.75):
        super().__init__()
        self.encoder    = ViTEncoder(img_size=img_size, patch_size=patch_size,
                                     mask_ratio=mask_ratio)
        num_patches     = (img_size // patch_size) ** 2
        self.decoder    = MAEDecoder(num_patches=num_patches)
        self.patch_size = patch_size

    def forward(self, imgs):
        latent, mask, ids_restore = self.encoder(imgs, apply_mask=True)
        pred   = self.decoder(latent, ids_restore)
        target = self.encoder.patchify(imgs)
        loss   = ((pred - target) ** 2).mean(dim=-1)
        loss   = (loss * mask).sum() / mask.sum()
        return loss, pred, mask


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_mae(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"WISE-MAE Pretraining")
    print(f"Run       : {args.run_name}")
    print(f"Dirs      : {args.patch_dirs}")
    print(f"Split file: {args.pretrain_slides}")
    print(f"Device    : {device}  |  Epochs: {args.epochs}")
    print(f"{'='*60}\n")

    # ── Load pretrain slide list (80% split) ─────────────────────────────────
    pretrain_slides = None
    if args.pretrain_slides:
        pretrain_slides = load_slide_list(args.pretrain_slides)
        print(f"Pretrain slide list: {len(pretrain_slides)} slides")

    # ── Dataset ──────────────────────────────────────────────────────────────
    dataset = PatchDataset(args.patch_dirs,
                           pretrain_slides=pretrain_slides,
                           img_size=args.img_size)
    print(f"Total patches for training: {len(dataset)}")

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
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

    # ── Model ────────────────────────────────────────────────────────────────
    model = WISEMAE(img_size=args.img_size, patch_size=16,
                    mask_ratio=args.mask_ratio).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")

    # ── Optimiser ────────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    run_dir = os.path.join(args.output_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    best_val_loss = float("inf")
    history       = []

    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        tr_losses = []
        for imgs in tqdm(train_loader,
                         desc=f"Epoch {epoch:3d}/{args.epochs} [train]",
                         leave=False):
            imgs = imgs.to(device)
            optimizer.zero_grad()
            loss, _, _ = model(imgs)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_losses.append(loss.item())
        scheduler.step()

        # Validate
        model.eval()
        val_losses = []
        with torch.no_grad():
            for imgs in val_loader:
                loss, _, _ = model(imgs.to(device))
                val_losses.append(loss.item())

        tr_loss  = np.mean(tr_losses)
        val_loss = np.mean(val_losses)
        lr_now   = scheduler.get_last_lr()[0]

        history.append({"epoch": epoch,
                        "train_loss": round(tr_loss, 5),
                        "val_loss":   round(val_loss, 5)})

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train={tr_loss:.4f} | val={val_loss:.4f} | lr={lr_now:.2e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.encoder.state_dict(),
                       os.path.join(run_dir, "best_encoder.pth"))
            print(f"  ✓ Saved best encoder (val={val_loss:.4f})")

        if epoch % 50 == 0:
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "optimizer": optimizer.state_dict()},
                       os.path.join(run_dir, f"checkpoint_ep{epoch}.pth"))

    with open(os.path.join(run_dir, "training_log.json"), "w") as f:
        json.dump({"run_name": args.run_name, "best_val_loss": best_val_loss,
                   "args": vars(args), "history": history}, f, indent=2)

    print(f"\n✓ Done. Best val loss: {best_val_loss:.4f}")
    print(f"  Encoder: {run_dir}/best_encoder.pth")


def main():
    parser = argparse.ArgumentParser(description="WISE-MAE pretraining")
    parser.add_argument("--patch_dirs",      type=str, nargs="+", required=True,
                        help="One or more patch directories (e.g. LUAD LUSC)")
    parser.add_argument("--pretrain_slides", type=str, default=None,
                        help="Path to pretrain_slides.txt (80% split from prepare_data.py)")
    parser.add_argument("--output_dir",      type=str, default="./mae_checkpoints")
    parser.add_argument("--run_name",        type=str, required=True)
    parser.add_argument("--epochs",          type=int,   default=300)
    parser.add_argument("--lr",              type=float, default=1e-4)
    parser.add_argument("--weight_decay",    type=float, default=0.05)
    parser.add_argument("--mask_ratio",      type=float, default=0.75)
    parser.add_argument("--batch_size",      type=int,   default=64)
    parser.add_argument("--img_size",        type=int,   default=224)
    parser.add_argument("--num_workers",     type=int,   default=4)
    args = parser.parse_args()
    train_mae(args)


if __name__ == "__main__":
    main()

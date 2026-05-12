"""
Part C Runner — Improved Image Generation
Run: python run_part_c.py --stage <stage>

Stages:
  train_vqvae   — train 6 per-class VQ-VAEs (fixes codebook class structure)
  train         — fine-tune LM on L_IMG with class-conditional tokens
  generate      — generate with CFG + top-k/p + best-of-N (shared VQ-VAE)
  generate_cc   — generate using per-class VQ-VAEs for decoding
  both          — train then generate_cc (full class-conditional pipeline)

Improvements over Part B:
  1. Per-class VQ-VAEs  → class-discriminative codebook (fixes mode collapse)
  2. Dedicated L_IMG fine-tuning (no VQA/text sharing the gradient)
  3. Classifier-free guidance at inference
  4. Top-k + top-p (nucleus) sampling
  5. Best-of-N by sequence log-probability
"""
import argparse
import os
import numpy as np
import torch

from part_a.logger import RunLogger
from part_b.vqvae import VQVAE
from part_b.train import setup_part_b
from part_b.dataset import (
    generate_dataset, stratified_split_b, CLASSES_B,
    SyntheticImageGenDataset,
)
from part_c.vqvae_class import train_class_vqvaes, load_class_vqvaes, encode_with_class_vqvaes
from part_c.train import train_imggen
from part_c.sample import generate_images_c, generate_images_class_conditional


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",       default="cuda")
    parser.add_argument("--stage",        default="both",
                        choices=["train_vqvae", "train", "generate",
                                 "generate_cc", "both"])
    parser.add_argument("--vqvae_path",   default="weights/vqvae_best.pt")
    parser.add_argument("--partb_ckpt",   default="weights/lm_partb_baseline.pt")
    parser.add_argument("--partc_ckpt",   default="weights/lm_partc.pt")
    parser.add_argument("--n_epochs",     type=int,   default=15)
    parser.add_argument("--lr",           type=float, default=1e-4)
    parser.add_argument("--cfg_scale",    type=float, default=2.0)
    parser.add_argument("--temperature",  type=float, default=0.4)
    parser.add_argument("--n_candidates", type=int,   default=8)
    parser.add_argument("--no_cfg",       action="store_true")
    parser.add_argument("--n_per_class",  type=int,   default=1000)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs("weights",  exist_ok=True)
    os.makedirs("plots_c",  exist_ok=True)
    os.makedirs("logs_c",   exist_ok=True)

    logger = RunLogger(log_dir="logs_c")
    logger.log_hyperparams(
        stage=args.stage,
        n_epochs=args.n_epochs,
        lr=args.lr,
        cfg_scale=args.cfg_scale if not args.no_cfg else 0.0,
        temperature=args.temperature,
        n_candidates=args.n_candidates,
        use_cfg=not args.no_cfg,
    )

    # ── Stage: train per-class VQ-VAEs ────────────────────────────────────────
    if args.stage in ("train_vqvae", "both"):
        print("\n=== Part C: Training Per-Class VQ-VAEs ===")
        images, labels = generate_dataset(n_per_class=args.n_per_class, seed=42)
        train_class_vqvaes(images, labels, device,
                           n_epochs=80, save_dir="weights", logger=logger)

    # ── Stage: fine-tune LM with class-conditional tokens ─────────────────────
    if args.stage in ("train", "both"):
        print("\n=== Part C: Fine-tuning LM with class-conditional tokens ===")

        # Generate dataset re-tokenized with per-class VQ-VAEs
        images, labels = generate_dataset(n_per_class=args.n_per_class, seed=42)
        train_idx, val_idx = stratified_split_b(images, labels, seed=42)

        class_vqvaes = load_class_vqvaes(save_dir="weights", device="cpu")
        print("Re-tokenizing training images with per-class VQ-VAEs...")
        all_indices = encode_with_class_vqvaes(images, labels, class_vqvaes, device)

        # Build imggen dataset with new class-conditional tokens
        train_images = images[train_idx]
        train_labels = [labels[i] for i in train_idx]
        train_indices = all_indices[train_idx]
        imggen_ds = SyntheticImageGenDataset(train_images, train_labels, train_indices)

        # Set up LM (Part B infrastructure reused)
        lm, tokenizer, overlay, _, _ = setup_part_b(device, args.vqvae_path)

        if os.path.exists(args.partb_ckpt):
            saved = torch.load(args.partb_ckpt, map_location=device)
            lm.load_state_dict(saved["lm"], strict=False)
            overlay.load_state_dict(saved["overlay"])
            print(f"Loaded Part B checkpoint from {args.partb_ckpt}")
        else:
            print(f"WARNING: {args.partb_ckpt} not found — training from init")

        hist = train_imggen(
            lm, tokenizer, overlay, imggen_ds, device,
            n_epochs=args.n_epochs, lr=args.lr,
            save_path=args.partc_ckpt, logger=logger,
        )
        logger.log_phase_summary("imggen_finetune_cc",
                                 final_loss=round(hist["img_loss"][-1], 6),
                                 best_epoch_avg=round(min(hist["epoch_avg"]), 6))

    # ── Stage: generate (shared VQ-VAE, inference-only improvements) ──────────
    if args.stage == "generate":
        lm, tokenizer, overlay, _, _ = setup_part_b(device, args.vqvae_path)
        if os.path.exists(args.partc_ckpt):
            saved = torch.load(args.partc_ckpt, map_location=device)
            lm.load_state_dict(saved["lm"], strict=False)
            overlay.load_state_dict(saved["overlay"])

        vqvae_dec = VQVAE(K=256, d=64, beta=0.25, use_ema=True)
        vqvae_dec.load_state_dict(torch.load(args.vqvae_path, map_location="cpu"))

        generate_images_c(
            lm, tokenizer, vqvae_dec, device,
            n_per_class=3, n_candidates=args.n_candidates,
            use_cfg=not args.no_cfg, cfg_scale=args.cfg_scale,
            temperature=args.temperature, save_dir="plots_c",
        )

    # ── Stage: generate_cc (per-class VQ-VAEs for decoding) ───────────────────
    if args.stage in ("generate_cc", "both"):
        if args.stage == "generate_cc":
            lm, tokenizer, overlay, _, _ = setup_part_b(device, args.vqvae_path)
            if os.path.exists(args.partc_ckpt):
                saved = torch.load(args.partc_ckpt, map_location=device)
                lm.load_state_dict(saved["lm"], strict=False)
                overlay.load_state_dict(saved["overlay"])

        class_vqvaes = load_class_vqvaes(save_dir="weights", device="cpu")

        generate_images_class_conditional(
            lm, tokenizer, class_vqvaes, device,
            n_per_class=3, n_candidates=args.n_candidates,
            use_cfg=not args.no_cfg, cfg_scale=args.cfg_scale,
            temperature=args.temperature, save_dir="plots_c",
        )

    logger.save()
    print("\nPart C complete.")


if __name__ == "__main__":
    main()

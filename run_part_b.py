"""
Part B Runner — Discrete VQ-VAE VLM
Run: python run_part_b.py [--device cuda] [--stage vqvae|lm|eval|ablation]
"""
import argparse
import math
import time
import torch
import os
import numpy as np

from part_a.logger import RunLogger
from part_b.vqvae import (
    VQVAE, train_vqvae, compute_quantisation_gap,
    codebook_analysis, plot_vqvae_history, verify_vqvae,
)
from part_b.dataset import (
    generate_dataset, stratified_split_b, visualise_grid,
    AlpacaDataset,
)
from part_b.train import (
    load_lm_b, compute_ppl0_b, setup_part_b, train_part_b,
    lambda_gamma_ablation, break_protection_test, vqvae_ablation,
    LM_MODEL_ID, LORA_CONFIG,
)
from part_b.evaluate import (
    compute_ppl_b, vqa_exact_match_b, generate_images,
    show_logit_histograms, temperature_sweep,
    plot_confusion_matrix, print_qualitative_b,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage",  default="all",
                        choices=["all", "vqvae", "lm", "eval",
                                 "ablation_vqvae", "ablation_lm",
                                 "break_protection"])
    parser.add_argument("--vqvae_path", default="weights/vqvae_best.pt")
    parser.add_argument("--n_per_class", type=int, default=1000)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    import time
    start_time = time.time()

    os.makedirs("weights",  exist_ok=True)
    os.makedirs("plots",    exist_ok=True)
    os.makedirs("cache_b",  exist_ok=True)

    if args.stage in ("ablation_vqvae",):
        log_dir = "logs_b_ablation_vqvae"
    elif args.stage in ("ablation_lm",):
        log_dir = "logs_b_ablation_lm"
    elif args.stage in ("break_protection",):
        log_dir = "logs_b_break_protection"
    else:
        log_dir = "logs_b"
    os.makedirs(log_dir, exist_ok=True)

    # ── Logger ──
    logger = RunLogger(log_dir=log_dir)
    logger.log_hyperparams(
        device=str(device),
        stage=args.stage,
        n_per_class=args.n_per_class,
        vqvae_path=args.vqvae_path,
        vqvae=dict(K=256, d=64, beta=0.25, use_ema=True, gamma=0.99, threshold=2,
                   n_epochs=150, batch_size=64, lr=3e-4),
        lm_model=LM_MODEL_ID,
        lora=LORA_CONFIG,
        lm_train=dict(n_epochs=3, batch_size=16, grad_accum=4,
                      lam=0.2, gamma_img=0.5, eval_every=300),
    )

    # ── VQ-VAE verification ──
    verify_vqvae()

    # ── Generate synthetic dataset ──
    print("\nGenerating synthetic dataset...")
    images, labels = generate_dataset(n_per_class=args.n_per_class, seed=42)
    train_idx, val_idx = stratified_split_b(images, labels, seed=42)
    visualise_grid(images, labels, n_per_class=5, save_path="plots/synthetic_grid.png")
    print(f"Dataset: {len(train_idx)} train, {len(val_idx)} val")
    logger.log_hyperparams(n_train=len(train_idx), n_val=len(val_idx))

    # ── Stage: VQ-VAE training ──
    if args.stage in ("all", "vqvae"):
        print("\n=== VQ-VAE Training ===")
        vqvae = VQVAE(K=256, d=64, beta=0.25, use_ema=True, gamma=0.99, threshold=2)
        hist = train_vqvae(
            vqvae, images, train_idx, val_idx, device,
            n_epochs=150, batch_size=64, lr=3e-4,
            save_path=args.vqvae_path,
        )
        plot_vqvae_history(hist, save_dir="plots")

        gap = compute_quantisation_gap(vqvae, images[val_idx], device)
        print(f"Quantisation gap Δ = {gap:.4f}  (expected ≈ 1.8)")

        logger.log_phase_summary("vqvae_train",
                                 final_recon_mse=round(hist["recon_mse"][-1], 6),
                                 final_perplexity=round(hist["perplexity"][-1], 2),
                                 final_dead_codes=hist["dead_codes"][-1],
                                 quantisation_gap=round(gap, 6),
                                 recon_mse_history=hist["recon_mse"],
                                 perplexity_history=hist["perplexity"],
                                 dead_codes_history=hist["dead_codes"])
        logger.log_check("vqvae_recon_mse", round(hist["recon_mse"][-1], 6),
                         hist["recon_mse"][-1] <= 0.01, expected="<= 0.01")
        logger.log_check("vqvae_perplexity", round(hist["perplexity"][-1], 2),
                         hist["perplexity"][-1] >= 200, expected=">= 200")
        logger.log_check("vqvae_dead_codes", hist["dead_codes"][-1],
                         hist["dead_codes"][-1] == 0, expected="0")
        logger.log_check("quantisation_gap", round(gap, 4),
                         True, note="expected ≈ 1.8")

        codebook_analysis(vqvae, images, labels, device, save_dir="plots")

    if args.stage in ("ablation_vqvae",):
        print("\n=== VQ-VAE Ablation (Table 2) ===")
        results = vqvae_ablation(images, train_idx, val_idx, device, logger=logger)
        print("\nTable 2:")
        print(f"{'Config':<10} {'K':>5} {'β':>5} {'EMA':>5} {'Perp':>8} {'MSE':>8} {'Δ':>8}")
        for r in results:
            print(f"{r['name']:<10} {r['K']:>5} {r['beta']:>5.2f} "
                  f"{str(r['use_ema']):>5} {r['final_perp']:>8.1f} "
                  f"{r['final_mse']:>8.5f} {r['gap']:>8.4f}")
        logger.log_phase_summary("vqvae_ablation", results=results)

    # ── Stage: LM training ──
    if args.stage in ("all", "lm"):
        print("\n=== Part B LM Setup + Training ===")
        lm, tokenizer, overlay, vqvae, datasets = setup_part_b(device, args.vqvae_path)
        alpaca_ds = AlpacaDataset(n=1000)
        ppl0 = compute_ppl0_b(lm, tokenizer, device)
        logger.log_hyperparams(ppl0=round(ppl0, 4))

        expected_step0_loss = math.log(49410)
        print(f"\nExpected step-0 loss: {expected_step0_loss:.3f} nats")
       
        logger.log_check("expected_step0_loss", round(expected_step0_loss, 4), True,
                         note="log(49410) ≈ 10.8 nats")
        logger.log_check("lm_hidden_size", lm.config.hidden_size,
                         lm.config.hidden_size == 960, expected=960)
        logger.log_check("lm_vocab_size_original", lm.config.vocab_size,
                         lm.config.vocab_size == 49152, expected=49152)

        history = train_part_b(
            lm, tokenizer, overlay, datasets, alpaca_ds, device, ppl0,
            n_epochs=3, batch_size=16, grad_accum=4,
            lam=0.2, gamma_img=0.5, eval_every=300,
            logger=logger,
        )
        final_R = history["R"][-1] if history["R"] else None
        print(f"\nFinal R = {final_R:.4f}" if final_R else "No R recorded")
        if final_R is not None:
            logger.log_check("forgetting_ratio_R", round(final_R, 4),
                             final_R < 1.3, expected="< 1.3")
        logger.log_phase_summary("lm_train",
                                 ppl_history=history["ppl"],
                                 R_history=history["R"])

        torch.save({"lm": lm.state_dict(), "overlay": overlay.state_dict()},
                   "weights/lm_partb_baseline.pt")

    # ── Stage: Evaluation ──
    if args.stage in ("all", "eval"):
        print("\n=== Part B Evaluation ===")
        lm, tokenizer, overlay, vqvae, datasets = setup_part_b(device, args.vqvae_path)
        lm.gradient_checkpointing_disable()

        ckpt = "weights/lm_partb_baseline.pt"
        if os.path.exists(ckpt):
            saved = torch.load(ckpt, map_location=device)
            lm.load_state_dict(saved["lm"], strict=False)
            overlay.load_state_dict(saved["overlay"])
            print(f"Loaded checkpoint from {ckpt}")
        logger.log_check("checkpoint_loaded", ckpt, os.path.exists(ckpt))

        # VQA accuracy
        vqa_results = vqa_exact_match_b(
            lm, tokenizer, datasets["vqa_val_ds"], device, n_samples=500
        )
        print(f"VQA overall: {vqa_results['overall']*100:.2f}%")
        print("Per-template:", {k: f"{v*100:.1f}%" for k,v in vqa_results['per_template'].items()})
        print("Per-class:",   {k: f"{v*100:.1f}%" for k,v in vqa_results['per_class'].items()})
        logger.log_phase_summary("eval",
                                 vqa_overall=round(vqa_results["overall"], 6),
                                 per_template=vqa_results["per_template"],
                                 per_class=vqa_results["per_class"])

        # Save all VQA generations
        for ex in vqa_results["examples"]:
            logger.log_generation("vqa_eval", **ex)

        # Confusion matrix
        plot_confusion_matrix(vqa_results["examples"], save_path="plots/confusion_b.png")

        # Qualitative examples
        print_qualitative_b(vqa_results["examples"])

        # Image generation (T=1.0)
        vqvae_model = VQVAE(K=256, d=64, beta=0.25, use_ema=True)
        vqvae_model.load_state_dict(torch.load(args.vqvae_path, map_location="cpu"))
        generate_images(lm, tokenizer, vqvae_model, device,
                        n_per_class=2, temperature=1.0, save_dir="plots")

        # Temperature sweep
        temperature_sweep(lm, tokenizer, vqvae_model, device, save_dir="plots")

        # Logit histograms
        show_logit_histograms(lm, tokenizer, datasets["vqa_val_ds"], device,
                              example_idx=0, save_path="plots/logit_histogram.png")

    # ── Stage: λ/γ ablation ──
    if args.stage in ("ablation_lm",):
        results = lambda_gamma_ablation(device, args.vqvae_path, logger=logger)
        logger.log_phase_summary("lambda_gamma_ablation", results=results)

    # ── Stage: break-the-protection ──
    if args.stage in ("break_protection",):
        lm, tokenizer, overlay, vqvae, datasets = setup_part_b(device, args.vqvae_path)
        alpaca_ds = AlpacaDataset(n=1000)
        ppl0 = compute_ppl0_b(lm, tokenizer, device)
        final_R = break_protection_test(lm, tokenizer, overlay, datasets, alpaca_ds, device, ppl0, logger=logger)
        logger.log_check("break_protection_R", round(final_R, 4),
                         final_R > 1.3, expected="> 1.3 (catastrophic forgetting)")

    logger.save()
    end_time = time.time()
    if torch.cuda.is_available():
        vram = torch.cuda.max_memory_allocated() / 1e9
        print(f"Peak VRAM: {vram:.2f} GB")
    print(f"Total time: {(end_time - start_time)/60:.2f} min")

    print("\nPart B complete.")


if __name__ == "__main__":
    main()

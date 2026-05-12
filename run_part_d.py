"""
Part D Runner — Contrastive Cross-Modal Alignment
Run: python run_part_d.py [--lam_nce 0.3] [--nce_temp 0.07]

Adds InfoNCE contrastive loss to Phase 2, directly optimising for
cross-modal alignment (cross_matched metric in the modality gap).
Everything else (Phase 1, Phase 3, evaluation) is identical to Part A.

Outputs written to: logs_d/, weights_d/, plots_d/  — nothing in Part A is touched.
"""
import argparse
import os
import torch

from part_a.connector import MLPConnector, verify_connector
from part_a.dataset import build_datasets, AlpacaDataset
from part_a.logger import RunLogger
from part_a.train import (
    load_models, compute_ppl0, phase1_train, phase1_check_rnorm,
    phase3_train, LM_MODEL_ID, CLIP_MODEL_ID, LORA_CONFIG,
)
from part_a.evaluate import (
    compute_ppl, vqa_exact_match, majority_baseline, text_only_baseline,
    compute_modality_gap, plot_training_curves,
)
from part_d.train import phase2_train_d, phase3_train_d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",   default="cuda")
    parser.add_argument("--lam",      type=float, default=0.2,
                        help="Language replay weight (same as Part A)")
    parser.add_argument("--lam_nce",  type=float, default=1.0,
                        help="InfoNCE+variance weight (applied before /grad_accum; text is no_grad so safe at 1.0)")
    parser.add_argument("--nce_temp", type=float, default=0.1,
                        help="InfoNCE temperature (0.1 is more stable than 0.07 at batch=16)")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs("weights_d", exist_ok=True)
    os.makedirs("plots_d",   exist_ok=True)
    os.makedirs("cache",     exist_ok=True)
    os.makedirs("logs_d",    exist_ok=True)

    logger = RunLogger(log_dir="logs_d")
    logger.log_hyperparams(
        device=str(device),
        lm_model=LM_MODEL_ID,
        clip_model=CLIP_MODEL_ID,
        lora=LORA_CONFIG,
        lam=args.lam,
        lam_nce=args.lam_nce,
        nce_temperature=args.nce_temp,
        phase1=dict(n_epochs=1, batch_size=32, lr=3e-4),
        phase2=dict(n_epochs=1, batch_size=16, lr=5e-4, grad_accum=4,
                    note="lam_nce effective weight = lam_nce/grad_accum per step"),
        phase3=dict(n_epochs=1, batch_size=16, lr=2e-4),
    )

    verify_connector()

    clip, processor, lm, tokenizer = load_models(device)
    clip = clip.to(device)
    logger.log_check("lm_hidden_size", lm.config.hidden_size,
                     lm.config.hidden_size == 960, expected=960)

    datasets  = build_datasets(clip, processor, device, cache_dir="cache")
    alpaca_ds = datasets["alpaca_ds"]

    ppl0 = compute_ppl0(lm, tokenizer, alpaca_ds, device)
    logger.log_hyperparams(ppl0=round(ppl0, 4))

    test_feats_200  = datasets["test_feats"][:200]
    test_questions  = [datasets["vqa_val_ds"][i][1] for i in range(200)]
    mg_history      = {}

    # ── Phase 0 ───────────────────────────────────────────────────────────────
    mg0 = compute_modality_gap(MLPConnector().to(device), lm, tokenizer,
                               test_feats_200, test_questions, device)
    mg_history["phase0"] = mg0
    logger.log_phase_summary("phase0", **{k: round(v, 6) for k, v in mg0.items()})
    print(f"Phase 0 | MG={mg0['MG']:.4f} | cross_matched={mg0['cross_matched']:.4f}")

    # ── Phase 1: Connector init (unchanged from Part A) ───────────────────────
    connector = MLPConnector().to(device)
    connector = phase1_train(
        connector, lm, tokenizer, datasets["caption_ds"], device,
        n_epochs=1, batch_size=32, lr=3e-4,
        save_path="weights_d/connector_phaseD1.pt",
        logger=logger,
    )
    phase1_check_rnorm(connector, lm, datasets["vqa_val_ds"], tokenizer, device,
                       logger=logger)

    mg1 = compute_modality_gap(connector, lm, tokenizer,
                               test_feats_200, test_questions, device)
    mg_history["phase1"] = mg1
    logger.log_phase_summary("phase1", **{k: round(v, 6) for k, v in mg1.items()})
    print(f"Phase 1 | MG={mg1['MG']:.4f} | cross_matched={mg1['cross_matched']:.4f}")

    # ── Phase 2: SFT + Replay + InfoNCE (Part D addition) ────────────────────
    history2 = phase2_train_d(
        connector, lm, tokenizer,
        datasets["vqa_train_ds"], alpaca_ds, device, ppl0,
        n_epochs=1, batch_size=16, lr=5e-4,
        lam=args.lam, lam_nce=args.lam_nce, nce_temperature=args.nce_temp,
        grad_accum=4,
        save_path="weights_d/connector_phaseD2.pt",
        logger=logger,
    )

    mg2 = compute_modality_gap(connector, lm, tokenizer,
                               test_feats_200, test_questions, device)
    mg_history["phase2"] = mg2
    logger.log_phase_summary("phase2_d", **{k: round(v, 6) for k, v in mg2.items()})
    print(f"Phase 2 | MG={mg2['MG']:.4f} | cross_matched={mg2['cross_matched']:.4f}")

    # ── Phase 3: VQA + InfoNCE (keeps alignment from regressing) ─────────────
    history3 = phase3_train_d(
        connector, lm, tokenizer, datasets["vqa_train_ds"], device, ppl0,
        n_epochs=1, batch_size=16, lr=2e-4,
        lam_nce=args.lam_nce, nce_temperature=args.nce_temp,
        save_path="weights_d/connector_phaseD3.pt",
        logger=logger,
    )

    mg3 = compute_modality_gap(connector, lm, tokenizer,
                               test_feats_200, test_questions, device)
    mg_history["phase3"] = mg3
    logger.log_phase_summary("phase3", **{k: round(v, 6) for k, v in mg3.items()})
    print(f"Phase 3 | MG={mg3['MG']:.4f} | cross_matched={mg3['cross_matched']:.4f}")

    # ── Final evaluation ──────────────────────────────────────────────────────
    print("\n=== Part D Final Evaluation ===")
    if hasattr(lm, 'gradient_checkpointing_disable'):
        lm.gradient_checkpointing_disable()

    vqa_results = vqa_exact_match(
        connector, lm, tokenizer, datasets["vqa_val_ds"], device, n_samples=500
    )
    maj_acc  = majority_baseline(datasets["vqa_val_ds"])
    text_acc = text_only_baseline(lm, tokenizer, datasets["vqa_val_ds"], device, n_samples=200)

    print(f"VQA overall:    {vqa_results['overall']*100:.2f}%")
    print(f"Majority base:  {maj_acc*100:.2f}%")
    print(f"Text-only base: {text_acc*100:.2f}%")

    logger.log_phase_summary("final_eval",
                             vqa_overall=round(vqa_results["overall"], 6),
                             per_template=vqa_results["per_template"],
                             per_class=vqa_results["per_class"],
                             majority_baseline=round(maj_acc, 6),
                             text_only_baseline=round(text_acc, 6))
    logger.log_check("vqa_beats_majority", vqa_results["overall"],
                     vqa_results["overall"] > maj_acc,
                     expected=f"> {maj_acc:.4f}")

    # ── Modality gap summary ───────────────────────────────────────────────────
    print("\n=== MG Change Across Phases (Part D) ===")
    for phase, mg in mg_history.items():
        print(f"  {phase}: MG={mg['MG']:.4f} | "
              f"within_v={mg['within_visual']:.4f} | "
              f"cross_match={mg['cross_matched']:.4f}")

    plot_training_curves({"phase2": history2, "phase3": history3},
                         ppl0, save_dir="plots_d")

    logger.save()
    print("\nPart D complete. Logs → logs_d/  Weights → weights_d/  Plots → plots_d/")


if __name__ == "__main__":
    main()

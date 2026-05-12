"""
Part E Runner — QFormer Connector VLM
Run: python run_part_e.py [--device cuda] [--m_queries 32]
                          [--lambda_ent 0.01] [--lambda_orth 0.1]
                          [--ablation none|m_sweep]

Ablations:
  none     — full 3-phase pipeline with M=m_queries
  m_sweep  — sweep M ∈ {4, 8, 16, 32} through Phase 1+2
"""
import argparse
import os
import time

import torch

from part_a.dataset import build_datasets, AlpacaDataset
from part_a.logger import RunLogger
from part_a.train import load_models, compute_ppl0, LM_MODEL_ID, CLIP_MODEL_ID, LORA_CONFIG
from part_a.evaluate import (
    compute_ppl,
    vqa_exact_match,
    majority_baseline,
    text_only_baseline,
    compute_modality_gap,
    plot_training_curves,
    print_qualitative_examples,
)

from part_e.qformer import (
    QFormerConnector,
    verify_qformer,
    compute_collapse_metric,
)
from part_e.train import (
    phase1_train,
    phase1_check_rnorm,
    phase2_train,
    phase3_train,
    m_ablation,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",      default="cuda")
    parser.add_argument("--m_queries",   type=int,   default=32,
                        help="Number of learnable query tokens (BLIP-2 canonical: 32)")
    parser.add_argument("--lambda_ent",  type=float, default=0.01,
                        help="Entropy regularisation weight (collapse prevention, Phase 1+2)")
    parser.add_argument("--lambda_orth", type=float, default=1.0,
                        help="Output orthogonality weight (collapse prevention, Phase 1+2)")
    parser.add_argument("--ablation",    default="none", choices=["none", "m_sweep"])
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(
        f"Device: {device}  |  M={args.m_queries}  |  "
        f"λ_ent={args.lambda_ent}  |  λ_orth={args.lambda_orth}"
    )

    start_time = time.time()

    for d in ["weights_e", "plots_e", "cache"]:
        os.makedirs(d, exist_ok=True)

    log_dir = "logs_e" if args.ablation == "none" else f"logs_e_{args.ablation}"
    os.makedirs(log_dir, exist_ok=True)

    logger = RunLogger(log_dir=log_dir)
    logger.log_hyperparams(
        device=str(device),
        M=args.m_queries,
        lambda_ent=args.lambda_ent,
        lambda_orth=args.lambda_orth,
        ablation=args.ablation,
        lm_model=LM_MODEL_ID,
        clip_model=CLIP_MODEL_ID,
        lora=LORA_CONFIG,
        phase1=dict(n_epochs=1, batch_size=32, lr=3e-4),
        phase2=dict(n_epochs=1, batch_size=16, lr=5e-4, lam=0.2, grad_accum=4),
        phase3=dict(n_epochs=1, batch_size=16, lr=2e-4),
    )

    # ── Verify QFormer architecture ──────────────────────────────────────────
    verify_qformer(M=args.m_queries)

    # ── Load models ──────────────────────────────────────────────────────────
    clip, processor, lm, tokenizer = load_models(device)
    clip = clip.to(device)
    logger.log_check("lm_hidden_size", lm.config.hidden_size,
                     lm.config.hidden_size == 960, expected=960)
    logger.log_check("vocab_size", lm.config.vocab_size,
                     lm.config.vocab_size == 49152, expected=49152)

    # ── Build datasets (reuse Part A CIFAR-10 cache) ─────────────────────────
    datasets  = build_datasets(clip, processor, device, cache_dir="cache")
    alpaca_ds = datasets["alpaca_ds"]

    ppl0 = compute_ppl0(lm, tokenizer, alpaca_ds, device)
    logger.log_hyperparams(ppl0=round(ppl0, 4))

    # Fixed probe for modality gap (same 200 items across all phases, seed=42)
    test_feats_200 = datasets["test_feats"][:200]
    test_questions = [datasets["vqa_val_ds"][i][1] for i in range(200)]
    mg_history     = {}

    # ── Phase 0: modality gap before any training ─────────────────────────────
    _untrained = QFormerConnector(M=args.m_queries).to(device)
    mg0 = compute_modality_gap(_untrained, lm, tokenizer,
                               test_feats_200, test_questions, device)
    mg_history["phase0"] = mg0
    logger.log_phase_summary("phase0", **{k: round(v, 6) for k, v in mg0.items()})
    print(f"Phase 0 MG = {mg0['MG']:.4f}")
    del _untrained

    # ── M sweep ablation (exits early) ───────────────────────────────────────
    if args.ablation == "m_sweep":
        m_ablation(
            clip, processor, lm, tokenizer, datasets, device, ppl0,
            m_values=[4, 8, 16, 32],
            lambda_ent=args.lambda_ent,
            lambda_orth=args.lambda_orth,
            logger=logger,
        )
        logger.save()
        return

    # ── Phase 1: QFormer Initialisation ──────────────────────────────────────
    connector = QFormerConnector(M=args.m_queries).to(device)
    connector = phase1_train(
        connector, lm, tokenizer, datasets["caption_ds"], device,
        n_epochs=1, batch_size=32, lr=3e-4,
        lambda_ent=args.lambda_ent, lambda_orth=args.lambda_orth,
        logger=logger,
    )
    rnorm, collapse1 = phase1_check_rnorm(
        connector, lm, datasets["vqa_val_ds"], tokenizer, device, logger=logger
    )
    logger.log_phase_summary("phase1", rnorm=round(rnorm, 6), collapse=round(collapse1, 6))

    mg1 = compute_modality_gap(connector, lm, tokenizer,
                               test_feats_200, test_questions, device)
    mg_history["phase1"] = mg1
    logger.log_phase_summary("phase1", **{k: round(v, 6) for k, v in mg1.items()})
    print(f"Phase 1 MG = {mg1['MG']:.4f}  |  collapse = {collapse1:.4f}")

    # Phase 1 caption samples (greedy)
    print("\nPhase 1 caption samples (greedy):")
    lm.eval()
    connector.eval()
    if hasattr(lm, "gradient_checkpointing_disable"):
        lm.gradient_checkpointing_disable()
    _embed   = lm.get_input_embeddings()
    em_dtype = _embed.weight.dtype
    for i in range(5):
        feat    = datasets["vqa_val_ds"].features[i:i+1].to(device).float()
        vis     = connector(feat).to(em_dtype)                         # [1, M, 960]
        bos_emb = _embed(torch.tensor([[tokenizer.bos_token_id]], device=device))
        prompt  = torch.cat([bos_emb, vis], dim=1)
        attn    = torch.ones(1, prompt.shape[1], dtype=torch.long, device=device)
        out_ids = lm.generate(inputs_embeds=prompt, attention_mask=attn,
                               max_new_tokens=20, do_sample=False, use_cache=True)
        caption = tokenizer.decode(out_ids[0], skip_special_tokens=True)
        print(f"  [{i}] {caption}")
        logger.log_generation("phase1_caption", sample_idx=i, caption=caption)
    connector.train()
    lm.train()

    # ── Phase 2: SFT + Replay ────────────────────────────────────────────────
    history2 = phase2_train(
        connector, lm, tokenizer,
        datasets["vqa_train_ds"], alpaca_ds, device, ppl0,
        n_epochs=1, batch_size=16, lr=5e-4, lam=0.2, grad_accum=4,
        lambda_ent=args.lambda_ent, lambda_orth=args.lambda_orth,
        logger=logger,
    )
    mg2 = compute_modality_gap(connector, lm, tokenizer,
                               test_feats_200, test_questions, device)
    mg_history["phase2"] = mg2
    logger.log_phase_summary("phase2", **{k: round(v, 6) for k, v in mg2.items()})
    print(f"Phase 2 MG = {mg2['MG']:.4f}")

    # ── Phase 3: VQA Alignment ───────────────────────────────────────────────
    history3 = phase3_train(
        connector, lm, tokenizer,
        datasets["vqa_train_ds"], device, ppl0,
        n_epochs=1, batch_size=16, lr=2e-4,
        logger=logger,
    )
    mg3 = compute_modality_gap(connector, lm, tokenizer,
                               test_feats_200, test_questions, device)
    mg_history["phase3"] = mg3
    logger.log_phase_summary("phase3", **{k: round(v, 6) for k, v in mg3.items()})
    print(f"Phase 3 MG = {mg3['MG']:.4f}")

    # ── Final Evaluation ─────────────────────────────────────────────────────
    print("\n=== Final Evaluation ===")
    if hasattr(lm, "gradient_checkpointing_disable"):
        lm.gradient_checkpointing_disable()

    vqa_results = vqa_exact_match(
        connector, lm, tokenizer, datasets["vqa_val_ds"], device, n_samples=10_000
    )
    print(f"VQA overall: {vqa_results['overall']*100:.2f}%")
    print("Per-template:", {k: f"{v*100:.1f}%" for k, v in vqa_results["per_template"].items()})
    print("Per-class:",   {k: f"{v*100:.1f}%" for k, v in vqa_results["per_class"].items()})
    logger.log_phase_summary("final_eval",
                             vqa_overall=round(vqa_results["overall"], 6),
                             per_template=vqa_results["per_template"],
                             per_class=vqa_results["per_class"])
    for ex in vqa_results["examples"]:
        logger.log_generation("vqa_eval", **ex)

    maj_acc  = majority_baseline(datasets["vqa_val_ds"])
    text_acc = text_only_baseline(lm, tokenizer, datasets["vqa_val_ds"], device, n_samples=200)
    print(f"Majority: {maj_acc*100:.2f}%  |  Text-only: {text_acc*100:.2f}%")
    logger.log_phase_summary("final_eval",
                             majority_baseline=round(maj_acc, 6),
                             text_only_baseline=round(text_acc, 6))
    logger.log_check("vqa_beats_majority", vqa_results["overall"],
                     vqa_results["overall"] > maj_acc, expected=f"> {maj_acc:.4f}")
    logger.log_check("forgetting_ratio_R",
                     round(history2["R"][-1], 4) if history2["R"] else None,
                     (history2["R"][-1] < 1.3)   if history2["R"] else False,
                     expected="< 1.3")
    if history2["collapse"]:
        logger.log_check("final_collapse",
                         round(history2["collapse"][-1], 4),
                         history2["collapse"][-1] < 0.5, expected="< 0.5")

    print_qualitative_examples(vqa_results["examples"])
    plot_training_curves({"phase2": history2, "phase3": history3},
                         ppl0, save_dir="plots_e")

    # ── Modality gap summary ─────────────────────────────────────────────────
    print("\n=== Modality Gap Summary ===")
    for phase, mg in mg_history.items():
        print(f"  {phase}: MG={mg['MG']:.4f} | "
              f"within_v={mg['within_visual']:.4f} | "
              f"cross_match={mg['cross_matched']:.4f}")

    elapsed = (time.time() - start_time) / 60
    if torch.cuda.is_available():
        vram = torch.cuda.max_memory_allocated() / 1e9
        print(f"Peak VRAM: {vram:.2f} GB")
        logger.log_hyperparams(peak_vram_gb=round(vram, 3))
    print(f"Total time: {elapsed:.2f} min")
    logger.log_hyperparams(total_time_min=round(elapsed, 2))

    logger.save()
    print("\nPart E complete.")


if __name__ == "__main__":
    main()

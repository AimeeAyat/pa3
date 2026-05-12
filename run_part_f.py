"""
Part F Runner — Flamingo-style Gated Cross-Attention VLM
Run: python run_part_f.py [--device cuda]

Architecture contrast vs Part A (MLP) and Part E (QFormer):
  • Input sequence has NO visual tokens — text only: [BOS, question..., answer..., EOS]
  • CLIP patches are injected inside the LM via gated cross-attention at layer 0
  • Gate tanh(α) starts at 0 (pure LM) and opens during training
  • Only ~3.3M new parameters (one cross-attention layer)
"""
import argparse
import os
import time

import torch

from part_a.dataset import build_datasets, AlpacaDataset
from part_a.logger import RunLogger
from part_a.train import load_models, compute_ppl0, LM_MODEL_ID, CLIP_MODEL_ID, LORA_CONFIG
from part_a.evaluate import (
    majority_baseline,
    text_only_baseline,
    plot_training_curves,
    print_qualitative_examples,
)

from part_f.gated_xattn import insert_gated_xattn, verify_gated_xattn, get_wrapper
from part_f.train import (
    phase1_train,
    phase1_check_gate,
    phase2_train,
    phase3_train,
)
from part_f.evaluate import (
    vqa_exact_match_f,
    gate_stats,
    compute_modality_gap_f,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    start_time = time.time()

    for d in ["weights_f", "plots_f", "cache"]:
        os.makedirs(d, exist_ok=True)
    os.makedirs("logs_f", exist_ok=True)

    logger = RunLogger(log_dir="logs_f")
    logger.log_hyperparams(
        device=str(device),
        lm_model=LM_MODEL_ID,
        clip_model=CLIP_MODEL_ID,
        lora=LORA_CONFIG,
        phase1=dict(n_epochs=1, batch_size=32, lr=3e-4),
        phase2=dict(n_epochs=1, batch_size=16, lr=5e-4, lam=0.2, grad_accum=4),
        phase3=dict(n_epochs=1, batch_size=16, lr=2e-4),
        architecture="gated_cross_attention",
        note="single first-layer wrap; no visual tokens in sequence",
    )

    # ── Verify architecture ───────────────────────────────────────────────────
    verify_gated_xattn()

    # ── Load models ───────────────────────────────────────────────────────────
    clip, processor, lm, tokenizer = load_models(device)
    clip = clip.to(device)
    logger.log_check("lm_hidden_size", lm.config.hidden_size,
                     lm.config.hidden_size == 960, expected=960)
    logger.log_check("vocab_size", lm.config.vocab_size,
                     lm.config.vocab_size == 49152, expected=49152)

    # ── Insert gated XAttn BEFORE apply_lora (so peft can traverse correctly) ─
    wrapper = insert_gated_xattn(lm)
    print(f"Inserted GatedXAttnWrapper at lm.model.layers[0]")
    logger.log_check("gated_xattn_inserted",
                     type(lm.model.layers[0]).__name__,
                     type(lm.model.layers[0]).__name__ == "GatedXAttnWrapper",
                     expected="GatedXAttnWrapper")
    logger.log_check("gate_init_zero",
                     wrapper.xattn.gate_value(), wrapper.xattn.gate_value() == 0.0,
                     expected=0.0)

    # ── Build datasets (reuse Part A CIFAR-10 cache) ──────────────────────────
    datasets  = build_datasets(clip, processor, device, cache_dir="cache")
    alpaca_ds = datasets["alpaca_ds"]

    ppl0 = compute_ppl0(lm, tokenizer, alpaca_ds, device)
    logger.log_hyperparams(ppl0=round(ppl0, 4))

    test_feats_200 = datasets["test_feats"][:200]
    test_questions = [datasets["vqa_val_ds"][i][1] for i in range(200)]
    mg_history     = {}

    # ── Phase 0: proxy modality gap before training ───────────────────────────
    mg0 = compute_modality_gap_f(wrapper, lm, tokenizer,
                                 test_feats_200, test_questions, device)
    mg_history["phase0"] = mg0
    logger.log_phase_summary("phase0", **{k: round(v, 6) for k, v in mg0.items()})
    print(f"Phase 0 MG (proxy) = {mg0['MG']:.4f}  gate={wrapper.xattn.gate_value():.4f}")

    # ── Phase 1: Gated XAttn Initialisation ──────────────────────────────────
    wrapper = phase1_train(
        wrapper, lm, tokenizer, datasets["caption_ds"], device,
        n_epochs=1, batch_size=32, lr=3e-4,
        logger=logger,
    )
    gate1 = phase1_check_gate(wrapper, logger=logger)
    logger.log_phase_summary("phase1", gate_after_p1=round(gate1, 6))

    mg1 = compute_modality_gap_f(wrapper, lm, tokenizer,
                                 test_feats_200, test_questions, device)
    mg_history["phase1"] = mg1
    logger.log_phase_summary("phase1", **{k: round(v, 6) for k, v in mg1.items()})
    print(f"Phase 1 MG = {mg1['MG']:.4f}  gate={gate1:.4f}")

    # Phase 1 caption samples (greedy)
    print("\nPhase 1 caption samples (greedy):")
    lm.eval()
    if hasattr(lm, "gradient_checkpointing_disable"):
        lm.gradient_checkpointing_disable()
    for i in range(5):
        feat   = datasets["vqa_val_ds"].features[i:i+1].to(device).float()
        bos_id = torch.tensor([[tokenizer.bos_token_id]], device=device)
        wrapper.set_clip_feats(feat)
        out_ids = lm.generate(
            input_ids=bos_id,
            max_new_tokens=20, do_sample=False, use_cache=True,
        )
        wrapper.set_clip_feats(None)
        caption = tokenizer.decode(out_ids[0][1:], skip_special_tokens=True)
        print(f"  [{i}] {caption}")
        logger.log_generation("phase1_caption", sample_idx=i, caption=caption)
    lm.train()

    # ── Phase 2: SFT + Replay ─────────────────────────────────────────────────
    history2 = phase2_train(
        wrapper, lm, tokenizer,
        datasets["vqa_train_ds"], alpaca_ds, device, ppl0,
        n_epochs=1, batch_size=16, lr=5e-4, lam=0.2, grad_accum=4,
        logger=logger,
    )
    mg2 = compute_modality_gap_f(wrapper, lm, tokenizer,
                                 test_feats_200, test_questions, device)
    mg_history["phase2"] = mg2
    logger.log_phase_summary("phase2", **{k: round(v, 6) for k, v in mg2.items()})
    print(f"Phase 2 MG = {mg2['MG']:.4f}  gate={wrapper.xattn.gate_value():.4f}")

    # ── Phase 3: VQA Alignment ────────────────────────────────────────────────
    history3 = phase3_train(
        wrapper, lm, tokenizer,
        datasets["vqa_train_ds"], device, ppl0,
        n_epochs=1, batch_size=16, lr=2e-4,
        logger=logger,
    )
    mg3 = compute_modality_gap_f(wrapper, lm, tokenizer,
                                 test_feats_200, test_questions, device)
    mg_history["phase3"] = mg3
    logger.log_phase_summary("phase3", **{k: round(v, 6) for k, v in mg3.items()})
    print(f"Phase 3 MG = {mg3['MG']:.4f}  gate={wrapper.xattn.gate_value():.4f}")

    # ── Final Evaluation ──────────────────────────────────────────────────────
    print("\n=== Final Evaluation ===")
    if hasattr(lm, "gradient_checkpointing_disable"):
        lm.gradient_checkpointing_disable()

    vqa_results = vqa_exact_match_f(
        wrapper, lm, tokenizer, datasets["vqa_val_ds"], device, n_samples=10_000
    )
    print(f"VQA overall: {vqa_results['overall']*100:.2f}%")
    print("Per-template:", {k: f"{v*100:.1f}%" for k, v in vqa_results["per_template"].items()})
    print("Per-class:",   {k: f"{v*100:.1f}%" for k, v in vqa_results["per_class"].items()})
    logger.log_phase_summary("final_eval",
                             vqa_overall=round(vqa_results["overall"], 6),
                             per_template=vqa_results["per_template"],
                             per_class=vqa_results["per_class"],
                             **gate_stats(wrapper))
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

    print_qualitative_examples(vqa_results["examples"])
    plot_training_curves({"phase2": history2, "phase3": history3},
                         ppl0, save_dir="plots_f")

    # ── Modality gap + gate summary ───────────────────────────────────────────
    print("\n=== Modality Gap Summary (proxy) ===")
    for phase, mg in mg_history.items():
        print(f"  {phase}: MG={mg['MG']:.4f} | "
              f"within_v={mg['within_visual']:.4f} | "
              f"cross_match={mg['cross_matched']:.4f}")

    print(f"\nFinal gate: α={wrapper.xattn.alpha.item():.6f}  "
          f"tanh(α)={wrapper.xattn.gate_value():.6f}")

    elapsed = (time.time() - start_time) / 60
    if torch.cuda.is_available():
        vram = torch.cuda.max_memory_allocated() / 1e9
        print(f"Peak VRAM: {vram:.2f} GB")
        logger.log_hyperparams(peak_vram_gb=round(vram, 3))
    print(f"Total time: {elapsed:.2f} min")
    logger.log_hyperparams(total_time_min=round(elapsed, 2))

    logger.save()
    print("\nPart F complete.")


if __name__ == "__main__":
    main()

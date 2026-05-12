"""
Part B Training — Mixed-objective fine-tuning
L_mixed = L_VQA + λ·L_LM + γ_img·L_IMG

Design choices (from papers):
- Sequential forward/backward (not joint): uses 1/3 peak activation memory
- Single scaler.step() after all three backward passes
- Gradient accumulation ×4, OneCycleLR (10% warmup)
- Reference model πref on CPU (saves ~0.72 GB GPU)
- gradient_checkpointing during training, disabled for generate() (KV-cache incompatible)
- steps_per_epoch = max(len(vqa), len(imggen), len(text)) to use largest dataset as epoch clock
"""
import os
import copy
import math
import torch
import torch.nn as nn
from .logger import RunLogger
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
from .vocab import mask_logits_for_text, mask_logits_for_image

from .vqvae import VQVAE, train_vqvae, compute_quantisation_gap
from .vocab import (
    expand_vocabulary, OverlayEmbedding, attach_overlay,
    CodebookProjector, mask_logits_for_text, projector_warmup, embedding_transplant,
    verify_norm_ratio, V_TXT, V_TOTAL,
)
from .dataset import (
    build_datasets_b, make_vqa_collate_b, make_imggen_collate,
    make_alpaca_collate_b, infinite_loader_b, AlpacaDataset,
    generate_dataset, stratified_split_b, visualise_grid,
)
from .evaluate import (
    compute_ppl_b, vqa_exact_match_b, generate_images,
    show_logit_histograms,
)

LM_MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"

LORA_CONFIG = dict(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
)


# ── Model loading ─────────────────────────────────────────────────────────────

def load_lm_b(device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(LM_MODEL_ID)
    tokenizer.padding_side = "left"  # CRITICAL for decoder-only batched generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lm = AutoModelForCausalLM.from_pretrained(LM_MODEL_ID, torch_dtype=torch.bfloat16)
    lm = lm.to(device)

    assert lm.config.hidden_size == 960
    assert lm.config.vocab_size  == 49152
    print(f"SmolLM2 loaded | d={lm.config.hidden_size} | vocab={lm.config.vocab_size}")
    return lm, tokenizer


# ── PPL0 baseline ─────────────────────────────────────────────────────────────

def compute_ppl0_b(lm, tokenizer, device, n_samples=100) -> float:
    alpaca_ds = AlpacaDataset(n=1000)
    ppl = compute_ppl_b(lm, tokenizer, alpaca_ds, device, n_samples=n_samples)
    print(f"[BASELINE] PPL0 = {ppl:.3f} (after vocab expansion to {49410} tokens, expected ≈ 11)")
    return ppl


# ── Full Part B setup ─────────────────────────────────────────────────────────

def setup_part_b(device: torch.device, vqvae_path: str = "weights/vqvae_best.pt"):
    """
    1. Load SmolLM2
    2. Load trained VQ-VAE
    3. Expand vocabulary (BEFORE LoRA)
    4. Projector warm-up (Phase 1)
    5. Embedding transplant (Phase 2)
    6. Apply LoRA
    Returns: lm, tokenizer, overlay, vqvae, datasets
    """
    lm, tokenizer = load_lm_b(device)

    # Load trained VQ-VAE (frozen hereafter)
    vqvae = VQVAE(K=256, d=64, beta=0.25, use_ema=True)
    vqvae.load_state_dict(torch.load(vqvae_path, map_location="cpu"))
    vqvae.eval()
    for p in vqvae.parameters():
        p.requires_grad_(False)
    print(f"VQ-VAE loaded from {vqvae_path}")

    # Build datasets (pre-encode images; vqvae goes to CPU after)
    datasets = build_datasets_b(vqvae, device)

    # Measure true baseline PPL on original vocab before any expansion
    _alpaca_ds = AlpacaDataset(n=1000)
    _ppl_pre = compute_ppl_b(lm, tokenizer, _alpaca_ds, device, n_samples=100)
    print(f"[BASELINE] PPL0 (pre-expansion, 49152 tokens) = {_ppl_pre:.3f}  ← expected ≈ 8")

    # Step 1: Expand vocabulary BEFORE LoRA
    expand_vocabulary(lm, tokenizer)

    # Create overlay embedding
    overlay = OverlayEmbedding(d_lm=960).to(device)
    attach_overlay(lm, overlay)

    # Step 2: Projector warm-up
    projector = CodebookProjector(d_cb=64, d_lm=960)
    text_mean = lm.model.embed_tokens.weight[:V_TXT].float().mean(dim=0).detach()
    projector = projector_warmup(
        projector, vqvae.codebook, text_mean, device, n_epochs=5, lr=5e-4
    )

    # Step 3: Embedding transplant
    embedding_transplant(lm, projector, vqvae.codebook, overlay, device)
    verify_norm_ratio(overlay, lm)
    del projector  # No longer needed

    # Step 4: Apply LoRA (AFTER resize and transplant)
    config = LoraConfig(**LORA_CONFIG)
    lm = get_peft_model(lm, config)
    lm.print_trainable_parameters()

    total = sum(p.numel() for p in lm.parameters())
    trainable = sum(p.numel() for p in lm.parameters() if p.requires_grad)
    print(f"Trainable params: {trainable/total*100:.4f}% (should be <1%)")



    return lm, tokenizer, overlay, vqvae, datasets


# ── Mixed-objective training ──────────────────────────────────────────────────

def train_part_b(
    lm,
    tokenizer,
    overlay: OverlayEmbedding,
    datasets: dict,
    alpaca_ds,
    device: torch.device,
    ppl0: float,
    n_epochs: int = 3,
    batch_size: int = 16,
    grad_accum: int = 4,
    lam: float = 0.2,
    gamma_img: float = 0.5,
    eval_every: int = 300,
    save_path: str = "weights/lm_partb.pt",
    log_prefix: str = "",
    logger: RunLogger = None,
) -> dict:
    """
    Mixed-objective training: L_VQA + λ·L_LM + γ_img·L_IMG
    Sequential forward/backward per task to minimise peak activation memory.
    """
    print(f"\n=== Part B Mixed Training (λ={lam}, γ_img={gamma_img}) ===")

    lm.train()
    lm.enable_input_require_grads()   # needed for grad checkpointing with integer input_ids
    lm.gradient_checkpointing_enable()

    vqa_collate    = make_vqa_collate_b(tokenizer, lm, device)
    imggen_collate = make_imggen_collate(tokenizer, device)
    alpaca_collate = make_alpaca_collate_b(tokenizer, device)

    vqa_loader    = DataLoader(datasets["vqa_train_ds"], batch_size=batch_size,
                               shuffle=True, collate_fn=vqa_collate, drop_last=True)
    imggen_loader = DataLoader(datasets["imggen_ds"], batch_size=batch_size,
                               shuffle=True, collate_fn=imggen_collate, drop_last=True)
    text_loader   = DataLoader(alpaca_ds, batch_size=batch_size, shuffle=True,
                               collate_fn=alpaca_collate, drop_last=True)

    # Steps per epoch = max of all three loaders (epoch clock follows largest)
    steps_per_epoch = max(len(vqa_loader), len(imggen_loader), len(text_loader))
    total_steps = n_epochs * steps_per_epoch
    print(f"Steps/epoch={steps_per_epoch} | Total steps={total_steps}")

    # LR groups per assignment spec: LoRA at 5e-4, overlay visual rows at 5e-5
    lora_params    = [p for n, p in lm.named_parameters() if p.requires_grad and "lora" in n]
    overlay_params = list(overlay.parameters())

    optimizer = Adam([
        {"params": lora_params,    "lr": 5e-4},
        {"params": overlay_params, "lr": 5e-5},
    ])
    scheduler = OneCycleLR(
        optimizer, max_lr=[5e-4, 5e-5],
        total_steps=total_steps, pct_start=0.1
    )
    scaler = torch.amp.GradScaler("cuda")

    # Infinite loaders (cycle smaller datasets)
    vqa_iter    = infinite_loader_b(vqa_loader)
    imggen_iter = infinite_loader_b(imggen_loader)
    text_iter   = infinite_loader_b(text_loader)

    history = {"vqa_loss": [], "img_loss": [], "lm_loss": [], "ppl": [], "R": []}
    step = 0

                    
    for epoch in range(n_epochs):
        for local_step in range(steps_per_epoch):
            vqa_batch    = next(vqa_iter)
            imggen_batch = next(imggen_iter)
            text_batch   = next(text_iter)

            if local_step % grad_accum == 0:
                optimizer.zero_grad()

            

                    
            # ── Task 1: VQA (sequential backward) ──
            labels_vqa = vqa_batch["labels"].clone()
            labels_vqa[labels_vqa >= V_TXT] = -100
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out_vqa = lm(
                    input_ids=vqa_batch["input_ids"],
                    attention_mask=vqa_batch["attention_mask"],
                    labels=labels_vqa,
                )
                loss_vqa = out_vqa.loss

            vqa_v = loss_vqa.item()
            # Check BEFORE backward: NaN backward poisons the gradient buffer and
            # causes GradScaler to skip the update for ALL tasks (including valid LM).
            if math.isfinite(vqa_v):
                scaler.scale(loss_vqa / grad_accum).backward()
            else:
                print(f"  [WARN] VQA NaN/Inf at step {step+1}, skipping VQA backward")

            # ── Task 2: Image generation (sequential backward) ──
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out_img = lm(
                    input_ids=imggen_batch["input_ids"],
                    attention_mask=imggen_batch["attention_mask"],
                    labels=imggen_batch["labels"],
                )
                loss_img = out_img.loss

            img_v = loss_img.item()
            if math.isfinite(img_v):
                scaler.scale(gamma_img * loss_img / grad_accum).backward()
            else:
                print(f"  [WARN] IMG NaN/Inf at step {step+1}, skipping IMG backward")

            # ── Task 3: Language replay — always backward (text-only, always finite) ──
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out_lm = lm(
                    input_ids=text_batch["input_ids"],
                    attention_mask=text_batch["attention_mask"],
                    labels=text_batch["labels"],
                )
                loss_lm = out_lm.loss

            lm_v = loss_lm.item()
            scaler.scale(lam * loss_lm / grad_accum).backward()

            # ── Single update step ──
            if (local_step + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(lora_params + overlay_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

            step += 1

            if step % 25 == 0:
                print(f"  [B] step {step}/{total_steps} | "
                      f"VQA={vqa_v:.3f} | IMG={img_v:.3f} | LM={lm_v:.3f}")
            if logger:
                logger.log_step(f"{log_prefix}lm_train", step,
                                vqa_loss=round(vqa_v, 6),
                                img_loss=round(img_v, 6),
                                lm_loss=round(lm_v, 6))
            history["vqa_loss"].append(vqa_v)
            history["img_loss"].append(img_v)
            history["lm_loss"].append(lm_v)

            if step % eval_every == 0:
                lm.gradient_checkpointing_disable()
                ppl = compute_ppl_b(lm, tokenizer, alpaca_ds, device, n_samples=100)
                R = ppl / ppl0
                

                status = "OK" if R <= 1.2 else "FORGETTING"
                print(f"  [Eval] step={step} | PPL={ppl:.3f} | R={R:.4f} [{status}]")

                history["ppl"].append(ppl)
                history["R"].append(R)
                if logger:
                    logger.log_eval(f"{log_prefix}lm_train", step=step,
                                    ppl=round(ppl, 4), R=round(R, 4))
                lm.gradient_checkpointing_enable()

        print(f"Epoch {epoch+1}/{n_epochs} done")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        "lm": lm.state_dict(),
        "overlay": overlay.state_dict(),
    }, save_path)
    print(f"Part B checkpoint → {save_path}")
    return history


# ── λ/γ Ablation (Table 3) ────────────────────────────────────────────────────

def lambda_gamma_ablation(device: torch.device, vqvae_path: str = "weights/vqvae_best.pt",
                          logger=None):
    """
    Run Part B training for each (λ, γ_img) configuration.
    Condition  | λ    | γ_img
    No replay  | 0.00 | 0.00
    Weak       | 0.05 | 0.05
    Baseline   | 0.20 | 0.50
    Strong     | 0.50 | 0.50
    """
    configs = [
        ("No replay", 0.00, 0.00),
        ("Weak",      0.05, 0.05),
        ("Baseline",  0.20, 0.50),
        ("Strong",    0.50, 0.50),
    ]
    results = []
    alpaca_ds = AlpacaDataset(n=1000)

    for name, lam, g_img in configs:
        print(f"\n=== Ablation: {name} (λ={lam}, γ={g_img}) ===")
        lm, tokenizer, overlay, vqvae, datasets = setup_part_b(device, vqvae_path)
        ppl0 = compute_ppl0_b(lm, tokenizer, device)

        abl_tag = name.lower().replace(" ", "_")
        prefix = f"abl_{abl_tag}_"
        hist = train_part_b(
            lm, tokenizer, overlay, datasets, alpaca_ds, device, ppl0,
            n_epochs=1, lam=lam, gamma_img=g_img,
            save_path=f"weights/lm_partb_abl_{abl_tag}.pt",
            log_prefix=prefix, logger=logger,
        )
        lm.gradient_checkpointing_disable()
        acc = vqa_exact_match_b(lm, tokenizer, datasets["vqa_val_ds"], device,
                                n_samples=200)
        R = hist["R"][-1] if hist["R"] else float("nan")
        results.append({"name": name, "lambda": lam, "gamma": g_img,
                        "vqa_acc": acc["overall"], "R": R})
        print(f"  → VQA={acc['overall']*100:.1f}% | R={R:.4f}")
        if logger:
            logger.log_phase_summary(f"abl_{abl_tag}",
                                     vqa_acc=round(acc["overall"], 6), R=round(R, 6),
                                     lam=lam, gamma=g_img)
            logger.log_check(f"abl_{abl_tag}_R", round(R, 4), R < 1.3, expected="< 1.3")
            for ex in acc.get("examples", []):
                logger.log_generation(f"abl_{abl_tag}_vqa", **ex)

    print("\n=== Table 3: Part B Mixed Training Ablation ===")
    print(f"{'Condition':<12} {'λ':>6} {'γ_img':>6} {'VQA (%)':>9} {'R':>8}")
    for r in results:
        print(f"{r['name']:<12} {r['lambda']:>6.2f} {r['gamma']:>6.2f} "
              f"{r['vqa_acc']*100:>9.2f} {r['R']:>8.4f}")
    return results


# ── Break-the-protection test ─────────────────────────────────────────────────

def break_protection_test(lm, tokenizer, overlay, datasets, alpaca_ds, device, ppl0,
                          logger=None):
    """
    LoRA r=64, λ=0, γ_img=0 → report R (should be high: catastrophic forgetting).
    """
    print("\n=== Break-the-Protection Test (r=64, λ=0, γ=0) ===")

    # Merge the existing baseline LoRA into the base weights and remove it,
    # then re-wrap with a fresh r=64 adapter.  Without this, get_peft_model
    # stacks a second adapter on top of the first (different rank, different
    # optimizer dynamics) instead of replacing it, so the aggressive rank
    # never actually kicks in and R stays low.
    lm = lm.merge_and_unload()

    config = LoraConfig(
        r=64, lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05, bias="none"
    )
    lm = get_peft_model(lm, config)

    # 3 epochs with no replay — enough to measure catastrophic forgetting
    hist = train_part_b(
        lm, tokenizer, overlay, datasets, alpaca_ds, device, ppl0,
        n_epochs=3, lam=0.0, gamma_img=0.0,
        save_path="weights/lm_partb_break_protection.pt",
        log_prefix="break_prot_", logger=logger,
    )
    final_R = hist["R"][-1] if hist["R"] else float("nan")
    print(f"Break-protection result: R={final_R:.4f}  (expected >> 1.3)")
    if logger:
        logger.log_phase_summary("break_prot", R=round(final_R, 6))
    return final_R


# ── VQ-VAE ablations (Table 2) ────────────────────────────────────────────────

def vqvae_ablation(images, train_idx, val_idx, device, logger=None):
    """
    Run 4 VQ-VAE training configurations:
    Baseline: K=256, β=0.25, gradient
    A: K=128, β=0.25, gradient
    B: K=256, β=1.00, gradient
    C: K=256, β=0.25, EMA (γ=0.99)
    """
    configs = [
        ("Baseline", 256, 0.25, False),
        ("A",        128, 0.25, False),
        ("B",        256, 1.00, False),
        ("C",        256, 0.25, True),
    ]
    results = []
    for name, K, beta, use_ema in configs:
        print(f"\n--- VQ-VAE ablation: {name} (K={K}, β={beta}, EMA={use_ema}) ---")
        vqvae = VQVAE(K=K, d=64, beta=beta, use_ema=use_ema)
        tag = name.lower()
        hist = train_vqvae(
            vqvae, images, train_idx, val_idx, device,
            n_epochs=80, batch_size=64, lr=3e-4,
            save_path=f"weights/vqvae_{tag}.pt",
            enforce_checks=False,
            log_prefix=f"vqvae_{tag}_", logger=logger,
        )
        gap = compute_quantisation_gap(vqvae, images[val_idx], device)
        results.append({
            "name": name, "K": K, "beta": beta, "use_ema": use_ema,
            "final_perp": hist["perplexity"][-1],
            "final_mse": hist["recon_mse"][-1],
            "gap": gap,
        })
        if logger:
            logger.log_phase_summary(f"vqvae_{tag}",
                                     final_perp=round(hist["perplexity"][-1], 2),
                                     final_mse=round(hist["recon_mse"][-1], 6),
                                     gap=round(gap, 6), K=K, beta=beta, use_ema=use_ema)
            logger.log_check(f"vqvae_{tag}_perp", round(hist["perplexity"][-1], 1),
                             hist["perplexity"][-1] >= 200, expected=">= 200")
            logger.log_check(f"vqvae_{tag}_mse", round(hist["recon_mse"][-1], 6),
                             hist["recon_mse"][-1] <= 0.01, expected="<= 0.01")
            logger.log_check(f"vqvae_{tag}_dead", hist["dead_codes"][-1],
                             hist["dead_codes"][-1] == 0, expected="0")
    return results

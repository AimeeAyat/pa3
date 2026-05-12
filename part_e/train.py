"""
Part E Training — QFormer connector, same 3-phase pipeline as Part A.

Phase 1: QFormer only on captions          (LM + CLIP frozen)
Phase 2: QFormer + LoRA + Alpaca replay    (CLIP frozen)
Phase 3: QFormer + LoRA, VQA only          (no replay)

Key differences vs Part A MLP connector:
  - Sequence prefix length is 1+M instead of 1+49 (M queries, M ≤ 49)
  - Connector returns (visual, attn_weights) when return_attn=True
  - Diversity losses (entropy + orthogonality) added to Phase 1 and Phase 2
  - Phase 3 omits diversity losses — connector is converged, clean VQA signal preferred
  - m_ablation sweeps M ∈ {4, 8, 16, 32} to show compression–accuracy tradeoff
"""
import os
import copy
import math
import torch
import torch.nn as nn
from torch.amp import GradScaler
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from part_a.train import (
    load_models, apply_lora, compute_ppl0,
    LM_MODEL_ID, CLIP_MODEL_ID, LORA_CONFIG,
)
from part_a.logger import RunLogger
from part_a.dataset import (
    make_caption_collate,
    make_vqa_collate,
    make_alpaca_collate,
    infinite_loader,
)
from part_a.evaluate import compute_ppl, vqa_exact_match

from .qformer import (
    QFormerConnector,
    entropy_regularization,
    orthogonality_loss,
    compute_rnorm,
    compute_collapse_metric,
    rescale_qformer_if_needed,
)


# ── Sequence builders (accept pre-computed visual to avoid double forward) ────

def _build_caption_embeds(lm, tokenizer, batch, visual, device):
    """
    Build inputs_embeds and labels for Phase 1 caption training.
    Accepts pre-computed visual [B, M, 960] so the caller can also get attn_weights
    from the same forward pass for the diversity loss.

    Sequence: [BOS_emb, visual_1:M, caption_embs]
    Labels:   [-100]*(1+M) + caption_ids  (padding → -100)
    """
    M        = visual.shape[1]
    embed    = lm.get_input_embeddings()
    em_dtype = embed.weight.dtype
    cap_ids  = batch["cap_ids"].to(device)
    cap_mask = batch["cap_mask"].to(device)
    B        = visual.shape[0]

    visual_cast = visual.to(em_dtype)
    with torch.no_grad():
        bos_emb = embed(torch.full((B, 1), tokenizer.bos_token_id, device=device))
        cap_emb = embed(cap_ids)

    inputs_embeds = torch.cat([bos_emb, visual_cast, cap_emb], dim=1)

    prefix_labels = torch.full((B, 1 + M), -100, dtype=torch.long, device=device)
    cap_labels    = cap_ids.clone()
    cap_labels[cap_mask == 0] = -100
    labels        = torch.cat([prefix_labels, cap_labels], dim=1)

    attn_mask = torch.cat([
        torch.ones(B, 1 + M, dtype=torch.long, device=device),
        cap_mask,
    ], dim=1)
    return inputs_embeds, labels, attn_mask


def _build_vqa_embeds(lm, tokenizer, batch, visual, device):
    """
    Build inputs_embeds and labels for Phase 2/3 VQA training.
    Accepts pre-computed visual [B, M, 960].

    Sequence: [BOS_emb, visual_1:M, q_embs, a_embs, EOS_emb]
    Labels:   [-100]*(1+M+Lq) + answer_ids + [EOS]
    """
    M        = visual.shape[1]
    embed    = lm.get_input_embeddings()
    em_dtype = embed.weight.dtype
    q_ids    = batch["q_ids"].to(device)
    q_mask   = batch["q_mask"].to(device)
    a_ids    = batch["a_ids"].to(device)
    a_mask   = batch["a_mask"].to(device)
    B        = visual.shape[0]

    visual_cast = visual.to(em_dtype)
    with torch.no_grad():
        bos_emb = embed(torch.full((B, 1), tokenizer.bos_token_id, device=device))
        eos_emb = embed(torch.full((B, 1), tokenizer.eos_token_id, device=device))
        q_emb   = embed(q_ids)
        a_emb   = embed(a_ids)

    inputs_embeds = torch.cat([bos_emb, visual_cast, q_emb, a_emb, eos_emb], dim=1)

    prefix_len    = 1 + M + q_ids.shape[1]
    prefix_labels = torch.full((B, prefix_len), -100, dtype=torch.long, device=device)
    a_labels      = a_ids.clone()
    a_labels[a_mask == 0] = -100
    eos_labels    = torch.full((B, 1), tokenizer.eos_token_id, dtype=torch.long, device=device)
    labels        = torch.cat([prefix_labels, a_labels, eos_labels], dim=1)

    attn_mask = torch.ones(B, inputs_embeds.shape[1], dtype=torch.long, device=device)
    return inputs_embeds, labels, attn_mask


# ── Phase 1: QFormer Initialisation ──────────────────────────────────────────

def phase1_train(
    connector: QFormerConnector,
    lm,
    tokenizer,
    caption_ds,
    device: torch.device,
    n_epochs: int = 1,
    batch_size: int = 32,
    lr: float = 3e-4,
    lambda_ent: float = 0.01,
    lambda_orth: float = 1.0,
    save_path: str = "weights_e/qformer_e1.pt",
    log_prefix: str = "",
    logger: RunLogger = None,
) -> QFormerConnector:
    """
    Train only the QFormer on caption pairs.
    CLIP and LM are frozen.
    Objective: L_ITT + λ_ent * L_entropy + λ_orth * L_orth
    LM temporarily converted to fp32 (same reason as Part A: untrained visual
    token distributions overflow fp16 attention arithmetic from step 1).
    """
    print(f"\n=== Part E Phase 1: QFormer Init (M={connector.M}) ===")
    lm.eval()
    for p in lm.parameters():
        p.requires_grad_(False)

    connector = connector.to(device).float()
    connector.train()

    n   = connector.count_params()
    pct = n / 360e6 * 100
    print(f"QFormer params: {n:,} ({pct:.4f}% of LM)")
    if logger:
        logger.log_check(f"{log_prefix}qformer_param_count", n, True, pct_of_lm=round(pct, 4))

    _lm_dtype = next(lm.parameters()).dtype
    lm.float()

    collate = make_caption_collate(tokenizer, device)
    loader  = DataLoader(caption_ds, batch_size=batch_size, shuffle=True,
                         collate_fn=collate, drop_last=True)
    optimizer   = Adam(connector.parameters(), lr=lr)
    total_steps = n_epochs * len(loader)
    step = 0

    for epoch in range(n_epochs):
        epoch_loss = 0.0
        n_valid = 0
        for batch in loader:
            optimizer.zero_grad()

            feats           = batch["feats"].to(device).float()           # [B, 49, 768]
            visual, attn_w  = connector(feats, return_attn=True)          # [B,M,960], [B,15,M,49]

            inputs_embeds, labels, attn_mask = _build_caption_embeds(
                lm, tokenizer, batch, visual, device
            )
            outputs = lm(inputs_embeds=inputs_embeds,
                         attention_mask=attn_mask, labels=labels)

            loss = outputs.loss.float()
            if lambda_ent > 0:
                loss = loss + lambda_ent * entropy_regularization(attn_w)
            if lambda_orth > 0:
                loss = loss + lambda_orth * orthogonality_loss(visual)

            loss_val = loss.item()
            step += 1
            if math.isnan(loss_val) or math.isinf(loss_val):
                if step % 50 == 0:
                    print(f"  [E-P1] step {step}/{total_steps}  loss=NaN/Inf — skipped")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(connector.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss_val
            n_valid    += 1
            if step % 50 == 0:
                print(f"  [E-P1] step {step}/{total_steps}  loss={loss_val:.4f}")
            if logger:
                logger.log_step(f"{log_prefix}phase1", step, loss=round(loss_val, 6))

        avg = epoch_loss / max(n_valid, 1)
        print(f"Epoch {epoch+1} | avg_loss={avg:.4f}")
        if logger:
            logger.log_phase_summary(f"{log_prefix}phase1",
                                     **{f"epoch{epoch+1}_avg_loss": round(avg, 6)})

    lm.to(_lm_dtype)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(connector.state_dict(), save_path)
    print(f"QFormer saved → {save_path}")
    return connector


def phase1_check_rnorm(
    connector: QFormerConnector,
    lm,
    vqa_val_ds,
    tokenizer,
    device: torch.device,
    n: int = 200,
    logger: RunLogger = None,
):
    """
    Measure r_norm and query collapse after Phase 1. Rescale if needed.
    Returns (rnorm, collapse_metric).
    """
    connector.eval()
    embed = lm.get_input_embeddings()

    with torch.no_grad():
        feats      = vqa_val_ds.features[:n].float().to(device)    # [n, 49, 768]
        visual     = connector(feats)                               # [n, M, 960]
        sample_ids = torch.randint(0, lm.config.vocab_size, (n, 20), device=device)
        text_emb   = embed(sample_ids).float()                     # [n, 20, 960]

    rnorm    = compute_rnorm(visual, text_emb)
    in_range = 0.3 <= rnorm <= 3.0
    print(f"r_norm = {rnorm:.4f} (target: [0.3, 3.0])")
    if logger:
        logger.log_check("rnorm_before_rescale", round(rnorm, 6), in_range,
                         expected="[0.3, 3.0]")

    if not in_range:
        scale  = rescale_qformer_if_needed(connector, rnorm)
        visual = connector(feats)
        rnorm  = compute_rnorm(visual, text_emb)
        print(f"  → Rescaled by {scale:.4f} → r_norm={rnorm:.4f}")
        if logger:
            logger.log_check("rnorm_after_rescale", round(rnorm, 6),
                             0.3 <= rnorm <= 3.0, expected="[0.3, 3.0]",
                             scale_applied=round(scale, 6))

    collapse = compute_collapse_metric(visual)
    print(f"Query collapse = {collapse:.4f}  (ideal < 0.3,  alert > 0.5)")
    if logger:
        logger.log_check("query_collapse_after_p1", round(collapse, 6),
                         collapse < 0.5, expected="< 0.5")

    connector.train()
    return rnorm, collapse


# ── Phase 2: SFT with Language Replay ────────────────────────────────────────

def phase2_train(
    connector: QFormerConnector,
    lm,
    tokenizer,
    vqa_train_ds,
    alpaca_ds,
    device: torch.device,
    ppl0: float,
    n_epochs: int = 1,
    batch_size: int = 16,
    lr: float = 5e-4,
    lam: float = 0.2,
    grad_accum: int = 4,
    eval_every: int = 300,
    lambda_ent: float = 0.01,
    lambda_orth: float = 1.0,
    save_path: str = "weights_e/qformer_e2.pt",
    log_prefix: str = "",
    logger: RunLogger = None,
) -> dict:
    """
    Phase 2: QFormer + LoRA fine-tuning with Alpaca language replay.
    L_mixed = L_VQA + λ_ent*L_entropy + λ_orth*L_orth + λ*L_LM
    Diversity losses continue through Phase 2 to guard against collapse as the
    LoRA adapts the LM and may shift the cross-attention landscape.
    """
    print(f"\n=== Part E Phase 2: SFT + Replay (M={connector.M}, λ={lam}) ===")

    lm = apply_lora(lm)
    lm.train()
    connector.train()

    vqa_collate    = make_vqa_collate(tokenizer, device)
    alpaca_collate = make_alpaca_collate(tokenizer, device)
    vqa_loader     = DataLoader(vqa_train_ds, batch_size=batch_size, shuffle=True,
                                collate_fn=vqa_collate,    drop_last=True)
    alpaca_loader  = DataLoader(alpaca_ds,    batch_size=batch_size, shuffle=True,
                                collate_fn=alpaca_collate, drop_last=True)

    params      = list(connector.parameters()) + [p for p in lm.parameters() if p.requires_grad]
    optimizer   = Adam(params, lr=lr)
    total_steps = n_epochs * len(vqa_loader)
    scheduler   = OneCycleLR(optimizer, max_lr=lr, total_steps=total_steps, pct_start=0.1)
    scaler      = GradScaler("cuda")

    alpaca_iter = infinite_loader(alpaca_loader)
    step    = 0
    history = {"vqa_loss": [], "lm_loss": [], "ppl": [], "R": [], "collapse": []}

    for epoch in range(n_epochs):
        optimizer.zero_grad()
        for i, vqa_batch in enumerate(vqa_loader):

            # ── VQA forward (connector in fp32, outside autocast) ──
            feats          = vqa_batch["feats"].to(device).float()
            visual, attn_w = connector(feats, return_attn=True)        # fp32 outputs

            inputs_embeds, labels, attn_mask = _build_vqa_embeds(
                lm, tokenizer, vqa_batch, visual, device
            )
            with torch.amp.autocast("cuda"):
                out_vqa = lm(inputs_embeds=inputs_embeds,
                             attention_mask=attn_mask, labels=labels)

            # Combine in fp32 to avoid mixed-precision accumulation issues
            loss_vqa = (
                out_vqa.loss.float()
                + lambda_ent * entropy_regularization(attn_w)
                + lambda_orth * orthogonality_loss(visual)
            )
            scaler.scale(loss_vqa / grad_accum).backward()

            # ── Language replay (text only — no visual tokens) ──
            alpaca_batch = next(alpaca_iter)
            assert "feats" not in alpaca_batch, "Visual tokens leaked into Alpaca batch"
            with torch.amp.autocast("cuda"):
                out_lm = lm(
                    input_ids=alpaca_batch["input_ids"].to(device),
                    attention_mask=alpaca_batch["attention_mask"].to(device),
                    labels=alpaca_batch["labels"].to(device),
                )
            scaler.scale(lam * out_lm.loss / grad_accum).backward()

            if (i + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            vqa_loss_val = out_vqa.loss.item()
            lm_loss_val  = out_lm.loss.item()
            step += 1
            if step % 25 == 0:
                print(f"  [E-P2] step {step} | L_VQA={vqa_loss_val:.4f} "
                      f"L_LM={lm_loss_val:.4f}")
            if logger:
                logger.log_step(f"{log_prefix}phase2", step,
                                vqa_loss=round(vqa_loss_val, 6),
                                lm_loss=round(lm_loss_val, 6))
            history["vqa_loss"].append(vqa_loss_val)
            history["lm_loss"].append(lm_loss_val)

            if step % eval_every == 0:
                ppl      = compute_ppl(lm, tokenizer, alpaca_ds, device, n_samples=100)
                R        = ppl / ppl0
                collapse = compute_collapse_metric(visual.detach())
                print(f"  [Eval] step={step} | PPL={ppl:.3f} | R={R:.4f} "
                      f"| collapse={collapse:.4f}")
                history["ppl"].append(ppl)
                history["R"].append(R)
                history["collapse"].append(collapse)
                if logger:
                    logger.log_eval(f"{log_prefix}phase2", step=step,
                                    ppl=round(ppl, 4), R=round(R, 4),
                                    collapse=round(collapse, 4))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({"connector": connector.state_dict(),
                "lm_lora":   lm.state_dict()}, save_path)
    print(f"Phase 2 checkpoint → {save_path}")
    return history


# ── Phase 3: VQA Alignment (no replay) ──────────────────────────────────────

def phase3_train(
    connector: QFormerConnector,
    lm,
    tokenizer,
    vqa_train_ds,
    device: torch.device,
    ppl0: float,
    n_epochs: int = 1,
    batch_size: int = 16,
    lr: float = 2e-4,
    save_path: str = "weights_e/qformer_e3.pt",
    logger: RunLogger = None,
) -> dict:
    """
    Phase 3: VQA only, no language replay (λ=0), no diversity losses.
    Diversity losses omitted here: connector is converged and adding them
    to a fine-tuning-only phase can interfere with answer-token gradients.
    Measures R increase (catastrophic forgetting without replay).
    """
    print("\n=== Part E Phase 3: VQA Alignment (λ=0) ===")
    lm.train()
    connector.train()

    vqa_collate = make_vqa_collate(tokenizer, device)
    vqa_loader  = DataLoader(vqa_train_ds, batch_size=batch_size, shuffle=True,
                             collate_fn=vqa_collate, drop_last=True)
    params    = list(connector.parameters()) + [p for p in lm.parameters() if p.requires_grad]
    optimizer = Adam(params, lr=lr)
    scaler    = GradScaler("cuda")
    history   = {"ppl": [], "R": []}
    step = 0

    for epoch in range(n_epochs):
        for i, vqa_batch in enumerate(vqa_loader):
            optimizer.zero_grad()
            feats  = vqa_batch["feats"].to(device).float()
            visual = connector(feats)                                  # no attn needed
            inputs_embeds, labels, attn_mask = _build_vqa_embeds(
                lm, tokenizer, vqa_batch, visual, device
            )
            with torch.amp.autocast("cuda"):
                out = lm(inputs_embeds=inputs_embeds,
                         attention_mask=attn_mask, labels=labels)
            loss_val = out.loss.item()
            if math.isfinite(loss_val):
                scaler.scale(out.loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            step += 1
            if i % 50 == 0:
                print(f"  [E-P3] step {i} | L_VQA={loss_val:.4f}")
            if logger:
                logger.log_step("phase3", step, vqa_loss=round(loss_val, 6))

        ppl = compute_ppl(lm, tokenizer, None, device, n_samples=100)
        R   = ppl / ppl0
        print(f"Epoch {epoch+1} | PPL={ppl:.3f} | R={R:.4f}")
        history["ppl"].append(ppl)
        history["R"].append(R)
        if logger:
            logger.log_eval("phase3", step=step, ppl=round(ppl, 4), R=round(R, 4))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({"connector": connector.state_dict(),
                "lm_lora":   lm.state_dict()}, save_path)
    print(f"Phase 3 checkpoint → {save_path}")
    return history


# ── M Ablation ────────────────────────────────────────────────────────────────

def m_ablation(
    clip,
    processor,
    lm_base,
    tokenizer,
    datasets: dict,
    device: torch.device,
    ppl0: float,
    m_values: list = None,
    lambda_ent: float = 0.01,
    lambda_orth: float = 0.1,
    logger: RunLogger = None,
) -> list[dict]:
    """
    Sweep M ∈ {4, 8, 16, 32} through Phase 1 + Phase 2.
    Reports: VQA accuracy, forgetting ratio R, query collapse metric.

    Compression tradeoff: smaller M → shorter context for LM but less spatial info.
    BLIP-2 canonical: M=32.  We expect accuracy to degrade for M < 8.
    """
    if m_values is None:
        m_values = [4, 8, 16, 32]
    results = []

    for M in m_values:
        print(f"\n--- M ablation: M={M} ---")
        connector = QFormerConnector(M=M).to(device)
        lm        = copy.deepcopy(lm_base)

        connector = phase1_train(
            connector, lm, tokenizer, datasets["caption_ds"], device,
            n_epochs=1, batch_size=32, lr=3e-4,
            lambda_ent=lambda_ent, lambda_orth=lambda_orth,
            save_path=f"weights_e/abl_M{M}_p1.pt",
            log_prefix=f"M{M}_", logger=logger,
        )

        history = phase2_train(
            connector, lm, tokenizer,
            datasets["vqa_train_ds"], datasets["alpaca_ds"],
            device, ppl0,
            n_epochs=1, lam=0.2,
            lambda_ent=lambda_ent, lambda_orth=lambda_orth,
            save_path=f"weights_e/abl_M{M}_p2.pt",
            log_prefix=f"M{M}_", logger=logger,
        )

        result   = vqa_exact_match(connector, lm, tokenizer,
                                   datasets["vqa_val_ds"], device, n_samples=500)
        acc      = result["overall"]
        R        = history["R"][-1]       if history["R"]       else float("nan")
        collapse = history["collapse"][-1] if history["collapse"] else float("nan")

        results.append({"M": M, "vqa_acc": acc, "R": R, "collapse": collapse})
        print(f"M={M:2d} | VQA={acc*100:.2f}% | R={R:.4f} | collapse={collapse:.4f}")
        if logger:
            logger.log_phase_summary(
                f"M{M}", vqa_acc=round(acc, 6), R=round(R, 6),
                collapse=round(collapse, 6)
            )
            logger.log_check(f"M{M}_R", round(R, 4), R < 1.3, expected="< 1.3")

    print("\nM ablation table:")
    print(f"{'M':>4} {'VQA (%)':>10} {'R':>8} {'collapse':>10}")
    for r in results:
        print(f"{r['M']:>4} {r['vqa_acc']*100:>10.2f} {r['R']:>8.4f} {r['collapse']:>10.4f}")
    return results

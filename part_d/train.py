"""
Part D: Phase 2 with contrastive cross-modal alignment.

Adds an InfoNCE term to the mixed objective:
  L = L_VQA + λ·L_LM + λ_nce·L_NCE

L_NCE pulls mean-pooled visual tokens toward their matched question embeddings
on the unit sphere, directly improving the cross_matched component of the
modality gap. All other training logic (LoRA, GradScaler, scheduler, Alpaca
replay) is identical to Part A Phase 2.
"""
import os
import math
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from part_a.logger import RunLogger
from part_a.train import (
    _build_vqa_embeds, make_vqa_collate, make_alpaca_collate,
    infinite_loader, apply_lora, compute_ppl,
)
from part_d.contrast import infonce_loss, variance_loss, build_contrastive_embeddings


def phase3_train_d(
    connector,
    lm,
    tokenizer,
    vqa_train_ds,
    device: torch.device,
    ppl0: float,
    n_epochs: int = 1,
    batch_size: int = 16,
    lr: float = 2e-4,
    lam_nce: float = 0.1,
    nce_temperature: float = 0.07,
    save_path: str = "weights/connector_phaseD3.pt",
    log_prefix: str = "",
    logger: RunLogger = None,
) -> dict:
    """
    Phase 3 with InfoNCE — keeps cross_matched from regressing after Phase 2.
    Without this, the connector drifts back negative during VQA-only training.
    """
    from part_a.train import _build_vqa_embeds, make_vqa_collate, compute_ppl
    print(f"\n=== Part D Phase 3: VQA + InfoNCE (λ_nce={lam_nce}) ===")
    lm.train(); connector.train()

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
            inputs_embeds, labels, attn_mask = _build_vqa_embeds(
                connector, lm, tokenizer, vqa_batch, device)
            with torch.amp.autocast("cuda"):
                out = lm(inputs_embeds=inputs_embeds,
                         attention_mask=attn_mask, labels=labels)
            loss_val = out.loss.item()
            if not math.isfinite(loss_val):
                step += 1; continue
            scaler.scale(out.loss).backward()

            # InfoNCE + VICReg variance keeps alignment from regressing
            vis_norm, text_norm = build_contrastive_embeddings(
                connector, lm, tokenizer, vqa_batch, device)
            loss_nce  = infonce_loss(vis_norm, text_norm, temperature=nce_temperature)
            loss_var  = variance_loss(vis_norm)
            loss_cont = loss_nce + 25.0 * loss_var
            scaler.scale(lam_nce * loss_cont).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer); scaler.update()

            step += 1
            if i % 50 == 0:
                print(f"  [D3] step {i} | L_VQA={loss_val:.4f} "
                      f"L_NCE={loss_nce.item():.4f} L_VAR={loss_var.item():.4f}")
            if logger:
                logger.log_step(f"{log_prefix}phase3_d", step,
                                vqa_loss=round(loss_val, 6),
                                nce_loss=round(loss_nce.item(), 6),
                                var_loss=round(loss_var.item(), 6))

        ppl = compute_ppl(lm, tokenizer, None, device, n_samples=100)
        R   = ppl / ppl0
        print(f"Epoch {epoch+1} | PPL={ppl:.3f} | R={R:.4f}")
        history["ppl"].append(ppl); history["R"].append(R)
        if logger:
            logger.log_eval(f"{log_prefix}phase3_d", step=step,
                            ppl=round(ppl, 4), R=round(R, 4))

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save({"connector": connector.state_dict(), "lm_lora": lm.state_dict()}, save_path)
    print(f"Part D Phase 3 checkpoint → {save_path}")
    return history


def phase2_train_d(
    connector,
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
    lam_nce: float = 0.1,
    nce_temperature: float = 0.07,
    grad_accum: int = 4,
    eval_every: int = 300,
    save_path: str = "weights/connector_phaseD2.pt",
    log_prefix: str = "",
    logger: RunLogger = None,
) -> dict:
    """
    Phase 2 with InfoNCE cross-modal alignment.

    lam_nce: weight on the contrastive term (default 0.1 — small enough not
             to override VQA task loss, large enough to shift cross_matched).
    nce_temperature: InfoNCE softmax temperature (0.07 is standard CLIP value).
    """
    print(f"\n=== Part D Phase 2: SFT + Replay + Contrastive (λ={lam}, λ_nce={lam_nce}) ===")

    lm = apply_lora(lm)
    lm.train()
    connector.train()

    vqa_collate    = make_vqa_collate(tokenizer, device)
    alpaca_collate = make_alpaca_collate(tokenizer, device)

    vqa_loader    = DataLoader(vqa_train_ds, batch_size=batch_size, shuffle=True,
                               collate_fn=vqa_collate, drop_last=True)
    alpaca_loader = DataLoader(alpaca_ds, batch_size=batch_size, shuffle=True,
                               collate_fn=alpaca_collate, drop_last=True)

    params    = list(connector.parameters()) + [p for p in lm.parameters() if p.requires_grad]
    optimizer = Adam(params, lr=lr)

    steps_per_epoch = len(vqa_loader)
    total_steps     = n_epochs * steps_per_epoch
    scheduler = OneCycleLR(optimizer, max_lr=lr, total_steps=total_steps, pct_start=0.1)
    scaler    = GradScaler('cuda')

    alpaca_iter = infinite_loader(alpaca_loader)
    step    = 0
    history = {"vqa_loss": [], "lm_loss": [], "nce_loss": [], "ppl": [], "R": []}

    for epoch in range(n_epochs):
        optimizer.zero_grad()
        for i, vqa_batch in enumerate(vqa_loader):

            # ── VQA loss ───────────────────────────────────────────────────────
            inputs_embeds, labels, attn_mask = _build_vqa_embeds(
                connector, lm, tokenizer, vqa_batch, device
            )
            with torch.amp.autocast('cuda'):
                out_vqa  = lm(inputs_embeds=inputs_embeds,
                              attention_mask=attn_mask, labels=labels)
                loss_vqa = out_vqa.loss

            scaler.scale(loss_vqa / grad_accum).backward()

            # ── Language replay ────────────────────────────────────────────────
            alpaca_batch = next(alpaca_iter)
            with torch.amp.autocast('cuda'):
                out_lm  = lm(
                    input_ids=alpaca_batch["input_ids"].to(device),
                    attention_mask=alpaca_batch["attention_mask"].to(device),
                    labels=alpaca_batch["labels"].to(device),
                )
                loss_lm = out_lm.loss

            scaler.scale(lam * loss_lm / grad_accum).backward()

            # ── InfoNCE + VICReg variance ──────────────────────────────────────
            vis_norm, text_norm = build_contrastive_embeddings(
                connector, lm, tokenizer, vqa_batch, device
            )
            loss_nce  = infonce_loss(vis_norm, text_norm, temperature=nce_temperature)
            loss_var  = variance_loss(vis_norm)            # non-zero gradient at collapse
            loss_cont = loss_nce + 25.0 * loss_var
            scaler.scale(lam_nce * loss_cont / grad_accum).backward()

            # ── Optimiser step ─────────────────────────────────────────────────
            if (i + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            vqa_v  = loss_vqa.item()
            lm_v   = loss_lm.item()
            nce_v  = loss_nce.item()
            unif_v = loss_unif.item()
            step += 1

            if step % 25 == 0:
                print(f"  [D2] step {step} | L_VQA={vqa_v:.4f} "
                      f"L_LM={lm_v:.4f} L_NCE={nce_v:.4f} L_UNIF={unif_v:.4f}")
            if logger:
                logger.log_step(f"{log_prefix}phase2_d", step,
                                vqa_loss=round(vqa_v, 6),
                                lm_loss=round(lm_v, 6),
                                nce_loss=round(nce_v, 6),
                                unif_loss=round(unif_v, 6))
            history["vqa_loss"].append(vqa_v)
            history["lm_loss"].append(lm_v)
            history["nce_loss"].append(nce_v)

            if step % eval_every == 0:
                ppl = compute_ppl(lm, tokenizer, alpaca_ds, device, n_samples=100)
                R   = ppl / ppl0
                print(f"  [Eval] step={step} | PPL={ppl:.3f} | R={R:.4f}")
                history["ppl"].append(ppl)
                history["R"].append(R)
                if logger:
                    logger.log_eval(f"{log_prefix}phase2_d", step=step,
                                    ppl=round(ppl, 4), R=round(R, 4))

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save({"connector": connector.state_dict(), "lm_lora": lm.state_dict()}, save_path)
    print(f"Part D Phase 2 checkpoint → {save_path}")
    return history

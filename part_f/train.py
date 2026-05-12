"""
Part F Training — Flamingo-style Gated Cross-Attention, same 3-phase pipeline.

Key differences from Parts A (MLP) and E (QFormer):
  • No visual tokens in the input sequence — sequence is text-only [BOS, text..., EOS]
  • CLIP patches are injected via gated cross-attention INSIDE the first LM layer
  • Sequence builders produce token IDs (not inputs_embeds) → simpler and shorter
  • wrapper.set_clip_feats(z) must be called before every LM forward/generate
  • wrapper.set_clip_feats(None) for Alpaca batches (text-only, no visual context)
  • After apply_lora(), XAttn params are explicitly un-frozen (peft freezes everything)
  • Gate tanh(α) is logged at each eval step to track how the gate opens
"""
import os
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
from part_a.evaluate import compute_ppl

from .gated_xattn import (
    GatedCrossAttentionLayer,
    GatedXAttnWrapper,
    insert_gated_xattn,
    get_wrapper,
)


# ── Sequence builders — produce input_ids / labels (no inputs_embeds) ─────────

def _build_caption_ids(tokenizer, batch, device):
    """
    Text-only caption sequence for Phase 1.
    Sequence : [BOS, cap_1 … cap_N]
    Labels   : [-100, cap_1 … cap_N]   (don't predict BOS; do predict every caption token)
    CLIP patches injected via the wrapper, not in the sequence.
    """
    cap_ids  = batch["cap_ids"].to(device)       # [B, Lcap]
    cap_mask = batch["cap_mask"].to(device)
    B        = cap_ids.shape[0]

    bos = torch.full((B, 1), tokenizer.bos_token_id, dtype=torch.long, device=device)
    input_ids  = torch.cat([bos, cap_ids], dim=1)                    # [B, 1+Lcap]

    lbl_prefix = torch.full((B, 1), -100, dtype=torch.long, device=device)
    lbl_cap    = cap_ids.clone()
    lbl_cap[cap_mask == 0] = -100
    labels     = torch.cat([lbl_prefix, lbl_cap], dim=1)             # [B, 1+Lcap]

    attn_mask  = torch.cat([
        torch.ones(B, 1, dtype=torch.long, device=device), cap_mask
    ], dim=1)                                                         # [B, 1+Lcap]
    return input_ids, labels, attn_mask


def _build_vqa_ids(tokenizer, batch, device):
    """
    Text-only VQA sequence for Phase 2/3.
    Sequence : [BOS, q_1 … q_Lq, a_1 … a_La, EOS]
    Labels   : [-100] × (1+Lq) + answer_ids + [EOS]
    CLIP patches injected via the wrapper.
    """
    q_ids  = batch["q_ids"].to(device)
    q_mask = batch["q_mask"].to(device)
    a_ids  = batch["a_ids"].to(device)
    a_mask = batch["a_mask"].to(device)
    B      = q_ids.shape[0]

    bos = torch.full((B, 1), tokenizer.bos_token_id, dtype=torch.long, device=device)
    eos = torch.full((B, 1), tokenizer.eos_token_id, dtype=torch.long, device=device)
    input_ids = torch.cat([bos, q_ids, a_ids, eos], dim=1)

    prefix_len    = 1 + q_ids.shape[1]
    prefix_labels = torch.full((B, prefix_len), -100, dtype=torch.long, device=device)
    a_labels      = a_ids.clone()
    a_labels[a_mask == 0] = -100
    labels        = torch.cat([prefix_labels, a_labels, eos], dim=1)

    attn_mask = torch.ones(B, input_ids.shape[1], dtype=torch.long, device=device)
    return input_ids, labels, attn_mask


# ── Phase 1: Gated XAttn Initialisation ──────────────────────────────────────

def phase1_train(
    wrapper: GatedXAttnWrapper,
    lm: nn.Module,
    tokenizer,
    caption_ds,
    device: torch.device,
    n_epochs: int = 1,
    batch_size: int = 32,
    lr: float = 3e-4,
    save_path: str = "weights_f/gated_e1.pt",
    log_prefix: str = "",
    logger: RunLogger = None,
) -> GatedXAttnWrapper:
    """
    Train only the GatedCrossAttentionLayer on captions (LM frozen).
    Loss: L_ITT = -Σ log P(y_t | y_{<t})  with CLIP patches in the XAttn gate.

    α starts at 0 (gate closed) → gradient via tanh'(0)=1 opens it quickly.
    LM temporarily converted to fp32 (same reason as Parts A and E: overflow
    risk as α grows away from 0 and xattn_out starts to contribute).
    """
    print(f"\n=== Part F Phase 1: Gated XAttn Init ===")
    lm.eval()
    for p in lm.parameters():
        p.requires_grad_(False)

    # Unfreeze XAttn parameters explicitly (they live inside the LM tree
    # but were not originally there — they are always trainable in all phases)
    for p in wrapper.xattn.parameters():
        p.requires_grad_(True)

    n   = wrapper.xattn.count_params()
    pct = n / 360e6 * 100
    print(f"Gated XAttn params: {n:,} ({pct:.4f}% of LM)")
    if logger:
        logger.log_check(f"{log_prefix}xattn_param_count", n, True, pct_of_lm=round(pct, 4))

    _lm_dtype = next(lm.parameters()).dtype
    lm.float()

    collate = make_caption_collate(tokenizer, device)
    loader  = DataLoader(caption_ds, batch_size=batch_size, shuffle=True,
                         collate_fn=collate, drop_last=True)
    optimizer   = Adam(wrapper.xattn.parameters(), lr=lr)
    total_steps = n_epochs * len(loader)
    step = 0

    for epoch in range(n_epochs):
        epoch_loss = 0.0
        n_valid = 0
        for batch in loader:
            optimizer.zero_grad()

            feats = batch["feats"].to(device).float()   # [B, 49, 768]
            input_ids, labels, attn_mask = _build_caption_ids(tokenizer, batch, device)

            # Inject CLIP patches; LM forward with gate active
            wrapper.set_clip_feats(feats)
            outputs = lm(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            wrapper.set_clip_feats(None)

            loss     = outputs.loss.float()
            loss_val = loss.item()
            step += 1
            if math.isnan(loss_val) or math.isinf(loss_val):
                if step % 50 == 0:
                    print(f"  [F-P1] step {step}/{total_steps}  loss=NaN/Inf — skipped")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.xattn.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss_val
            n_valid    += 1
            if step % 50 == 0:
                gate = wrapper.xattn.gate_value()
                print(f"  [F-P1] step {step}/{total_steps}  loss={loss_val:.4f}  "
                      f"tanh(α)={gate:.4f}")
            if logger:
                logger.log_step(f"{log_prefix}phase1", step,
                                loss=round(loss_val, 6),
                                gate=round(wrapper.xattn.gate_value(), 6))

        avg  = epoch_loss / max(n_valid, 1)
        gate = wrapper.xattn.gate_value()
        print(f"Epoch {epoch+1} | avg_loss={avg:.4f} | tanh(α)={gate:.4f}")
        if logger:
            logger.log_phase_summary(f"{log_prefix}phase1",
                                     **{f"epoch{epoch+1}_avg_loss": round(avg, 6)},
                                     gate_after=round(gate, 6))

    # lm.to(fp16) would also cast wrapper.xattn to fp16; restore to fp32 so
    # Phase 2's GradScaler can unscale its gradients.
    lm.to(_lm_dtype)
    wrapper.xattn.float()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(wrapper.xattn.state_dict(), save_path)
    print(f"Gated XAttn saved → {save_path}")
    return wrapper


def phase1_check_gate(wrapper: GatedXAttnWrapper, logger: RunLogger = None) -> float:
    """Log the gate value after Phase 1.  α should have moved away from 0."""
    gate = wrapper.xattn.gate_value()
    alpha_raw = wrapper.xattn.alpha.item()
    opened = abs(gate) > 0.01
    print(f"Gate after Phase 1: α={alpha_raw:.6f}  tanh(α)={gate:.6f}  "
          f"({'opened' if opened else 'still closed — check lr/loss'})")
    if logger:
        logger.log_check("gate_after_phase1", round(gate, 6), opened,
                         expected="tanh(α) > 0.01")
    return gate


# ── Phase 2: SFT with Language Replay ────────────────────────────────────────

def phase2_train(
    wrapper: GatedXAttnWrapper,
    lm: nn.Module,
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
    save_path: str = "weights_f/gated_e2.pt",
    log_prefix: str = "",
    logger: RunLogger = None,
) -> dict:
    """
    Phase 2: GatedXAttn + LoRA fine-tuning with Alpaca language replay.
    L_mixed = L_VQA + λ * L_LM

    apply_lora() freezes all non-LoRA params including xattn — we unfreeze
    xattn explicitly so both LoRA and xattn train together.
    """
    print(f"\n=== Part F Phase 2: SFT + Replay (λ={lam}) ===")

    lm = apply_lora(lm)

    # peft freezes everything except LoRA; restore xattn trainability and fp32
    for p in wrapper.xattn.parameters():
        p.requires_grad_(True)
    wrapper.xattn.float()   # GradScaler requires fp32 params; fp16 gradients → ValueError

    lm.train()

    vqa_collate    = make_vqa_collate(tokenizer, device)
    alpaca_collate = make_alpaca_collate(tokenizer, device)
    vqa_loader     = DataLoader(vqa_train_ds, batch_size=batch_size, shuffle=True,
                                collate_fn=vqa_collate,    drop_last=True)
    alpaca_loader  = DataLoader(alpaca_ds,    batch_size=batch_size, shuffle=True,
                                collate_fn=alpaca_collate, drop_last=True)

    # XAttn params + LoRA params (xattn is inside lm so already in lm.parameters())
    params      = [p for p in lm.parameters() if p.requires_grad]
    optimizer   = Adam(params, lr=lr)
    total_steps = n_epochs * len(vqa_loader)
    scheduler   = OneCycleLR(optimizer, max_lr=lr, total_steps=total_steps, pct_start=0.1)
    scaler      = GradScaler("cuda")

    alpaca_iter = infinite_loader(alpaca_loader)
    step    = 0
    history = {"vqa_loss": [], "lm_loss": [], "ppl": [], "R": [], "gate": []}

    for epoch in range(n_epochs):
        optimizer.zero_grad()
        for i, vqa_batch in enumerate(vqa_loader):

            # ── VQA forward (with CLIP context) ──
            feats = vqa_batch["feats"].to(device).float()   # [B, 49, 768]
            input_ids, labels, attn_mask = _build_vqa_ids(tokenizer, vqa_batch, device)

            wrapper.set_clip_feats(feats)
            with torch.amp.autocast("cuda"):
                out_vqa = lm(input_ids=input_ids,
                             attention_mask=attn_mask, labels=labels)
            wrapper.set_clip_feats(None)

            scaler.scale(out_vqa.loss / grad_accum).backward()

            # ── Alpaca replay (text-only — gate closed via set_clip_feats(None)) ──
            alpaca_batch = next(alpaca_iter)
            assert "feats" not in alpaca_batch, "Visual tokens in Alpaca batch"
            # wrapper._z is already None; Alpaca forward has no visual context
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
                gate = wrapper.xattn.gate_value()
                print(f"  [F-P2] step {step} | L_VQA={vqa_loss_val:.4f} "
                      f"L_LM={lm_loss_val:.4f} | tanh(α)={gate:.4f}")
            if logger:
                logger.log_step(f"{log_prefix}phase2", step,
                                vqa_loss=round(vqa_loss_val, 6),
                                lm_loss=round(lm_loss_val, 6),
                                gate=round(wrapper.xattn.gate_value(), 6))
            history["vqa_loss"].append(vqa_loss_val)
            history["lm_loss"].append(lm_loss_val)

            if step % eval_every == 0:
                ppl  = compute_ppl(lm, tokenizer, alpaca_ds, device, n_samples=100)
                R    = ppl / ppl0
                gate = wrapper.xattn.gate_value()
                print(f"  [Eval] step={step} | PPL={ppl:.3f} | R={R:.4f} "
                      f"| tanh(α)={gate:.4f}")
                history["ppl"].append(ppl)
                history["R"].append(R)
                history["gate"].append(gate)
                if logger:
                    logger.log_eval(f"{log_prefix}phase2", step=step,
                                    ppl=round(ppl, 4), R=round(R, 4),
                                    gate=round(gate, 6))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({"xattn": wrapper.xattn.state_dict(),
                "lm_lora": lm.state_dict()}, save_path)
    print(f"Phase 2 checkpoint → {save_path}")
    return history


# ── Phase 3: VQA Alignment (no replay) ──────────────────────────────────────

def phase3_train(
    wrapper: GatedXAttnWrapper,
    lm: nn.Module,
    tokenizer,
    vqa_train_ds,
    device: torch.device,
    ppl0: float,
    n_epochs: int = 1,
    batch_size: int = 16,
    lr: float = 2e-4,
    save_path: str = "weights_f/gated_e3.pt",
    logger: RunLogger = None,
) -> dict:
    """Phase 3: VQA only, no replay, no diversity losses."""
    print("\n=== Part F Phase 3: VQA Alignment (λ=0) ===")
    wrapper.xattn.float()   # defensive: ensure fp32 after any previous dtype changes
    lm.train()

    vqa_collate = make_vqa_collate(tokenizer, device)
    vqa_loader  = DataLoader(vqa_train_ds, batch_size=batch_size, shuffle=True,
                             collate_fn=vqa_collate, drop_last=True)
    params    = [p for p in lm.parameters() if p.requires_grad]
    optimizer = Adam(params, lr=lr)
    scaler    = GradScaler("cuda")
    history   = {"ppl": [], "R": [], "gate": []}
    step = 0

    for epoch in range(n_epochs):
        for i, vqa_batch in enumerate(vqa_loader):
            optimizer.zero_grad()
            feats = vqa_batch["feats"].to(device).float()
            input_ids, labels, attn_mask = _build_vqa_ids(tokenizer, vqa_batch, device)

            wrapper.set_clip_feats(feats)
            with torch.amp.autocast("cuda"):
                out = lm(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            wrapper.set_clip_feats(None)

            loss_val = out.loss.item()
            if math.isfinite(loss_val):
                scaler.scale(out.loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            step += 1
            if i % 50 == 0:
                print(f"  [F-P3] step {i} | L_VQA={loss_val:.4f}")
            if logger:
                logger.log_step("phase3", step, vqa_loss=round(loss_val, 6))

        ppl  = compute_ppl(lm, tokenizer, None, device, n_samples=100)
        R    = ppl / ppl0
        gate = wrapper.xattn.gate_value()
        print(f"Epoch {epoch+1} | PPL={ppl:.3f} | R={R:.4f} | tanh(α)={gate:.4f}")
        history["ppl"].append(ppl)
        history["R"].append(R)
        history["gate"].append(gate)
        if logger:
            logger.log_eval("phase3", step=step,
                            ppl=round(ppl, 4), R=round(R, 4), gate=round(gate, 6))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({"xattn": wrapper.xattn.state_dict(),
                "lm_lora": lm.state_dict()}, save_path)
    print(f"Phase 3 checkpoint → {save_path}")
    return history

"""
Part A Training — all three phases + ablations
Phase 1: connector only on captions          (LM + CLIP frozen)
Phase 2: connector + LoRA + Alpaca replay    (CLIP frozen)
Phase 3: connector + LoRA, VQA only          (no replay)
"""
import os
import math
import time
import torch
import torch.nn as nn
from torch.amp import GradScaler
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    CLIPModel,
    CLIPImageProcessor,
)
from peft import LoraConfig, get_peft_model

from .connector import MLPConnector, compute_rnorm, rescale_connector_if_needed
from .logger import RunLogger
from .dataset import (
    build_datasets,
    make_caption_collate,
    make_vqa_collate,
    make_alpaca_collate,
    infinite_loader,
)
from .evaluate import (
    compute_ppl,
    vqa_exact_match,
    compute_modality_gap,
)

# ── Constants ────────────────────────────────────────────────────────────────

LM_MODEL_ID   = "HuggingFaceTB/SmolLM2-360M-Instruct"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
D_LM          = 960
D_CLIP        = 768
N_PATCHES     = 49

LORA_CONFIG = dict(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
)


# ── Model loading ────────────────────────────────────────────────────────────

def load_models(device: torch.device):
    """Load CLIP (frozen, fp32) and SmolLM2 (float16)."""
    print("Loading CLIP...")
    processor = CLIPImageProcessor.from_pretrained(CLIP_MODEL_ID)
    clip = CLIPModel.from_pretrained(CLIP_MODEL_ID)
    clip.requires_grad_(False)  # Frozen entirely
    clip.eval()

    print("Loading SmolLM2-360M...")
    tokenizer = AutoTokenizer.from_pretrained(LM_MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lm = AutoModelForCausalLM.from_pretrained(LM_MODEL_ID, torch_dtype=torch.float16)
    lm = lm.to(device)

    # Verify dimensions
    assert lm.config.hidden_size == D_LM, f"Expected d_LM={D_LM}, got {lm.config.hidden_size}"
    assert lm.config.vocab_size == 49152, f"Unexpected vocab size: {lm.config.vocab_size}"
    print(f"SmolLM2 loaded | d_LM={D_LM} | vocab={lm.config.vocab_size}")

    return clip, processor, lm, tokenizer


def apply_lora(lm: nn.Module) -> nn.Module:
    config = LoraConfig(**LORA_CONFIG)
    lm = get_peft_model(lm, config)
    lm.print_trainable_parameters()
    return lm


# ── PPL0 baseline ────────────────────────────────────────────────────────────

def compute_ppl0(lm, tokenizer, alpaca_ds, device, n_samples=100) -> float:
    """Compute baseline perplexity on 100 Alpaca examples before any fine-tuning."""
    lm.eval()
    ppl = compute_ppl(lm, tokenizer, alpaca_ds, device, n_samples=n_samples)
    print(f"PPL0 (baseline) = {ppl:.3f}")
    return ppl


# ── Phase 1: Connector Initialisation ────────────────────────────────────────

def _build_caption_embeds(connector, lm, tokenizer, batch, device):
    """
    Build inputs_embeds and labels for Phase 1 caption training.
    Sequence: [BOS_emb, connector(feats), caption_embs]
    Labels:   [-100]*(1+49) + caption_ids  (padding → -100)
    Connector runs in float32; output cast to LM embed dtype (float16).
    """
    embed    = lm.get_input_embeddings()
    em_dtype = embed.weight.dtype           # float16 (LM loaded in fp16)

    feats   = batch["feats"].to(device).float()          # [B,49,768] float32
    cap_ids = batch["cap_ids"].to(device)                # [B, Lcap]
    cap_mask= batch["cap_mask"].to(device)               # [B, Lcap]
    B       = feats.shape[0]

    # Connector: float32 in → float32 out → cast to fp16 for LM
    visual  = connector(feats).to(em_dtype)              # [B, 49, 960] fp16

    with torch.no_grad():
        bos_id  = torch.full((B, 1), tokenizer.bos_token_id, device=device)
        bos_emb = embed(bos_id)                          # [B, 1, 960] fp16
        cap_emb = embed(cap_ids)                         # [B, Lcap, 960] fp16

    inputs_embeds = torch.cat([bos_emb, visual, cap_emb], dim=1)  # [B, 1+49+Lcap, 960]

    prefix_labels = torch.full((B, 50), -100, dtype=torch.long, device=device)
    cap_labels    = cap_ids.clone()
    cap_labels[cap_mask == 0] = -100
    labels        = torch.cat([prefix_labels, cap_labels], dim=1)  # [B, 1+49+Lcap]

    attn_mask = torch.cat([
        torch.ones(B, 50, dtype=torch.long, device=device),
        cap_mask,
    ], dim=1)

    return inputs_embeds, labels, attn_mask


def _build_vqa_embeds(connector, lm, tokenizer, batch, device):
    """
    Build inputs_embeds and labels for Phase 2/3 VQA training.
    Sequence: [BOS_emb, connector(feats), q_embs, a_embs, EOS_emb]
    Labels:   [-100]*(1+49+Lq) + a_ids + [EOS]  (padding → -100)
    """
    embed    = lm.get_input_embeddings()
    em_dtype = embed.weight.dtype

    feats  = batch["feats"].to(device).float()           # [B,49,768] float32
    q_ids  = batch["q_ids"].to(device)
    q_mask = batch["q_mask"].to(device)
    a_ids  = batch["a_ids"].to(device)
    a_mask = batch["a_mask"].to(device)
    B      = feats.shape[0]

    visual = connector(feats).to(em_dtype)               # [B,49,960] fp16

    with torch.no_grad():
        bos_id  = torch.full((B, 1), tokenizer.bos_token_id,  device=device)
        eos_id  = torch.full((B, 1), tokenizer.eos_token_id,  device=device)
        bos_emb = embed(bos_id)                          # [B,1,960]
        q_emb   = embed(q_ids)                           # [B,Lq,960]
        a_emb   = embed(a_ids)                           # [B,La,960]
        eos_emb = embed(eos_id)                          # [B,1,960]

    inputs_embeds = torch.cat([bos_emb, visual, q_emb, a_emb, eos_emb], dim=1)

    prefix_len    = 1 + 49 + q_ids.shape[1]
    prefix_labels = torch.full((B, prefix_len), -100, dtype=torch.long, device=device)
    a_labels      = a_ids.clone()
    a_labels[a_mask == 0] = -100
    eos_labels    = torch.full((B, 1), tokenizer.eos_token_id, dtype=torch.long, device=device)
    labels        = torch.cat([prefix_labels, a_labels, eos_labels], dim=1)

    total_len = inputs_embeds.shape[1]
    attn_mask = torch.ones(B, total_len, dtype=torch.long, device=device)

    return inputs_embeds, labels, attn_mask


def phase1_train(
    connector: MLPConnector,
    lm: nn.Module,
    tokenizer,
    caption_ds,
    device: torch.device,
    n_epochs: int = 1,
    batch_size: int = 32,
    lr: float = 3e-4,
    save_path: str = "weights/connector_phaseA1.pt",
    log_prefix: str = "",
    logger: RunLogger = None,
) -> MLPConnector:
    """
    Train only the MLP connector on caption pairs.
    CLIP and LM are completely frozen.
    Objective: L_ITT = -Σ log P(y_t | y_{<t}, V)
    inputs_embeds built here so connector gradients flow correctly.
    """
    print("\n=== Phase 1: Connector Initialisation ===")
    lm.eval()
    for p in lm.parameters():
        p.requires_grad_(False)

    connector = connector.to(device).float()   # connector stays float32
    connector.train()
    n = connector.count_params()
    pct = n / 360e6 * 100
    print(f"Connector params: {n} ({pct:.4f}% of LM)")
    if logger:
        logger.log_check(f"{log_prefix}connector_param_count", n, True,
                         pct_of_lm=round(pct, 4))

    # LM is frozen, so converting to float32 costs no extra gradient memory.
    # fp16 attention arithmetic overflows for untrained visual token distributions,
    # producing NaN loss from step 1. fp32 eliminates this entirely.
    _lm_dtype = next(lm.parameters()).dtype
    lm.float()

    collate = make_caption_collate(tokenizer, device)
    loader  = DataLoader(caption_ds, batch_size=batch_size, shuffle=True,
                         collate_fn=collate, drop_last=True)

    optimizer = Adam(connector.parameters(), lr=lr)
    total_steps = n_epochs * len(loader)
    step = 0

    for epoch in range(n_epochs):
        epoch_loss = 0.0
        n_valid = 0
        for batch in loader:
            optimizer.zero_grad()

            inputs_embeds, labels, attn_mask = _build_caption_embeds(
                connector, lm, tokenizer, batch, device
            )
            outputs = lm(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                labels=labels,
            )
            loss = outputs.loss

            #Passing labels to a Hugging Face CausalLM makes it auto-shift targets for next-token prediction and compute cross-entropy (negative log-likelihood) 
            #while ignoring -100 tokens.

            loss_val = loss.item()
            step += 1
            if math.isnan(loss_val) or math.isinf(loss_val):
                if step % 50 == 0:
                    print(f"  [P1] step {step}/{total_steps}  loss=NaN/Inf — skipped")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(connector.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss_val
            n_valid += 1
            if step % 50 == 0:
                print(f"  [P1] step {step}/{total_steps}  loss={loss_val:.4f}")
            if logger:
                logger.log_step(f"{log_prefix}phase1", step, loss=round(loss_val, 6))

        avg = epoch_loss / max(n_valid, 1)
        print(f"Epoch {epoch+1} | avg_loss={avg:.4f}")
        if logger:
            logger.log_phase_summary(f"{log_prefix}phase1", **{f"epoch{epoch+1}_avg_loss": round(avg, 6)})

    # Restore LM to its original dtype (fp16) for Phase 2/3
    lm.to(_lm_dtype)

    # Save connector
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(connector.state_dict(), save_path)
    print(f"Connector saved → {save_path}")
    return connector


def phase1_check_rnorm(connector, lm, vqa_val_ds, tokenizer, device, n=200,
                       logger: RunLogger = None) -> float:
    """
    Measure r_norm after Phase 1. Rescale if outside [0.3, 3.0].
    """
    connector.eval()
    embed = lm.get_input_embeddings()

    with torch.no_grad():
        # feats from dataset are float32; connector stays float32
        feats  = vqa_val_ds.features[:n].float().to(device)  # [n, 49, 768]
        visual = connector(feats)                             # [n, 49, 960] float32

        sample_ids = torch.randint(0, lm.config.vocab_size, (n, 20), device=device)
        text_emb   = embed(sample_ids).float()                # [n, 20, 960] float32

    rnorm = compute_rnorm(visual, text_emb)
    in_range = 0.3 <= rnorm <= 3.0
    print(f"r_norm = {rnorm:.4f} (target: [0.3, 3.0])")
    if logger:
        logger.log_check("rnorm_before_rescale", round(rnorm, 6), in_range,
                         expected="[0.3, 3.0]")

    if not in_range:
        scale = rescale_connector_if_needed(connector, rnorm)
        print(f"  → Rescaled connector by {scale:.4f}")
        visual2 = connector(feats)
        rnorm   = compute_rnorm(visual2, text_emb)
        print(f"  → r_norm after rescale = {rnorm:.4f}")
        if logger:
            logger.log_check("rnorm_after_rescale", round(rnorm, 6),
                             0.3 <= rnorm <= 3.0, expected="[0.3, 3.0]",
                             scale_applied=round(scale, 6))

    connector.train()
    return rnorm


# ── Phase 2: SFT with Language Replay ────────────────────────────────────────

def phase2_train(
    connector: MLPConnector,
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
    save_path: str = "weights/connector_phaseA2.pt",
    use_norm_loss: bool = False,
    norm_loss_weight: float = 1e-2,
    log_prefix: str = "",
    logger: RunLogger = None,
) -> dict:
    """
    Phase 2: connector + LoRA fine-tuning with Alpaca language replay.
    L_mixed = L_VQA + λ * L_LM
    """
    print(f"\n=== Phase 2: SFT + Replay (λ={lam}) ===")

    # Apply LoRA
    lm = apply_lora(lm)
    lm.train()
    connector.train()

    vqa_collate    = make_vqa_collate(tokenizer, device)
    alpaca_collate = make_alpaca_collate(tokenizer, device)

    vqa_loader    = DataLoader(vqa_train_ds, batch_size=batch_size, shuffle=True,
                               collate_fn=vqa_collate, drop_last=True)
    alpaca_loader = DataLoader(alpaca_ds, batch_size=batch_size, shuffle=True,
                               collate_fn=alpaca_collate, drop_last=True)

    params = list(connector.parameters()) + [p for p in lm.parameters() if p.requires_grad]
    optimizer = Adam(params, lr=lr)

    steps_per_epoch = len(vqa_loader)
    total_steps = n_epochs * steps_per_epoch
    scheduler = OneCycleLR(optimizer, max_lr=lr, total_steps=total_steps, pct_start=0.1)
    scaler = GradScaler('cuda')

    alpaca_iter = infinite_loader(alpaca_loader)
    step = 0
    history = {"vqa_loss": [], "lm_loss": [], "ppl": [], "R": []}

    for epoch in range(n_epochs):
        optimizer.zero_grad()
        for i, vqa_batch in enumerate(vqa_loader):
            # Build inputs_embeds outside autocast so connector runs in float32
            inputs_embeds, labels, attn_mask = _build_vqa_embeds(
                connector, lm, tokenizer, vqa_batch, device
            )
            with torch.amp.autocast('cuda'):
                out_vqa  = lm(inputs_embeds=inputs_embeds,
                              attention_mask=attn_mask, labels=labels)
                loss_vqa = out_vqa.loss

                if use_norm_loss:
                    from .connector import norm_alignment_loss
                    visual = connector(vqa_batch["feats"].to(device).float())
                    text = lm.get_input_embeddings()(vqa_batch["q_ids"].to(device))
                    loss_vqa = loss_vqa + norm_loss_weight * norm_alignment_loss(visual, text)

            scaler.scale(loss_vqa / grad_accum).backward()

            # Language replay — text-only, NO visual tokens in Alpaca batches
            alpaca_batch = next(alpaca_iter)
            leak = "feats" in alpaca_batch
            if logger:
                logger.log_check(f"{log_prefix}alpaca_no_visual_leak", not leak, not leak,
                                 step=step)
            assert not leak, "ERROR: visual tokens leaked into Alpaca batch"

            with torch.amp.autocast('cuda'):
                out_lm = lm(
                    input_ids=alpaca_batch["input_ids"].to(device),
                    attention_mask=alpaca_batch["attention_mask"].to(device),
                    labels=alpaca_batch["labels"].to(device),
                )
                loss_lm = out_lm.loss

            scaler.scale(lam * loss_lm / grad_accum).backward()
# By calling .backward() on both, the gradients in the model are effectively the derivative of (L_VQA + λ * L_LM).


            if (i + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            vqa_loss_val = loss_vqa.item()
            lm_loss_val  = loss_lm.item()
            step += 1
            if step % 25 == 0:
                print(f"  [P2] step {step} | L_VQA={vqa_loss_val:.4f} "
                      f"L_LM={lm_loss_val:.4f}")
            if logger:
                logger.log_step(f"{log_prefix}phase2", step,
                                vqa_loss=round(vqa_loss_val, 6),
                                lm_loss=round(lm_loss_val, 6))
            history["vqa_loss"].append(vqa_loss_val)
            history["lm_loss"].append(lm_loss_val)

            if step % eval_every == 0:
                ppl = compute_ppl(lm, tokenizer, alpaca_ds, device, n_samples=100)
                R = ppl / ppl0
                print(f"  [Eval] step={step} | PPL={ppl:.3f} | R={R:.4f}")
                history["ppl"].append(ppl)
                history["R"].append(R)
                if logger:
                    logger.log_eval(f"{log_prefix}phase2", step=step,
                                    ppl=round(ppl, 4), R=round(R, 4))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        "connector": connector.state_dict(),
        "lm_lora": lm.state_dict(),
    }, save_path)
    print(f"Phase 2 checkpoint → {save_path}")
    return history


# ── Phase 3: VQA Alignment (no replay) ──────────────────────────────────────

def phase3_train(
    connector: MLPConnector,
    lm: nn.Module,
    tokenizer,
    vqa_train_ds,
    device: torch.device,
    ppl0: float,
    n_epochs: int = 1,
    batch_size: int = 16,
    lr: float = 2e-4,
    save_path: str = "weights/connector_phaseA3.pt",
    logger: RunLogger = None,
) -> dict:
    """
    Phase 3: VQA only, no language replay (λ=0).
    Measures if R increases (catastrophic forgetting without replay).
    Optional: unfreeze last 4 CLIP ViT blocks at lr=1e-5 (pass clip model if desired).
    """
    print("\n=== Phase 3: VQA Alignment (λ=0) ===")
    lm.train()
    connector.train()

    vqa_collate = make_vqa_collate(tokenizer, device)
    vqa_loader  = DataLoader(vqa_train_ds, batch_size=batch_size, shuffle=True,
                             collate_fn=vqa_collate, drop_last=True)

    params = list(connector.parameters()) + [p for p in lm.parameters() if p.requires_grad]
    optimizer = Adam(params, lr=lr)
    scaler = GradScaler('cuda')
    history = {"ppl": [], "R": []}

    total = sum(p.numel() for p in lm.parameters())
    trainable = sum(p.numel() for p in lm.parameters() if p.requires_grad)
    pct_trainable = trainable / total * 100
    print(f"Trainable params: {pct_trainable:.4f}%")
    if logger:
        logger.log_check("phase3_trainable_pct", round(pct_trainable, 4), True)

    step = 0
    for epoch in range(n_epochs):
        for i, vqa_batch in enumerate(vqa_loader):
            optimizer.zero_grad()
            # Build inputs_embeds outside autocast so connector runs in float32
            inputs_embeds, labels, attn_mask = _build_vqa_embeds(
                connector, lm, tokenizer, vqa_batch, device
            )
            with torch.amp.autocast('cuda'):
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
                print(f"  [P3] step {i} | L_VQA={loss_val:.4f}")
            if logger:
                logger.log_step("phase3", step, vqa_loss=round(loss_val, 6))

        ppl = compute_ppl(lm, tokenizer, None, device, n_samples=100)
        R = ppl / ppl0
        print(f"Epoch {epoch+1} | PPL={ppl:.3f} | R={R:.4f}")
        history["ppl"].append(ppl)
        history["R"].append(R)
        if logger:
            logger.log_eval("phase3", step=step,
                            ppl=round(ppl, 4), R=round(R, 4))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        "connector": connector.state_dict(),
        "lm_lora": lm.state_dict(),
    }, save_path)
    print(f"Phase 3 checkpoint → {save_path}")
    return history


# ── λ Ablation (Table 1) ─────────────────────────────────────────────────────

def lambda_ablation(
    clip, processor, lm_base, tokenizer, datasets, device, ppl0,
    logger: RunLogger = None,
) -> list[dict]:
    """
    Run Phase 2 for each λ ∈ {0.00, 0.05, 0.20, 0.50}.
    Returns table rows: [{"lambda": λ, "vqa_acc": ..., "R": ...}, ...]
    """
    lam_values = [0.00, 0.05, 0.20, 0.50]
    results = []

    for lam in lam_values:
        print(f"\n--- λ ablation: λ={lam} ---")
        lam_tag = str(lam).replace(".", "p")
        prefix = f"lam_{lam_tag}_"

        # Fresh connector and LM for each run
        connector = MLPConnector().to(device)
        import copy
        lm = copy.deepcopy(lm_base)

        # Phase 1 must run first: fp16 LM overflows with an untrained connector.
        # phase1_train temporarily converts lm to fp32, trains connector, restores fp16.
        connector = phase1_train(
            connector, lm, tokenizer, datasets["caption_ds"], device,
            n_epochs=1, batch_size=32, lr=3e-4,
            save_path=f"weights/connector_ablation_lam{lam}_p1.pt",
            log_prefix=prefix, logger=logger,
        )

        history = phase2_train(
            connector, lm, tokenizer,
            datasets["vqa_train_ds"], datasets["alpaca_ds"],
            device, ppl0, lam=lam, n_epochs=1,
            save_path=f"weights/connector_ablation_lam{lam_tag}_p2.pt",
            log_prefix=prefix, logger=logger,
        )
        # Final eval
        from .evaluate import vqa_exact_match
        result = vqa_exact_match(connector, lm, tokenizer, datasets["vqa_val_ds"], device,
                                 n_samples=500)
        acc = result["overall"]
        R = history["R"][-1] if history["R"] else float("nan")
        results.append({"lambda": lam, "vqa_acc": acc, "R": R})
        print(f"λ={lam} | VQA acc={acc*100:.2f}% | R={R:.4f}")
        if logger:
            logger.log_phase_summary(f"lam_{lam_tag}",
                                     vqa_acc=round(acc, 6), R=round(R, 6))
            logger.log_check(f"lam_{lam_tag}_R", round(R, 4), R < 1.3, expected="< 1.3")
            for ex in result.get("examples", []):
                logger.log_generation(f"lam_{lam_tag}_vqa", **ex)

    print("\nλ ablation table:")
    print(f"{'λ':>6} {'VQA acc (%)':>12} {'R':>8}")
    for r in results:
        print(f"{r['lambda']:>6.2f} {r['vqa_acc']*100:>12.2f} {r['R']:>8.4f}")
    return results

def rank_ablation(
    clip, processor, lm_base, tokenizer, datasets, device, ppl0,
    logger: RunLogger = None,
) -> list[dict]:
    """
    LoRA rank ablation: r ∈ {2, 4, 16, 32}
    Returns: [{"rank": r, "vqa_acc": ..., "R": ...}]
    """
    from peft import LoraConfig, get_peft_model
    import copy

    ranks = [2, 4, 16, 32]
    results = []

    for r in ranks:
        print(f"\n--- Rank ablation: r={r} ---")
        prefix = f"rank_r{r}_"

        # Fresh connector + LM
        connector = MLPConnector().to(device)
        lm = copy.deepcopy(lm_base)

        # Phase 1 before LoRA: mirrors main pipeline order and avoids fp16 overflow
        # from an untrained connector. phase1_train converts lm fp16→fp32→fp16 internally.
        connector = phase1_train(
            connector, lm, tokenizer, datasets["caption_ds"], device,
            n_epochs=1, batch_size=32, lr=3e-4,
            save_path=f"weights/connector_ablation_r{r}_p1.pt",
            log_prefix=prefix, logger=logger,
        )

        # Apply LoRA with NEW rank
        config = LoraConfig(
            r=r,
            lora_alpha=2*r,  # standard scaling
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
        )
        lm = get_peft_model(lm, config)

        # Train Phase 2 only
        history = phase2_train(
            connector, lm, tokenizer,
            datasets["vqa_train_ds"], datasets["alpaca_ds"],
            device, ppl0,
            n_epochs=1, lam=0.2,
            save_path=f"weights/connector_ablation_r{r}_p2.pt",
            log_prefix=prefix, logger=logger,
        )

        # Evaluate
        from .evaluate import vqa_exact_match
        result = vqa_exact_match(
            connector, lm, tokenizer,
            datasets["vqa_val_ds"], device, n_samples=500
        )

        acc = result["overall"]
        R = history["R"][-1] if history["R"] else float("nan")

        results.append({"rank": r, "vqa_acc": acc, "R": R})
        print(f"r={r} | VQA={acc*100:.2f}% | R={R:.4f}")
        if logger:
            logger.log_phase_summary(f"rank_r{r}",
                                     vqa_acc=round(acc, 6), R=round(R, 6))
            logger.log_check(f"rank_r{r}_R", round(R, 4), R < 1.3, expected="< 1.3")
            for ex in result.get("examples", []):
                logger.log_generation(f"rank_r{r}_vqa", **ex)

    # Print table
    print("\nRank ablation table:")
    print(f"{'r':>6} {'VQA acc (%)':>12} {'R':>8}")
    for res in results:
        print(f"{res['rank']:>6} {res['vqa_acc']*100:>12.2f} {res['R']:>8.4f}")

    return results
# ── Full training pipeline ────────────────────────────────────────────────────

def run_part_a(device_str: str = "cuda"):
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    clip, processor, lm, tokenizer = load_models(device)
    clip = clip.to(device)

    datasets = build_datasets(clip, processor, device, cache_dir="cache")

    # Baseline PPL before any training
    ppl0 = compute_ppl0(lm, tokenizer, datasets["alpaca_ds"], device)

    # Phase 1
    connector = MLPConnector().to(device)
    connector = phase1_train(
        connector, lm, tokenizer, datasets["caption_ds"], device,
        n_epochs=1, batch_size=32, lr=3e-4,
    )
    rnorm = phase1_check_rnorm(connector, lm, datasets["vqa_val_ds"], tokenizer, device)

    # Phase 2
    history2 = phase2_train(
        connector, lm, tokenizer,
        datasets["vqa_train_ds"], datasets["alpaca_ds"],
        device, ppl0,
        n_epochs=1, batch_size=16, lr=5e-4, lam=0.2, grad_accum=4,
    )

    # Phase 3
    history3 = phase3_train(
        connector, lm, tokenizer,
        datasets["vqa_train_ds"], device, ppl0,
        n_epochs=1, batch_size=16, lr=2e-4,
    )
    print("\n=== Phase Comparison ===")
    if history2["R"] and history3["R"]:
        print(f"Phase2 R: {history2['R'][-1]:.4f}")
        print(f"Phase3 R: {history3['R'][-1]:.4f}")


    return connector, lm, tokenizer, datasets, ppl0, history2, history3


if __name__ == "__main__":
    run_part_a()

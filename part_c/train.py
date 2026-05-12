"""
Part C: Dedicated image-generation fine-tuner.

Loads the Part B baseline checkpoint and fine-tunes exclusively on L_IMG,
giving the visual vocabulary undivided gradient signal instead of sharing
it with VQA and text replay.
"""
import os
import math
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from part_b.vocab import VIS_OFFSET


def train_imggen(
    lm,
    tokenizer,
    overlay,
    imggen_ds,
    device: torch.device,
    n_epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-4,
    grad_accum: int = 4,
    save_path: str = "weights/lm_partc.pt",
    logger=None,
) -> dict:
    """
    Fine-tune on image generation only.

    Key difference from Part B: no VQA or text-replay terms compete with L_IMG,
    so every gradient step pushes the visual token logits toward the correct
    codebook indices for the given class prompt.
    """
    from part_b.dataset import make_imggen_collate

    lm.train()
    lm.enable_input_require_grads()
    lm.gradient_checkpointing_enable()

    collate = make_imggen_collate(tokenizer, device)
    loader  = DataLoader(imggen_ds, batch_size=batch_size, shuffle=True,
                         collate_fn=collate, drop_last=True)

    lora_params    = [p for n, p in lm.named_parameters()
                      if p.requires_grad and "lora" in n]
    overlay_params = list(overlay.parameters())

    optimizer = AdamW([
        {"params": lora_params,    "lr": lr},
        {"params": overlay_params, "lr": lr * 5},  # visual rows need faster adaptation
    ], weight_decay=1e-2)

    total_updates = n_epochs * math.ceil(len(loader) / grad_accum)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_updates, eta_min=lr * 0.05)
    scaler    = torch.amp.GradScaler("cuda")

    history = {"img_loss": [], "epoch_avg": []}
    step = 0

    for epoch in range(n_epochs):
        lm.train()
        epoch_loss, n_batches = 0.0, 0

        for local_step, batch in enumerate(loader):
            if local_step % grad_accum == 0:
                optimizer.zero_grad()

            labels = batch["labels"].clone()
            # Only supervise visual tokens — mask out any text tokens that appear in labels
            # (the EOS at sequence end is kept; BOS/prompt already masked by collate)
            text_in_labels = (labels != -100) & (labels < VIS_OFFSET)
            labels[text_in_labels] = -100

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = lm(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=labels,
                )

            loss_val = out.loss.item()
            if not math.isfinite(loss_val):
                optimizer.zero_grad()
                continue

            scaler.scale(out.loss / grad_accum).backward()

            if (local_step + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(lora_params + overlay_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

            step += 1
            epoch_loss += loss_val
            n_batches  += 1

            if step % 50 == 0:
                print(f"  [C] step {step} | L_IMG={loss_val:.4f}")
            if logger:
                logger.log_step("imggen_finetune", step, img_loss=round(loss_val, 6))
            history["img_loss"].append(loss_val)

        avg  = epoch_loss / max(n_batches, 1)
        # Proxy perplexity over the 256-token codebook vocabulary
        perp = math.exp(min(avg, 20))
        print(f"Epoch {epoch+1}/{n_epochs} | avg_loss={avg:.4f} | codebook_perp≈{perp:.1f}")
        history["epoch_avg"].append(avg)
        if logger:
            logger.log_eval("imggen_finetune", step=step,
                            avg_loss=round(avg, 6), codebook_perp=round(perp, 2))

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save({"lm": lm.state_dict(), "overlay": overlay.state_dict()}, save_path)
    print(f"Part C checkpoint → {save_path}")
    return history

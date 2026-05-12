"""
Part C: Improved image sampling.

Three improvements over Part B's basic temperature sampling:
  1. Top-k + top-p (nucleus) filtering  — prunes the long tail of unlikely tokens
  2. Classifier-free guidance (CFG)     — amplifies the class-conditional signal
  3. Best-of-N selection                — pick the highest log-prob candidate

CFG formula (applied per autoregressive step):
  logits = logits_uncond + cfg_scale * (logits_cond - logits_uncond)

cond   prompt: [BOS, class_text_tokens, <image>]
uncond prompt: [BOS, <image>]
"""
import os
import math
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import LogitsProcessor, LogitsProcessorList

from part_b.vocab import (
    V_TXT, VIS_OFFSET, V_TOTAL,
    mask_logits_for_image, token_id_to_codebook_idx,
)
from part_b.dataset import CLASSES_B, IMAGE_GEN_TEMPLATES


# ── Filtering helpers ─────────────────────────────────────────────────────────

def _top_k_top_p(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    """Apply top-k then top-p (nucleus) filtering to a [B, V] logit tensor."""
    if top_k > 0:
        k     = min(top_k, logits.size(-1))
        kth   = torch.topk(logits, k).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        remove    = (cum_probs - torch.softmax(sorted_logits, dim=-1)) > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.zeros_like(logits).scatter(-1, sorted_idx, sorted_logits)
    return logits


class TopKTopPImageMask(LogitsProcessor):
    """Visual-token mask + top-k/top-p — used with HF .generate() for non-CFG path."""
    def __init__(self, top_k: int = 100, top_p: float = 0.9):
        self.top_k = top_k
        self.top_p = top_p

    def __call__(self, input_ids, scores):
        scores = mask_logits_for_image(scores)
        vis    = _top_k_top_p(scores[..., VIS_OFFSET:V_TOTAL], self.top_k, self.top_p)
        scores = scores.clone()
        scores[..., VIS_OFFSET:V_TOTAL] = vis
        return scores


# ── Single-sample generation ──────────────────────────────────────────────────

@torch.no_grad()
def _generate_hf(
    lm, tokenizer, prompt_ids, device,
    temperature, top_k, top_p,
) -> tuple[list[int], float]:
    """
    HF-generate path (no CFG). Returns (vis_token_ids, sequence_log_prob).
    log_prob is estimated from the returned scores.
    """
    bos       = tokenizer.bos_token_id
    IMG_START = V_TXT
    IMG_END   = V_TXT + 1

    input_ids = torch.tensor(
        [[bos] + prompt_ids + [IMG_START]], dtype=torch.long, device=device
    )
    attn = torch.ones_like(input_ids)

    out = lm.generate(
        input_ids=input_ids,
        attention_mask=attn,
        max_new_tokens=17,
        min_new_tokens=16,
        do_sample=True,
        temperature=temperature,
        use_cache=True,
        logits_processor=LogitsProcessorList([
            TopKTopPImageMask(top_k=top_k, top_p=top_p)
        ]),
        eos_token_id=IMG_END,
        output_scores=True,
        return_dict_in_generate=True,
    )

    new_ids  = out.sequences[0, input_ids.shape[1]:].tolist()
    vis_ids  = [t for t in new_ids if VIS_OFFSET <= t < V_TOTAL][:16]
    if len(vis_ids) < 16:
        vis_ids += [VIS_OFFSET] * (16 - len(vis_ids))

    # Sequence log-prob from processed scores
    log_prob = 0.0
    for tid, score in zip(new_ids, out.scores):
        lp = torch.log_softmax(score[0], dim=-1)[tid].item()
        if math.isfinite(lp):
            log_prob += lp

    return vis_ids, log_prob


@torch.no_grad()
def _generate_cfg(
    lm, tokenizer, prompt_ids, device,
    cfg_scale, temperature, top_k, top_p,
) -> tuple[list[int], float]:
    """
    CFG autoregressive loop.

    Both the conditional (with class prompt) and unconditional (no prompt)
    forward passes share the same generated tokens, updated in lockstep.
    The blended logits steer generation toward the class while preserving
    codebook diversity.
    """
    bos       = tokenizer.bos_token_id
    IMG_START = V_TXT

    cond_ids   = torch.tensor([[bos] + prompt_ids + [IMG_START]],
                              dtype=torch.long, device=device)
    uncond_ids = torch.tensor([[bos, IMG_START]],
                              dtype=torch.long, device=device)

    cond_past = uncond_past = None
    cond_in   = cond_ids
    uncond_in  = uncond_ids
    vis_ids    = []
    log_prob   = 0.0

    for _ in range(16):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cond_out   = lm(input_ids=cond_in,   past_key_values=cond_past,
                            use_cache=True)
            uncond_out = lm(input_ids=uncond_in,  past_key_values=uncond_past,
                            use_cache=True)

        cond_logits   = cond_out.logits[:, -1, :].float()
        uncond_logits = uncond_out.logits[:, -1, :].float()
        cond_past     = cond_out.past_key_values
        uncond_past   = uncond_out.past_key_values

        # CFG blend, then mask to visual tokens only
        blended = uncond_logits + cfg_scale * (cond_logits - uncond_logits)
        masked  = mask_logits_for_image(blended)

        # Top-k/p on the visual slice
        vis_slice = _top_k_top_p(masked[..., VIS_OFFSET:V_TOTAL].clone(), top_k, top_p)
        masked    = masked.clone()
        masked[..., VIS_OFFSET:V_TOTAL] = vis_slice

        # Sample
        probs   = torch.softmax(masked / temperature, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1).item()

        lp = torch.log_softmax(masked[0] / temperature, dim=-1)[next_id].item()
        if math.isfinite(lp):
            log_prob += lp

        vis_ids.append(next_id)
        tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
        cond_in   = tok
        uncond_in = tok

    return vis_ids, log_prob


# ── Best-of-N ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def best_of_n(
    lm, tokenizer, prompt_ids, device,
    n: int = 8,
    use_cfg: bool = True,
    cfg_scale: float = 2.0,
    temperature: float = 0.4,
    top_k: int = 100,
    top_p: float = 0.9,
) -> list[int]:
    """
    Generate N candidates and return the one with the highest sequence log-prob.
    Higher log-prob means the model is more confident — a simple proxy for
    visual coherence when no reference image is available.
    """
    best_lp, best_ids = float("-inf"), None
    for _ in range(n):
        if use_cfg:
            ids, lp = _generate_cfg(lm, tokenizer, prompt_ids, device,
                                    cfg_scale, temperature, top_k, top_p)
        else:
            ids, lp = _generate_hf(lm, tokenizer, prompt_ids, device,
                                   temperature, top_k, top_p)
        if lp > best_lp:
            best_lp, best_ids = lp, ids
    return best_ids


# ── Decode + plot ─────────────────────────────────────────────────────────────

def _decode(vis_ids: list[int], vqvae, device) -> np.ndarray:
    """Convert 16 visual token IDs → 16×16×3 RGB image via VQ-VAE decoder."""
    cb_idx = torch.tensor(
        [token_id_to_codebook_idx(t) for t in vis_ids],
        dtype=torch.long, device=device,
    ).reshape(1, 4, 4)
    z_q = vqvae.codebook[cb_idx.reshape(-1)]           # [16, 64]
    z_q = z_q.reshape(1, 4, 4, 64).permute(0, 3, 1, 2) # [1, 64, 4, 4]
    img = vqvae.decoder(z_q)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    return img


@torch.no_grad()
def generate_images_c(
    lm,
    tokenizer,
    vqvae,
    device: torch.device,
    n_per_class: int = 3,
    n_candidates: int = 8,
    use_cfg: bool = True,
    cfg_scale: float = 2.0,
    temperature: float = 0.4,
    top_k: int = 100,
    top_p: float = 0.9,
    save_dir: str = "plots_c",
) -> None:
    """
    Generate class-conditional images using CFG + top-k/p + best-of-N.
    Saves a grid plot to save_dir/generated_partc.png.
    """
    lm.eval()
    lm.gradient_checkpointing_disable()
    vqvae = vqvae.to(device).eval()
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(
        len(CLASSES_B), n_per_class,
        figsize=(n_per_class * 2.5, len(CLASSES_B) * 2.5),
    )

    for cls_idx, cls_name in enumerate(CLASSES_B):
        for k in range(n_per_class):
            prompt   = IMAGE_GEN_TEMPLATES[k % len(IMAGE_GEN_TEMPLATES)].format(cls=cls_name)
            p_ids    = tokenizer.encode(prompt, add_special_tokens=False)

            vis_ids = best_of_n(
                lm, tokenizer, p_ids, device,
                n=n_candidates, use_cfg=use_cfg, cfg_scale=cfg_scale,
                temperature=temperature, top_k=top_k, top_p=top_p,
            )
            img = _decode(vis_ids, vqvae, device)

            ax = axes[cls_idx][k] if n_per_class > 1 else axes[cls_idx]
            ax.imshow(img)
            ax.set_title(cls_name, fontsize=8)
            ax.axis("off")

    tag = f"CFG={cfg_scale}, T={temperature}, N={n_candidates}"
    plt.suptitle(f"Part C: {tag}", fontsize=9)
    plt.tight_layout()
    path = os.path.join(save_dir, "generated_partc.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Part C images → {path}")

    vqvae.cpu()
    lm.gradient_checkpointing_enable()


@torch.no_grad()
def generate_images_class_conditional(
    lm,
    tokenizer,
    class_vqvaes: dict,           # {cls_name: VQVAE} — one per class
    device: torch.device,
    n_per_class: int = 3,
    n_candidates: int = 8,
    use_cfg: bool = True,
    cfg_scale: float = 2.0,
    temperature: float = 0.4,
    top_k: int = 100,
    top_p: float = 0.9,
    save_dir: str = "plots_c",
) -> None:
    """
    Class-conditional generation using per-class VQ-VAEs.

    Each class was tokenized with its own VQ-VAE during training, so the LM
    has learned class-specific token distributions.  At generation time we
    decode the predicted tokens with the matching class VQ-VAE — the codebook
    vectors are specialized for that class's textures and colours, producing
    images that are visually more consistent within each class.
    """
    lm.eval()
    lm.gradient_checkpointing_disable()
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(
        len(CLASSES_B), n_per_class,
        figsize=(n_per_class * 2.5, len(CLASSES_B) * 2.5),
    )

    for cls_idx, cls_name in enumerate(CLASSES_B):
        vqvae = class_vqvaes[cls_name].to(device).eval()

        for k in range(n_per_class):
            prompt = IMAGE_GEN_TEMPLATES[k % len(IMAGE_GEN_TEMPLATES)].format(cls=cls_name)
            p_ids  = tokenizer.encode(prompt, add_special_tokens=False)

            vis_ids = best_of_n(
                lm, tokenizer, p_ids, device,
                n=n_candidates, use_cfg=use_cfg, cfg_scale=cfg_scale,
                temperature=temperature, top_k=top_k, top_p=top_p,
            )
            # Decode with class-specific VQ-VAE
            img = _decode(vis_ids, vqvae, device)

            ax = axes[cls_idx][k] if n_per_class > 1 else axes[cls_idx]
            ax.imshow(img)
            ax.set_title(cls_name, fontsize=8)
            ax.axis("off")

        vqvae.cpu()

    tag = f"Class-conditional VQ-VAE | CFG={cfg_scale}, T={temperature}, N={n_candidates}"
    plt.suptitle(f"Part C (class-conditional): {tag}", fontsize=8)
    plt.tight_layout()
    path = os.path.join(save_dir, "generated_partc_classconditional.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Part C class-conditional images → {path}")

    lm.gradient_checkpointing_enable()

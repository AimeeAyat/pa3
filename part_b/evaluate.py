"""
Part B Evaluation
- VQA exact-match accuracy (overall, per-template, per-class)
- Image generation with logit masking + VQ-VAE decode
- Codebook analysis (usage histogram, similarity heatmap, token maps)
- Logit histograms before/after masking
- Temperature sweep
- Forgetting ratio R = PPL_fine / PPL0
"""
import os
import math
import random
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from transformers import LogitsProcessorList, LogitsProcessor

from .dataset import CLASSES_B, VQA_TEMPLATES_B, make_alpaca_collate_b, infinite_loader_b
from .vocab import (
    mask_logits_for_text, mask_logits_for_image,
    V_TXT, VIS_OFFSET, V_TOTAL, token_id_to_codebook_idx,
)


# ── Perplexity ────────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_ppl_b(lm, tokenizer, alpaca_ds, device, n_samples=100) -> float:
    """Text-only perplexity on Alpaca examples. NO visual tokens."""
    was_training = lm.training
    lm.eval()
    collate = make_alpaca_collate_b(tokenizer, device)
    loader = DataLoader(alpaca_ds, batch_size=16, shuffle=False,
                        collate_fn=collate, drop_last=False)

    total_nll, total_tokens, count = 0.0, 0, 0
    for batch in loader:
        if count >= n_samples:
            break
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out = lm(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
        n_tok = (batch["labels"] != -100).sum().item()
        total_nll    += out.loss.item() * n_tok
        total_tokens += n_tok
        count        += batch["input_ids"].shape[0]

    if was_training:
        lm.train()
    return math.exp(total_nll / max(total_tokens, 1))


# ── VQA exact-match ───────────────────────────────────────────────────────────

@torch.no_grad()
def vqa_exact_match_b(
    lm,
    tokenizer,
    vqa_val_ds,
    device: torch.device,
    n_samples: int = 500,
    use_kv_cache: bool = True,
) -> dict:
    """
    Greedy decode answers for VQA val pairs.
    Logit mask applied: text tokens only (block visual IDs).
    Returns overall + per-template + per-class accuracy + examples.
    """
    lm.eval()
    lm.gradient_checkpointing_disable()  # KV-cache incompatible with gradient_checkpointing

    # Define mask once outside the loop (not per-iteration)
    class TextOnlyMask(LogitsProcessor):
        def __call__(self, input_ids, scores):
            return mask_logits_for_text(scores)

    correct_total, total = 0, 0
    per_template = defaultdict(lambda: [0, 0])
    per_class    = defaultdict(lambda: [0, 0])
    examples     = []

    # Shuffle indices so all 6 classes are represented even with small n_samples.
    # Without shuffling, the class-ordered dataset means n=500 only covers spiral.
    all_indices = list(range(len(vqa_val_ds)))
    random.shuffle(all_indices)
    eval_indices = all_indices[:min(n_samples, len(vqa_val_ds))]

    for idx in eval_indices:
        vq_indices, question, answer_gt, skill = vqa_val_ds[idx]
        img_idx = vqa_val_ds.pairs[idx][0]
        cls_name = CLASSES_B[vqa_val_ds.labels[img_idx]]

        # Build input token IDs
        IMG_START = V_TXT
        IMG_END   = V_TXT + 1
        bos       = tokenizer.bos_token_id
        vis_ids   = (vq_indices + VIS_OFFSET).tolist()
        q_ids     = tokenizer.encode(question, add_special_tokens=False)

        input_ids = torch.tensor(
            [[bos, IMG_START] + vis_ids + [IMG_END] + q_ids],
            dtype=torch.long, device=device
        )
        attention_mask = torch.ones_like(input_ids)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out_ids = lm.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=10,
                min_new_tokens=1,
                do_sample=False,
                use_cache=use_kv_cache,
                logits_processor=LogitsProcessorList([TextOnlyMask()]),
            )

        # Decode only newly generated tokens
        new_ids = out_ids[0, input_ids.shape[1]:]
        pred = tokenizer.decode(new_ids, skip_special_tokens=True).strip().lower()
        gt   = answer_gt.strip().lower()
        is_correct = (pred == gt) or (gt in pred)

        correct_total += int(is_correct)
        total += 1
        per_template[skill][0] += int(is_correct)
        per_template[skill][1] += 1
        per_class[cls_name][0]  += int(is_correct)
        per_class[cls_name][1]  += 1

        # Top-5 tokens from MASKED logits (same mask as generation)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            raw_logits = lm(input_ids=input_ids, attention_mask=attention_mask).logits[:, -1, :]
        masked_logits = mask_logits_for_text(raw_logits)
        topk = torch.topk(masked_logits, 5)
        top_tokens = [tokenizer.decode([i]) for i in topk.indices[0]]


        if len(examples) < 50:
            examples.append({
                "question": question,
                "answer_gt": answer_gt,
                "pred": pred,
                "top5": top_tokens,
                "correct": is_correct,
                "skill": skill,
                "class": cls_name,
            })

    lm.train()
    lm.gradient_checkpointing_enable()

    return {
        "overall":      correct_total / max(total, 1),
        "per_template": {k: v[0]/max(v[1],1) for k,v in per_template.items()},
        "per_class":    {k: v[0]/max(v[1],1) for k,v in per_class.items()},
        "examples":     examples,
    }


# ── Image generation ──────────────────────────────────────────────────────────

@torch.no_grad()
def generate_images(
    lm,
    tokenizer,
    vqvae,
    device: torch.device,
    n_per_class: int = 2,
    temperature: float = 1.0,
    save_dir: str = "plots",
) -> None:
    """
    Autoregressively generate image token sequences for each class.
    Logit mask: visual tokens only during generation.
    Decode via frozen VQ-VAE decoder.
    """
    from .dataset import CLASSES_B, IMAGE_GEN_TEMPLATES

    lm.eval()
    lm.gradient_checkpointing_disable()
    vqvae = vqvae.to(device)
    vqvae.eval()

    class ImageOnlyMask(LogitsProcessor):
        def __call__(self, input_ids, scores):
            return mask_logits_for_image(scores)

    IMG_START = V_TXT
    IMG_END   = V_TXT + 1
    bos       = tokenizer.bos_token_id

    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(len(CLASSES_B), n_per_class,
                             figsize=(n_per_class * 2, len(CLASSES_B) * 2))
    if len(CLASSES_B) == 1:
        axes = [axes]

    for cls_idx, cls_name in enumerate(CLASSES_B):
        for k in range(n_per_class):
            prompt = IMAGE_GEN_TEMPLATES[k % len(IMAGE_GEN_TEMPLATES)].format(cls=cls_name)
            p_ids = tokenizer.encode(prompt, add_special_tokens=False)

            # Prompt: [BOS, prompt_tokens, <image>]
            input_ids = torch.tensor(
                [[bos] + p_ids + [IMG_START]],
                dtype=torch.long, device=device
            )
            attention_mask = torch.ones_like(input_ids)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out_ids = lm.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=17,    # 16 visual tokens + </image>
                    min_new_tokens=16,    # must generate all 16 visual tokens
                    do_sample=True,
                    temperature=temperature,
                    use_cache=True,
                    logits_processor=LogitsProcessorList([ImageOnlyMask()]),
                    eos_token_id=IMG_END,
                )

            # Extract visual token IDs (between <image> and </image>)
            new_ids = out_ids[0, input_ids.shape[1]:].tolist()
            vis_ids = [tid for tid in new_ids if VIS_OFFSET <= tid < V_TOTAL][:16]

            if len(vis_ids) < 16:
                vis_ids = vis_ids + [VIS_OFFSET] * (16 - len(vis_ids))

            # Convert to codebook indices → decode via VQ-VAE
            cb_indices = torch.tensor(
                [token_id_to_codebook_idx(tid) for tid in vis_ids],
                dtype=torch.long, device=device
            ).reshape(1, 4, 4)  # [1, 4, 4]

            # Lookup codebook and decode
            z_q = vqvae.codebook[cb_indices.reshape(-1)]      # [16, 64]
            z_q = z_q.reshape(1, 4, 4, 64).permute(0, 3, 1, 2)  # [1, 64, 4, 4]
            img = vqvae.decoder(z_q)[0].permute(1, 2, 0).cpu().numpy()  # [16, 16, 3]

            ax = axes[cls_idx][k] if n_per_class > 1 else axes[cls_idx]
            ax.imshow(np.clip(img, 0, 1))
            ax.set_title(f"{cls_name}", fontsize=7)
            ax.axis("off")

    plt.suptitle(f"Generated Images (T={temperature})", fontsize=10)
    plt.tight_layout()
    fname = os.path.join(save_dir, f"generated_images_T{temperature:.1f}.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Generated images → {fname}")

    vqvae.cpu()
    lm.gradient_checkpointing_enable()


# ── Logit histogram (before/after masking) ────────────────────────────────────

@torch.no_grad()
def show_logit_histograms(
    lm,
    tokenizer,
    vqa_val_ds,
    device: torch.device,
    example_idx: int = 0,
    save_path: str = "plots/logit_histogram.png",
):
    """
    Show raw vs masked logit distribution for one VQA example.
    Demonstrates that masking eliminates visual tokens from VQA output.
    """
    lm.eval()
    lm.gradient_checkpointing_disable()

    vq_indices, question, _, _ = vqa_val_ds[example_idx]
    IMG_START = V_TXT
    VIS_OFF   = VIS_OFFSET
    bos = tokenizer.bos_token_id
    vis_ids = (vq_indices + VIS_OFF).tolist()
    q_ids   = tokenizer.encode(question, add_special_tokens=False)
    input_ids = torch.tensor(
        [[bos, IMG_START] + vis_ids + [V_TXT + 1] + q_ids],
        dtype=torch.long, device=device
    )
    attention_mask = torch.ones_like(input_ids)

    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        out = lm(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits[0, -1, :].float().cpu()  # last token logits [V_TOTAL]

    masked = logits.clone()
    masked[V_TXT:] = float("-inf")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].hist(logits.numpy(), bins=100, log=True)
    axes[0].axvline(x=logits[:V_TXT].max().item(), color="blue",
                    linestyle="--", label="max text logit")
    axes[0].axvline(x=logits[VIS_OFFSET:].max().item(), color="red",
                    linestyle="--", label="max visual logit")
    axes[0].set_title("Raw Logits")
    axes[0].legend()

    display_masked = masked.numpy()
    display_masked[display_masked == float("-inf")] = logits.min().item() - 1
    axes[1].hist(display_masked[:V_TXT], bins=100, log=True, color="blue",
                 label="text logits")
    axes[1].set_title("After Text Mask (visual = -inf)")
    axes[1].legend()

    plt.suptitle(f"Logits for: '{question}'", fontsize=9)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Logit histogram → {save_path}")

    lm.gradient_checkpointing_enable()
    lm.train()


# ── Temperature sweep ─────────────────────────────────────────────────────────

def temperature_sweep(lm, tokenizer, vqvae, device, save_dir="plots"):
    """Generate images at T ∈ {0.5, 1.0, 1.5}."""
    for T in [0.5, 1.0, 1.5]:
        generate_images(lm, tokenizer, vqvae, device,
                        n_per_class=2, temperature=T, save_dir=save_dir)


# ── Confusion matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(examples: list[dict], save_path: str = "plots/confusion.png"):
    """Confusion matrix for 'What shape is in this image?' template."""
    recog_examples = [e for e in examples if e["skill"] == "recognition"]
    classes = CLASSES_B

    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for ex in recog_examples:
        gt_idx   = classes.index(ex["answer_gt"])  if ex["answer_gt"]  in classes else -1
        pred_idx = classes.index(ex["pred"])        if ex["pred"]        in classes else -1
        if gt_idx >= 0 and pred_idx >= 0:
            matrix[gt_idx, pred_idx] += 1

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title("Confusion Matrix — 'What shape?' template")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=7)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix → {save_path}")


# ── Qualitative examples ──────────────────────────────────────────────────────

def print_qualitative_b(examples: list[dict]):
    correct = [e for e in examples if e["correct"]]
    fail    = [e for e in examples if not e["correct"]]

    print("\n=== Part B Qualitative Examples ===")
    for label, group in [("CORRECT VQA", correct[:2]),
                         ("FAILURE VQA", fail[:2])]:
        print(f"\n--- {label} ---")
        for ex in group:
            print(f"  Class: {ex['class']} | Skill: {ex['skill']}")
            print(f"  Q: {ex['question']}")
            print(f"  GT: {ex['answer_gt']}  |  Pred: {ex['pred']}  "
                f"{'✓' if ex['correct'] else '✗'}")
            if "top5" in ex:
                print(f"  Top-5: {ex['top5']}")

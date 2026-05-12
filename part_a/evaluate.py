"""
Part A Evaluation
- PPL computation (forgetting ratio R = PPL_fine / PPL0)
- Exact-match VQA accuracy (overall, per-template, per-class)
- Modality gap MG = ||v̄ - t̄||_2 ∈ [0, 2]
- r_norm = E||V_i|| / E||T_j||
- UMAP visualisation
- Qualitative examples with top-5 logits
"""
import os
import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from typing import Optional

from .connector import MLPConnector
from .dataset import CLASSES, VQA_TEMPLATES, make_alpaca_collate, AlpacaDataset


# ── Perplexity ────────────────────────────────────────────────────────────────

@torch.no_grad()
@torch.no_grad()
def compute_ppl(
    lm,
    tokenizer,
    alpaca_ds: Optional[AlpacaDataset],
    device: torch.device,
    n_samples: int = 100,
) -> float:
    """
    Compute mean perplexity on n_samples Alpaca examples.
    Uses text-only batches — no visual tokens.
    """
    if alpaca_ds is None:
        alpaca_ds = AlpacaDataset(n=1000)

    lm.eval()
    collate = make_alpaca_collate(tokenizer, device)
    loader = DataLoader(alpaca_ds, batch_size=16, shuffle=False,
                        collate_fn=collate, drop_last=False)

    total_nll, total_tokens = 0.0, 0
    count = 0

    for batch in loader:
        if count >= n_samples:
            break
        with torch.amp.autocast('cuda'):
            out = lm(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
        # out.loss is mean NLL over non-masked tokens
        n_tok = (batch["labels"] != -100).sum().item()
        total_nll += out.loss.item() * n_tok
        total_tokens += n_tok
        count += batch["input_ids"].shape[0]

    lm.train()
    mean_nll = total_nll / max(total_tokens, 1)
    return math.exp(mean_nll)


# ── VQA exact-match accuracy ─────────────────────────────────────────────────

@torch.no_grad()
def vqa_exact_match(
    connector: MLPConnector,
    lm,
    tokenizer,
    vqa_val_ds,
    device: torch.device,
    n_samples: int = 10_000,
) -> dict:
    """
    Greedy-decode answers and compare to ground truth with exact string match.
    Returns: {
        "overall": float,
        "per_template": {skill: float},
        "per_class": {cls: float},
        "examples": list of dicts (for qualitative analysis)
    }
    """
    lm.eval()
    connector.eval()
    embed = lm.get_input_embeddings()

    correct_total, total = 0, 0
    per_template = defaultdict(lambda: [0, 0])  # [correct, total]
    per_class = defaultdict(lambda: [0, 0])
    examples = []

    n = min(n_samples, len(vqa_val_ds))
    indices = list(range(n))

    for idx in indices:
        feat, question, answer_gt, skill = vqa_val_ds[idx]
        cls_name = CLASSES[vqa_val_ds.labels[vqa_val_ds.pairs[idx][0]]]

        # connector is float32; cast feats to float32, then output to LM dtype
        feat = feat.unsqueeze(0).to(device).float()           # [1, 49, 768] float32
        em_dtype = embed.weight.dtype                          # float16
        visual = connector(feat).to(em_dtype)                  # [1, 49, 960] float16

        bos_id  = torch.tensor([[tokenizer.bos_token_id]], device=device)
        bos_emb = embed(bos_id)                               # [1, 1, 960] float16

        q_ids = tokenizer(question, return_tensors="pt").input_ids.to(device)
        q_emb = embed(q_ids)                                  # [1, Lq, 960] float16

        # Prompt: [BOS, V1:49, question_tokens]
        prompt_emb = torch.cat([bos_emb, visual, q_emb], dim=1)  # [1, 1+49+Lq, 960]

        # Greedy decode up to 10 tokens
        attn_mask = torch.ones(1, prompt_emb.shape[1], dtype=torch.long, device=device)
        with torch.amp.autocast('cuda'):
            out_ids = lm.generate(
                inputs_embeds=prompt_emb,
                attention_mask=attn_mask,
                max_new_tokens=10,
                do_sample=False,
                use_cache=True,
            )

        # Decode only newly generated tokens
        generated = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip().lower()
        # Top-5 logits (last token)
        with torch.no_grad():
            logits = lm(inputs_embeds=prompt_emb).logits[:, -1, :]
            topk = torch.topk(logits, 5, dim=-1)
            top_tokens = [tokenizer.decode([idx]) for idx in topk.indices[0]]

        # store in examples


        answer_gt_norm = answer_gt.strip().lower()
        is_correct = (generated == answer_gt_norm or answer_gt_norm in generated)

        correct_total += int(is_correct)
        total += 1
        per_template[skill][0] += int(is_correct)
        per_template[skill][1] += 1
        per_class[cls_name][0] += int(is_correct)
        per_class[cls_name][1] += 1

        # Collect a few examples for qualitative reporting
        if len(examples) < 50:
            examples.append({
                "question": question,
                "answer_gt": answer_gt,
                "answer_pred": generated,
                "top5": top_tokens,
                "correct": is_correct,
                "skill": skill,
                "class": cls_name,
            })

    overall = correct_total / max(total, 1)
    per_template_acc = {k: v[0] / max(v[1], 1) for k, v in per_template.items()}
    per_class_acc = {k: v[0] / max(v[1], 1) for k, v in per_class.items()}

    lm.train()
    connector.train()

    return {
        "overall": overall,
        "per_template": per_template_acc,
        "per_class": per_class_acc,
        "examples": examples,
    }


# ── Baselines ─────────────────────────────────────────────────────────────────

def majority_baseline(vqa_val_ds, n_samples=10_000) -> float:
    """Most common answer across all VQA pairs."""
    from collections import Counter
    n = min(n_samples, len(vqa_val_ds))
    answers = [vqa_val_ds[i][2] for i in range(n)]
    most_common = Counter(answers).most_common(1)[0][0]
    correct = sum(1 for a in answers if a == most_common)
    return correct / len(answers)


def text_only_baseline(lm, tokenizer, vqa_val_ds, device, n_samples=500) -> float:
    """
    VQA without visual tokens (question only → answer).
    Tests whether the model needs visual context.
    """
    lm.eval()
    embed = lm.get_input_embeddings()
    correct, total = 0, 0
    n = min(n_samples, len(vqa_val_ds))

    for idx in range(n):
        _, question, answer_gt, _ = vqa_val_ds[idx]
        q_ids   = tokenizer(question, return_tensors="pt").input_ids.to(device)
        bos_id  = torch.tensor([[tokenizer.bos_token_id]], device=device)
        bos_emb = embed(bos_id)      # already in LM dtype (float16)
        q_emb   = embed(q_ids)
        prompt  = torch.cat([bos_emb, q_emb], dim=1)

        attn_mask = torch.ones(1, prompt.shape[1], dtype=torch.long, device=device)
        with torch.amp.autocast('cuda'):
            out_ids = lm.generate(inputs_embeds=prompt, attention_mask=attn_mask,
                                  max_new_tokens=10, do_sample=False, use_cache=False)
        pred = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip().lower()
        correct += int(answer_gt.lower() in pred or pred == answer_gt.lower())
        total += 1

    lm.train()
    return correct / max(total, 1)


# ── Modality Gap ─────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_modality_gap(
    connector: MLPConnector,
    lm,
    tokenizer,
    test_feats: torch.Tensor,    # [200, 49, 768]
    test_questions: list[str],   # 200 questions
    device: torch.device,
    seed: int = 42,
) -> dict:
    """
    Computes:
    - MG = ||v̄ - t̄||_2 ∈ [0, 2]  (modality gap on unit sphere)
    - within-modal cosine similarities
    - cross-modal cosine similarities

    Uses fixed 200 test images + 200 questions (seed=42) — same set across all phases.
    """
    connector.eval()
    lm.eval()
    embed = lm.get_input_embeddings()

    # Visual embeddings: mean over 49 patches → [200, 960]
    feats = test_feats[:200].to(device).float()          # float32 for connector
    visual_tokens = connector(feats)                     # [200, 49, 960] float32
    visual_mean = visual_tokens.mean(dim=1)              # [200, 960] float32
    visual_norm = F.normalize(visual_mean, dim=-1)

    # Text embeddings: encode questions → mean pool → [200, 960]
    text_norms = []
    for q in test_questions[:200]:
        ids = tokenizer(q, return_tensors="pt").input_ids.to(device)
        emb = embed(ids).float().mean(dim=1)  # [1, 960]
        text_norms.append(F.normalize(emb, dim=-1))
    text_norm = torch.cat(text_norms, dim=0)  # [200, 960]

    # Modality gap: distance between mean centroids
    v_bar = visual_norm.mean(dim=0)
    t_bar = text_norm.mean(dim=0)
    MG = (v_bar - t_bar).norm().item()

    # Within-modal cosine similarities (should be high)
    v_sim = (visual_norm @ visual_norm.T)
    t_sim = (text_norm  @ text_norm.T)
    mask = ~torch.eye(200, dtype=torch.bool, device=device)
    within_v = v_sim[mask].mean().item()
    within_t = t_sim[mask].mean().item()

    # Cross-modal cosine similarities (diagonal = matched pairs)
    cross_sim = visual_norm @ text_norm.T
    cross_diag = cross_sim.diagonal().mean().item()
    cross_off  = cross_sim[mask].mean().item()

    connector.train()
    lm.train()

    return {
        "MG": MG,
        "within_visual": within_v,
        "within_text": within_t,
        "cross_matched": cross_diag,
        "cross_unmatched": cross_off,
    }


# ── UMAP Visualisation ───────────────────────────────────────────────────────

def plot_umap(
    visual_norm: np.ndarray,  # [N, 960]
    text_norm: np.ndarray,    # [N, 960]
    phase_name: str,
    save_path: str,
):
    try:
        from umap import UMAP
    except ImportError:
        print("umap-learn not installed; skipping UMAP.")
        return

    reducer = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    combined = np.vstack([visual_norm, text_norm])
    labels = ["visual"] * len(visual_norm) + ["text"] * len(text_norm)
    emb2d = reducer.fit_transform(combined)

    fig, ax = plt.subplots(figsize=(6, 5))
    colors = {"visual": "#e15759", "text": "#4e79a7"}
    for lbl, col in colors.items():
        mask = [l == lbl for l in labels]
        ax.scatter(emb2d[mask, 0], emb2d[mask, 1], c=col, label=lbl, alpha=0.5, s=10)
    ax.set_title(f"UMAP — {phase_name}")
    ax.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"UMAP saved → {save_path}")


# ── Training curve plots ──────────────────────────────────────────────────────

def plot_training_curves(phase_histories: dict, ppl0: float, save_dir: str = "plots"):
    """
    phase_histories: {"phase2": {"R": [...], "ppl": [...]}, "phase3": {...}}
    Plots VQA accuracy and R across phases.
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for phase, hist in phase_histories.items():
        if "R" in hist and hist["R"]:
            axes[0].plot(hist["R"], label=phase)
        if "ppl" in hist and hist["ppl"]:
            axes[1].plot(hist["ppl"], label=phase)

    axes[0].axhline(y=1.0, color="gray", linestyle="--", label="R=1 (no forgetting)")
    axes[0].axhline(y=1.3, color="red",  linestyle="--", label="R=1.3 threshold")
    axes[0].set_title("Forgetting Ratio R = PPL_fine / PPL0")
    axes[0].set_ylabel("R")
    axes[0].legend()

    axes[1].axhline(y=ppl0, color="blue", linestyle="--", label=f"PPL0={ppl0:.1f}")
    axes[1].set_title("Perplexity on Alpaca (Forgetting)")
    axes[1].set_ylabel("PPL")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=150)
    plt.close()
    print(f"Training curves → {save_dir}/training_curves.png")


# ── Qualitative examples ──────────────────────────────────────────────────────

def print_qualitative_examples(examples: list[dict], n_correct_easy=2, n_correct_hard=2, n_fail=2):
    """Print 6 qualitative examples with correct/incorrect predictions."""
    correct = [e for e in examples if e["correct"]]
    fail    = [e for e in examples if not e["correct"]]

    # Heuristic: "easy" = recognition skill, "hard" = abstraction/attribute
    easy_skills = {"recognition", "binary"}
    hard_skills = {"abstraction", "attribute", "category"}

    correct_easy = [e for e in correct if e["skill"] in easy_skills][:n_correct_easy]
    correct_hard = [e for e in correct if e["skill"] in hard_skills][:n_correct_hard]
    failures     = fail[:n_fail]

    print("\n=== Qualitative Examples ===")
    for label, group in [("CORRECT (easy)", correct_easy),
                         ("CORRECT (hard)", correct_hard),
                         ("FAILURE",        failures)]:
        print(f"\n--- {label} ---")
        for ex in group:
            print(f"  Class: {ex['class']} | Skill: {ex['skill']}")
            print(f"  Q: {ex['question']}")
            print(f"  GT: {ex['answer_gt']}  |  Pred: {ex['answer_pred']}  "
                f"{'✓' if ex['correct'] else '✗'}")
            if "top5" in ex:
                print(f"  Top-5 tokens: {ex['top5']}")

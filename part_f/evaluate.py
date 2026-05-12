"""
Part F Evaluation
Adapted from Part A — key difference: no visual prefix in the sequence.
CLIP patches are injected via wrapper.set_clip_feats() before each forward.
"""
import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from collections import defaultdict
from typing import Optional

from part_a.dataset import CLASSES, AlpacaDataset, make_alpaca_collate
from part_a.evaluate import (
    compute_ppl,
    majority_baseline,
    text_only_baseline,
    plot_umap,
    plot_training_curves,
    print_qualitative_examples,
)
from .gated_xattn import GatedXAttnWrapper


# ── VQA exact-match ────────────────────────────────────────────────────────────

@torch.no_grad()
def vqa_exact_match_f(
    wrapper: GatedXAttnWrapper,
    lm,
    tokenizer,
    vqa_val_ds,
    device: torch.device,
    n_samples: int = 10_000,
) -> dict:
    """
    Greedy-decode VQA answers with CLIP patches injected via wrapper.
    Sequence: [BOS, question_tokens]  (no visual prefix — gate handles it)
    """
    lm.eval()
    embed = lm.get_input_embeddings()

    correct_total, total = 0, 0
    per_template = defaultdict(lambda: [0, 0])
    per_class    = defaultdict(lambda: [0, 0])
    examples     = []

    n = min(n_samples, len(vqa_val_ds))

    for idx in range(n):
        feat, question, answer_gt, skill = vqa_val_ds[idx]
        cls_name = CLASSES[vqa_val_ds.labels[vqa_val_ds.pairs[idx][0]]]

        feat = feat.unsqueeze(0).to(device).float()     # [1, 49, 768]

        bos_id  = torch.tensor([[tokenizer.bos_token_id]], device=device)
        q_ids   = tokenizer(question, return_tensors="pt").input_ids.to(device)
        # Prompt: [BOS, question_tokens] — visual context via wrapper
        prompt_ids = torch.cat([bos_id, q_ids], dim=1)   # [1, 1+Lq]
        attn_mask  = torch.ones(1, prompt_ids.shape[1], dtype=torch.long, device=device)

        wrapper.set_clip_feats(feat)
        with torch.amp.autocast("cuda"):
            out_ids = lm.generate(
                input_ids=prompt_ids,
                attention_mask=attn_mask,
                max_new_tokens=10,
                do_sample=False,
                use_cache=True,
            )
        wrapper.set_clip_feats(None)

        generated   = tokenizer.decode(out_ids[0][prompt_ids.shape[1]:],
                                       skip_special_tokens=True).strip().lower()
        answer_gt_n = answer_gt.strip().lower()
        is_correct  = (generated == answer_gt_n or answer_gt_n in generated)

        correct_total += int(is_correct)
        total         += 1
        per_template[skill][0] += int(is_correct)
        per_template[skill][1] += 1
        per_class[cls_name][0] += int(is_correct)
        per_class[cls_name][1] += 1

        if len(examples) < 50:
            examples.append({
                "question":   question,
                "answer_gt":  answer_gt,
                "answer_pred": generated,
                "correct":    is_correct,
                "skill":      skill,
                "class":      cls_name,
            })

    overall          = correct_total / max(total, 1)
    per_template_acc = {k: v[0] / max(v[1], 1) for k, v in per_template.items()}
    per_class_acc    = {k: v[0] / max(v[1], 1) for k, v in per_class.items()}

    lm.train()
    return {
        "overall":      overall,
        "per_template": per_template_acc,
        "per_class":    per_class_acc,
        "examples":     examples,
    }


# ── Gate diagnostics ──────────────────────────────────────────────────────────

def gate_stats(wrapper: GatedXAttnWrapper) -> dict:
    """Return current gate values for logging."""
    alpha = wrapper.xattn.alpha.item()
    gate  = wrapper.xattn.gate_value()
    return {"alpha_raw": round(alpha, 6), "tanh_alpha": round(gate, 6)}


# ── Modality gap proxy for Part F ─────────────────────────────────────────────

@torch.no_grad()
def compute_modality_gap_f(
    wrapper: GatedXAttnWrapper,
    lm,
    tokenizer,
    test_feats: torch.Tensor,       # [N, 49, 768]
    test_questions: list[str],
    device: torch.device,
) -> dict:
    """
    Proxy modality gap for Part F.

    Unlike Parts A/E (where visual tokens are explicit in the sequence),
    Part F has no visual tokens to compare directly.  We use:
      Visual repr  = cross-attention output from a BOS-token query attending
                     to each image's CLIP patches (what layer-0 hidden state
                     "absorbs" from CLIP).  Mean-pooled to [d_lm].
      Text repr    = mean-pooled question token embeddings.

    The BOS query is the natural probe: it is always the first token the
    gate operates on, and its hidden state is what carries visual context
    into the rest of the LM.
    """
    lm.eval()
    xattn  = wrapper.xattn
    embed  = lm.get_input_embeddings()
    N      = min(len(test_feats), len(test_questions), 200)

    # dtype must match xattn parameters
    xattn_dtype = next(xattn.parameters()).dtype

    bos_id  = torch.tensor([[tokenizer.bos_token_id]], device=device)
    bos_emb = embed(bos_id).to(xattn_dtype)              # [1, 1, d_lm]

    vis_reps = []
    for i in range(N):
        z = test_feats[i:i+1].to(device=device, dtype=xattn_dtype)  # [1, 49, 768]
        # Cross-attention: BOS hidden state attends to CLIP patches
        q     = xattn.norm_q(bos_emb)                    # [1, 1, d_lm]
        xout, _ = xattn.cross_attn(q, z, z)              # [1, 1, d_lm]
        # xout is the raw cross-attention value (before gate / residual)
        vis_reps.append(F.normalize(xout[0, 0].float(), dim=-1))   # [d_lm]

    vis_norm = torch.stack(vis_reps, dim=0)               # [N, d_lm]

    # Text: mean-pool question token embeddings
    text_norms = []
    for q_str in test_questions[:N]:
        ids = tokenizer(q_str, return_tensors="pt").input_ids.to(device)
        emb = embed(ids).float().mean(dim=1).squeeze(0)   # [d_lm]
        text_norms.append(F.normalize(emb, dim=-1))
    text_norm = torch.stack(text_norms, dim=0)            # [N, d_lm]

    v_bar = vis_norm.mean(0)
    t_bar = text_norm.mean(0)
    MG    = (v_bar - t_bar).norm().item()

    mask      = ~torch.eye(N, dtype=torch.bool, device=device)
    within_v  = (vis_norm @ vis_norm.T)[mask].mean().item()
    cross_diag = (vis_norm @ text_norm.T).diagonal().mean().item()

    lm.train()
    return {
        "MG":            MG,
        "within_visual": within_v,
        "cross_matched": cross_diag,
    }

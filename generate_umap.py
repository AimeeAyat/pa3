"""
Standalone UMAP generation for Task A-C5.
Loads saved Phase 1/2/3 checkpoints and computes exact embeddings —
identical to what would have been produced mid-training.

Run: python generate_umap.py [--device cuda]
Saves: plots/umap_phase*.png
"""
import argparse
import os
import torch
import torch.nn.functional as F
import numpy as np

from part_a.connector import MLPConnector
from part_a.train import load_models, LM_MODEL_ID, CLIP_MODEL_ID
from part_a.dataset import build_datasets
from part_a.evaluate import plot_umap


@torch.no_grad()
def extract_embeddings(connector, lm, test_feats, test_questions, tokenizer, device):
    """
    Returns (visual_norm [N,960], text_norm [N,960]) — same computation
    as compute_modality_gap, just returning the raw arrays for UMAP.
    """
    connector.eval()
    lm.eval()
    embed = lm.get_input_embeddings()

    # Visual: connector output → mean over 49 patches → L2-norm
    feats = test_feats.to(device).float()
    visual_tokens = connector(feats)                    # [N, 49, 960]
    visual_mean   = visual_tokens.mean(dim=1)           # [N, 960]
    visual_norm   = F.normalize(visual_mean.float(), dim=-1).cpu().numpy()

    # Text: embed questions → mean pool → L2-norm
    text_norms = []
    for q in test_questions:
        ids = tokenizer(q, return_tensors="pt").input_ids.to(device)
        emb = embed(ids).float().mean(dim=1)            # [1, 960]
        text_norms.append(F.normalize(emb, dim=-1).cpu())
    text_norm = torch.cat(text_norms, dim=0).numpy()   # [N, 960]

    return visual_norm, text_norm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs("plots", exist_ok=True)

    # ── Load models (same as run_part_a.py) ──────────────────────────────────
    print("Loading CLIP + LM...")
    clip, processor, lm, tokenizer = load_models(device)
    clip = clip.to(device)

    # ── Build datasets (cached) ───────────────────────────────────────────────
    print("Building datasets (from cache)...")
    datasets = build_datasets(clip, processor, device, cache_dir="cache")

    # Fixed 200 test images + 200 questions (seed 42) — same as training
    test_feats_200 = datasets["test_feats"][:200]
    test_questions = [datasets["vqa_val_ds"][i][1] for i in range(200)]

    # ── Phase 0: untrained connector ──────────────────────────────────────────
    print("\nPhase 0 (untrained connector)...")
    connector0 = MLPConnector().to(device)
    vis0, txt0 = extract_embeddings(connector0, lm, test_feats_200,
                                    test_questions, tokenizer, device)
    plot_umap(vis0, txt0, "Phase 0 — Before Training", "plots/umap_phase0_D.png")

    # ── Phase 1 checkpoint ───────────────────────────────────────────────────
    ckpt1 = "weights_d/connector_phaseD1.pt"
    if os.path.exists(ckpt1):
        print("\nPhase 1 (connector init)...")
        connector1 = MLPConnector().to(device)
        saved = torch.load(ckpt1, map_location=device)
        # checkpoint stores just connector state dict directly
        state = saved.get("connector", saved)
        connector1.load_state_dict(state)
        vis1, txt1 = extract_embeddings(connector1, lm, test_feats_200,
                                        test_questions, tokenizer, device)
        plot_umap(vis1, txt1, "Phase 1 — Connector Init", "plots/umap_phase1_D.png")
    else:
        print(f"Skipping Phase 1 — {ckpt1} not found")

    # ── Phase 2 checkpoint ───────────────────────────────────────────────────
    ckpt2 = "weights_d/connector_phaseD2.pt"
    if os.path.exists(ckpt2):
        print("\nPhase 2 (SFT + replay)...")
        connector2 = MLPConnector().to(device)
        saved = torch.load(ckpt2, map_location=device)
        connector2.load_state_dict(saved.get("connector", saved))
        # Also load LoRA weights into lm for accurate text embeddings
        from peft import PeftModel
        lm2 = PeftModel.from_pretrained(lm, ckpt2) if False else lm
        lm.load_state_dict(saved.get("lm_lora", {}), strict=False)
        vis2, txt2 = extract_embeddings(connector2, lm, test_feats_200,
                                        test_questions, tokenizer, device)
        plot_umap(vis2, txt2, "Phase 2 — SFT + Language Replay", "plots/umap_phase2_D.png")
    else:
        print(f"Skipping Phase 2 — {ckpt2} not found")

    # ── Phase 3 checkpoint ───────────────────────────────────────────────────
    ckpt3 = "weights_d/connector_phaseD3.pt"
    if os.path.exists(ckpt3):
        print("\nPhase 3 (VQA only)...")
        connector3 = MLPConnector().to(device)
        saved = torch.load(ckpt3, map_location=device)
        connector3.load_state_dict(saved.get("connector", saved))
        lm.load_state_dict(saved.get("lm_lora", {}), strict=False)
        vis3, txt3 = extract_embeddings(connector3, lm, test_feats_200,
                                        test_questions, tokenizer, device)
        plot_umap(vis3, txt3, "Phase 3 — VQA Alignment", "plots/umap_phase3_D.png")
    else:
        print(f"Skipping Phase 3 — {ckpt3} not found")

    # ── Combined 4-panel plot ─────────────────────────────────────────────────
    print("\nGenerating combined 4-panel UMAP...")
    try:
        from umap import UMAP
        import matplotlib.pyplot as plt

        panels = []
        if 'vis0' in dir(): panels.append(("Phase 0\n(before)", vis0, txt0))
        if 'vis1' in dir(): panels.append(("Phase 1\n(connector)", vis1, txt1))
        if 'vis2' in dir(): panels.append(("Phase 2\n(SFT+replay)", vis2, txt2))
        if 'vis3' in dir(): panels.append(("Phase 3\n(VQA)", vis3, txt3))

        fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5))
        if len(panels) == 1:
            axes = [axes]

        for ax, (title, vis, txt) in zip(axes, panels):
            combined = np.vstack([vis, txt])
            labels   = ["visual"] * len(vis) + ["text"] * len(txt)
            emb2d    = UMAP(n_components=2, random_state=42,
                            n_neighbors=15, min_dist=0.1).fit_transform(combined)
            for lbl, col in [("visual", "#e15759"), ("text", "#4e79a7")]:
                mask = np.array([l == lbl for l in labels])
                ax.scatter(emb2d[mask, 0], emb2d[mask, 1],
                           c=col, label=lbl, alpha=0.5, s=10)
            ax.set_title(title, fontsize=9)
            ax.legend(fontsize=7)
            ax.axis("off")

        plt.suptitle("UMAP — Modality Gap Across Phases (Part A)", fontsize=11)
        plt.tight_layout()
        plt.savefig("plots/umap_all_phases.png", dpi=150)
        plt.close()
        print("Combined UMAP saved → plots/umap_all_phases.png")

    except ImportError:
        print("umap-learn not installed. Run: pip install umap-learn")

    print("\nDone. UMAP plots saved to plots/")


if __name__ == "__main__":
    main()

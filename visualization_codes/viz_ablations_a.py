"""
Part A Ablation Visualizations
Reads: logs_ablation_lambda/, logs_ablation_rank/  (if present)
Saves: viz_ablations_a/

Note: per-lambda/rank training curves are only available if the ablation was
run AFTER the logging fix (log_prefix support added to phase1_train/phase2_train).
This script shows whatever data is available and skips missing sections.
"""
import json, os
import matplotlib.pyplot as plt
import numpy as np

OUT = "viz_ablations_a"
os.makedirs(OUT, exist_ok=True)


def load_hist(log_dir):
    p = f"{log_dir}/training_history.json"
    return json.load(open(p)) if os.path.exists(p) else {}

def load_checks(log_dir):
    p = f"{log_dir}/checks.json"
    return json.load(open(p)) if os.path.exists(p) else []


lam_hist   = load_hist("logs_ablation_lambda")
rank_hist  = load_hist("logs_ablation_rank")
lam_checks = load_checks("logs_ablation_lambda")
rank_checks= load_checks("logs_ablation_rank")

LAM_VALUES  = [0.00, 0.05, 0.20, 0.50]
LAM_TAGS    = ["0p0", "0p05", "0p2", "0p5"]
RANK_VALUES = [2, 4, 16, 32]


# ── Helper: extract per-config summary ───────────────────────────────────────
def get_lam_summary(hist, lam_tag):
    return hist.get(f"lam_{lam_tag}", {}).get("summary", {})

def get_rank_summary(hist, r):
    return hist.get(f"rank_r{r}", {}).get("summary", {})


# ── 1. Lambda ablation comparison table (if logged) ──────────────────────────
lam_summaries = {t: get_lam_summary(lam_hist, t) for t in LAM_TAGS}
has_lam = any(s for s in lam_summaries.values())

if has_lam:
    lam_vqa = [lam_summaries[t].get("vqa_acc", float("nan")) * 100 for t in LAM_TAGS]
    lam_R   = [lam_summaries[t].get("R", float("nan")) for t in LAM_TAGS]
    x = np.arange(len(LAM_VALUES))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bars = axes[0].bar(x, lam_vqa, color="steelblue", width=0.5)
    axes[0].bar_label(bars, fmt="%.1f%%", padding=2)
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"λ={v}" for v in LAM_VALUES])
    axes[0].set_ylabel("VQA Accuracy (%)"); axes[0].set_title("λ Ablation — VQA Accuracy")

    bars = axes[1].bar(x, lam_R, color="crimson", width=0.5)
    axes[1].bar_label(bars, fmt="%.3f", padding=2)
    axes[1].axhline(1.3, color="red", linestyle="--", linewidth=0.8, label="R=1.3 limit")
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"λ={v}" for v in LAM_VALUES])
    axes[1].set_ylabel("Forgetting Ratio R"); axes[1].set_title("λ Ablation — Forgetting Ratio R")
    axes[1].legend()

    plt.suptitle("Part A — λ Ablation Results")
    plt.tight_layout()
    plt.savefig(f"{OUT}/lambda_ablation_results.png", dpi=150); plt.close()
    print("Saved lambda_ablation_results.png")
else:
    print("NOTE: Per-lambda summary data not found — re-run ablation with updated logging.")

# ── 2. Lambda ablation phase2 training curves (if logged) ────────────────────
has_curves = any(f"lam_{t}_phase2" in lam_hist for t in LAM_TAGS)
if has_curves:
    COLORS = ["steelblue", "darkorange", "seagreen", "crimson"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for t, lam, color in zip(LAM_TAGS, LAM_VALUES, COLORS):
        phase2 = lam_hist.get(f"lam_{t}_phase2", {})
        steps  = [s["step"]     for s in phase2.get("steps", [])]
        vqa_l  = [s["vqa_loss"] for s in phase2.get("steps", [])]
        evals  = phase2.get("evals", [])
        e_step = [e["step"] for e in evals]
        e_R    = [e["R"]    for e in evals]
        if steps:
            axes[0].plot(steps, vqa_l, color=color, linewidth=0.7, alpha=0.8,
                         label=f"λ={lam}")
        if e_step:
            axes[1].plot(e_step, e_R, marker="o", color=color, label=f"λ={lam}")

    axes[0].set_xlabel("Step"); axes[0].set_ylabel("VQA Loss")
    axes[0].set_title("Phase 2 VQA Loss per λ"); axes[0].legend()
    axes[1].axhline(1.3, color="red", linestyle="--", linewidth=0.8, label="R=1.3")
    axes[1].set_xlabel("Step"); axes[1].set_ylabel("R")
    axes[1].set_title("Forgetting Ratio R per λ"); axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{OUT}/lambda_training_curves.png", dpi=150); plt.close()
    print("Saved lambda_training_curves.png")

# ── 3. Rank ablation comparison (if logged) ───────────────────────────────────
rank_summaries = {r: get_rank_summary(rank_hist, r) for r in RANK_VALUES}
has_rank = any(s for s in rank_summaries.values())

if has_rank:
    rank_vqa = [rank_summaries[r].get("vqa_acc", float("nan")) * 100 for r in RANK_VALUES]
    rank_R   = [rank_summaries[r].get("R", float("nan")) for r in RANK_VALUES]
    x = np.arange(len(RANK_VALUES))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bars = axes[0].bar(x, rank_vqa, color="mediumpurple", width=0.5)
    axes[0].bar_label(bars, fmt="%.1f%%", padding=2)
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"r={r}" for r in RANK_VALUES])
    axes[0].set_ylabel("VQA Accuracy (%)"); axes[0].set_title("Rank Ablation — VQA Accuracy")

    bars = axes[1].bar(x, rank_R, color="crimson", width=0.5)
    axes[1].bar_label(bars, fmt="%.3f", padding=2)
    axes[1].axhline(1.3, color="red", linestyle="--", linewidth=0.8, label="R=1.3 limit")
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"r={r}" for r in RANK_VALUES])
    axes[1].set_ylabel("Forgetting Ratio R"); axes[1].set_title("Rank Ablation — Forgetting Ratio R")
    axes[1].legend()

    plt.suptitle("Part A — LoRA Rank Ablation Results")
    plt.tight_layout()
    plt.savefig(f"{OUT}/rank_ablation_results.png", dpi=150); plt.close()
    print("Saved rank_ablation_results.png")
else:
    print("NOTE: Rank ablation data not found — run: python run_part_a.py --ablation rank")

# ── 4. Pre-ablation phase1 connector loss (what was captured) ─────────────────
p1_steps = [s["step"] for s in lam_hist.get("phase1", {}).get("steps", [])]
p1_loss  = [s["loss"] for s in lam_hist.get("phase1", {}).get("steps", [])]

if p1_steps:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(p1_steps, p1_loss, color="steelblue", linewidth=0.8)
    ax.set_xlabel("Step"); ax.set_ylabel("Loss")
    ax.set_title("Phase 1 Connector Loss (ablation run — pre-ablation)")
    plt.tight_layout()
    plt.savefig(f"{OUT}/ablation_phase1_loss.png", dpi=150); plt.close()
    print("Saved ablation_phase1_loss.png")

print(f"\nAll Part A ablation plots saved to {OUT}/")

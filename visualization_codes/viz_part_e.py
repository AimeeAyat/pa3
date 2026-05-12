"""
Part E Visualizations — QFormer Connector
Reads: logs_e/training_history.json, logs_e/hyperparams.json, logs_e/checks.json
Saves: viz_part_e/

Plots:
  1. Phase 1 caption loss
  2. Phase 2 VQA + LM replay losses
  3. Phase 3 VQA loss
  4. Forgetting ratio R + PPL (Phase 2 evals)
  5. Query collapse metric over training   ← QFormer-specific
  6. R vs collapse (joint trajectory)      ← QFormer-specific
  7. Modality gap across phases
  8. VQA accuracy per template and class
  9. Part A vs Part E summary comparison   (requires logs/ to exist)
"""
import json
import os
import math

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────────
LOG_DIR = "logs_e"
OUT     = "viz_part_e"
os.makedirs(OUT, exist_ok=True)

hist   = json.load(open(f"{LOG_DIR}/training_history.json"))
hp     = json.load(open(f"{LOG_DIR}/hyperparams.json"))
checks = json.load(open(f"{LOG_DIR}/checks.json"))
ppl0   = hp.get("ppl0", None)
M      = hp.get("M", 32)

COLORS = {
    "vqa":     "steelblue",
    "lm":      "darkorange",
    "phase3":  "seagreen",
    "R":       "crimson",
    "collapse":"darkorchid",
    "MG":      "mediumpurple",
    "orth":    "teal",
}

def smooth(vals, k=10):
    """Simple moving-average smoother for noisy step-level curves."""
    if len(vals) <= k:
        return vals
    return [sum(vals[max(0, i-k):i+1]) / len(vals[max(0, i-k):i+1]) for i in range(len(vals))]


# ── 1. Phase 1 caption loss ───────────────────────────────────────────────────
p1_steps = [s["step"] for s in hist.get("phase1", {}).get("steps", [])]
p1_loss  = [s["loss"]  for s in hist.get("phase1", {}).get("steps", [])]

if p1_steps:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(p1_steps, smooth(p1_loss), color=COLORS["vqa"], linewidth=1.0, alpha=0.9)
    ax.plot(p1_steps, p1_loss, color=COLORS["vqa"], linewidth=0.3, alpha=0.35)
    ax.set_xlabel("Step")
    ax.set_ylabel("Caption Loss  (L_ITT + λ_ent + λ_orth)")
    ax.set_title(f"Part E Phase 1 — QFormer Initialisation (M={M})")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
    plt.tight_layout()
    plt.savefig(f"{OUT}/phase1_loss.png", dpi=150)
    plt.close()
    print("Saved phase1_loss.png")

# ── 2. Phase 2 VQA + LM replay losses ────────────────────────────────────────
p2      = hist.get("phase2", {}).get("steps", [])
steps2  = [s["step"]     for s in p2]
vqa_l   = [s["vqa_loss"] for s in p2]
lm_l    = [s["lm_loss"]  for s in p2]

if steps2:
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(steps2, smooth(vqa_l), color=COLORS["vqa"], linewidth=1.0)
    axes[0].plot(steps2, vqa_l,         color=COLORS["vqa"], linewidth=0.3, alpha=0.3)
    axes[0].set_ylabel("VQA Loss")
    axes[0].set_title(f"Part E Phase 2 — SFT + Replay (M={M})")

    axes[1].plot(steps2, smooth(lm_l), color=COLORS["lm"], linewidth=1.0)
    axes[1].plot(steps2, lm_l,         color=COLORS["lm"], linewidth=0.3, alpha=0.3)
    axes[1].set_ylabel("LM Replay Loss")
    axes[1].set_xlabel("Step")

    for ax in axes:
        ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
    plt.tight_layout()
    plt.savefig(f"{OUT}/phase2_losses.png", dpi=150)
    plt.close()
    print("Saved phase2_losses.png")

# ── 3. Phase 3 VQA loss ───────────────────────────────────────────────────────
p3_steps = [s["step"]     for s in hist.get("phase3", {}).get("steps", [])]
p3_loss  = [s["vqa_loss"] for s in hist.get("phase3", {}).get("steps", [])]

if p3_steps:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(p3_steps, smooth(p3_loss), color=COLORS["phase3"], linewidth=1.0)
    ax.plot(p3_steps, p3_loss,         color=COLORS["phase3"], linewidth=0.3, alpha=0.3)
    ax.set_xlabel("Step")
    ax.set_ylabel("VQA Loss")
    ax.set_title("Part E Phase 3 — VQA Alignment (no replay, no diversity losses)")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
    plt.tight_layout()
    plt.savefig(f"{OUT}/phase3_loss.png", dpi=150)
    plt.close()
    print("Saved phase3_loss.png")

# ── 4. Forgetting ratio R + PPL (Phase 2 evals) ──────────────────────────────
evals  = hist.get("phase2", {}).get("evals", [])
e_step = [e["step"] for e in evals]
e_R    = [e["R"]    for e in evals]
e_ppl  = [e["ppl"]  for e in evals]

if e_step:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(e_step, e_R, marker="o", color=COLORS["R"], linewidth=1.2)
    axes[0].axhline(1.3, color="red",  linestyle="--", linewidth=0.9, label="R = 1.3 limit")
    axes[0].axhline(1.0, color="grey", linestyle=":",  linewidth=0.7, label="R = 1.0 (no forgetting)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("R = PPL_fine / PPL₀")
    axes[0].set_title(f"Forgetting Ratio R — Part E (M={M})")
    axes[0].legend()

    axes[1].plot(e_step, e_ppl, marker="s", color=COLORS["vqa"], linewidth=1.2)
    if ppl0:
        axes[1].axhline(ppl0, color="grey", linestyle="--", linewidth=0.9,
                        label=f"PPL₀ = {ppl0:.2f}")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("PPL on Alpaca")
    axes[1].set_title("Perplexity During Phase 2")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{OUT}/phase2_R_ppl.png", dpi=150)
    plt.close()
    print("Saved phase2_R_ppl.png")

# ── 5. Query collapse metric over training  (QFormer-specific) ────────────────
e_collapse = [e.get("collapse", float("nan")) for e in evals]
e_collapse = [c for c in e_collapse if not math.isnan(c)]
e_step_col = e_step[:len(e_collapse)]

if e_step_col:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(e_step_col, e_collapse, marker="D", color=COLORS["collapse"], linewidth=1.2)
    ax.axhline(0.5, color="red",  linestyle="--", linewidth=0.9, label="Alert threshold (0.5)")
    ax.axhline(0.3, color="gold", linestyle="--", linewidth=0.9, label="Ideal ceiling (0.3)")

    # Annotate final value
    if e_collapse:
        ax.annotate(
            f"final: {e_collapse[-1]:.3f}",
            xy=(e_step_col[-1], e_collapse[-1]),
            xytext=(e_step_col[-1] * 0.85, e_collapse[-1] + 0.03),
            fontsize=8, color=COLORS["collapse"],
        )

    ax.set_xlabel("Step")
    ax.set_ylabel("Mean inter-query cosine similarity")
    ax.set_title(
        f"Query Collapse Metric — M={M}\n"
        "(lower = more diverse queries;  1.0 = full collapse)"
    )
    ax.set_ylim([-0.05, 1.05])
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT}/query_collapse.png", dpi=150)
    plt.close()
    print("Saved query_collapse.png")

# ── 6. R vs collapse joint trajectory  (QFormer-specific) ────────────────────
if e_step_col and len(e_R) == len(e_collapse):
    fig, ax = plt.subplots(figsize=(6, 5))

    sc = ax.scatter(e_collapse, e_R,
                    c=e_step_col, cmap="viridis",
                    s=60, zorder=3)
    # Connect points in order
    ax.plot(e_collapse, e_R, color="lightgrey", linewidth=0.8, zorder=2)

    # Mark first and last
    ax.scatter([e_collapse[0]],  [e_R[0]],  marker="^", s=100, color="green",
               zorder=4, label="start")
    ax.scatter([e_collapse[-1]], [e_R[-1]], marker="*", s=130, color="red",
               zorder=4, label="end")

    ax.axvline(0.5, color="red",  linestyle="--", linewidth=0.8, label="collapse alert (0.5)")
    ax.axhline(1.3, color="red",  linestyle=":",  linewidth=0.8, label="R=1.3 limit")

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Training step")
    ax.set_xlabel("Query collapse (inter-query cosine similarity)")
    ax.set_ylabel("Forgetting ratio R")
    ax.set_title(f"Collapse vs Forgetting Trajectory (M={M})")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{OUT}/collapse_vs_R.png", dpi=150)
    plt.close()
    print("Saved collapse_vs_R.png")

# ── 7. Modality gap across phases ────────────────────────────────────────────
phases = ["phase0", "phase1", "phase2", "phase3"]
labels = ["Phase 0\n(untrained)", "Phase 1\n(QFormer init)",
          "Phase 2\n(SFT+replay)", "Phase 3\n(VQA only)"]

mg_vals = [hist.get(p, {}).get("summary", {}).get("MG",            float("nan")) for p in phases]
wv_vals = [hist.get(p, {}).get("summary", {}).get("within_visual",  float("nan")) for p in phases]
cm_vals = [hist.get(p, {}).get("summary", {}).get("cross_matched",  float("nan")) for p in phases]

valid_mg = [v for v in mg_vals if not math.isnan(v)]
if valid_mg:
    x = list(range(len(phases)))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([i - w for i in x], mg_vals, w, label="MG (overall)",  color="mediumpurple")
    ax.bar([i      for i in x], wv_vals, w, label="Within-visual", color=COLORS["vqa"])
    ax.bar([i + w  for i in x], cm_vals, w, label="Cross-matched", color=COLORS["lm"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Modality Gap / Cosine Similarity")
    ax.set_title(f"Modality Gap Across Phases — Part E QFormer (M={M})")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT}/modality_gap.png", dpi=150)
    plt.close()
    print("Saved modality_gap.png")

# ── 8. VQA accuracy per template and class ───────────────────────────────────
fe        = hist.get("final_eval", {}).get("summary", {})
per_tmpl  = fe.get("per_template", {})
per_class = fe.get("per_class", {})
overall   = fe.get("vqa_overall", None)

if per_tmpl or per_class:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    if per_tmpl:
        names = list(per_tmpl.keys())
        vals  = [per_tmpl[k] * 100 for k in names]
        bars  = axes[0].barh(names, vals, color=COLORS["vqa"])
        axes[0].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
        if overall:
            axes[0].axvline(overall * 100, color="red", linestyle="--",
                            label=f"Overall {overall*100:.1f}%")
        axes[0].set_xlabel("Accuracy (%)")
        axes[0].set_title(f"VQA Accuracy per Template (M={M})")
        axes[0].set_xlim([0, 110])
        axes[0].legend()

    if per_class:
        names = list(per_class.keys())
        vals  = [per_class[k] * 100 for k in names]
        bars  = axes[1].barh(names, vals, color=COLORS["lm"])
        axes[1].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
        if overall:
            axes[1].axvline(overall * 100, color="red", linestyle="--",
                            label=f"Overall {overall*100:.1f}%")
        axes[1].set_xlabel("Accuracy (%)")
        axes[1].set_title(f"VQA Accuracy per Class (M={M})")
        axes[1].set_xlim([0, 110])
        axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{OUT}/vqa_accuracy.png", dpi=150)
    plt.close()
    print("Saved vqa_accuracy.png")

# ── 9. Part A vs Part E summary comparison ───────────────────────────────────
PARTA_LOG = "logs"
parta_exists = os.path.exists(f"{PARTA_LOG}/training_history.json")

if parta_exists:
    hist_a  = json.load(open(f"{PARTA_LOG}/training_history.json"))
    hp_a    = json.load(open(f"{PARTA_LOG}/hyperparams.json"))
    ppl0_a  = hp_a.get("ppl0", ppl0)

    def _get(h, phase, key):
        evals = h.get(phase, {}).get("evals", [])
        vals  = [e[key] for e in evals if key in e]
        return vals[-1] if vals else float("nan")

    def _get_summary(h, phase, key):
        return h.get(phase, {}).get("summary", {}).get(key, float("nan"))

    metrics = {
        "VQA acc (%)":    [_get_summary(hist_a, "final_eval", "vqa_overall") * 100,
                           _get_summary(hist,   "final_eval", "vqa_overall") * 100],
        "R (Phase 2)":    [_get(hist_a, "phase2", "R"),
                           _get(hist,   "phase2", "R")],
        "MG (Phase 2)":   [_get_summary(hist_a, "phase2", "MG"),
                           _get_summary(hist,   "phase2", "MG")],
        "Cross-matched":  [_get_summary(hist_a, "phase2", "cross_matched"),
                           _get_summary(hist,   "phase2", "cross_matched")],
    }

    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 5))
    bar_colors = ["steelblue", "darkorchid"]
    bar_labels = ["Part A\n(MLP, 49 tok)", f"Part E\n(QFormer, M={M})"]

    for ax, (metric_name, vals) in zip(axes, metrics.items()):
        safe_vals = [v if not math.isnan(v) else 0 for v in vals]
        bars = ax.bar(bar_labels, safe_vals, color=bar_colors, width=0.5)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set_title(metric_name)
        ax.set_ylabel(metric_name)

        # Reference lines
        if "R" in metric_name:
            ax.axhline(1.3, color="red", linestyle="--", linewidth=0.8, label="limit 1.3")
            ax.legend(fontsize=7)
        if "VQA" in metric_name:
            ax.set_ylim([0, 110])

    fig.suptitle("Part A (MLP connector) vs Part E (QFormer) — Phase 2 Summary",
                 fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(f"{OUT}/parta_vs_parte.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved parta_vs_parte.png")
else:
    print("logs/training_history.json not found — skipping Part A vs E comparison.")

print(f"\nAll Part E plots saved to {OUT}/")

"""
Part D Visualizations — Contrastive Cross-Modal Alignment
Reads: logs_d/, logs/ (Part A baseline for comparison)
Saves: viz_part_d/
"""
import json, os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

OUT = "viz_part_d"
os.makedirs(OUT, exist_ok=True)


def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


hist_d = load("logs_d/training_history.json")
hist_a = load("logs/training_history.json")       # Part A baseline for comparison
hp_d   = load("logs_d/hyperparams.json")

if not hist_d:
    print("logs_d/training_history.json not found — run Part D first.")
    exit(0)

lam_nce = hp_d.get("lam_nce", "?")
nce_t   = hp_d.get("nce_temperature", "?")

# ── 1. Phase 2 training losses — VQA, LM replay, NCE ─────────────────────────
p2d = hist_d.get("phase2_d", {})
steps  = [s["step"]      for s in p2d.get("steps", [])]
vqa_l  = [s["vqa_loss"]  for s in p2d.get("steps", [])]
lm_l   = [s["lm_loss"]   for s in p2d.get("steps", [])]
nce_l  = [s["nce_loss"]  for s in p2d.get("steps", [])]

if steps:
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, vals, label, color in zip(
        axes,
        [vqa_l, lm_l, nce_l],
        ["VQA Loss", "LM Replay Loss", "InfoNCE Loss"],
        ["steelblue", "darkorange", "seagreen"],
    ):
        ax.plot(steps, vals, color=color, linewidth=0.6, alpha=0.8)
        ax.set_ylabel(label)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
    axes[-1].set_xlabel("Step")
    plt.suptitle(f"Part D Phase 2 — SFT + Replay + InfoNCE "
                 f"(λ_nce={lam_nce}, τ={nce_t})")
    plt.tight_layout()
    plt.savefig(f"{OUT}/phase2_losses.png", dpi=150); plt.close()
    print("Saved phase2_losses.png")

# ── 2. Forgetting ratio R — Part D vs Part A ──────────────────────────────────
def get_evals(h, phase):
    return h.get(phase, {}).get("evals", [])

evals_d = get_evals(hist_d, "phase2_d")
evals_a = get_evals(hist_a, "phase2")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for evals, label, color, marker in [
    (evals_d, "Part D (+ InfoNCE)", "seagreen",  "o"),
    (evals_a, "Part A baseline",    "steelblue", "s"),
]:
    e_step = [e["step"] for e in evals]
    e_R    = [e["R"]    for e in evals]
    e_ppl  = [e["ppl"]  for e in evals]
    if e_step:
        axes[0].plot(e_step, e_R,   marker=marker, color=color, label=label)
        axes[1].plot(e_step, e_ppl, marker=marker, color=color, label=label)

axes[0].axhline(1.3, color="red", linestyle="--", linewidth=0.8, label="R=1.3 limit")
axes[0].set_xlabel("Step"); axes[0].set_ylabel("R = PPL / PPL₀")
axes[0].set_title("Forgetting Ratio R — Part D vs Part A"); axes[0].legend()

axes[1].set_xlabel("Step"); axes[1].set_ylabel("PPL")
axes[1].set_title("Perplexity During Phase 2"); axes[1].legend()

plt.tight_layout()
plt.savefig(f"{OUT}/R_ppl_comparison.png", dpi=150); plt.close()
print("Saved R_ppl_comparison.png")

# ── 3. Modality gap comparison — the key metric for Part D ────────────────────
phases     = ["phase0", "phase1", "phase2", "phase3"]
phase_labels = ["Phase 0\n(before)", "Phase 1\n(connector)", "Phase 2\n(SFT+NCE)", "Phase 3\n(VQA)"]

def mg_val(h, phase, key="MG"):
    return h.get(phase, {}).get("summary", {}).get(key, float("nan"))

def mg_val_d(h, phase, key="MG"):
    # Phase 2 is stored as phase2_d in Part D
    actual = "phase2_d" if phase == "phase2" else phase
    return h.get(actual, {}).get("summary", {}).get(key, float("nan"))

metrics = {
    "MG (overall)":    ("MG",             "mediumpurple"),
    "cross_matched":   ("cross_matched",  "seagreen"),
    "within_visual":   ("within_visual",  "steelblue"),
}

x = np.arange(len(phases))
w = 0.35

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, (metric_label, (key, color)) in zip(axes, metrics.items()):
    vals_a = [mg_val(hist_a, p, key)   for p in phases]
    vals_d = [mg_val_d(hist_d, p, key) for p in phases]

    ax.plot(x, vals_a, marker="s", color="steelblue",  linewidth=1.2, label="Part A baseline")
    ax.plot(x, vals_d, marker="o", color=color,        linewidth=1.2, label="Part D (+ InfoNCE)")
    ax.set_xticks(x); ax.set_xticklabels(phase_labels, fontsize=8)
    ax.set_ylabel(metric_label); ax.set_title(metric_label); ax.legend(fontsize=8)

    if key == "cross_matched":
        ax.axhline(0, color="grey", linestyle=":", linewidth=0.8)

plt.suptitle("Part D vs Part A — Modality Gap Metrics Across Phases\n"
             "cross_matched should increase with InfoNCE alignment", fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUT}/modality_gap_comparison.png", dpi=150); plt.close()
print("Saved modality_gap_comparison.png")

# ── 4. cross_matched focus — before/after InfoNCE ─────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
cm_a = [mg_val(hist_a,   p, "cross_matched") for p in phases]
cm_d = [mg_val_d(hist_d, p, "cross_matched") for p in phases]

ax.bar(x - 0.2, cm_a, 0.35, color="steelblue",  label="Part A (no contrastive)")
ax.bar(x + 0.2, cm_d, 0.35, color="seagreen",   label="Part D (+ InfoNCE)")
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(x); ax.set_xticklabels(phase_labels, fontsize=9)
ax.set_ylabel("cross_matched cosine similarity")
ax.set_title("Cross-Modal Alignment (cross_matched)\n"
             "Positive = visual tokens align with their paired questions")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/cross_matched_comparison.png", dpi=150); plt.close()
print("Saved cross_matched_comparison.png")

# ── 5. VQA accuracy comparison — Part A vs Part D ─────────────────────────────
fe_a = hist_a.get("final_eval", {}).get("summary", {})
fe_d = hist_d.get("final_eval", {}).get("summary", {})

oa = fe_a.get("vqa_overall", None)
od = fe_d.get("vqa_overall", None)

if oa or od:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax_idx, (fe, label, color) in enumerate([
        (fe_a, "Part A baseline",   "steelblue"),
        (fe_d, "Part D (+ InfoNCE)","seagreen"),
    ]):
        per_tmpl = fe.get("per_template", {})
        overall  = fe.get("vqa_overall", None)
        if per_tmpl:
            names = list(per_tmpl.keys())
            vals  = [per_tmpl[k] * 100 for k in names]
            axes[ax_idx].barh(names, vals, color=color)
            if overall:
                axes[ax_idx].axvline(overall * 100, color="red", linestyle="--",
                                     label=f"Overall {overall*100:.1f}%")
            axes[ax_idx].set_xlabel("Accuracy (%)"); axes[ax_idx].set_title(label)
            axes[ax_idx].legend()

    plt.suptitle("VQA Accuracy — Part A vs Part D")
    plt.tight_layout()
    plt.savefig(f"{OUT}/vqa_accuracy_comparison.png", dpi=150); plt.close()
    print("Saved vqa_accuracy_comparison.png")

# ── 6. NCE loss curve alone (shows alignment converging) ──────────────────────
if nce_l and steps:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, nce_l, color="seagreen", linewidth=0.7, alpha=0.8)
    ax.set_xlabel("Step"); ax.set_ylabel("InfoNCE Loss")
    ax.set_title(f"InfoNCE Cross-Modal Alignment Loss (λ_nce={lam_nce}, τ={nce_t})\n"
                 "Decreasing → visual and text embeddings becoming more aligned")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
    plt.tight_layout()
    plt.savefig(f"{OUT}/nce_loss.png", dpi=150); plt.close()
    print("Saved nce_loss.png")

print(f"\nAll Part D plots saved to {OUT}/")

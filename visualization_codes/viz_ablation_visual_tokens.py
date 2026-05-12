"""
Visualization: A-C6 Ablation 2 — CLS vs Patches vs Mean-pooled
Reads: logs_abl_vistok/training_history.json
Saves: viz_abl_vistok/
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt

OUT = "viz_abl_vistok"
os.makedirs(OUT, exist_ok=True)

def load(p): return json.load(open(p)) if os.path.exists(p) else {}

hist = load("logs_abl_vistok/training_history.json")
hp   = load("logs_abl_vistok/hyperparams.json")

if not hist:
    print("logs_abl_vistok/training_history.json not found — run ablation first.")
    exit(0)

MODES   = ["patches", "cls", "mean"]
COLORS  = {"patches": "steelblue", "cls": "darkorange", "mean": "seagreen"}
LABELS  = {"patches": "Patches (49 tok, 768-d)\n[baseline]",
           "cls":     "CLS (1 tok, 768-d)",
           "mean":    "Mean-pooled (1 tok, 768-d)"}

# ── Pull per-mode summaries ───────────────────────────────────────────────────
rows = []
for mode in MODES:
    s = hist.get(f"mode_{mode}", {}).get("summary", {})
    rows.append({
        "mode":    mode,
        "n_vis":   s.get("n_visual_tokens", "?"),
        "vqa_acc": s.get("vqa_acc", float("nan")),
        "R":       s.get("R",       float("nan")),
        "ppl":     s.get("ppl",     float("nan")),
    })

# ── 1. VQA accuracy comparison ────────────────────────────────────────────────
x      = np.arange(len(MODES))
vqa    = [r["vqa_acc"] * 100 for r in rows]
R_vals = [r["R"]             for r in rows]
ppl    = [r["ppl"]           for r in rows]
colors = [COLORS[r["mode"]]  for r in rows]
xlbls  = [LABELS[r["mode"]]  for r in rows]

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

# VQA accuracy
bars = axes[0].bar(x, vqa, color=colors, width=0.5)
axes[0].bar_label(bars, fmt="%.1f%%", padding=2)
axes[0].set_xticks(x); axes[0].set_xticklabels(xlbls, fontsize=7)
axes[0].set_ylabel("VQA Accuracy (%)"); axes[0].set_title("VQA Accuracy per Token Mode")
axes[0].set_ylim(0, 110)

# Forgetting ratio R
bars = axes[1].bar(x, R_vals, color=colors, width=0.5)
axes[1].bar_label(bars, fmt="%.3f", padding=2)
axes[1].axhline(1.3, color="red", linestyle="--", linewidth=0.8, label="R=1.3 limit")
axes[1].set_xticks(x); axes[1].set_xticklabels(xlbls, fontsize=7)
axes[1].set_ylabel("Forgetting Ratio R"); axes[1].set_title("Forgetting Ratio R per Token Mode")
axes[1].legend(fontsize=8)

# PPL
bars = axes[2].bar(x, ppl, color=colors, width=0.5)
axes[2].bar_label(bars, fmt="%.2f", padding=2)
ppl0 = hp.get("ppl0")
if ppl0:
    axes[2].axhline(ppl0, color="grey", linestyle="--", linewidth=0.8,
                    label=f"PPL₀={ppl0:.2f}")
axes[2].set_xticks(x); axes[2].set_xticklabels(xlbls, fontsize=7)
axes[2].set_ylabel("PPL"); axes[2].set_title("Perplexity per Token Mode")
axes[2].legend(fontsize=8)

plt.suptitle("A-C6 Ablation 2: CLS vs Patches vs Mean-pooled Visual Tokens", fontsize=10)
plt.tight_layout()
plt.savefig(f"{OUT}/vistok_comparison.png", dpi=150); plt.close()
print("Saved vistok_comparison.png")

# ── 2. Number of visual tokens vs VQA accuracy (scatter) ─────────────────────
n_vis_vals = [r["n_vis"] if isinstance(r["n_vis"], int) else 0 for r in rows]

if any(n_vis_vals):
    fig, ax = plt.subplots(figsize=(7, 5))
    for r, nv, color in zip(rows, n_vis_vals, colors):
        ax.scatter(nv, r["vqa_acc"] * 100, s=200, color=color,
                   label=LABELS[r["mode"]], zorder=3)
        ax.annotate(f"{r['vqa_acc']*100:.1f}%",
                    (nv, r["vqa_acc"] * 100),
                    textcoords="offset points", xytext=(8, 4), fontsize=9)
    ax.set_xlabel("Number of Visual Tokens")
    ax.set_ylabel("VQA Accuracy (%)")
    ax.set_title("VQA Accuracy vs Number of Visual Tokens\n"
                 "More tokens ≠ necessarily better — quality of representation matters")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/vistok_scatter.png", dpi=150); plt.close()
    print("Saved vistok_scatter.png")

# ── 3. Summary table as figure ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 3))
ax.axis("off")
col_labels = ["Mode", "N tokens", "VQA acc (%)", "R", "PPL"]
table_data = [
    [r["mode"],
     str(r["n_vis"]),
     f"{r['vqa_acc']*100:.2f}",
     f"{r['R']:.4f}",
     f"{r['ppl']:.3f}"]
    for r in rows
]
tbl = ax.table(cellText=table_data, colLabels=col_labels,
               cellLoc="center", loc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(11)
tbl.scale(1.2, 2.0)

# Highlight header
for j in range(len(col_labels)):
    tbl[(0, j)].set_facecolor("#2c3e50"); tbl[(0, j)].set_text_props(color="white")

# Highlight best VQA row
best_idx = int(np.nanargmax([r["vqa_acc"] for r in rows])) + 1
for j in range(len(col_labels)):
    tbl[(best_idx, j)].set_facecolor("#d5f5e3")

plt.title("A-C6 Ablation 2 Results — CLS vs Patches vs Mean-pooled",
          fontsize=12, pad=15)
plt.tight_layout()
plt.savefig(f"{OUT}/vistok_table.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved vistok_table.png")

print(f"\nAll plots saved to {OUT}/")

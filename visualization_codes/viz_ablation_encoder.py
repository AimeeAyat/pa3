"""
Visualization: A-C6 Ablation 4 — CLIP vs DINOv2
Reads: logs_abl_encoder/training_history.json
Saves: viz_abl_encoder/
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt

OUT = "viz_abl_encoder"
os.makedirs(OUT, exist_ok=True)

def load(p): return json.load(open(p)) if os.path.exists(p) else {}

hist = load("logs_abl_encoder/training_history.json")
hp   = load("logs_abl_encoder/hyperparams.json")

if not hist:
    print("logs_abl_encoder/training_history.json not found — run ablation first.")
    exit(0)

ENCODERS = ["clip", "dinov2"]
COLORS   = {"clip": "steelblue", "dinov2": "darkorange"}
LABELS   = {"clip":   "CLIP\n(49 patches, 768-d)",
            "dinov2": "DINOv2-small\n(256 patches, 384-d)"}

# ── Pull per-encoder summaries ────────────────────────────────────────────────
rows = []
for enc in ENCODERS:
    s = hist.get(f"encoder_{enc}", {}).get("summary", {})
    rows.append({
        "encoder": enc,
        "d_v":     s.get("d_v",     "?"),
        "n_vis":   s.get("n_vis",   "?"),
        "vqa_acc": s.get("vqa_acc", float("nan")),
        "R":       s.get("R",       float("nan")),
        "ppl":     s.get("ppl",     float("nan")),
    })

x      = np.arange(len(ENCODERS))
colors = [COLORS[r["encoder"]] for r in rows]
xlbls  = [LABELS[r["encoder"]] for r in rows]

# ── 1. Main comparison bar charts ────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 5))

vqa    = [r["vqa_acc"] * 100 for r in rows]
R_vals = [r["R"]             for r in rows]
ppl    = [r["ppl"]           for r in rows]

bars = axes[0].bar(x, vqa, color=colors, width=0.45)
axes[0].bar_label(bars, fmt="%.1f%%", padding=2)
axes[0].set_xticks(x); axes[0].set_xticklabels(xlbls, fontsize=8)
axes[0].set_ylabel("VQA Accuracy (%)"); axes[0].set_title("VQA Accuracy")
axes[0].set_ylim(0, 110)

bars = axes[1].bar(x, R_vals, color=colors, width=0.45)
axes[1].bar_label(bars, fmt="%.3f", padding=2)
axes[1].axhline(1.3, color="red", linestyle="--", linewidth=0.8, label="R=1.3 limit")
axes[1].set_xticks(x); axes[1].set_xticklabels(xlbls, fontsize=8)
axes[1].set_ylabel("Forgetting Ratio R"); axes[1].set_title("Forgetting Ratio R")
axes[1].legend(fontsize=8)

bars = axes[2].bar(x, ppl, color=colors, width=0.45)
axes[2].bar_label(bars, fmt="%.2f", padding=2)
ppl0 = hp.get("ppl0")
if ppl0:
    axes[2].axhline(ppl0, color="grey", linestyle="--", linewidth=0.8,
                    label=f"PPL₀={ppl0:.2f}")
axes[2].set_xticks(x); axes[2].set_xticklabels(xlbls, fontsize=8)
axes[2].set_ylabel("PPL"); axes[2].set_title("Perplexity After Phase 2")
axes[2].legend(fontsize=8)

plt.suptitle("A-C6 Ablation 4: CLIP vs DINOv2 Encoder", fontsize=10)
plt.tight_layout()
plt.savefig(f"{OUT}/encoder_comparison.png", dpi=150); plt.close()
print("Saved encoder_comparison.png")

# ── 2. Architecture properties comparison (radar-style table) ─────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: token count vs accuracy scatter
n_vis  = [r["n_vis"] if isinstance(r["n_vis"], int) else 0 for r in rows]
for r, nv, color in zip(rows, n_vis, colors):
    axes[0].scatter(nv, r["vqa_acc"] * 100, s=300, color=color,
                    label=LABELS[r["encoder"]], zorder=3)
    axes[0].annotate(f"{r['vqa_acc']*100:.1f}%",
                     (nv, r["vqa_acc"] * 100),
                     textcoords="offset points", xytext=(10, 4), fontsize=10)
axes[0].set_xlabel("Number of Visual Tokens (patch count)")
axes[0].set_ylabel("VQA Accuracy (%)")
axes[0].set_title("Token Count vs VQA Accuracy")
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

# Right: feature dim vs accuracy
d_v_vals = [r["d_v"] if isinstance(r["d_v"], int) else 0 for r in rows]
for r, dv, color in zip(rows, d_v_vals, colors):
    axes[1].scatter(dv, r["vqa_acc"] * 100, s=300, color=color,
                    label=LABELS[r["encoder"]], zorder=3)
    axes[1].annotate(f"{r['vqa_acc']*100:.1f}%",
                     (dv, r["vqa_acc"] * 100),
                     textcoords="offset points", xytext=(10, 4), fontsize=10)
axes[1].set_xlabel("Visual Feature Dimension d_v")
axes[1].set_ylabel("VQA Accuracy (%)")
axes[1].set_title("Feature Dim vs VQA Accuracy")
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

plt.suptitle("CLIP vs DINOv2: Architecture Properties vs Performance", fontsize=10)
plt.tight_layout()
plt.savefig(f"{OUT}/encoder_scatter.png", dpi=150); plt.close()
print("Saved encoder_scatter.png")

# ── 3. Summary table ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 3))
ax.axis("off")
col_labels = ["Encoder", "Model ID", "d_v", "N patches", "VQA acc (%)", "R", "PPL"]
model_ids  = {"clip": "clip-vit-base-patch32", "dinov2": "facebook/dinov2-small"}
table_data = [
    [r["encoder"],
     model_ids[r["encoder"]],
     str(r["d_v"]),
     str(r["n_vis"]),
     f"{r['vqa_acc']*100:.2f}",
     f"{r['R']:.4f}",
     f"{r['ppl']:.3f}"]
    for r in rows
]
tbl = ax.table(cellText=table_data, colLabels=col_labels,
               cellLoc="center", loc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(10)
tbl.scale(1.2, 2.2)
for j in range(len(col_labels)):
    tbl[(0, j)].set_facecolor("#2c3e50"); tbl[(0, j)].set_text_props(color="white")

best_idx = int(np.nanargmax([r["vqa_acc"] for r in rows])) + 1
for j in range(len(col_labels)):
    tbl[(best_idx, j)].set_facecolor("#d5f5e3")

plt.title("A-C6 Ablation 4 Results — CLIP vs DINOv2", fontsize=12, pad=15)
plt.tight_layout()
plt.savefig(f"{OUT}/encoder_table.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved encoder_table.png")

print(f"\nAll plots saved to {OUT}/")

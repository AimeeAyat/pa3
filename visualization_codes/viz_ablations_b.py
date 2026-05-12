"""
Part B Ablation Visualizations
Reads: logs_b_ablation_lm/, logs_b_ablation_vqvae/, logs_b_break_protection/
Saves: viz_ablations_b/
"""
import json, os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

OUT = "viz_ablations_b"
os.makedirs(OUT, exist_ok=True)


def load(log_dir, fname="training_history.json"):
    p = f"{log_dir}/{fname}"
    return json.load(open(p)) if os.path.exists(p) else {}


lm_hist   = load("logs_b_ablation_lm")
vq_hist   = load("logs_b_ablation_vqvae")
bp_hist   = load("logs_b_break_protection")

# ── 1. λ/γ LM ablation — VQA accuracy & R comparison ─────────────────────────
CONFIGS = [
    ("no_replay", "No replay\nλ=0.00 γ=0.00", "steelblue"),
    ("weak",      "Weak\nλ=0.05 γ=0.05",      "darkorange"),
    ("baseline",  "Baseline\nλ=0.20 γ=0.50",  "seagreen"),
    ("strong",    "Strong\nλ=0.50 γ=0.50",    "mediumpurple"),
]

cfg_vqa = []
cfg_R   = []
cfg_labels = []
cfg_colors = []

for tag, label, color in CONFIGS:
    s = lm_hist.get(f"abl_{tag}", {}).get("summary", {})
    cfg_vqa.append(s.get("vqa_acc", float("nan")) * 100)
    cfg_R.append(s.get("R", float("nan")))
    cfg_labels.append(label)
    cfg_colors.append(color)

x = np.arange(len(CONFIGS))
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

bars = axes[0].bar(x, cfg_vqa, color=cfg_colors, width=0.5)
axes[0].bar_label(bars, fmt="%.1f%%", padding=2)
axes[0].set_xticks(x); axes[0].set_xticklabels(cfg_labels, fontsize=8)
axes[0].set_ylabel("VQA Accuracy (%)"); axes[0].set_title("λ/γ Ablation — VQA Accuracy")

bars = axes[1].bar(x, cfg_R, color=cfg_colors, width=0.5)
axes[1].bar_label(bars, fmt="%.3f", padding=2)
axes[1].axhline(1.3, color="red", linestyle="--", linewidth=0.8, label="R=1.3 limit")
axes[1].set_xticks(x); axes[1].set_xticklabels(cfg_labels, fontsize=8)
axes[1].set_ylabel("Forgetting Ratio R"); axes[1].set_title("λ/γ Ablation — Forgetting Ratio R")
axes[1].legend()

plt.suptitle("Part B — λ/γ Mixed Training Ablation (Table 3)")
plt.tight_layout()
plt.savefig(f"{OUT}/lm_ablation_results.png", dpi=150); plt.close()
print("Saved lm_ablation_results.png")

# ── 2. λ/γ LM ablation — training loss curves per config ─────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for tag, label, color in CONFIGS:
    train = lm_hist.get(f"abl_{tag}_lm_train", {})
    steps = [s["step"]     for s in train.get("steps", [])]
    vqa_l = [s["vqa_loss"] for s in train.get("steps", [])]
    evals = train.get("evals", [])
    e_step= [e["step"] for e in evals]
    e_R   = [e["R"]    for e in evals]
    if steps:
        axes[0].plot(steps, vqa_l, color=color, linewidth=0.7, alpha=0.8, label=label.replace("\n"," "))
    if e_step:
        axes[1].plot(e_step, e_R, marker="o", color=color, label=label.replace("\n"," "))

axes[0].set_xlabel("Step"); axes[0].set_ylabel("VQA Loss")
axes[0].set_title("VQA Loss per Config"); axes[0].legend(fontsize=7)
axes[0].xaxis.set_major_locator(ticker.MaxNLocator(5))
axes[1].axhline(1.3, color="red", linestyle="--", linewidth=0.8, label="R=1.3")
axes[1].set_xlabel("Step"); axes[1].set_ylabel("R")
axes[1].set_title("Forgetting Ratio R per Config"); axes[1].legend(fontsize=7)

plt.tight_layout()
plt.savefig(f"{OUT}/lm_ablation_curves.png", dpi=150); plt.close()
print("Saved lm_ablation_curves.png")

# ── 3. VQ-VAE ablation — final metrics comparison ────────────────────────────
VQ_CONFIGS = [
    ("baseline", "Baseline\nK=256 β=0.25\nGradient", "steelblue"),
    ("a",        "A\nK=128 β=0.25\nGradient",        "darkorange"),
    ("b",        "B\nK=256 β=1.00\nGradient",        "seagreen"),
    ("c",        "C\nK=256 β=0.25\nEMA ✓",           "mediumpurple"),
]

vq_perp = []
vq_mse  = []
vq_dead = []
vq_labels = []
vq_colors = []

for tag, label, color in VQ_CONFIGS:
    s = vq_hist.get(f"vqvae_{tag}", {}).get("summary", {})
    vq_perp.append(s.get("final_perp", float("nan")))
    vq_mse.append(s.get("final_mse",  float("nan")) * 1000)  # show as ×10⁻³
    vq_dead.append(s.get("final_mse",  float("nan")))
    vq_labels.append(label)
    vq_colors.append(color)

# Read dead codes from checks
vq_dead_counts = {}
for ch in load("logs_b_ablation_vqvae", "checks.json"):
    if ch["name"].endswith("_dead"):
        tag = ch["name"].replace("vqvae_", "").replace("_dead", "")
        vq_dead_counts[tag] = ch["value"]

x = np.arange(len(VQ_CONFIGS))
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Perplexity
bars = axes[0].bar(x, vq_perp, color=vq_colors, width=0.5)
axes[0].bar_label(bars, fmt="%.0f", padding=2)
axes[0].axhline(200, color="red", linestyle="--", linewidth=0.8, label="Target ≥ 200")
axes[0].set_xticks(x); axes[0].set_xticklabels(vq_labels, fontsize=7)
axes[0].set_ylabel("Codebook Perplexity"); axes[0].set_title("VQ-VAE Perplexity")
axes[0].legend(fontsize=8)

# MSE
bars = axes[1].bar(x, vq_mse, color=vq_colors, width=0.5)
axes[1].bar_label(bars, fmt="%.2f", padding=2)
axes[1].axhline(10, color="red", linestyle="--", linewidth=0.8, label="Target ≤ 0.01 (=10×10⁻³)")
axes[1].set_xticks(x); axes[1].set_xticklabels(vq_labels, fontsize=7)
axes[1].set_ylabel("Recon MSE (×10⁻³)"); axes[1].set_title("Reconstruction MSE")
axes[1].legend(fontsize=8)

# Dead codes
dead_vals = [vq_dead_counts.get(t, float("nan")) for t, _, _ in VQ_CONFIGS]
bars = axes[2].bar(x, dead_vals, color=vq_colors, width=0.5)
axes[2].bar_label(bars, fmt="%.0f", padding=2)
axes[2].axhline(0, color="red", linestyle="--", linewidth=0.8, label="Target = 0")
axes[2].set_xticks(x); axes[2].set_xticklabels(vq_labels, fontsize=7)
axes[2].set_ylabel("Dead Codes"); axes[2].set_title("Dead Codes")
axes[2].legend(fontsize=8)

plt.suptitle("Part B — VQ-VAE Ablation (Table 2): EMA vs Gradient Codebook Updates")
plt.tight_layout()
plt.savefig(f"{OUT}/vqvae_ablation_results.png", dpi=150); plt.close()
print("Saved vqvae_ablation_results.png")

# ── 4. VQ-VAE ablation — perplexity training curves ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for tag, label, color in VQ_CONFIGS:
    evals = vq_hist.get(f"vqvae_{tag}_vqvae", {}).get("evals", [])
    epochs = [e["step"]        for e in evals]
    perp   = [e["perplexity"]  for e in evals]
    mse    = [e["recon_mse"]   for e in evals]
    if epochs:
        axes[0].plot(epochs, perp, color=color, linewidth=1.0, label=label.replace("\n"," "))
        axes[1].plot(epochs, mse,  color=color, linewidth=1.0, label=label.replace("\n"," "))

axes[0].axhline(200, color="red", linestyle="--", linewidth=0.8, label="Target ≥ 200")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Codebook Perplexity")
axes[0].set_title("Codebook Perplexity over Training"); axes[0].legend(fontsize=7)

axes[1].axhline(0.01, color="red", linestyle="--", linewidth=0.8, label="Target ≤ 0.01")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Recon MSE")
axes[1].set_title("Reconstruction MSE over Training"); axes[1].legend(fontsize=7)

plt.suptitle("VQ-VAE Ablation — Training Curves (80 epochs)")
plt.tight_layout()
plt.savefig(f"{OUT}/vqvae_ablation_curves.png", dpi=150); plt.close()
print("Saved vqvae_ablation_curves.png")

# ── 5. Break-protection test R over training ──────────────────────────────────
bp_evals = bp_hist.get("break_prot_lm_train", {}).get("evals", [])
if bp_evals:
    e_step = [e["step"] for e in bp_evals]
    e_R    = [e["R"]    for e in bp_evals]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(e_step, e_R, marker="o", color="crimson")
    ax.axhline(1.3, color="red", linestyle="--", linewidth=0.8, label="R=1.3 protection threshold")
    final_R = bp_hist.get("break_prot", {}).get("summary", {}).get("R", None)
    if final_R:
        ax.axhline(final_R, color="darkorange", linestyle=":", linewidth=0.8,
                   label=f"Final R={final_R:.4f}")
    ax.set_xlabel("Step"); ax.set_ylabel("R = PPL / PPL₀")
    ax.set_title("Break-the-Protection Test (r=64, λ=0, γ=0)\nExpected: R >> 1.3")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT}/break_protection.png", dpi=150); plt.close()
    print("Saved break_protection.png")

print(f"\nAll Part B ablation plots saved to {OUT}/")

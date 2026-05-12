"""
Part C Visualizations — Class-Conditional VQ-VAE + Improved Sampling
Reads: logs_c/, plots_c/
Saves: viz_part_c/
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

OUT = "viz_part_c"
os.makedirs(OUT, exist_ok=True)

CLASSES = ["spiral", "triangle", "circle", "cross", "checkerboard", "gradient"]
COLORS  = ["steelblue", "darkorange", "seagreen", "crimson", "mediumpurple", "saddlebrown"]


def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


hist = load("logs_c/training_history.json")
hp   = load("logs_c/hyperparams.json")

# ── 1. Per-class VQ-VAE training curves (perplexity + MSE) ───────────────────
has_vqvae = any(f"vqvae_{c}_vqvae" in hist for c in CLASSES)
if has_vqvae:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for cls_name, color in zip(CLASSES, COLORS):
        key   = f"vqvae_{cls_name}_vqvae"
        evals = hist.get(key, {}).get("evals", [])
        epochs= [e["step"]       for e in evals]
        perp  = [e["perplexity"] for e in evals]
        mse   = [e["recon_mse"]  for e in evals]
        if epochs:
            axes[0].plot(epochs, perp, color=color, linewidth=1.0, label=cls_name)
            axes[1].plot(epochs, mse,  color=color, linewidth=1.0, label=cls_name)

    axes[0].axhline(200, color="red", linestyle="--", linewidth=0.8, label="Target ≥ 200")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Codebook Perplexity")
    axes[0].set_title("Per-Class VQ-VAE — Codebook Perplexity"); axes[0].legend(fontsize=7)

    axes[1].axhline(0.01, color="red", linestyle="--", linewidth=0.8, label="Target ≤ 0.01")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Recon MSE")
    axes[1].set_title("Per-Class VQ-VAE — Reconstruction MSE"); axes[1].legend(fontsize=7)

    plt.suptitle("Part C: Per-Class VQ-VAE Training Curves (6 × 80 epochs)")
    plt.tight_layout()
    plt.savefig(f"{OUT}/class_vqvae_curves.png", dpi=150); plt.close()
    print("Saved class_vqvae_curves.png")

# ── 2. Final metrics comparison across classes ────────────────────────────────
perps, mses = [], []
for cls_name in CLASSES:
    s = hist.get(f"vqvae_class_{cls_name}", {}).get("summary", {})
    perps.append(s.get("final_perp", float("nan")))
    mses.append(s.get("final_mse",   float("nan")) * 1000)  # ×10⁻³

x = np.arange(len(CLASSES))
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

bars = axes[0].bar(x, perps, color=COLORS, width=0.6)
axes[0].bar_label(bars, fmt="%.0f", padding=2)
axes[0].axhline(200, color="red", linestyle="--", linewidth=0.8, label="Shared VQ-VAE target ≥ 200")
axes[0].set_xticks(x); axes[0].set_xticklabels(CLASSES, rotation=15)
axes[0].set_ylabel("Codebook Perplexity")
axes[0].set_title("Final Perplexity per Class VQ-VAE"); axes[0].legend(fontsize=8)

bars = axes[1].bar(x, mses, color=COLORS, width=0.6)
axes[1].bar_label(bars, fmt="%.3f", padding=2)
axes[1].axhline(10, color="red", linestyle="--", linewidth=0.8, label="0.01 (=10 ×10⁻³)")
axes[1].set_xticks(x); axes[1].set_xticklabels(CLASSES, rotation=15)
axes[1].set_ylabel("Recon MSE (×10⁻³)")
axes[1].set_title("Final Reconstruction MSE per Class VQ-VAE"); axes[1].legend(fontsize=8)

plt.suptitle("Part C: Per-Class VQ-VAE Final Metrics — Each class gets dedicated codebook")
plt.tight_layout()
plt.savefig(f"{OUT}/class_vqvae_final_metrics.png", dpi=150); plt.close()
print("Saved class_vqvae_final_metrics.png")

# ── 3. Shared vs per-class codebook comparison (key insight) ──────────────────
# Load shared VQ-VAE ablation baseline perp for comparison
shared_hist = load("logs_b/training_history.json")
shared_perp = shared_hist.get("vqvae_train", {}).get("summary", {}).get(
    "perplexity_history", [])
shared_final_perp = shared_perp[-1] if shared_perp else None

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x, perps, color=COLORS, width=0.6, label="Per-class VQ-VAE (Part C)")
if shared_final_perp:
    ax.axhline(shared_final_perp, color="black", linestyle="--", linewidth=1.2,
               label=f"Shared VQ-VAE Part B (perp={shared_final_perp:.0f})")
ax.axhline(200, color="red", linestyle=":", linewidth=0.8, label="Target ≥ 200")
ax.set_xticks(x); ax.set_xticklabels(CLASSES, rotation=15)
ax.set_ylabel("Codebook Perplexity"); ax.legend()
ax.set_title("Codebook Perplexity: Shared VQ-VAE (Part B) vs Per-Class VQ-VAEs (Part C)\n"
             "Higher perplexity per class = more uniform codebook usage = better class separation")
plt.tight_layout()
plt.savefig(f"{OUT}/shared_vs_class_vqvae.png", dpi=150); plt.close()
print("Saved shared_vs_class_vqvae.png")

# ── 4. LM image-gen fine-tuning curves (if available) ─────────────────────────
for ft_key in ("imggen_finetune", "imggen_finetune_cc"):
    if ft_key not in hist:
        continue
    ft    = hist[ft_key]
    steps = [s["step"]      for s in ft.get("steps", [])]
    loss  = [s["img_loss"]  for s in ft.get("steps", [])]
    evals = ft.get("evals", [])
    e_step= [e["step"]      for e in evals]
    e_avg = [e["avg_loss"]  for e in evals]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if steps:
        axes[0].plot(steps, loss, color="steelblue", linewidth=0.6, alpha=0.7)
        axes[0].set_xlabel("Step"); axes[0].set_ylabel("L_IMG")
        axes[0].set_title("Image-Gen Fine-Tuning Loss (per step)")
    if e_step:
        axes[1].plot(e_step, e_avg, marker="o", color="darkorange")
        axes[1].set_xlabel("Step"); axes[1].set_ylabel("Avg Loss")
        axes[1].set_title("Image-Gen Avg Loss per Epoch")

    plt.suptitle("Part C: L_IMG Dedicated Fine-Tuning")
    plt.tight_layout()
    plt.savefig(f"{OUT}/imggen_finetune_curves.png", dpi=150); plt.close()
    print("Saved imggen_finetune_curves.png")
    break

# ── 5. Generated image grids (embed the actual saved PNGs) ────────────────────
image_files = {
    "Part B (shared VQ-VAE, basic sampling)":     "plots/generated_images_T0.5.png",
    "Part C (shared VQ-VAE, CFG+top-k/p+N=8)":   "plots_c/generated_partc.png",
    "Part C (per-class VQ-VAE, class-conditional)":"plots_c/generated_partc_classconditional.png",
}

available = {k: v for k, v in image_files.items() if os.path.exists(v)}
if available:
    fig, axes = plt.subplots(1, len(available), figsize=(6 * len(available), 16))
    if len(available) == 1:
        axes = [axes]
    for ax, (title, path) in zip(axes, available.items()):
        img = mpimg.imread(path)
        ax.imshow(img)
        ax.set_title(title, fontsize=8, wrap=True)
        ax.axis("off")
    plt.suptitle("Image Generation Quality Comparison", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{OUT}/generation_comparison.png", dpi=150); plt.close()
    print("Saved generation_comparison.png")

print(f"\nAll Part C plots saved to {OUT}/")

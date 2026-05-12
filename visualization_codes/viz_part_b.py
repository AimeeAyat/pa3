"""
Part B Baseline Visualizations
Reads: logs_b/training_history.json, logs_b/hyperparams.json
Saves: viz_part_b/
"""
import json, os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

OUT = "viz_part_b"
os.makedirs(OUT, exist_ok=True)

hist = json.load(open("logs_b/training_history.json"))
hp   = json.load(open("logs_b/hyperparams.json"))
ppl0 = hp.get("ppl0", None)

# ── 1. VQ-VAE training curves ─────────────────────────────────────────────────
vq = hist.get("vqvae_train", {}).get("summary", {})
mse_h  = vq.get("recon_mse_history",  [])
perp_h = vq.get("perplexity_history", [])
dead_h = vq.get("dead_codes_history", [])

if mse_h:
    epochs = list(range(1, len(mse_h) + 1))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(epochs, mse_h, color="steelblue")
    axes[0].axhline(0.01, color="red", linestyle="--", linewidth=0.8, label="Target ≤ 0.01")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Recon MSE")
    axes[0].set_title("VQ-VAE Reconstruction MSE"); axes[0].legend()

    axes[1].plot(epochs, perp_h, color="darkorange")
    axes[1].axhline(200, color="red", linestyle="--", linewidth=0.8, label="Target ≥ 200")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Codebook Perplexity")
    axes[1].set_title("VQ-VAE Codebook Perplexity"); axes[1].legend()

    axes[2].plot(epochs, dead_h, color="crimson")
    axes[2].axhline(0, color="grey", linestyle="--", linewidth=0.8, label="Target = 0")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Dead Codes")
    axes[2].set_title("VQ-VAE Dead Codes"); axes[2].legend()

    plt.suptitle("VQ-VAE Training (80 epochs, EMA codebook)", y=1.01)
    plt.tight_layout()
    plt.savefig(f"{OUT}/vqvae_training.png", dpi=150); plt.close()
    print("Saved vqvae_training.png")

# ── 2. LM training losses ─────────────────────────────────────────────────────
lm_steps = hist.get("lm_train", {}).get("steps", [])
steps    = [s["step"]     for s in lm_steps]
vqa_l    = [s["vqa_loss"] for s in lm_steps]
img_l    = [s["img_loss"] for s in lm_steps]
lm_l     = [s["lm_loss"]  for s in lm_steps]

if steps:
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, vals, label, color in zip(
        axes,
        [vqa_l, img_l, lm_l],
        ["VQA Loss", "Image Gen Loss", "LM Replay Loss"],
        ["steelblue", "darkorange", "seagreen"]
    ):
        ax.plot(steps, vals, color=color, linewidth=0.6, alpha=0.8)
        ax.set_ylabel(label)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
    axes[-1].set_xlabel("Step")
    plt.suptitle("Part B LM Training — Mixed Objective (λ=0.2, γ=0.5)")
    plt.tight_layout()
    plt.savefig(f"{OUT}/lm_training_losses.png", dpi=150); plt.close()
    print("Saved lm_training_losses.png")

# ── 3. Forgetting ratio R ─────────────────────────────────────────────────────
evals  = hist.get("lm_train", {}).get("evals", [])
e_step = [e["step"] for e in evals]
e_R    = [e["R"]    for e in evals]
e_ppl  = [e["ppl"]  for e in evals]

if e_step:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(e_step, e_R, marker="o", color="crimson")
    axes[0].axhline(1.3, color="red", linestyle="--", linewidth=0.8, label="R=1.3 limit")
    axes[0].set_xlabel("Step"); axes[0].set_ylabel("R = PPL / PPL₀")
    axes[0].set_title("Forgetting Ratio R"); axes[0].legend()

    axes[1].plot(e_step, e_ppl, marker="s", color="steelblue")
    if ppl0:
        axes[1].axhline(ppl0, color="grey", linestyle="--", linewidth=0.8,
                        label=f"PPL₀={ppl0:.2f}")
    axes[1].set_xlabel("Step"); axes[1].set_ylabel("PPL")
    axes[1].set_title("Perplexity During LM Training"); axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{OUT}/lm_R_ppl.png", dpi=150); plt.close()
    print("Saved lm_R_ppl.png")

# ── 4. VQA accuracy breakdown ─────────────────────────────────────────────────
fe = hist.get("eval", {}).get("summary", {})
per_tmpl  = fe.get("per_template", {})
per_class = fe.get("per_class", {})
overall   = fe.get("vqa_overall", None)

if per_tmpl or per_class:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    if per_tmpl:
        names = list(per_tmpl.keys())
        vals  = [per_tmpl[k] * 100 for k in names]
        axes[0].barh(names, vals, color="steelblue")
        if overall:
            axes[0].axvline(overall * 100, color="red", linestyle="--",
                            label=f"Overall {overall*100:.1f}%")
        axes[0].set_xlabel("Accuracy (%)"); axes[0].set_title("VQA per Template")
        axes[0].legend()

    if per_class:
        names = list(per_class.keys())
        vals  = [per_class[k] * 100 for k in names]
        axes[1].barh(names, vals, color="darkorange")
        if overall:
            axes[1].axvline(overall * 100, color="red", linestyle="--",
                            label=f"Overall {overall*100:.1f}%")
        axes[1].set_xlabel("Accuracy (%)"); axes[1].set_title("VQA per Class")
        axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{OUT}/vqa_accuracy.png", dpi=150); plt.close()
    print("Saved vqa_accuracy.png")

print(f"\nAll Part B plots saved to {OUT}/")

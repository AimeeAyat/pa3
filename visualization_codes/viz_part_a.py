"""
Part A Baseline Visualizations
Reads: logs/training_history.json, logs/hyperparams.json
Saves: viz_part_a/
"""
import json, os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

OUT = "viz_part_a"
os.makedirs(OUT, exist_ok=True)

hist = json.load(open("logs/training_history.json"))
hp   = json.load(open("logs/hyperparams.json"))
ppl0 = hp.get("ppl0", None)

COLORS = {"vqa": "steelblue", "lm": "darkorange", "phase3": "seagreen",
          "R": "crimson", "MG": "mediumpurple"}

# ── 1. Phase 1 training loss ──────────────────────────────────────────────────
steps = [s["step"] for s in hist["phase1"]["steps"]]
loss  = [s["loss"] for s in hist["phase1"]["steps"]]

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(steps, loss, color="steelblue", linewidth=0.8, alpha=0.8)
ax.set_xlabel("Step"); ax.set_ylabel("Caption Loss")
ax.set_title("Phase 1 — Connector Initialisation Loss")
ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
plt.tight_layout()
plt.savefig(f"{OUT}/phase1_loss.png", dpi=150); plt.close()
print("Saved phase1_loss.png")

# ── 2. Phase 2 VQA + LM loss ─────────────────────────────────────────────────
p2     = hist["phase2"]["steps"]
steps2 = [s["step"]     for s in p2]
vqa_l  = [s["vqa_loss"] for s in p2]
lm_l   = [s["lm_loss"]  for s in p2]

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
axes[0].plot(steps2, vqa_l, color=COLORS["vqa"], linewidth=0.7, alpha=0.8)
axes[0].set_ylabel("VQA Loss"); axes[0].set_title("Phase 2 — SFT + Replay")
axes[1].plot(steps2, lm_l, color=COLORS["lm"], linewidth=0.7, alpha=0.8)
axes[1].set_ylabel("LM Replay Loss"); axes[1].set_xlabel("Step")
for ax in axes:
    ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
plt.tight_layout()
plt.savefig(f"{OUT}/phase2_losses.png", dpi=150); plt.close()
print("Saved phase2_losses.png")

# ── 3. Phase 3 VQA loss ───────────────────────────────────────────────────────
p3_steps = [s["step"]     for s in hist.get("phase3", {}).get("steps", [])]
p3_loss  = [s["vqa_loss"] for s in hist.get("phase3", {}).get("steps", [])]

if p3_steps:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(p3_steps, p3_loss, color=COLORS["phase3"], linewidth=0.8, alpha=0.8)
    ax.set_xlabel("Step"); ax.set_ylabel("VQA Loss")
    ax.set_title("Phase 3 — VQA Alignment (no replay)")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
    plt.tight_layout()
    plt.savefig(f"{OUT}/phase3_loss.png", dpi=150); plt.close()
    print("Saved phase3_loss.png")

# ── 4. Forgetting ratio R (phase 2 evals) ────────────────────────────────────
evals  = hist["phase2"]["evals"]
e_step = [e["step"] for e in evals]
e_R    = [e["R"]    for e in evals]
e_ppl  = [e["ppl"]  for e in evals]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(e_step, e_R, marker="o", color=COLORS["R"])
axes[0].axhline(1.3, color="red", linestyle="--", linewidth=0.8, label="R=1.3 limit")
axes[0].set_xlabel("Step"); axes[0].set_ylabel("R = PPL / PPL₀")
axes[0].set_title("Forgetting Ratio R (Phase 2)"); axes[0].legend()

axes[1].plot(e_step, e_ppl, marker="s", color="steelblue")
if ppl0:
    axes[1].axhline(ppl0, color="grey", linestyle="--", linewidth=0.8, label=f"PPL₀={ppl0:.2f}")
axes[1].set_xlabel("Step"); axes[1].set_ylabel("PPL")
axes[1].set_title("Perplexity During Phase 2"); axes[1].legend()

plt.tight_layout()
plt.savefig(f"{OUT}/phase2_R_ppl.png", dpi=150); plt.close()
print("Saved phase2_R_ppl.png")

# ── 5. Modality gap across phases ─────────────────────────────────────────────
phases = ["phase0", "phase1", "phase2", "phase3"]
labels = ["Phase 0\n(before)", "Phase 1\n(connector)", "Phase 2\n(SFT)", "Phase 3\n(VQA)"]
mg_vals = [hist.get(p, {}).get("summary", {}).get("MG", float("nan")) for p in phases]
wv_vals = [hist.get(p, {}).get("summary", {}).get("within_visual", float("nan")) for p in phases]
cm_vals = [hist.get(p, {}).get("summary", {}).get("cross_matched", float("nan")) for p in phases]

x = range(len(phases))
fig, ax = plt.subplots(figsize=(9, 5))
w = 0.25
ax.bar([i - w for i in x], mg_vals, w, label="MG (overall)",     color="mediumpurple")
ax.bar([i     for i in x], wv_vals, w, label="Within-visual",    color="steelblue")
ax.bar([i + w for i in x], cm_vals, w, label="Cross-matched",    color="darkorange")
ax.set_xticks(list(x)); ax.set_xticklabels(labels)
ax.set_ylabel("Modality Gap"); ax.set_title("Modality Gap Across Training Phases")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/modality_gap.png", dpi=150); plt.close()
print("Saved modality_gap.png")

# ── 6. VQA accuracy breakdown ─────────────────────────────────────────────────
fe = hist.get("final_eval", {}).get("summary", {})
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
        axes[0].set_xlabel("Accuracy (%)"); axes[0].set_title("VQA Accuracy per Template")
        axes[0].legend()

    if per_class:
        names = list(per_class.keys())
        vals  = [per_class[k] * 100 for k in names]
        axes[1].barh(names, vals, color="darkorange")
        if overall:
            axes[1].axvline(overall * 100, color="red", linestyle="--",
                            label=f"Overall {overall*100:.1f}%")
        axes[1].set_xlabel("Accuracy (%)"); axes[1].set_title("VQA Accuracy per Class")
        axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{OUT}/vqa_accuracy.png", dpi=150); plt.close()
    print("Saved vqa_accuracy.png")

print(f"\nAll Part A plots saved to {OUT}/")

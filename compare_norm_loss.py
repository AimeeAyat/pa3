"""
Compare baseline vs --norm_loss Part A runs.
Run: python compare_norm_loss.py
"""
import json
import matplotlib.pyplot as plt


def load(log_dir):
    with open(f"{log_dir}/training_history.json") as f:
        return json.load(f)

def load_hp(log_dir):
    with open(f"{log_dir}/hyperparams.json") as f:
        return json.load(f)


baseline = load("logs_baseline")
norm     = load("logs")
hp_base  = load_hp("logs_baseline")
hp_norm  = load_hp("logs")

# ── Console table ─────────────────────────────────────────────────────────────

def mg(hist, phase):
    s = hist.get(phase, {}).get("summary", {})
    return s.get("MG", float("nan"))

def vqa(hist):
    return hist.get("final_eval", {}).get("summary", {}).get("vqa_overall", float("nan"))

def last_R(hist, phase):
    evals = hist.get(phase, {}).get("evals", [])
    return evals[-1]["R"] if evals else float("nan")

print(f"\n{'Metric':<35} {'Baseline':>12} {'+ L_norm':>12}")
print("-" * 61)
for ph in ["phase0", "phase1", "phase2", "phase3"]:
    b, n = mg(baseline, ph), mg(norm, ph)
    print(f"  MG {ph:<30} {b:>12.4f} {n:>12.4f}")
print(f"  {'VQA overall accuracy':<33} {vqa(baseline):>12.4f} {vqa(norm):>12.4f}")
print(f"  {'Forgetting R (phase2 final)':<33} {last_R(baseline,'phase2'):>12.4f} {last_R(norm,'phase2'):>12.4f}")
print(f"  {'PPL0':<33} {hp_base.get('ppl0', float('nan')):>12.4f} {hp_norm.get('ppl0', float('nan')):>12.4f}")

# ── Plots ─────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# 1. Phase 2 VQA loss
for label, hist, color in [("Baseline", baseline, "steelblue"), ("+ L_norm", norm, "darkorange")]:
    steps = [s["step"] for s in hist.get("phase2", {}).get("steps", [])]
    vqa_l = [s["vqa_loss"] for s in hist.get("phase2", {}).get("steps", [])]
    if steps:
        axes[0].plot(steps, vqa_l, label=label, color=color, alpha=0.7, linewidth=0.8)
axes[0].set_title("Phase 2 VQA Loss")
axes[0].set_xlabel("Step")
axes[0].legend()

# 2. Phase 2 PPL / R over eval steps
for label, hist, color in [("Baseline", baseline, "steelblue"), ("+ L_norm", norm, "darkorange")]:
    evals = hist.get("phase2", {}).get("evals", [])
    steps = [e["step"] for e in evals]
    Rs    = [e["R"]    for e in evals]
    if steps:
        axes[1].plot(steps, Rs, marker="o", label=label, color=color)
axes[1].axhline(1.3, color="red", linestyle="--", linewidth=0.8, label="R=1.3 threshold")
axes[1].set_title("Phase 2 Forgetting Ratio R")
axes[1].set_xlabel("Step")
axes[1].legend()

# 3. Modality gap across phases
phases = ["phase0", "phase1", "phase2", "phase3"]
x = range(len(phases))
mg_base = [mg(baseline, p) for p in phases]
mg_norm = [mg(norm,     p) for p in phases]
axes[2].plot(x, mg_base, marker="o", label="Baseline", color="steelblue")
axes[2].plot(x, mg_norm, marker="s", label="+ L_norm", color="darkorange")
axes[2].set_xticks(list(x))
axes[2].set_xticklabels(phases, rotation=15)
axes[2].set_title("Modality Gap Across Phases")
axes[2].legend()

plt.tight_layout()
plt.savefig("plots/compare_norm_loss.png", dpi=150)
plt.close()
print("\nPlot saved → plots/compare_norm_loss.png")

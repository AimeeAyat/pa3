"""
Sanity Checks Visualization — all checks.json files across every run
Saves: viz_checks/
"""
import json, os, math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT = "viz_checks"
os.makedirs(OUT, exist_ok=True)

SOURCES = [
    ("logs",                      "Part A Baseline"),
    ("logs_b",                    "Part B Baseline"),
    ("logs_ablation_lambda",      "Part A λ Ablation"),
    ("logs_ablation_rank",        "Part A Rank Ablation"),
    ("logs_b_ablation_lm",        "Part B LM Ablation"),
    ("logs_b_ablation_vqvae",     "Part B VQ-VAE Ablation"),
    ("logs_b_break_protection",   "Part B Break-Protection"),
]

PASS_COLOR = "#c8e6c9"   # light green
FAIL_COLOR = "#ffcdd2"   # light red
TEXT_PASS  = "#1b5e20"
TEXT_FAIL  = "#b71c1c"


def fmt_val(v):
    if isinstance(v, float) and not math.isfinite(v):
        return "nan"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def render_checks(checks, title, filename, max_rows=60):
    """Render a list of check dicts as a colour-coded table."""
    if not checks:
        print(f"  (no checks in {filename})")
        return

    # Truncate to max_rows
    checks = checks[:max_rows]
    n = len(checks)

    fig_h = max(3, 0.35 * n + 1.2)
    fig, ax = plt.subplots(figsize=(13, fig_h))
    ax.axis("off")

    col_labels = ["Check name", "Value", "Expected", "Pass?"]
    col_w      = [0.42, 0.18, 0.26, 0.14]
    x_pos      = [sum(col_w[:i]) for i in range(len(col_w))]

    # Header
    for xi, label in zip(x_pos, col_labels):
        ax.text(xi + 0.005, 1.0, label, transform=ax.transAxes,
                fontsize=8, fontweight="bold", va="top")

    row_h = 0.88 / n
    for row_i, check in enumerate(checks):
        y = 1.0 - (row_i + 1) * row_h - 0.06
        passed = check.get("passed", True)
        bg = PASS_COLOR if passed else FAIL_COLOR
        tc = TEXT_PASS  if passed else TEXT_FAIL

        rect = mpatches.FancyBboxPatch(
            (0, y - 0.005), 1.0, row_h - 0.002,
            boxstyle="round,pad=0.001",
            transform=ax.transAxes, clip_on=True,
            facecolor=bg, edgecolor="white", linewidth=0.4,
        )
        ax.add_patch(rect)

        cells = [
            check.get("name", ""),
            fmt_val(check.get("value", "")),
            str(check.get("expected", "—")),
            "✓ PASS" if passed else "✗ FAIL",
        ]
        for xi, cell in zip(x_pos, cells):
            ax.text(xi + 0.008, y + row_h * 0.35, cell,
                    transform=ax.transAxes,
                    fontsize=7, va="center", color=tc,
                    clip_on=True)

    n_pass = sum(1 for c in checks if c.get("passed", True))
    n_fail = len(checks) - n_pass
    ax.set_title(f"{title}  —  {n_pass} passed / {n_fail} failed",
                 fontsize=10, pad=6)
    plt.tight_layout()
    plt.savefig(f"{OUT}/{filename}", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {filename}  ({n_pass}/{len(checks)} passed)")


for log_dir, label in SOURCES:
    path = f"{log_dir}/checks.json"
    if not os.path.exists(path):
        print(f"  Skipping {log_dir} — checks.json not found")
        continue

    checks = json.load(open(path))
    # Deduplicate by name (keep last occurrence — most recent value)
    seen, deduped = {}, []
    for c in checks:
        seen[c["name"]] = c
    deduped = list(seen.values())

    safe_name = log_dir.replace("/", "_").replace("\\", "_")
    render_checks(deduped, label, f"checks_{safe_name}.png")

# ── Combined summary: pass rate per source ────────────────────────────────────
source_labels, pass_rates, total_counts = [], [], []
for log_dir, label in SOURCES:
    path = f"{log_dir}/checks.json"
    if not os.path.exists(path):
        continue
    checks = json.load(open(path))
    seen = {}
    for c in checks:
        seen[c["name"]] = c
    deduped = list(seen.values())
    n = len(deduped)
    p = sum(1 for c in deduped if c.get("passed", True))
    source_labels.append(label)
    pass_rates.append(p / n * 100 if n else 0)
    total_counts.append(n)

if source_labels:
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#388e3c" if r == 100 else "#f57c00" if r >= 50 else "#d32f2f"
              for r in pass_rates]
    bars = ax.barh(source_labels, pass_rates, color=colors)
    for bar, total in zip(bars, total_counts):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.0f}%  (n={total})",
                va="center", fontsize=8)
    ax.set_xlim(0, 115)
    ax.set_xlabel("Pass rate (%)")
    ax.set_title("Sanity Check Pass Rate — All Runs")
    ax.axvline(100, color="grey", linestyle="--", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(f"{OUT}/checks_summary.png", dpi=150)
    plt.close()
    print("Saved checks_summary.png")

print(f"\nAll checks plots saved to {OUT}/")

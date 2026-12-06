"""Figures for the paper. Usage: python -I figures.py <results_dir> <out_dir>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(sys.argv[1]); A = R / "analysis"; OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"lr": ("#2a78d6", "o", "Logistic regression"), "hgb": ("#eb6834", "s", "Gradient boosting"),
          "rf": ("#1baf7a", "^", "Random forest")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---------- Figure 1: Brier difference vs A1 (forest) ----------
rq2 = pd.read_csv(A / "rq2_adaptation_diffs.csv")
ex = pd.read_csv(A / "explore_diffs.csv")
rows = [("A0_raw - A1_platt", "A0  no recalibration", rq2), ("A2_em - A1_platt", "A2  EM prior shift", rq2),
        ("A3_iw - A1_platt", "A3  importance weighting", rq2), ("A2b_bbse - A1_platt", "A2b BBSE prior shift*", ex),
        ("A4_rank_A1_platt - A1_platt", "A4  within-presentation ranks*", ex),
        ("O1_oracle_prior - A1_platt", "O1  oracle prior (diagnostic)", ex),
        ("O2_oracle_recal - A1_platt", "O2  oracle recalibration (diagnostic)", ex)]
models = [m for m in ["lr", "hgb", "rf"] if m in set(rq2.model)]
XL, XH = -0.02, 0.03
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True)
for ax, d in zip(axes, [7, 14, 28]):
    ax.axvline(0, color=INK2, lw=1)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for i, (comp, label, src) in enumerate(rows):
        for j, m in enumerate(models):
            r = src[(src.model == m) & (src.day == d) & (src.comparison == comp)]
            if r.empty:
                continue
            r = r.iloc[0]; y = i + (j - 1) * 0.22
            col, mk, _ = SERIES[m]
            pt, lo, hi = r.brier_diff_macro, r.ci_low, r.ci_high
            if pt > XH:  # off-scale: arrow at edge; one range label per row added below
                ax.plot([XH - 0.0005], [y], marker=">", color=col, ms=5, mec="white", mew=0.6, ls="none")
            else:
                ax.plot([max(lo, XL), min(hi, XH)], [y, y], color=col, lw=2, solid_capstyle="round")
                ax.plot([pt], [y], marker=mk, color=col, ms=5, mec="white", mew=0.8, ls="none")
        vals = [src[(src.model == m) & (src.day == d) & (src.comparison == comp)].brier_diff_macro for m in models]
        vals = [v.iloc[0] for v in vals if len(v)]
        if vals and max(vals) > XH:
            ax.text(XH - 0.003, i, f"+{min(vals):.2f}…+{max(vals):.2f}", va="center", ha="right", fontsize=6.5, color=INK2,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.set_xlim(XL, XH); ax.set_title(f"Day {d}", fontsize=10, color=INK)
axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([r[1] for r in rows], fontsize=8)
axes[0].invert_yaxis()
handles = [plt.Line2D([], [], color=SERIES[m][0], marker=SERIES[m][1], lw=2, mec="white", label=SERIES[m][2]) for m in models]
fig.supxlabel("Δ module-averaged Brier score vs. A1 (negative = better); bars: 95% bootstrap CIs", fontsize=8, x=0.6, y=0.07)
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.6, -0.01))
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(OUT / "fig1_brier_diffs.png", dpi=300); plt.close(fig)

# ---------- Figure 2: prior estimates vs truth; domain separability ----------
pr = pd.read_csv(A / "prior_estimates.csv")
meta = pd.read_csv(A / "lomo_fold_meta.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.15, 1]})
est = [("pi_s", "Source prevalence", "#2a78d6", "o"), ("em_pi_t", "EM (A2)", "#eb6834", "s"), ("bbse_pi_t", "BBSE (A2b)", "#1baf7a", "^")]
a1.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
for col, lab, c, mk in est:
    jitter = (np.random.default_rng(0).random(len(pr)) - 0.5) * 0.012
    a1.plot(pr.pi_t + jitter, pr[col], marker=mk, color=c, ls="none", ms=4.5, mec="white", mew=0.6, label=lab, alpha=0.9)
a1.set_xlim(0.2, 0.62); a1.set_ylim(-0.04, 1.04)
a1.set_xlabel("Observed non-success prevalence (held-out module)"); a1.set_ylabel("Estimated prevalence")
a1.grid(color=GRID, lw=0.6); a1.set_axisbelow(True)
a1.legend(frameon=True, framealpha=0.95, edgecolor="none", fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.93))
a1.set_title("(a) Prior estimates vs. truth", fontsize=9.5, color=INK)
days = [7, 14, 28]
for k, d in enumerate(days):
    v = meta[(meta.day == d) & (meta.model == models[0])]  # domain classifier does not depend on the learner
    a2.plot(np.full(len(v), k), v.domain_auc, marker="o", color="#2a78d6", ls="none", ms=5, mec="white", mew=0.6)
a2.set_xticks(range(3)); a2.set_xticklabels([f"Day {d}" for d in days])
a2.set_ylim(0.8, 1.01); a2.set_ylabel("Domain-classifier AUROC")
a2.grid(axis="y", color=GRID, lw=0.6); a2.set_axisbelow(True)
a2.set_title("(b) Separability of held-out module", fontsize=9.5, color=INK)
fig.tight_layout(); fig.savefig(OUT / "fig2_shift_diagnostics.png", dpi=300); plt.close(fig)
print("figures written")

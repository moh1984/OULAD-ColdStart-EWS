"""Back-of-envelope check used in the Discussion (Section 7): how well could a domain classifier separate
source and target modules if they differed ONLY in the class prior (pure label shift)?

Model: equal-variance Gaussian classes whose separation reproduces the observed outcome AUROC.
Inputs are read from the analysis outputs:
  * largest |pi_t - pi_s| over all LOMO folds   (results/analysis/lomo_fold_meta.csv)
  * highest module-averaged AUROC of A1          (results/analysis/lomo_macro.csv)
Usage: python -I label_shift_bound.py <results_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

A = Path(sys.argv[1]) / "analysis"
meta = pd.read_csv(A / "lomo_fold_meta.csv")
macro = pd.read_csv(A / "lomo_macro.csv")
a1 = macro[macro.method == "A1_platt"].auroc
worst = meta.loc[meta.shift_abs.idxmax()]
pi_s, pi_t = float(worst.pi_s), float(worst.pi_t)
auc_y = float(a1.max())  # most favourable case for separation
d = np.sqrt(2) * norm.ppf(auc_y)  # Gaussian separation giving this outcome AUROC

rng = np.random.default_rng(2026)
n = 500_000


def mixture(pi):
    y = rng.random(n) < pi
    return np.where(y, rng.normal(d, 1, n), rng.normal(0, 1, n))


xs, xt = mixture(pi_s), mixture(pi_t)
dom = np.r_[np.zeros(n), np.ones(n)]
auc = roc_auc_score(dom, np.r_[xs, xt])
auc = max(auc, 1 - auc)
print(f"outcome AUROC range (A1, module-averaged): {a1.min():.3f}-{a1.max():.3f}")
print(f"largest prior shift: |{pi_t:.3f} - {pi_s:.3f}| = {abs(pi_t - pi_s):.3f}")
print(f"domain AUROC under pure label shift: {auc:.3f}")
print(f"observed domain AUROC range: {meta.domain_auc.min():.2f}-{meta.domain_auc.max():.2f}")

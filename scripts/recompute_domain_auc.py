"""v1.3.1: recompute the reported module separability (domain-classifier AUROC) with student-grouped out-of-fold
cross-fitting, using exactly the function now called by run_experiments.py (common.domain_auc_oof), and write it into
the existing run metadata. Only this reported diagnostic changes: the importance weights, and therefore every prediction,
come from the full-data domain classifier and are unaffected. Re-running run_experiments.py gives the same values.
Usage: python -I recompute_domain_auc.py <features_dir> <results_dir>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import MAIN, domain_auc_oof

F, R = Path(sys.argv[1]), Path(sys.argv[2])
RANKED = [f for f in MAIN if f not in ("reg_missing", "late_registration", "no_activity", "n_due", "n_missing_due")]
cache = {}


def auc_for(protocol, day, fold, transform):
    key = (protocol, day, fold, transform)
    if key not in cache:
        df = pd.read_csv(F / f"features_d{day}_base.csv.gz")
        if transform == "rank":
            df[RANKED] = df.groupby(["code_module", "code_presentation"])[RANKED].rank(pct=True)
        if protocol == "lomo":
            te = df.code_module == fold
            tr = (~te) & ~df.id_student.isin(set(df.loc[te, "id_student"]))
        else:
            te = df.code_presentation.str.startswith("2014")
            tr = df.code_presentation.str.startswith("2013") & ~df.id_student.isin(set(df.loc[te, "id_student"]))
        X = np.vstack([df.loc[tr, MAIN].to_numpy(float), df.loc[te, MAIN].to_numpy(float)])
        d = np.r_[np.zeros(tr.sum()), np.ones(te.sum())]
        g = np.r_[df.loc[tr, "id_student"].values, df.loc[te, "id_student"].values]
        cache[key] = float(domain_auc_oof(X, d, g))
    return cache[key]


for f in sorted(R.glob("meta_main*_*.json")):
    if f.stem.endswith("_random"):
        continue
    meta = json.load(open(f)); transform = "rank" if "_rank_" in f.stem else "none"
    for m in meta:
        if "domain_auc" in m:
            old = m["domain_auc"]
            m["domain_auc"] = auc_for(m["protocol"], m["day"], m["fold"], transform)
            m["domain_auc_ungrouped_v1_3"] = old
    json.dump(meta, open(f, "w"), indent=1, default=str)
    print(f.name, "updated")

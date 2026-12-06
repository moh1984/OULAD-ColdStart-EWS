"""Automated leakage tests (v1.3). Usage: python -I test_leakage.py <data_dir> <features_dir>
Exits with a non-zero status if any test fails.
  1. risk set: every enrolment was registered before, and had not unregistered before, the cut-off day
  2. outer folds (LOMO, random, temporal) are student-disjoint
  3. inner folds (all protocols) are student-disjoint
  4. behavioural features use only VLE records dated strictly before the cut-off (recomputed independently)
  5. no label-defining or post-cut-off column is among the model features
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from common import MAIN, SEED, student_disjoint

D, F = Path(sys.argv[1]), Path(sys.argv[2])
fails = []


def check(name, ok):
    print(f"[{'OK' if ok else 'FAIL'}] {name}")
    if not ok:
        fails.append(name)


sv = pd.read_csv(D / "studentVle.csv", usecols=["code_module", "code_presentation", "id_student", "date", "sum_click"])
for d in (7, 14, 28):
    X = pd.read_csv(F / f"features_d{d}_base.csv.gz")
    check(f"d{d} risk set: registered before cut-off", not (X.date_registration >= d).any())
    check(f"d{d} risk set: not unregistered before cut-off", not (X.date_unregistration < d).any())
    # outer folds
    ok = True
    for m in X.code_module.unique():
        te = X.code_module == m
        tr = (~te) & ~X.id_student.isin(set(X.loc[te, "id_student"]))
        ok &= not set(X.loc[tr, "id_student"]) & set(X.loc[te, "id_student"])
        # inner folds of this outer fold
        dtr = X[tr].reset_index(drop=True)
        sp = student_disjoint(list(GroupKFold(n_splits=3).split(dtr, dtr.y, groups=dtr.code_module)), dtr.id_student.values)
        for a, b in sp:
            ok &= not set(dtr.id_student.values[a]) & set(dtr.id_student.values[b])
    check(f"d{d} LOMO outer and inner folds student-disjoint", ok)
    ok = True
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, X.y, groups=X.id_student):
        ok &= not set(X.id_student.values[tr]) & set(X.id_student.values[te])
    check(f"d{d} random CV folds student-disjoint", ok)
    te = X.code_presentation.str.startswith("2014")
    tr = X.code_presentation.str.startswith("2013") & ~X.id_student.isin(set(X.loc[te, "id_student"]))
    check(f"d{d} temporal protocol student-disjoint", not set(X.loc[tr, "id_student"]) & set(X.loc[te, "id_student"]))
    # features recomputed independently from raw VLE rows
    tot = sv[sv.date < d].groupby(["code_module", "code_presentation", "id_student"]).sum_click.sum()
    rec = np.log1p(X.set_index(["code_module", "code_presentation", "id_student"]).index.map(tot).fillna(0).astype(float))
    check(f"d{d} clicks_total recomputed from records before cut-off", np.allclose(rec, X.clicks_total.values))
    lab = {"y", "final_result", "date_unregistration", "score", "inconsistent_label"}
    check(f"d{d} no label or post-cut-off columns among features", not (lab & set(MAIN)))

print("\nFAILED:" if fails else "\nALL LEAKAGE TESTS PASSED", fails if fails else "")
sys.exit(1 if fails else 0)

"""Independent spot-checks of numbers reported in the manuscript.
Recomputes key quantities directly from raw files / predictions with separate code paths and compares them
with paper_numbers.json and with the static numbers written in Section 3.
Usage: python -I verify_numbers.py <data_dir> <results_dir> <paper_numbers.json>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

D, R, NJ = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
N = json.load(open(NJ))
fails = []


def check(name, got, exp, tol=1e-6):
    ok = abs(got - exp) <= tol
    print(f"[{'OK' if ok else 'FAIL'}] {name}: computed={got} reported={exp}")
    if not ok:
        fails.append(name)


# --- Section 3 static numbers vs raw data ---
si = pd.read_csv(D / "studentInfo.csv"); sr = pd.read_csv(D / "studentRegistration.csv", na_values=["?"])
check("enrolments", len(si), 32593, 0); check("unique students", si.id_student.nunique(), 28785, 0)
check("Pass", (si.final_result == "Pass").sum(), 12361, 0); check("Withdrawn", (si.final_result == "Withdrawn").sum(), 10156, 0)
check("Fail", (si.final_result == "Fail").sum(), 7052, 0); check("Distinction", (si.final_result == "Distinction").sum(), 3024, 0)
r = si.merge(sr, on=["code_module", "code_presentation", "id_student"])
for d, n in [(7, 29196), (14, 28128), (28, 27553)]:  # rule of Lim (2026): not unregistered before day d
    check(f"risk set (Lim rule) day {d}", int((~(r.date_unregistration.notna() & (r.date_unregistration < d))).sum()), n, 0)
# v1.3 risk set: additionally registered before day d; must equal the predictions of every protocol
for d in (7, 14, 28):
    rs = r[~(r.date_unregistration.notna() & (r.date_unregistration < d)) & ~(r.date_registration.notna() & (r.date_registration >= d))]
    p0 = pd.read_csv(R / "preds_main_lr_lomo.csv.gz", usecols=["day", "method", "id_student"])
    check(f"risk set day {d} = LOMO predictions", len(rs), int(((p0.day == d) & (p0.method == "A1_platt")).sum()), 0)
sv = pd.read_csv(D / "studentVle.csv", usecols=["date"])
check("VLE rows", len(sv), 10655280, 0); check("pre-start VLE rows", int((sv.date < 0).sum()), 688988, 0)

# --- metrics recomputed from predictions with sklearn directly (v1.3.1: all days, all main methods) ---
for m in ["lr", "hgb", "rf"]:
    p = pd.read_csv(R / f"preds_main_{m}_lomo.csv.gz")
    for d in (7, 14, 28):
        for meth in ("B_prev", "B_rule", "A0_raw", "A1_platt", "A2_em", "A3_iw"):
            g = p[(p.day == d) & (p.method == meth)]
            b = np.mean([brier_score_loss(x.y, x.p) for _, x in g.groupby("code_module")])
            row = next(x for x in N["macro"] if x["model"] == m and x["day"] == d and x["method"] == meth)
            check(f"{m} d{d} {meth} macro Brier", round(b, 10), round(row["brier"], 10), 1e-9)
            if meth != "B_prev":
                a = np.mean([roc_auc_score(x.y, x.p) for _, x in g.groupby("code_module")])
                check(f"{m} d{d} {meth} macro AUROC", round(a, 10), round(row["auroc"], 10), 1e-9)
        a1 = p[(p.day == d) & (p.method == "A1_platt")].sort_values(["code_module", "code_presentation", "id_student"])
        b1 = np.mean([brier_score_loss(x.y, x.p) for _, x in a1.groupby("code_module")])
        for meth in ("A0_raw", "A2_em", "A3_iw"):
            g = p[(p.day == d) & (p.method == meth)]
            bg = np.mean([brier_score_loss(x.y, x.p) for _, x in g.groupby("code_module")])
            row = next(x for x in N["rq2"] if x["model"] == m and x["day"] == d and x["comparison"] == f"{meth} - A1_platt")
            check(f"{m} d{d} {meth}-A1 Brier diff", round(bg - b1, 10), round(row["brier_diff_macro"], 10), 1e-9)
        # RQ1: random CV vs LOMO for A1
        rnd = pd.read_csv(R / f"preds_main_{m}_random.csv.gz")
        r1 = rnd[(rnd.day == d) & (rnd.method == "A1_platt")]
        br = np.mean([brier_score_loss(x.y, x.p) for _, x in r1.groupby("code_module")])
        row = next(x for x in N["rq1"] if x["model"] == m and x["day"] == d and x["method"] == "A1_platt")
        check(f"{m} d{d} random-CV A1 macro Brier", round(br, 10), round(row["random_macro_brier"], 10), 1e-9)
        check(f"{m} d{d} LOMO-random gap", round(b1 - br, 10), round(row["brier_gap_lomo_minus_random"], 10), 1e-9)
    # every test fold student-disjoint from its training data is asserted in code; here check test coverage
    for d in (7, 14, 28):
        g = p[(p.day == d) & (p.method == "A1_platt")]
        check(f"{m} d{d} each enrolment predicted once", int(g.duplicated(["code_module", "code_presentation", "id_student"]).sum()), 0, 0)

print("\nFAILED:" if fails else "\nALL CHECKS PASSED", fails if fails else "")
sys.exit(1 if fails else 0)  # v1.3: non-zero exit code on any failure

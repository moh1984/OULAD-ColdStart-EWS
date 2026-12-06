"""Leakage-safe feature construction for OULAD cold-start early warning.

Usage: python -I features.py <data_dir> <out_dir>
For each cut-off day d in {7, 14, 28} and each variant, writes features_d{d}_{variant}.csv.gz.
Risk set (all variants, v1.3): registered before day d and not unregistered before day d.
Variants:
  base   : risk set = not unregistered strictly before day d; all studentVle rows kept
  dedup  : as base, exact duplicate studentVle rows removed
  le     : risk set = not unregistered on or before day d
Only information dated strictly before day d is used for behavioural features.
Demographic columns are written (prefixed demo_) but are used only in a sensitivity analysis.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
KEY = ["code_module", "code_presentation", "id_student"]
DAYS = (7, 14, 28)
GROUPS = {"forumng": "forum", "homepage": "homepage", "oucontent": "content", "resource": "resource",
          "subpage": "subpage", "quiz": "quiz"}  # all other activity types -> "other"


def rd(n, **kw):
    return pd.read_csv(D / n, na_values=["?"], **kw)


info = rd("studentInfo.csv"); reg = rd("studentRegistration.csv"); courses = rd("courses.csv")
assess = rd("assessments.csv"); sass = rd("studentAssessment.csv"); vle = rd("vle.csv")
svle_all = rd("studentVle.csv", dtype={"id_student": "int32", "id_site": "int32", "date": "int16", "sum_click": "int32"})
vle["grp"] = vle["activity_type"].map(GROUPS).fillna("other")
svle_all = svle_all.merge(vle[["id_site", "grp"]], on="id_site", how="left")
assert svle_all["grp"].notna().all()

base = info.merge(reg, on=KEY)
base["y"] = base["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
base["inconsistent_label"] = (((base.final_result == "Withdrawn") & base.date_unregistration.isna()) |
                              ((base.final_result != "Withdrawn") & base.date_unregistration.notna())).astype(int)
demo = pd.get_dummies(base[["gender", "highest_education", "imd_band", "age_band", "disability"]].fillna("missing"),
                      prefix="demo", dtype=int)
demo.columns = [c.replace(" ", "_").replace("%", "pct").replace("<=", "le").replace("-", "_") for c in demo.columns]
base = pd.concat([base, demo], axis=1)

sass = sass.merge(assess, on="id_assessment")
sass_nb = sass[(sass.is_banked == 0) & (sass.assessment_type != "Exam")]
due = assess[assess.assessment_type != "Exam"]


def build(d, svle, rule):
    if rule == "lt":
        known = base.date_unregistration.notna() & (base.date_unregistration < d)
    else:
        known = base.date_unregistration.notna() & (base.date_unregistration <= d)
    # v1.3: an enrolment enters the risk set only if it already exists at the cut-off, i.e. it was registered
    # before day d. Enrolments without a registration date (45 in total; 9 / 7 / 7 of them in the risk sets at days
    # 7 / 14 / 28) are kept and treated as registered, because they appear in the module's records from the start.
    not_yet = base.date_registration.notna() & (base.date_registration >= d)
    X = base.loc[~known & ~not_yet].copy()
    v = svle[svle.date < d]
    g = v.groupby(KEY)
    agg = pd.DataFrame({
        "clicks_total": g.sum_click.sum(),
        "sites_distinct": g.id_site.nunique(),
        "last_active_day": g.date.max(),
    })
    pre = v[v.date < 0].groupby(KEY)
    agg["clicks_pre"] = pre.sum_click.sum(); agg["days_active_pre"] = pre.date.nunique()
    inn = v[v.date >= 0].groupby(KEY)
    agg["clicks_in"] = inn.sum_click.sum(); agg["days_active_in"] = inn.date.nunique()
    l7 = v[v.date >= d - 7].groupby(KEY)
    agg["clicks_last7"] = l7.sum_click.sum(); agg["days_active_last7"] = l7.date.nunique()
    byg = v.pivot_table(index=KEY, columns="grp", values="sum_click", aggfunc="sum", fill_value=0)
    byg.columns = [f"clicks_{c}" for c in byg.columns]
    agg = agg.join(byg, how="left").reset_index()
    X = X.merge(agg, on=KEY, how="left")
    cnt = [c for c in X.columns if c.startswith(("clicks_", "days_active", "sites_"))]
    X[cnt] = X[cnt].fillna(0)
    X["no_activity"] = X["last_active_day"].isna().astype(int)
    X["days_since_active"] = (d - X["last_active_day"]).fillna(d + 30)  # no activity: d+30 sentinel
    X["frac_days_active_in"] = X["days_active_in"] / d
    # assessment design and submissions strictly before d
    n_due = due[due.date < d].groupby(["code_module", "code_presentation"]).size().rename("n_due").reset_index()
    X = X.merge(n_due, on=["code_module", "code_presentation"], how="left"); X["n_due"] = X["n_due"].fillna(0)
    sub = sass_nb[sass_nb.date_submitted < d].groupby(KEY).size().rename("n_submitted").reset_index()
    X = X.merge(sub, on=KEY, how="left"); X["n_submitted"] = X["n_submitted"].fillna(0)
    X["n_missing_due"] = (X["n_due"] - X.merge(
        sass_nb[(sass_nb.date_submitted < d) & (sass_nb.date < d)].groupby(KEY).size().rename("s").reset_index(),
        on=KEY, how="left")["s"].fillna(0).values).clip(lower=0)
    # registration
    X["reg_missing"] = X["date_registration"].isna().astype(int)
    X["reg_days_before_start"] = -X["date_registration"]
    X["late_registration"] = (X["date_registration"] > 0).astype(int)
    for c in [c for c in X.columns if c.startswith("clicks_")]:
        X[c] = np.log1p(X[c])
    X["cutoff_day"] = d
    # leakage assertions
    assert (v.date < d).all()
    assert not (X.date_registration >= d).any(), "enrolment registered on or after the cut-off"
    assert not X.duplicated(KEY).any()
    return X


for dedup_name, svle in [("base", svle_all), ("dedup", svle_all.drop_duplicates(subset=KEY + ["id_site", "date", "sum_click"]))]:
    for d in DAYS:
        X = build(d, svle, "lt")
        X.to_csv(OUT / f"features_d{d}_{dedup_name}.csv.gz", index=False)
        print(dedup_name, d, X.shape, round(X.y.mean(), 4))
for d in DAYS:
    X = build(d, svle_all, "le")
    X.to_csv(OUT / f"features_d{d}_le.csv.gz", index=False)
    print("le", d, X.shape, round(X.y.mean(), 4))

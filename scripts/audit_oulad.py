"""Phase 2 audit of OULAD. Usage: python -I audit_oulad.py <data_dir> <out_dir>
Writes audit_report.json and prints a readable summary. Read-only on data."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
R = {}


def rd(name, **kw):
    return pd.read_csv(D / name, na_values=["?"], **kw)


courses = rd("courses.csv")
assess = rd("assessments.csv")
sinfo = rd("studentInfo.csv")
sreg = rd("studentRegistration.csv")
sass = rd("studentAssessment.csv")
vle = rd("vle.csv")
svle = rd(
    "studentVle.csv",
    dtype={"code_module": "category", "code_presentation": "category", "id_student": "int32",
           "id_site": "int32", "date": "int16", "sum_click": "int32"},
)
KEY = ["code_module", "code_presentation", "id_student"]

# ---------- A. integrity ----------
R["rows"] = {n: int(len(t)) for n, t in [("courses", courses), ("assessments", assess), ("studentInfo", sinfo),
             ("studentRegistration", sreg), ("studentAssessment", sass), ("vle", vle), ("studentVle", svle)]}
R["descriptor_check"] = {
    "students_in_courses_expected_32593": int(len(sinfo)),
    "presentations_expected_22": int(len(courses)),
    "vle_pages_expected_6364": int(len(vle)),
    "vle_log_entries_expected_10655280": int(len(svle)),
    "assessments_expected_206": int(len(assess)),
    "assessment_entries_expected_173912": int(len(sass)),
}
R["key_unique_studentInfo"] = bool(not sinfo.duplicated(KEY).any())
R["key_unique_studentRegistration"] = bool(not sreg.duplicated(KEY).any())
m = sinfo.merge(sreg, on=KEY, how="outer", indicator=True)
R["info_vs_registration_merge"] = m["_merge"].value_counts().to_dict()
svle_keys = svle[KEY].drop_duplicates()
R["studentVle_enrolments_not_in_info"] = int(len(svle_keys.merge(sinfo[KEY], on=KEY, how="left", indicator=True).query("_merge=='left_only'")))
sass2 = sass.merge(assess[["id_assessment", "code_module", "code_presentation", "assessment_type", "date", "weight"]], on="id_assessment", how="left")
R["studentAssessment_unknown_assessment_ids"] = int(sass2["code_module"].isna().sum())
k3 = sass2[KEY].drop_duplicates().merge(sinfo[KEY], on=KEY, how="left", indicator=True)
R["studentAssessment_enrolments_not_in_info"] = int((k3["_merge"] == "left_only").sum())

# ---------- B. students and dependencies ----------
n_students = sinfo["id_student"].nunique()
per_student = sinfo.groupby("id_student").size()
mods_per_student = sinfo.groupby("id_student")["code_module"].nunique()
same_mod_multi_pres = sinfo.groupby(["id_student", "code_module"]).size()
R["students"] = {
    "unique_students": int(n_students),
    "enrolments": int(len(sinfo)),
    "students_with_>1_enrolment": int((per_student > 1).sum()),
    "max_enrolments_per_student": int(per_student.max()),
    "students_in_>1_module": int((mods_per_student > 1).sum()),
    "student_module_pairs_with_>1_presentation": int((same_mod_multi_pres > 1).sum()),
    "num_of_prev_attempts_dist": sinfo["num_of_prev_attempts"].value_counts().sort_index().to_dict(),
}
# Concurrent enrolment in same presentation period
conc = sinfo.groupby(["id_student", "code_presentation"])["code_module"].nunique()
R["students"]["student_presentation_pairs_with_>1_module_concurrently"] = int((conc > 1).sum())

# Student-disjoint LOMO: training enrolments lost per held-out module
lomo = {}
for mod in sorted(sinfo["code_module"].unique()):
    held_students = set(sinfo.loc[sinfo.code_module == mod, "id_student"])
    train = sinfo[sinfo.code_module != mod]
    removed = train["id_student"].isin(held_students)
    lomo[mod] = {"held_out_enrolments": int((sinfo.code_module == mod).sum()),
                 "train_enrolments_before": int(len(train)),
                 "train_enrolments_removed_for_disjointness": int(removed.sum())}
R["lomo_student_disjoint"] = lomo

# ---------- C. labels ----------
R["final_result_overall"] = sinfo["final_result"].value_counts().to_dict()
sinfo["nonsuccess"] = sinfo["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
pp = sinfo.groupby(["code_module", "code_presentation"]).agg(
    n=("id_student", "size"), nonsuccess_rate=("nonsuccess", "mean"),
    withdrawn=("final_result", lambda s: (s == "Withdrawn").mean()),
    fail=("final_result", lambda s: (s == "Fail").mean())).reset_index()
pp = pp.merge(courses, on=["code_module", "code_presentation"])
R["per_presentation"] = pp.round(4).to_dict(orient="records")
R["nonsuccess_rate_overall"] = round(float(sinfo["nonsuccess"].mean()), 4)

# ---------- D. missingness ----------
miss = {}
for n, t in [("studentInfo", sinfo), ("studentRegistration", sreg), ("assessments", assess),
             ("studentAssessment", sass), ("vle", vle)]:
    miss[n] = {c: int(v) for c, v in t.isna().sum().items() if v > 0}
R["missing_values"] = miss
R["missing_imd_by_region_top"] = sinfo[sinfo.imd_band.isna()]["region"].value_counts().head(5).to_dict()

# ---------- E. duplicates ----------
dup = {}
for n, t in [("studentInfo", sinfo), ("studentRegistration", sreg), ("studentAssessment", sass), ("vle", vle), ("assessments", assess)]:
    dup[n] = int(t.duplicated().sum())
dup["studentVle_exact"] = int(svle.duplicated().sum())
dup["studentVle_same_student_site_date"] = int(svle.duplicated(KEY + ["id_site", "date"]).sum())
dup["studentAssessment_same_student_assessment"] = int(sass.duplicated(["id_assessment", "id_student"]).sum())
R["duplicates"] = dup

# ---------- F. withdrawal / unregistration consistency ----------
reg = sinfo.merge(sreg, on=KEY)
has_unreg = reg["date_unregistration"].notna()
R["unregistration_vs_label"] = pd.crosstab(reg["final_result"], has_unreg).rename(columns={True: "has_unreg_date", False: "no_unreg_date"}).to_dict()
R["unregistration_date_quantiles"] = reg.loc[has_unreg, "date_unregistration"].quantile([0, .1, .25, .5, .75, .9, 1]).to_dict()
R["unregistered_on_or_before_day0"] = int((reg["date_unregistration"] <= 0).sum())
R["registration_after_start"] = int((reg["date_registration"] > 0).sum())
R["registration_date_quantiles"] = reg["date_registration"].quantile([0, .5, 1]).to_dict()

# ---------- G. timing ----------
svle_len = svle.merge(courses, on=["code_module", "code_presentation"])
R["studentVle_date_range"] = [int(svle["date"].min()), int(svle["date"].max())]
R["studentVle_rows_before_day0"] = int((svle["date"] < 0).sum())
R["studentVle_rows_after_module_end"] = int((svle_len["date"] > svle_len["module_presentation_length"]).sum())
# VLE activity after unregistration
last = svle.groupby(KEY, observed=True)["date"].max().reset_index().merge(reg[KEY + ["date_unregistration"]], on=KEY)
R["enrolments_with_vle_activity_after_unregistration"] = int((last["date"] > last["date_unregistration"]).sum())
# assessments
R["assessment_types"] = assess["assessment_type"].value_counts().to_dict()
R["assessments_missing_due_date_by_type"] = assess[assess["date"].isna()]["assessment_type"].value_counts().to_dict()
first_due = assess[assess.assessment_type != "Exam"].groupby(["code_module", "code_presentation"])["date"].min()
R["first_non_exam_due_day_per_presentation"] = {f"{a}-{b}": (None if pd.isna(v) else int(v)) for (a, b), v in first_due.items()}
R["presentations_with_assessment_due_by_day"] = {d: int((first_due <= d).sum()) for d in (7, 14, 28)}
R["studentAssessment_is_banked"] = int(sass["is_banked"].sum())
R["studentAssessment_submitted_before_day0"] = int((sass["date_submitted"] < 0).sum())
late = sass2.dropna(subset=["date"])
R["submissions_after_due_date_share"] = round(float((late["date_submitted"] > late["date"]).mean()), 4)
R["exam_score_rows"] = int((sass2["assessment_type"] == "Exam").sum())
R["exam_presentations_with_scores"] = int(sass2[sass2.assessment_type == "Exam"][["code_module", "code_presentation"]].drop_duplicates().shape[0])

# ---------- H/I. activity and risk sets per cutoff ----------
enr_with_vle = svle_keys.assign(any_vle=1)
reg2 = reg.merge(enr_with_vle, on=KEY, how="left")
R["enrolments_with_no_vle_records"] = int(reg2["any_vle"].isna().sum())
R["no_vle_records_label"] = reg2[reg2["any_vle"].isna()]["final_result"].value_counts().to_dict()
risk = {}
for d in (7, 14, 28):
    known = reg["date_unregistration"].notna() & (reg["date_unregistration"] <= d)
    rs = reg[~known]
    # still-registered students who later withdraw
    clicks_by_d = svle[svle["date"] <= d].groupby(KEY, observed=True)["sum_click"].sum().reset_index()
    rs2 = rs.merge(clicks_by_d, on=KEY, how="left")
    risk[d] = {
        "excluded_unregistered_on_or_before_cutoff": int(known.sum()),
        "risk_set": int(len(rs)),
        "nonsuccess_prevalence": round(float(rs["nonsuccess"].mean()), 4),
        "withdrawn_later_share": round(float((rs["final_result"] == "Withdrawn").mean()), 4),
        "zero_clicks_by_cutoff": int(rs2["sum_click"].isna().sum()),
        "per_module_prevalence": rs.groupby("code_module")["nonsuccess"].mean().round(4).to_dict(),
        "per_module_n": rs.groupby("code_module").size().to_dict(),
    }
R["risk_sets"] = risk

# ---------- J. design ----------
R["presentations_per_module"] = courses.groupby("code_module")["code_presentation"].apply(list).to_dict()
R["vle_activity_types"] = int(vle["activity_type"].nunique())
R["demographic_columns"] = ["gender", "region", "highest_education", "imd_band", "age_band", "disability"]
R["category_levels"] = {c: sinfo[c].value_counts(dropna=False).to_dict() for c in ["gender", "highest_education", "age_band", "disability"]}

(OUT / "audit_report.json").write_text(json.dumps(R, indent=1, default=str))
print(json.dumps(R, indent=1, default=str)[:20000])

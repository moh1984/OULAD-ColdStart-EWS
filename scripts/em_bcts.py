"""Robustness check for RQ2: EM label-shift adjustment with bias-corrected calibration, following
Alexandari, Kundaje & Shrikumar (2020).

For a binary classifier, bias-corrected temperature scaling (BCTS) on the two class logits
[log(1-p), log p] gives logit(p') = logit(p)/T + c, i.e. the same family as Platt scaling. What differs from
our main EM variant (A2) is therefore (i) WHERE the calibration map is fitted and (ii) HOW the source prior
is estimated. Variants (no target labels are used anywhere):

  A2      main analysis: Platt fitted on module-held-out source OOF predictions; pi_s = source prevalence
  A2c     Alexandari-style: BCTS fitted on in-distribution source OOF predictions (student-grouped random
          3-fold CV); pi_s = mean calibrated OOF prediction on the source data
  A2d     A1 calibration (module-held-out) with pi_s = mean calibrated OOF prediction
  A1c     in-distribution BCTS without EM (to separate the calibration effect from the EM step)

Hyperparameters are those selected in the main LOMO run (results/meta_main_<model>_lomo.json).
Usage: python -I em_bcts.py <features_dir> <results_dir> --models lr,hgb,rf
Writes results/preds_embcts_<model>.csv.gz and results/analysis/embcts_*.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from common import MAIN, SEED, Platt, em_prior_shift, fit_predict, metrics, student_disjoint

ap = argparse.ArgumentParser()
ap.add_argument("feat"); ap.add_argument("res"); ap.add_argument("--models", default="lr,hgb,rf")
ap.add_argument("--analyse-only", action="store_true")
a = ap.parse_args()
FEAT, RES = Path(a.feat), Path(a.res); AN = RES / "analysis"; AN.mkdir(parents=True, exist_ok=True)
MODELS = a.models.split(","); DAYS = (7, 14, 28)


def oof(model, cfg, X, y, splits):
    p = np.zeros(len(y))
    for tr, va in splits:
        p[va] = fit_predict(model, cfg, X[tr], y[tr], X[va])
    return p


def run(model):
    chosen = {(m["day"], m["fold"]): m["cfg"] for m in json.load(open(RES / f"meta_main_{model}_lomo.json"))}
    out, meta = [], []
    for d in DAYS:
        df = pd.read_csv(FEAT / f"features_d{d}_base.csv.gz")
        for mod in sorted(df.code_module.unique()):
            t0 = time.time()
            te = df.index[df.code_module == mod]
            tr = df.index[(df.code_module != mod) & ~df.id_student.isin(set(df.loc[te, "id_student"]))]
            dtr, dte = df.loc[tr].reset_index(drop=True), df.loc[te].reset_index(drop=True)
            assert not set(dtr.id_student) & set(dte.id_student)
            Xtr, ytr, Xte = dtr[MAIN].to_numpy(float), dtr.y.to_numpy(), dte[MAIN].to_numpy(float)
            cfg = chosen[(d, mod)]
            sp_mod = student_disjoint(list(GroupKFold(n_splits=3).split(dtr, ytr, groups=dtr.code_module)), dtr.id_student.values)
            sp_ind = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED).split(dtr, ytr, groups=dtr.id_student))
            p_mod, p_ind = oof(model, cfg, Xtr, ytr, sp_mod), oof(model, cfg, Xtr, ytr, sp_ind)
            p0 = fit_predict(model, cfg, Xtr, ytr, Xte)
            cal_mod, cal_ind = Platt().fit(p_mod, ytr), Platt().fit(p_ind, ytr)
            pi_emp = float(ytr.mean())
            pi_mod_cal, pi_ind_cal = float(cal_mod(p_mod).mean()), float(cal_ind(p_ind).mean())
            P = {"A1_platt": cal_mod(p0), "A1c_bcts_indist": cal_ind(p0)}
            P["A2_em"], e_a2 = em_prior_shift(P["A1_platt"], pi_emp)
            P["A2c_em_bcts"], e_a2c = em_prior_shift(P["A1c_bcts_indist"], pi_ind_cal)
            P["A2d_em_calprior"], e_a2d = em_prior_shift(P["A1_platt"], pi_mod_cal)
            b = dte[["code_module", "code_presentation", "id_student", "y"]]
            for k, v in P.items():
                out.append(b.assign(model=model, day=d, method=k, p=v))
            meta.append({"model": model, "day": d, "code_module": mod, "pi_t": float(dte.y.mean()), "pi_s_emp": pi_emp,
                         "pi_s_cal_mod": pi_mod_cal, "pi_s_cal_ind": pi_ind_cal, "em_A2": e_a2, "em_A2c": e_a2c,
                         "em_A2d": e_a2d, "seconds": round(time.time() - t0, 1)})
            print(model, d, mod, f"{meta[-1]['seconds']}s", flush=True)
    pd.concat(out).to_csv(RES / f"preds_embcts_{model}.csv.gz", index=False)
    pd.DataFrame(meta).to_csv(AN / f"embcts_meta_{model}.csv", index=False)


def boot(da, db, B=2000, seed=2026):
    rng = np.random.default_rng(seed); per, mats = {}, []
    for mod, ga in da.groupby("code_module", sort=True):
        gb = db.loc[ga.index]
        dl = (ga.p.values - ga.y.values) ** 2 - (gb.p.values - gb.y.values) ** 2
        per[mod] = dl.mean()
        s, idx = np.unique(ga.id_student.values, return_inverse=True)
        W = rng.multinomial(len(s), np.full(len(s), 1 / len(s)), size=B)[:, idx]
        mats.append((W @ dl) / W.sum(1))
    r = np.vstack(mats).mean(0)
    return float(np.mean(list(per.values()))), float(np.quantile(r, .025)), float(np.quantile(r, .975)), per


def analyse():
    rows, prior = [], []
    for m in MODELS:
        P = pd.read_csv(RES / f"preds_embcts_{m}.csv.gz")
        # sanity: A1 and A2 must reproduce the main run exactly
        main = pd.read_csv(RES / f"preds_main_{m}_lomo.csv.gz")
        for k in ("A1_platt", "A2_em"):
            x = P[P.method == k].sort_values(["day", "code_module", "code_presentation", "id_student"]).p.values
            y = main[main.method == k].sort_values(["day", "code_module", "code_presentation", "id_student"]).p.values
            print(m, k, "max |diff| vs main run:", float(np.abs(x - y).max()))
        for d in DAYS:
            g = P[P.day == d]; ref = g[g.method == "A1_platt"].reset_index(drop=True)
            for meth in ["A1c_bcts_indist", "A2_em", "A2c_em_bcts", "A2d_em_calprior"]:
                q = g[g.method == meth].reset_index(drop=True)
                assert (q.id_student.values == ref.id_student.values).all()
                pt, lo, hi, per = boot(q, ref)
                mm = pd.DataFrame([metrics(x.y.values, x.p.values) for _, x in q.groupby("code_module")]).mean()
                rows.append({"model": m, "day": d, "comparison": f"{meth} - A1_platt", "brier_diff_macro": pt, "ci_low": lo,
                             "ci_high": hi, "modules_improved": int(sum(v < 0 for v in per.values())),
                             "macro_brier": mm.brier, "macro_auroc": mm.auroc, "macro_ece": mm.ece, "macro_cal_slope": mm.cal_slope})
        mt = pd.read_csv(AN / f"embcts_meta_{m}.csv")
        prior.append({"model": m,
                      "mae_pi_s_emp": float((mt.pi_s_emp - mt.pi_t).abs().mean()),
                      "mae_em_A2": float((mt.em_A2 - mt.pi_t).abs().mean()),
                      "mae_em_A2c": float((mt.em_A2c - mt.pi_t).abs().mean()),
                      "mae_em_A2d": float((mt.em_A2d - mt.pi_t).abs().mean()),
                      "folds_extreme_A2c": int(((mt.em_A2c < .02) | (mt.em_A2c > .98)).sum()),
                      "folds_extreme_A2": int(((mt.em_A2 < .02) | (mt.em_A2 > .98)).sum()), "n_folds": len(mt)})
    R = pd.DataFrame(rows); R.to_csv(AN / "embcts_diffs.csv", index=False)
    Q = pd.DataFrame(prior); Q.to_csv(AN / "embcts_prior.csv", index=False)
    pd.set_option("display.width", 220); print(R.round(4).to_string()); print(Q.round(3).to_string())


if __name__ == "__main__":
    if not a.analyse_only:
        for m in MODELS:
            run(m)
    analyse()

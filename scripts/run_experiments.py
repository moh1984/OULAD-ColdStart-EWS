"""Main experiment runner.

Usage: python -I run_experiments.py <features_dir> <results_dir> --models lr,hgb,rf --stage main|aux
  main : protocols lomo (leave-one-module-out, student-disjoint), random (student-grouped 5-fold CV),
         temporal (2013 -> 2014, student-disjoint); full tuning inside the training boundary.
  aux  : ablation and sensitivity analyses on lomo, re-using the hyperparameters selected in 'main'.
Writes per-enrolment predictions (preds_*.csv.gz) and run metadata (meta_*.json).
Test-set labels are used only for computing metrics after all choices are made.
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
from common import (MAIN, REG, SEED, SUB, VLE, DEMO_PREFIX, Platt, brier_score_loss, em_prior_shift,
                    fit_predict, importance_weights, sample_configs, student_disjoint)

ap = argparse.ArgumentParser()
ap.add_argument("feat"); ap.add_argument("out")
ap.add_argument("--models", default="lr,hgb,rf"); ap.add_argument("--stage", default="main")
ap.add_argument("--days", default="7,14,28"); ap.add_argument("--protocols", default="lomo,random,temporal")
ap.add_argument("--transform", default="none", help="none | rank (within-presentation percentile ranks; exploratory A4)")
args = ap.parse_args()
FEAT = Path(args.feat); OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
MODELS = args.models.split(","); DAYS = [int(d) for d in args.days.split(",")]
SUFFIX = "" if args.transform == "none" else f"_{args.transform}"
LOG = open(OUT / f"log_{args.stage}{SUFFIX}_{'_'.join(MODELS)}.txt", "a")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a))
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


RANKED = [f for f in MAIN if f not in ("reg_missing", "late_registration", "no_activity", "n_due", "n_missing_due")]


def load(d, variant="base"):
    df = pd.read_csv(FEAT / f"features_d{d}_{variant}.csv.gz")
    if args.transform == "rank":
        # Unsupervised, transductive: each presentation's risk set is fully observed at the cut-off, labels unused.
        df[RANKED] = df.groupby(["code_module", "code_presentation"])[RANKED].rank(pct=True)
    return df


# ---------------- splits ----------------
def outer_splits(df, protocol):
    if protocol == "lomo":
        for m in sorted(df.code_module.unique()):
            te = df.index[df.code_module == m]
            held = set(df.loc[te, "id_student"])
            tr = df.index[(df.code_module != m) & (~df.id_student.isin(held))]
            yield m, tr, te
    elif protocol == "random":
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        for k, (tr, te) in enumerate(sgk.split(df, df.y, groups=df.id_student)):
            yield f"fold{k}", df.index[tr], df.index[te]
    elif protocol == "temporal":
        te = df.index[df.code_presentation.str.startswith("2014")]
        held = set(df.loc[te, "id_student"])
        tr = df.index[df.code_presentation.str.startswith("2013") & ~df.id_student.isin(held)]
        yield "2013to2014", tr, te


def inner_splits(dtr, protocol):
    """Inner folds for tuning and recalibration. v1.3: all protocols are student-disjoint inside the training data too."""
    if protocol == "lomo":
        sp = list(GroupKFold(n_splits=3).split(dtr, dtr.y, groups=dtr.code_module))
    elif protocol == "random":
        sp = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED).split(dtr, dtr.y, groups=dtr.id_student))
    elif protocol == "temporal":
        sp = list(GroupKFold(n_splits=3).split(dtr, dtr.y, groups=dtr.code_module + dtr.code_presentation))
    return student_disjoint(sp, dtr.id_student.values)


def oof(model, cfg, X, y, splits, w=None):
    p = np.full(len(y), np.nan)
    for tr, va in splits:
        p[va] = fit_predict(model, cfg, X[tr], y[tr], X[va], None if w is None else w[tr])
    assert not np.isnan(p).any()
    return p


def assert_disjoint(dtr, dte):
    assert not set(dtr.id_student) & set(dte.id_student), "student overlap between train and test"


# ---------------- one outer fold ----------------
def bbse_prior(p_oof, ytr, p_te, pi_s, thr=0.5):
    """Lipton et al. (2018) black-box shift estimation, binary case, hard predictions at thr."""
    yh = (p_oof >= thr).astype(int)
    C = np.array([[np.mean((yh == i) & (ytr == j)) for j in (0, 1)] for i in (0, 1)])
    mu = np.array([np.mean(p_te < thr), np.mean(p_te >= thr)])
    try:
        w = np.linalg.solve(C, mu)
    except np.linalg.LinAlgError:
        return np.nan
    q1 = np.clip(w[1] * pi_s, 0.01, 0.99)
    return float(q1)


def bayes_adjust(p, pi_s, pi_t):
    a = (pi_t / pi_s) * p; b = ((1 - pi_t) / (1 - pi_s)) * (1 - p)
    return a / (a + b)


def run_fold(model, dtr, dte, feats, protocol, cfg=None, adapt=True, rf_seeds=(), bbse=False):
    assert_disjoint(dtr, dte) if protocol != "random" else None
    if protocol == "random":
        assert not set(dtr.id_student) & set(dte.id_student)
    Xtr, ytr, Xte = dtr[feats].to_numpy(float), dtr.y.to_numpy(), dte[feats].to_numpy(float)
    splits = inner_splits(dtr, protocol)
    meta = {}
    t0 = time.time()
    if cfg is None:  # tune
        best = None
        for i, c in enumerate(sample_configs(model)):
            p = oof(model, c, Xtr, ytr, splits)
            b = brier_score_loss(ytr, p)
            if best is None or b < best[0]:
                best = (b, i, c, p)
        meta["inner_brier"], meta["cfg_index"], cfg, p_oof = best
    else:
        p_oof = oof(model, cfg, Xtr, ytr, splits)
        meta["inner_brier"] = brier_score_loss(ytr, p_oof)
    meta["cfg"] = cfg
    platt = Platt().fit(p_oof, ytr)
    pi_s = float(ytr.mean())
    p0 = fit_predict(model, cfg, Xtr, ytr, Xte)
    P = {"A0_raw": p0, "A1_platt": platt(p0)}
    if bbse:
        meta["bbse_pi_t"] = bbse_prior(platt(p_oof), ytr, P["A1_platt"], pi_s)
        P["A2b_bbse"] = bayes_adjust(P["A1_platt"], pi_s, meta["bbse_pi_t"])
    for s in rf_seeds:
        q = fit_predict(model, cfg, Xtr, ytr, Xte, seed=s)
        P[f"A0_raw_seed{s}"] = q; P[f"A1_platt_seed{s}"] = platt(q)
    if adapt:
        P["A2_em"], meta["em_pi_t"] = em_prior_shift(P["A1_platt"], pi_s)
        w, meta["ess"], meta["domain_auc"], meta["domain_auc_insample"] = importance_weights(
            Xtr, Xte, groups=np.r_[dtr.id_student.values, dte.id_student.values])
        p_oof_w = oof(model, cfg, Xtr, ytr, splits, w=w)
        platt_w = Platt().fit(p_oof_w, ytr, w=w)
        P["A3_iw"] = platt_w(fit_predict(model, cfg, Xtr, ytr, Xte, w=w))
        # baselines (model-independent, but cheap; stored once per fold under each model)
        P["B_prev"] = np.full(len(dte), pi_s)
        r_tr = (dtr.days_active_last7 == 0).to_numpy(); r_te = (dte.days_active_last7 == 0).to_numpy()
        P["B_rule"] = np.where(r_te, ytr[r_tr].mean(), ytr[~r_tr].mean())
    meta.update({"pi_s": pi_s, "n_train": int(len(dtr)), "n_test": int(len(dte)), "seconds": round(time.time() - t0, 1)})
    return P, meta


def pack(dte, P, **cols):
    base = dte[["code_module", "code_presentation", "id_student", "y", "final_result"]].copy()
    rows = []
    for k, v in P.items():
        b = base.copy(); b["method"] = k; b["p"] = v
        for c, val in cols.items():
            b[c] = val
        rows.append(b)
    return pd.concat(rows)


# ---------------- stages ----------------
def stage_main():
    for model in MODELS:
        for protocol in args.protocols.split(","):
            preds, metas = [], []
            for d in DAYS:
                df = load(d)
                for fold, tr, te in outer_splits(df, protocol):
                    dtr, dte = df.loc[tr].reset_index(drop=True), df.loc[te].reset_index(drop=True)
                    P, meta = run_fold(model, dtr, dte, MAIN, protocol, adapt=(protocol != "random"),
                                       rf_seeds=(1, 2) if (model == "rf" and protocol == "lomo") else ())
                    meta.update({"model": model, "protocol": protocol, "day": d, "fold": fold})
                    metas.append(meta); preds.append(pack(dte, P, model=model, protocol=protocol, day=d, fold=fold))
                    log(model, protocol, d, fold, f"inner_brier={meta['inner_brier']:.4f}", f"{meta['seconds']}s")
            pd.concat(preds).to_csv(OUT / f"preds_main{SUFFIX}_{model}_{protocol}.csv.gz", index=False)
            json.dump(metas, open(OUT / f"meta_main{SUFFIX}_{model}_{protocol}.json", "w"), indent=1, default=str)


def stage_aux():
    """Ablation and sensitivity on lomo, with hyperparameters fixed to those selected in the main run."""
    for model in MODELS:
        chosen = {(m["day"], m["fold"]): m["cfg"] for m in json.load(open(OUT / f"meta_main_{model}_lomo.json"))}
        variants = {
            "explore_bbse": ("base", MAIN, "bbse"),
            "abl_no_registration": ("base", [f for f in MAIN if f not in REG], None),
            "abl_no_vle": ("base", [f for f in MAIN if f not in VLE], None),
            "abl_no_submissions": ("base", [f for f in MAIN if f not in SUB], None),
            "sens_plus_demographics": ("base", None, "demo"),
            "sens_dedup_vle": ("dedup", MAIN, None),
            "sens_riskset_le": ("le", MAIN, None),
            "sens_exclude_inconsistent": ("base", MAIN, "consistent"),
        }
        preds, metas = [], []
        for name, (variant, feats, extra) in variants.items():
            for d in DAYS:
                df = load(d, variant)
                fts = feats
                if extra == "demo":
                    fts = MAIN + [c for c in df.columns if c.startswith(DEMO_PREFIX)]
                if extra == "consistent":
                    df = df[df.inconsistent_label == 0].reset_index(drop=True)
                for fold, tr, te in outer_splits(df, "lomo"):
                    dtr, dte = df.loc[tr].reset_index(drop=True), df.loc[te].reset_index(drop=True)
                    P, meta = run_fold(model, dtr, dte, fts, "lomo", cfg=chosen[(d, fold)], adapt=False, bbse=(extra == "bbse"))
                    P["A2_em"], meta["em_pi_t"] = em_prior_shift(P["A1_platt"], meta["pi_s"])
                    meta.update({"model": model, "variant": name, "day": d, "fold": fold})
                    metas.append(meta); preds.append(pack(dte, P, model=model, variant=name, day=d, fold=fold))
                    log("aux", model, name, d, fold, f"{meta['seconds']}s")
        pd.concat(preds).to_csv(OUT / f"preds_aux_{model}.csv.gz", index=False)
        json.dump(metas, open(OUT / f"meta_aux_{model}.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    import platform, sklearn
    env = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
           "sklearn": sklearn.__version__, "platform": platform.platform(), "seed": SEED}
    json.dump(env, open(OUT / "environment.json", "w"), indent=1)
    t = time.time()
    stage_main() if args.stage == "main" else stage_aux()
    log("DONE", args.stage, MODELS, f"{(time.time()-t)/60:.1f} min")

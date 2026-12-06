"""Analysis of experiment predictions. Usage: python -I analyse.py <results_dir>
Produces CSV tables in <results_dir>/analysis/ . All statistics are computed from saved predictions."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from common import metrics

R = Path(sys.argv[1]); A = R / "analysis"; A.mkdir(exist_ok=True)
B = 2000
rng = np.random.default_rng(2026)
MODELS = [m for m in ["lr", "hgb", "rf"] if all((R / f"preds_main_{m}_{p}.csv.gz").exists() for p in ("lomo", "random", "temporal"))]
MAIN_METHODS = ["B_prev", "B_rule", "A0_raw", "A1_platt", "A2_em", "A3_iw"]
print("models:", MODELS)


def load(m, prot):
    return pd.read_csv(R / f"preds_main_{m}_{prot}.csv.gz")


def per_module_metrics(df, keys):
    rows = []
    for k, g in df.groupby(keys):
        rows.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), **metrics(g.y.values, g.p.values)})
    return pd.DataFrame(rows)


def boot_brier_diff(df_a, df_b, modules_col="code_module"):
    """Paired student-cluster bootstrap of the macro-average (equal weight per module) Brier difference a-b.
    df_a and df_b must contain the same enrolments in the same order. Returns point, CI, per-module points."""
    per_mod_pt, reps = {}, []
    mats = []
    for mod, ga in df_a.groupby(modules_col, sort=True):
        gb = df_b.loc[ga.index]
        d = (ga.p.values - ga.y.values) ** 2 - (gb.p.values - gb.y.values) ** 2
        per_mod_pt[mod] = d.mean()
        stud, idx = np.unique(ga.id_student.values, return_inverse=True)
        K = len(stud)
        counts = rng.multinomial(K, np.full(K, 1 / K), size=B)
        W = counts[:, idx]
        mats.append((W @ d) / W.sum(1))
    reps = np.vstack(mats).mean(0)
    pt = float(np.mean(list(per_mod_pt.values())))
    return pt, float(np.quantile(reps, .025)), float(np.quantile(reps, .975)), per_mod_pt


summary = {}

# ---------------- main LOMO table ----------------
lomo = pd.concat([load(m, "lomo") for m in MODELS])
pm = per_module_metrics(lomo, ["model", "day", "method", "code_module"])
pm.to_csv(A / "lomo_per_module.csv", index=False)
macro = pm.groupby(["model", "day", "method"]).mean(numeric_only=True).reset_index()
macro.to_csv(A / "lomo_macro.csv", index=False)
pooled = per_module_metrics(lomo, ["model", "day", "method"])
pooled.to_csv(A / "lomo_pooled.csv", index=False)

# ---------------- RQ1: random CV vs LOMO ----------------
rows = []
for m in MODELS:
    rnd = load(m, "random"); lo = lomo[lomo.model == m]
    for d in sorted(rnd.day.unique()):
        for meth in ["A0_raw", "A1_platt"]:
            a = rnd[(rnd.day == d) & (rnd.method == meth)].set_index(["code_module", "code_presentation", "id_student"]).sort_index()
            b = lo[(lo.day == d) & (lo.method == meth)].set_index(["code_module", "code_presentation", "id_student"]).sort_index()
            assert a.index.equals(b.index)
            a = a.reset_index(); b = b.reset_index()
            ma = per_module_metrics(a, ["code_module"]).mean(numeric_only=True)
            mb = per_module_metrics(b, ["code_module"]).mean(numeric_only=True)
            pa = metrics(a.y.values, a.p.values); pb = metrics(b.y.values, b.p.values)
            pt, lo_ci, hi_ci, _ = boot_brier_diff(b, a)  # LOMO - random (positive = LOMO worse)
            rows.append({"model": m, "day": d, "method": meth,
                         "random_pooled_auroc": pa["auroc"], "lomo_pooled_auroc": pb["auroc"],
                         "random_macro_auroc": ma["auroc"], "lomo_macro_auroc": mb["auroc"],
                         "random_macro_brier": ma["brier"], "lomo_macro_brier": mb["brier"],
                         "random_macro_ece": ma["ece"], "lomo_macro_ece": mb["ece"],
                         "brier_gap_lomo_minus_random": pt, "gap_ci_low": lo_ci, "gap_ci_high": hi_ci})
rq1 = pd.DataFrame(rows); rq1.to_csv(A / "rq1_optimism_gap.csv", index=False)

# ---------------- RQ2: adaptation vs A1 (and A1 vs A0) ----------------
rows, permod = [], []
for m in MODELS:
    for d in sorted(lomo.day.unique()):
        g = lomo[(lomo.model == m) & (lomo.day == d)]
        ref = g[g.method == "A1_platt"].reset_index(drop=True)
        for meth, base in [("A0_raw", "A1_platt"), ("A2_em", "A1_platt"), ("A3_iw", "A1_platt"), ("A2_em", "A0_raw"),
                           ("A1_platt", "B_prev"), ("A1_platt", "B_rule")]:
            a = g[g.method == meth].reset_index(drop=True); b = g[g.method == base].reset_index(drop=True)
            assert (a.id_student.values == b.id_student.values).all()
            pt, l, h, pmods = boot_brier_diff(a, b)
            ece_a = per_module_metrics(a, ["code_module"]).set_index("code_module")
            ece_b = per_module_metrics(b, ["code_module"]).set_index("code_module")
            dm = np.array(list(pmods.values()))
            try:
                wp = wilcoxon(dm).pvalue
            except ValueError:
                wp = np.nan
            rows.append({"model": m, "day": d, "comparison": f"{meth} - {base}", "brier_diff_macro": pt, "ci_low": l, "ci_high": h,
                         "modules_improved": int((dm < 0).sum()), "n_modules": len(dm), "wilcoxon_p_descriptive": wp,
                         "ece_diff_macro": float((ece_a.ece - ece_b.ece).mean()),
                         "auroc_diff_macro": float((ece_a.auroc - ece_b.auroc).mean())})
            for mod, v in pmods.items():
                permod.append({"model": m, "day": d, "comparison": f"{meth} - {base}", "code_module": mod, "brier_diff": v,
                               "ece_diff": ece_a.ece[mod] - ece_b.ece[mod]})
pd.DataFrame(rows).to_csv(A / "rq2_adaptation_diffs.csv", index=False)
pd.DataFrame(permod).to_csv(A / "rq2_adaptation_per_module.csv", index=False)

# ---------------- RQ3: prior shift magnitude vs benefit; EM prior accuracy ----------------
metas = []
for m in MODELS:
    for x in json.load(open(R / f"meta_main_{m}_lomo.json")):
        metas.append(x)
meta = pd.DataFrame(metas)
true_prev = lomo[lomo.method == "A1_platt"].groupby(["model", "day", "code_module"]).y.mean().rename("pi_t").reset_index()
meta = meta.rename(columns={"fold": "code_module"}).merge(true_prev, on=["model", "day", "code_module"])
meta["shift_abs"] = (meta.pi_t - meta.pi_s).abs()
meta["em_abs_err"] = (meta.em_pi_t - meta.pi_t).abs()
pmd = pd.DataFrame(permod)
x = pmd[pmd.comparison == "A2_em - A1_platt"].merge(meta, on=["model", "day", "code_module"])
rho, p = spearmanr(x.shift_abs, x.brier_diff)
summary["rq3_spearman_shift_vs_em_gain"] = {"rho": rho, "p": p, "n": len(x)}
x2 = pmd[pmd.comparison == "A3_iw - A1_platt"].merge(meta, on=["model", "day", "code_module"])
rho2, p2 = spearmanr(x2.domain_auc, x2.brier_diff)
summary["rq3_spearman_domainauc_vs_iw_gain"] = {"rho": rho2, "p": p2, "n": len(x2)}
meta[["model", "day", "code_module", "pi_s", "pi_t", "em_pi_t", "shift_abs", "em_abs_err", "ess", "domain_auc", "domain_auc_insample",
      "inner_brier", "cfg", "seconds", "n_train", "n_test"]].to_csv(A / "lomo_fold_meta.csv", index=False)
x[["model", "day", "code_module", "shift_abs", "brier_diff"]].to_csv(A / "rq3_shift_vs_gain.csv", index=False)
# naive prior estimate (mean of A1 probabilities) vs EM estimate
mp = lomo[lomo.method == "A1_platt"].groupby(["model", "day", "code_module"]).p.mean().rename("mean_p_a1").reset_index()
meta = meta.merge(mp, on=["model", "day", "code_module"])
summary["prior_estimation"] = {
    "mae_source_prior": float((meta.pi_s - meta.pi_t).abs().mean()),
    "mae_mean_A1": float((meta.mean_p_a1 - meta.pi_t).abs().mean()),
    "mae_em": float(meta.em_abs_err.mean()),
}

# ---------------- temporal ----------------
tmp_rows = []
for m in MODELS:
    t = load(m, "temporal")
    for (d, meth), g in t.groupby(["day", "method"]):
        mm = per_module_metrics(g, ["code_module"]).mean(numeric_only=True)
        tmp_rows.append({"model": m, "day": d, "method": meth, "macro_brier": mm["brier"], "macro_auroc": mm["auroc"],
                         "macro_ece": mm["ece"], **{f"pooled_{k}": v for k, v in metrics(g.y.values, g.p.values).items()
                                                  if k in ("brier", "auroc", "ece")}})
    per_module_metrics(t, ["model", "day", "method", "code_module"]).to_csv(A / f"temporal_per_module_{m}.csv", index=False)
pd.DataFrame(tmp_rows).to_csv(A / "temporal_macro.csv", index=False)

# ---------------- RF seed variability ----------------
if "rf" in MODELS:
    rf = lomo[lomo.model == "rf"]
    s = []
    for meth in ["A0_raw", "A1_platt"]:
        for tag in ["", "_seed1", "_seed2"]:
            g = rf[rf.method == meth + tag]
            mm = per_module_metrics(g, ["day", "code_module"]).groupby("day").mean(numeric_only=True)
            for d, r in mm.iterrows():
                s.append({"method": meth, "seed": tag or "_seed0", "day": d, "macro_brier": r.brier, "macro_auroc": r.auroc})
    pd.DataFrame(s).to_csv(A / "rf_seed_variability.csv", index=False)

# ---------------- outcome-type analysis (Fail vs Withdrawn) ----------------
ot = []
for (m, d), g in lomo[lomo.method == "A1_platt"].groupby(["model", "day"]):
    for mod, gm in g.groupby("code_module"):
        k = max(1, int(round(.15 * len(gm))))
        top = gm.sort_values("p", ascending=False, kind="stable").head(k)
        for res in ["Withdrawn", "Fail"]:
            n_res = (gm.final_result == res).sum()
            ot.append({"model": m, "day": d, "code_module": mod, "outcome": res,
                       "recall_top15": (top.final_result == res).sum() / max(1, n_res),
                       "mean_p": gm.loc[gm.final_result == res, "p"].mean()})
pd.DataFrame(ot).groupby(["model", "day", "outcome"]).mean(numeric_only=True).reset_index().to_csv(A / "outcome_type.csv", index=False)

# ---------------- aux (ablation / sensitivity) ----------------
aux_rows = []
for m in MODELS:
    f = R / f"preds_aux_{m}.csv.gz"
    if not f.exists():
        continue
    ax = pd.read_csv(f)
    for (v, d, meth), g in ax.groupby(["variant", "day", "method"]):
        mm = per_module_metrics(g, ["code_module"]).mean(numeric_only=True)
        aux_rows.append({"model": m, "variant": v, "day": d, "method": meth, "macro_brier": mm["brier"],
                         "macro_auroc": mm["auroc"], "macro_ece": mm["ece"]})
    for d in sorted(lomo.day.unique()):
        for meth in ["A1_platt", "A2_em"]:
            g = lomo[(lomo.model == m) & (lomo.day == d) & (lomo.method == meth)]
            mm = per_module_metrics(g, ["code_module"]).mean(numeric_only=True)
            aux_rows.append({"model": m, "variant": "main", "day": d, "method": meth, "macro_brier": mm["brier"],
                             "macro_auroc": mm["auroc"], "macro_ece": mm["ece"]})
if aux_rows:
    pd.DataFrame(aux_rows).to_csv(A / "aux_macro.csv", index=False)

# ---------------- cost ----------------
cost = []
for m in MODELS:
    for prot in ["lomo", "random", "temporal"]:
        for x in json.load(open(R / f"meta_main_{m}_{prot}.json")):
            cost.append({"model": m, "protocol": prot, "day": x["day"], "seconds": x["seconds"], "n_train": x["n_train"]})
pd.DataFrame(cost).groupby(["model", "protocol"]).agg(total_seconds=("seconds", "sum"), mean_fold_seconds=("seconds", "mean")).reset_index().to_csv(A / "cost.csv", index=False)

json.dump(summary, open(A / "summary.json", "w"), indent=1, default=float)
print(json.dumps(summary, indent=1, default=float))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(macro[macro.method.isin(MAIN_METHODS)][["model", "day", "method", "brier", "auroc", "auprc", "ece", "cal_intercept", "cal_slope", "recall_top15"]].round(4).to_string())
print(rq1.round(4).to_string())
print(pd.read_csv(A / "rq2_adaptation_diffs.csv").round(4).to_string())
print(pd.read_csv(A / "temporal_macro.csv").round(4).to_string())

# =============== exploratory analyses (added after the main LR results; labelled exploratory) ===============
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from common import logit

def oracle_recal(g, seed=2026):
    """Diagnostic only: 2-fold student-grouped cross-fitted logistic recalibration using TARGET labels."""
    out = np.zeros(len(g))
    sgk = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    z = logit(g.p.values)[:, None]; y = g.y.values
    for tr, te in sgk.split(z, y, groups=g.id_student.values):
        out[te] = LogisticRegression(C=1e6, max_iter=5000).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
    return out

exp_rows, exp_permod, prior_rows = [], [], []
for m in MODELS:
    mm = meta[meta.model == m].set_index(["day", "code_module"])
    for d in sorted(lomo.day.unique()):
        ref = lomo[(lomo.model == m) & (lomo.day == d) & (lomo.method == "A1_platt")].reset_index(drop=True)
        cands = {}
        # O1 oracle prior, O2 oracle recalibration (per module)
        o1 = np.zeros(len(ref)); o2 = np.zeros(len(ref))
        for mod, g in ref.groupby("code_module"):
            pi_s = mm.loc[(d, mod), "pi_s"]; pi_t = g.y.mean()
            a = (pi_t / pi_s) * g.p.values; b = ((1 - pi_t) / (1 - pi_s)) * (1 - g.p.values)
            o1[g.index] = a / (a + b); o2[g.index] = oracle_recal(g)
        cands["O1_oracle_prior"] = o1; cands["O2_oracle_recal"] = o2
        # A2b BBSE (aux run)
        f = R / f"preds_aux_{m}.csv.gz"
        if f.exists():
            ax = pd.read_csv(f); ax = ax[(ax.variant == "explore_bbse") & (ax.day == d)]
            a1x = ax[ax.method == "A1_platt"].reset_index(drop=True)
            if len(a1x) == len(ref) and (a1x.id_student.values == ref.id_student.values).all():
                cands["A1_refit_check"] = a1x.p.values
                cands["A2b_bbse"] = ax[ax.method == "A2b_bbse"].p.values
                mx = [x for x in json.load(open(R / f"meta_aux_{m}.json")) if x["variant"] == "explore_bbse" and x["day"] == d]
                for x in mx:
                    prior_rows.append({"model": m, "day": d, "code_module": x["fold"], "bbse_pi_t": x["bbse_pi_t"]})
        # A4 rank (separate main run)
        f = R / f"preds_main_rank_{m}_lomo.csv.gz"
        if f.exists():
            rk = pd.read_csv(f); rk = rk[rk.day == d]
            for meth in ["A0_raw", "A1_platt", "A2_em", "A3_iw"]:
                q = rk[rk.method == meth].reset_index(drop=True)
                assert (q.id_student.values == ref.id_student.values).all()
                cands[f"A4_rank_{meth}"] = q.p.values
        for name, p in cands.items():
            a = ref.copy(); a["p"] = p
            pt, l, h, pmods = boot_brier_diff(a, ref)
            ma = per_module_metrics(a, ["code_module"]).set_index("code_module")
            mb = per_module_metrics(ref, ["code_module"]).set_index("code_module")
            dm = np.array(list(pmods.values()))
            exp_rows.append({"model": m, "day": d, "comparison": f"{name} - A1_platt", "brier_diff_macro": pt, "ci_low": l, "ci_high": h,
                             "modules_improved": int((dm < 0).sum()), "macro_brier": float(ma.brier.mean()),
                             "macro_auroc": float(ma.auroc.mean()), "macro_ece": float(ma.ece.mean()),
                             "macro_cal_intercept": float(ma.cal_intercept.mean()), "macro_cal_slope": float(ma.cal_slope.mean()),
                             "ece_diff_macro": float((ma.ece - mb.ece).mean()), "auroc_diff_macro": float((ma.auroc - mb.auroc).mean())})
            for mod, v in pmods.items():
                exp_permod.append({"model": m, "day": d, "comparison": f"{name} - A1_platt", "code_module": mod, "brier_diff": v})
pd.DataFrame(exp_rows).to_csv(A / "explore_diffs.csv", index=False)
pd.DataFrame(exp_permod).to_csv(A / "explore_per_module.csv", index=False)
if prior_rows:
    pr = pd.DataFrame(prior_rows).merge(meta[["model", "day", "code_module", "pi_s", "pi_t", "em_pi_t", "mean_p_a1"]], on=["model", "day", "code_module"])
    pr.to_csv(A / "prior_estimates.csv", index=False)
    summary["prior_estimation_mae_by_model"] = pr.assign(
        src=(pr.pi_s - pr.pi_t).abs(), meanp=(pr.mean_p_a1 - pr.pi_t).abs(), em=(pr.em_pi_t - pr.pi_t).abs(),
        bbse=(pr.bbse_pi_t - pr.pi_t).abs()).groupby("model")[["src", "meanp", "em", "bbse"]].mean().round(4).to_dict()
# domain separability summary
summary["domain_auc_by_day"] = meta.groupby("day").domain_auc.agg(["min", "median", "max"]).round(3).to_dict()
summary["domain_auc_insample_by_day"] = meta.groupby("day").domain_auc_insample.agg(["min", "median", "max"]).round(3).to_dict()
summary["ess_frac_by_day"] = (meta.ess / meta.n_train).groupby(meta.day).agg(["min", "median", "max"]).round(3).to_dict()
json.dump(summary, open(A / "summary.json", "w"), indent=1, default=float)
print(pd.DataFrame(exp_rows).round(4).to_string())
print(json.dumps({k: summary[k] for k in summary if k.startswith(("prior", "domain", "ess"))}, indent=1, default=float))


# =============== v1.3: leave-one-module-out jackknife of every module-averaged Brier difference ===============
# For each comparison, the module-averaged difference is recomputed seven times, each time leaving one held-out
# module out, to show whether any single module drives the conclusion.
jk = []
src = [("rq2", pd.read_csv(A / "rq2_adaptation_per_module.csv")), ("explore", pd.DataFrame(exp_permod))]
for name, dfp in src:
    for (m, d, comp), g in dfp.groupby(["model", "day", "comparison"]):
        v = g.set_index("code_module").brier_diff
        loo = [float(v.drop(k).mean()) for k in v.index]
        jk.append({"source": name, "model": m, "day": d, "comparison": comp, "full": float(v.mean()),
                   "jk_min": min(loo), "jk_max": max(loo), "sign_stable": bool((np.sign(loo) == np.sign(v.mean())).all()),
                   "most_influential_module": v.index[int(np.argmax([abs(x - v.mean()) for x in loo]))]})
# RQ1 gap per module (LOMO - random) for A1
for m in MODELS:
    rnd = load(m, "random"); lo = lomo[lomo.model == m]
    for d in sorted(rnd.day.unique()):
        a = rnd[(rnd.day == d) & (rnd.method == "A1_platt")].set_index(KEYS := ["code_module", "code_presentation", "id_student"]).sort_index().reset_index()
        b = lo[(lo.day == d) & (lo.method == "A1_platt")].set_index(KEYS).sort_index().reset_index()
        v = pd.Series({mod: float((((gb.p - gb.y) ** 2).values - ((a.loc[gb.index].p - a.loc[gb.index].y) ** 2).values).mean())
                       for mod, gb in b.groupby("code_module")})
        loo = [float(v.drop(k).mean()) for k in v.index]
        jk.append({"source": "rq1", "model": m, "day": d, "comparison": "A1 LOMO - random", "full": float(v.mean()),
                   "jk_min": min(loo), "jk_max": max(loo), "sign_stable": bool((np.sign(loo) == np.sign(v.mean())).all()),
                   "most_influential_module": v.index[int(np.argmax([abs(x - v.mean()) for x in loo]))]})
J = pd.DataFrame(jk); J.to_csv(A / "jackknife_lomo.csv", index=False)
summary["jackknife_sign_stable_share"] = J.groupby(["source", "comparison"]).sign_stable.mean().round(3).to_dict()
summary["jackknife_sign_stable_share"] = {f"{k[0]}|{k[1]}": v for k, v in summary["jackknife_sign_stable_share"].items()}
json.dump(summary, open(A / "summary.json", "w"), indent=1, default=float)
print(J.round(4).to_string())

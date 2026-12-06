"""Shared definitions: features, models, search spaces, adaptation methods, metrics."""
import numpy as np
from scipy.optimize import brentq
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

KEY = ["code_module", "code_presentation", "id_student"]
REG = ["num_of_prev_attempts", "studied_credits", "reg_days_before_start", "reg_missing", "late_registration"]
VLE = ["clicks_total", "sites_distinct", "clicks_pre", "days_active_pre", "clicks_in", "days_active_in",
       "clicks_last7", "days_active_last7", "clicks_content", "clicks_forum", "clicks_homepage", "clicks_other",
       "clicks_quiz", "clicks_resource", "clicks_subpage", "no_activity", "days_since_active", "frac_days_active_in"]
SUB = ["n_due", "n_submitted", "n_missing_due"]
MAIN = REG + VLE + SUB
DEMO_PREFIX = "demo_"
SEED = 2026
N_CONFIGS = 10  # tuning budget per model (identical for all models)


def sample_configs(model, n=N_CONFIGS, seed=SEED):
    rng = np.random.default_rng(seed + {"lr": 1, "hgb": 2, "rf": 3}[model])
    cfgs = []
    for i in range(n):
        if model == "lr":
            cfgs.append({"C": 1.0} if i == 0 else {"C": float(10 ** rng.uniform(-3, 1))})
        elif model == "hgb":
            cfgs.append({"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31, "min_samples_leaf": 20,
                         "l2_regularization": 0.0} if i == 0 else {
                "learning_rate": float(10 ** rng.uniform(np.log10(0.02), np.log10(0.2))),
                "max_iter": int(rng.choice([100, 200, 400])), "max_leaf_nodes": int(rng.choice([15, 31, 63])),
                "min_samples_leaf": int(rng.choice([20, 50, 100, 200])), "l2_regularization": float(rng.uniform(0, 1))})
        elif model == "rf":
            cfgs.append({"min_samples_leaf": 10, "max_features": "sqrt", "max_depth": None} if i == 0 else {
                "min_samples_leaf": int(rng.choice([1, 5, 10, 20, 50])),
                "max_features": [ "sqrt", 0.3, 0.5][int(rng.integers(3))],
                "max_depth": [None, 10, 20][int(rng.integers(3))]})
    return cfgs


def make_model(model, cfg, seed=0):
    if model == "lr":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                         ("clf", LogisticRegression(C=cfg["C"], max_iter=5000))])
    if model == "hgb":
        return Pipeline([("clf", HistGradientBoostingClassifier(early_stopping=False, random_state=seed, **cfg))])
    if model == "rf":
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("clf", RandomForestClassifier(n_estimators=100, max_samples=0.5, n_jobs=1,
                                                        random_state=seed, **cfg))])
    raise ValueError(model)


def fit_predict(model, cfg, Xtr, ytr, Xte, w=None, seed=0):
    m = make_model(model, cfg, seed)
    if w is None:
        m.fit(Xtr, ytr)
    else:
        m.fit(Xtr, ytr, clf__sample_weight=w)
    return m.predict_proba(Xte)[:, 1]


EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class Platt:
    """Logistic recalibration on the logit of the base score (fit on out-of-fold source predictions)."""
    def fit(self, p, y, w=None):
        self.m = LogisticRegression(C=1e6, max_iter=5000).fit(logit(p)[:, None], y, sample_weight=w)
        return self

    def __call__(self, p):
        return self.m.predict_proba(logit(p)[:, None])[:, 1]


def em_prior_shift(p, pi_s, tol=1e-8, max_iter=10000):
    """Saerens, Latinne & Decaestecker (2002): adjust calibrated posteriors to an unknown new prior via EM.
    Uses only unlabelled target predictions. Returns adjusted probabilities and the estimated target prior."""
    p = np.clip(p, EPS, 1 - EPS)
    pi = pi_s
    for _ in range(max_iter):
        a = (pi / pi_s) * p
        b = ((1 - pi) / (1 - pi_s)) * (1 - p)
        q = a / (a + b)
        new = q.mean()
        if abs(new - pi) < tol:
            pi = new
            break
        pi = new
    a = (pi / pi_s) * p; b = ((1 - pi) / (1 - pi_s)) * (1 - p)
    return a / (a + b), float(pi)


def student_disjoint(splits, students):
    """v1.3: remove from each inner training part every student who also appears in the inner validation part,
    so that inner folds (used for tuning and recalibration) are student-disjoint like the outer folds."""
    students = np.asarray(students)
    out = []
    for tr, va in splits:
        held = set(students[va])
        tr = np.asarray([i for i in tr if students[i] not in held])
        assert not set(students[tr]) & held
        out.append((tr, np.asarray(va)))
    return out


def domain_auc_oof(X, d, groups=None):
    """v1.3.1: out-of-fold AUROC of the logistic domain classifier, 5-fold stratified cross-fitting grouped by student
    (a student enrolled in several source modules never appears in both the fitting and the evaluation part)."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    clf = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=1.0, max_iter=5000))])
    cv = StratifiedKFold(5, shuffle=True, random_state=2026) if groups is None else StratifiedGroupKFold(5, shuffle=True, random_state=2026)
    p = np.zeros(len(d))
    for tr, te in cv.split(X, d, groups):
        p[te] = clf.fit(X[tr], d[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(d, p)


def importance_weights(Xs, Xt, clip_q=0.99, groups=None):
    """Covariate-shift weights w(x) ~ p_t(x)/p_s(x) from a logistic domain classifier (source=0, target=1).
    Weights are clipped at the clip_q quantile and normalised to mean 1 over the source sample."""
    X = np.vstack([Xs, Xt]); d = np.r_[np.zeros(len(Xs)), np.ones(len(Xt))]
    dc = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                   ("clf", LogisticRegression(C=1.0, max_iter=5000))]).fit(X, d)
    pt = np.clip(dc.predict_proba(Xs)[:, 1], EPS, 1 - EPS)
    w = pt / (1 - pt) * (len(Xs) / len(Xt))
    w = np.minimum(w, np.quantile(w, clip_q))
    w = w / w.mean()
    ess = w.sum() ** 2 / (w ** 2).sum()
    # separability is reported out of fold (v1.3), with folds grouped by student (v1.3.1); in-sample value kept for comparison
    try:
        dauc_in = roc_auc_score(d, dc.predict_proba(X)[:, 1])
        dauc = domain_auc_oof(X, d, groups)
    except ValueError:
        dauc = dauc_in = np.nan
    return w, float(ess), float(dauc), float(dauc_in)


# ---------------- metrics ----------------
def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def cal_intercept(y, p):
    """Calibration-in-the-large: a such that mean(sigmoid(a + logit p)) = mean(y)."""
    z = logit(p)
    f = lambda a: sigmoid(a + z).mean() - y.mean()
    try:
        return brentq(f, -20, 20)
    except ValueError:
        return np.nan


def cal_slope(y, p):
    if len(np.unique(y)) < 2:
        return np.nan
    return float(LogisticRegression(C=1e6, max_iter=5000).fit(logit(p)[:, None], y).coef_[0, 0])


def topk(y, p, frac=0.15):
    k = max(1, int(round(frac * len(p))))
    order = np.argsort(-p, kind="stable")[:k]
    tp = y[order].sum()
    return tp / max(1, y.sum()), tp / k


def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p)
    out = {"n": int(len(y)), "prev": float(y.mean()), "mean_p": float(p.mean()), "brier": brier_score_loss(y, p),
           "ece": ece(y, p), "cal_intercept": cal_intercept(y, p), "cal_slope": cal_slope(y, p)}
    if len(np.unique(y)) == 2:
        out["auroc"] = roc_auc_score(y, p); out["auprc"] = average_precision_score(y, p)
    else:
        out["auroc"] = np.nan; out["auprc"] = np.nan
    out["recall_top15"], out["precision_top15"] = topk(y, p)
    return out

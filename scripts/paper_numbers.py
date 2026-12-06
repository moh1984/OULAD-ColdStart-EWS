"""Export every number used in the paper from the analysis outputs into one JSON file.
Usage: python -I paper_numbers.py <results_dir> <out_json>"""
import json
import sys
from pathlib import Path

import pandas as pd

R = Path(sys.argv[1]); A = R / "analysis"; OUT = Path(sys.argv[2])


def recs(name, **filt):
    f = A / name
    if not f.exists():
        return []
    df = pd.read_csv(f)
    for k, v in filt.items():
        df = df[df[k].isin(v)]
    return json.loads(df.to_json(orient="records"))


N = {
    "macro": recs("lomo_macro.csv"),
    "per_module": recs("lomo_per_module.csv", method=["A1_platt", "A0_raw"]),
    "rq1": recs("rq1_optimism_gap.csv"),
    "rq2": recs("rq2_adaptation_diffs.csv"),
    "rq2_per_module": recs("rq2_adaptation_per_module.csv"),
    "explore": recs("explore_diffs.csv"),
    "explore_per_module": recs("explore_per_module.csv"),
    "temporal": recs("temporal_macro.csv"),
    "aux": recs("aux_macro.csv"),
    "rf_seeds": recs("rf_seed_variability.csv"),
    "cost": recs("cost.csv"),
    "outcome": recs("outcome_type.csv"),
    "fold_meta": recs("lomo_fold_meta.csv"),
    "prior_estimates": recs("prior_estimates.csv"),
    "summary": json.load(open(A / "summary.json")),
    "environment": json.load(open(R / "environment.json")),
}
OUT.write_text(json.dumps(N, indent=1))
print("exported", {k: (len(v) if isinstance(v, list) else "dict") for k, v in N.items()})

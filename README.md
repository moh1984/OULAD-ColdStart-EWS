# Cold-start early warning on OULAD: code and results

Reproduction package (code version 1.3) for the manuscript *"Early warning in a newly launched course: Evaluating transferred risk models and label-free corrections in online higher education"*.

All numbers, tables and figures in the manuscript are produced by the scripts in this repository from the public OULAD files.

## 1. Data

OULAD, CC-BY 4.0. We used the UCI Machine Learning Repository deposit: https://doi.org/10.24432/C5KK69

* Archive: `open_university_learning_analytics_dataset.zip`, 46,748,244 bytes
* MD5: `ea9f1293b549c3a93b70b8d349b442e2`
* The version 1.3 results were produced from a second copy of the same seven CSV files (archive of 44,198,573 bytes,
  MD5 `2f9ff3d99a567bfa2d27b56e748bc82f`). Archive checksums differ between copies; the contents are verified by
  `scripts/audit_oulad.py` and `scripts/verify_numbers.py` against every count in the data descriptor.
* SHA-256 of the seven CSV files used for version 1.3 (other copies may differ in line endings or encoding):

  | File | SHA-256 |
  |---|---|
  | assessments.csv | `8cc738fb88ad760571d6f2a23059bfee0ffcae3bcd830514c9cbd5c6d5a046f1` |
  | courses.csv | `4f16eee7454b15e109b0a21a0e43be820e6846ed6f9301bb7feb5ab5ad737a75` |
  | studentAssessment.csv | `fd5320786328d05af841ee7dd4b5871b9dada3b9fe9d6a3642b2f42635510a6e` |
  | studentInfo.csv | `7e6f3e474a5eee00639d2a414a6c7e928745823c2d2c2563ca1780145f99b0d6` |
  | studentRegistration.csv | `0d32676285372aaf2e7a80304e5b274b4fba24313e2ca4c04317225e1ec90170` |
  | studentVle.csv | `52668253d876c5becbcb72185977152700cecab2942aca807fecc3dd54b937f0` |
  | vle.csv | `d1b28303dea802ad87b4484e1196e878e06824850b9a4fe8aa34693439fe87e9` |

The data are **not** redistributed here. Unzip the archive so that the seven CSV files sit directly in `oulad_raw/`.

## 2. Environment

* Python packages (exact versions used): `pip install -r requirements.txt`
* Node.js and `npm install` are needed only to rebuild the manuscript files in `paper/manuscript_build/`:
  `python -I derive.py ../paper_numbers.json ../../results/analysis values.json`, then
  `node build_manuscript.js out.docx` and `node make_tex.js main.tex`.
* Runs on CPU only; no GPU is needed. The full pipeline took about 2 hours on 2 CPU cores.
* Set `OMP_NUM_THREADS=1` when running several processes at once. Gradient boosting is multithreaded and slows down sharply under oversubscription.

## 3. Running

```bash
./run_all.sh                 # complete pipeline (audit -> features -> experiments -> analysis -> figures -> checks)
```

Individual steps, if you only need part of it:

| Step | Command | Output |
|---|---|---|
| Data audit (Additional file 1, Section A) | `python -I scripts/audit_oulad.py oulad_raw audit` | `audit/audit_report.json` |
| Risk-set check vs. Lim (2026) | `python -I scripts/audit_riskset.py oulad_raw audit/audit_riskset_lt.json` | cohort sizes per cut-off |
| Duplicate / boundary details | `python -I scripts/audit_duplicates.py oulad_raw` | printed |
| Features (days 7/14/28) | `python -I scripts/features.py oulad_raw features` | `features/*.csv.gz` |
| Main experiments | `python -I scripts/run_experiments.py features results --models lr --stage main` (repeat for `hgb`, `rf`) | `results/preds_main_*`, `results/meta_main_*` |
| Ablation / sensitivity / BBSE | `... --stage aux` | `results/preds_aux_*` |
| Within-presentation ranks (A4) | `... --stage main --protocols lomo --transform rank` | `results/preds_main_rank_*` |
| Analysis | `python -I scripts/analyse.py results` | `results/analysis/*.csv` |
| Figures 1–2 | `python -I scripts/figures.py results paper/figs` | `paper/figs/*.png` |
| Numbers used in the paper | `python -I scripts/paper_numbers.py results paper/paper_numbers.json` | `paper/paper_numbers.json` |
| EM with bias-corrected calibration (Additional file 1, Table D4) | `python -I scripts/em_bcts.py features results --models lr,hgb,rf` | `results/analysis/embcts_*.csv` |
| Label-shift bound (Discussion) | `python -I scripts/label_shift_bound.py results` | printed |
| Separability recomputed with student-grouped folds (v1.3.1) | `python -I scripts/recompute_domain_auc.py features results` | updates `domain_auc` in `results/meta_main_*` |
| Independent checks | `python -I scripts/verify_numbers.py oulad_raw results paper/paper_numbers.json` | `ALL CHECKS PASSED` (non-zero exit code on failure) |
| Leakage tests | `python -I scripts/test_leakage.py oulad_raw features` | `ALL LEAKAGE TESTS PASSED` |

## 4. Repository layout

```
scripts/   audit, features, experiments (common.py, run_experiments.py), analysis, figures, checks
results/   environment.json, per-fold metadata (selected hyperparameters, timings), logs, analysis/*.csv
audit/     audit outputs
paper/     paper_numbers.json, figures, manuscript_build/ (manuscript text, tables and values generated from the results)
```

`results/preds_*.csv.gz` (about 140 MB) hold every out-of-sample prediction. They are not tracked in git; they are regenerated by the experiment step and are attached as assets to the GitHub release of this version.

## 5. Reproducibility notes

* Seed 2026 is used for all splits and configuration sampling. The selected RF models were also refitted with seeds 1 and 2.
* Student-disjointness and the rule that features use only records dated strictly before the cut-off are enforced by assertions in code.
* Test labels are used only to compute metrics and for the clearly labelled oracle diagnostics (O1, O2).
* A clean re-run of the audit, the feature construction and all logistic-regression experiments reproduced the stored outputs exactly: identical audit JSON, identical feature tables, and a maximum absolute difference of 0 in predicted probabilities.
* `paper/paper_numbers.json` holds every number reported in the manuscript; the manuscript tables and results-dependent numbers are generated from it.
* `scripts/verify_numbers.py` exits with a non-zero status if any check fails.

## 6. Changes in version 1.3 and 1.3.1

* Risk set: an enrolment enters the risk set at cut-off day d only if it was registered before day d
  (previously, enrolments registered on or after the cut-off were included: 93 / 59 / 18 at days 7 / 14 / 28).
* Inner folds for tuning and recalibration are student-disjoint in every protocol (previously, in the
  leave-one-module-out and temporal protocols they were grouped by module only). Outer folds were always student-disjoint.
* Module separability (domain-classifier AUROC) is reported out of fold; the in-sample value is kept for comparison.
* New: leave-one-module-out jackknife of every module-averaged comparison (`results/analysis/jackknife_lomo.csv`).
* `verify_numbers.py` returns a non-zero exit code on failure.

### Version 1.3.1
* Module separability is computed with out-of-fold cross-fitting grouped by student (`common.domain_auc_oof`), so a
  student enrolled in several source modules is never in both parts. Only this reported diagnostic changes; the stored
  values were updated with `scripts/recompute_domain_auc.py` (the previous values are kept as `domain_auc_ungrouped_v1_3`).
* Enrolments without a registration date (45; 9 / 7 / 7 in the risk sets at days 7 / 14 / 28) are kept and treated as registered.
* `verify_numbers.py` now checks all three cut-off days, all main methods, all pre-specified differences and the RQ1 gap.
* `paper/Additional_file_1.pdf` is included.

## 7. Licence and citation

Code: see `LICENSE`; citation metadata in `CITATION.cff`. Data: CC-BY 4.0, cite Kuzilek et al. (2017), https://doi.org/10.1038/sdata.2017.171.
[AUTHOR INPUT: add the manuscript citation once published.]

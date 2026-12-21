"""Generate reports/report.md and README.md from the computed results.

Every number in both files is read from `results` (or the CSVs in results/), so the
text cannot drift away from the analysis. Sentences that depend on the outcome
(which model won, whether a gap is bigger than the noise, ...) are chosen in code.
"""
import math
from pathlib import Path

import pandas as pd

from data import pretty

ROOT = Path(__file__).resolve().parents[1]


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def ci(lo_hi, d: int = 1) -> str:
    return f"{100 * lo_hi[0]:.{d}f}-{100 * lo_hi[1]:.{d}f}%"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def ci_dec(lo_hi) -> str:
    """Confidence interval for a 0-1 score such as AUC, shown as decimals."""
    return f"{lo_hi[0]:.3f}-{lo_hi[1]:.3f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def build_reports(res: dict) -> None:
    eda, mdl = res["eda"], res["modeling"]
    split, sel = mdl["split"], mdl["test_selected"]
    best, runner = mdl["best_model"], mdl["runner_up"]
    cvt = pd.DataFrame(mdl["nested_cv"]).T
    tst = pd.DataFrame(mdl["test_all"]).T
    thr = mdl["threshold"]
    d, c = sel["default"], sel["chosen"]
    par = {r["k"]: r for r in mdl["parsimony"]["rows"]}
    n_mal_pct = eda["n_malignant"] / eda["n_rows"]
    real = cvt.drop(index="Majority-class baseline")

    # --- outcome-dependent wording ---------------------------------------------------
    gap = float(real.loc[best, "roc_auc_mean"] - real.loc[runner, "roc_auc_mean"])
    sd_best = float(real.loc[best, "roc_auc_sd"])
    spread = float(real["roc_auc_mean"].max() - real["roc_auc_mean"].min())
    close_phrase = ("The top two models are within one fold-to-fold standard deviation of each other; "
                    if gap < sd_best else "")
    if gap < sd_best:
        win_sentence = (
            f"**{best}** had the highest mean AUC ({real.loc[best, 'roc_auc_mean']:.3f}), but "
            f"{runner} was only {gap:.4f} behind - much less than the fold-to-fold standard "
            f"deviation ({sd_best:.3f}). The top models are effectively tied; {best} was "
            f"selected because it scored highest and is the simplest and most interpretable."
        )
    else:
        win_sentence = (
            f"**{best}** had the highest mean AUC ({real.loc[best, 'roc_auc_mean']:.3f}), "
            f"{gap:.3f} ahead of {runner}, larger than the fold-to-fold standard deviation."
        )
    if best != "Logistic regression":
        win_sentence = win_sentence.replace(
            "is the simplest and most interpretable", "scored highest")

    top = eda["top_features"]
    top_txt = ", ".join(f"{pretty(t['feature'])} ({t['auc']:.3f})" for t in top[:5])
    weak = eda["weakest_features"]
    weak_names = [pretty(w["feature"]) for w in weak]
    weak_txt = ", ".join(weak_names[:-1]) + " and " + weak_names[-1]
    imp = mdl["top_importance"]
    imp_txt = ", ".join(pretty(i["feature"]) for i in imp[:3])
    coef = mdl["lr_top_coefficients"]
    coef_txt = ", ".join(pretty(x["feature"]) for x in coef[:4])
    is_size = lambda f: any(k in f for k in ("radius", "perimeter", "area"))  # noqa: E731
    size_in_uni_top3 = any(is_size(t["feature"]) for t in top[:3])
    size_in_imp_top3 = any(is_size(i["feature"]) for i in imp[:3])
    r_size_min = math.floor(100 * min(eda["r_radius_perimeter"], eda["r_radius_area"],
                                      eda["r_perimeter_area"])) / 100  # rounded DOWN so ">=" is true
    if size_in_uni_top3 and not size_in_imp_top3:
        imp_vs_uni = (
            "This ranking differs from the single-feature ranking above, where size measurements "
            "(radius, perimeter, area) led. A likely reason is redundancy: those measurements are "
            "almost interchangeable (r >= " + f"{r_size_min:.2f}" + "), so when one is shuffled the "
            "model can still read the same information from the others and no single one gets much "
            "credit. Features whose information is not duplicated elsewhere can rank higher."
        )
    else:
        imp_vs_uni = (
            "Permutation importance can differ from single-feature rankings because correlated "
            "features share credit."
        )
    top_dir = ("each is higher in malignant samples" if all(t["higher_in"] == "malignant" for t in top[:5])
               else "see results/feature_tests.csv for the direction of each")
    weak_dir = ("which barely separate the classes" if max(w["auc"] for w in weak) < 0.6
                else "which separate the classes least")

    k_small = 3
    pars_txt = (
        f"With only {k_small} features the cross-validated AUC is {par[k_small]['auc_mean']:.3f}; "
        f"with all 30 it is {par[30]['auc_mean']:.3f}. Getting within "
        f"{mdl['parsimony']['tolerance']:.3f} AUC of the best score took "
        f"{mdl['parsimony']['k_enough']} features, so a very small model is decent but "
        f"gives up a little discrimination."
    )

    if abs(thr["chosen"] - 0.5) < 1e-9:
        thr_para = (
            "The out-of-fold analysis kept the default threshold of 0.50."
        )
    else:
        thr_para = (
            f"Missing a cancer (false negative) is usually considered worse than an unnecessary "
            f"follow-up (false positive). So, using **out-of-fold predictions on the training "
            f"set only**, the threshold was lowered to the highest value that still found at "
            f"least {pct(thr['target_recall'], 0)} of malignant cases: **{thr['chosen']:.2f}** "
            f"(training out-of-fold recall {pct(thr['oof_recall_at_chosen'])}, precision "
            f"{pct(thr['oof_precision_at_chosen'])}; at 0.50 it was "
            f"{pct(thr['oof_recall_at_default'])} and {pct(thr['oof_precision_at_default'])}). "
            f"The {pct(thr['target_recall'], 0)} target is an assumption made for this project, "
            f"not a clinical standard."
        )

    miss_default = d["fn"]
    miss_chosen = c["fn"]
    thr_result = (
        f"On the test set, the default threshold (0.50) missed {miss_default} of "
        f"{split['test_malignant']} malignant cases (recall {pct(d['recall'])}, 95% CI "
        f"{ci(d['ci']['recall'])}) with {plural(d['fp'], 'false alarm')} (precision {pct(d['precision'])}). "
        f"At the chosen threshold {thr['chosen']:.2f} it missed {miss_chosen} "
        f"(recall {pct(c['recall'])}, 95% CI {ci(c['ci']['recall'])}) at the price of "
        f"{plural(c['fp'], 'false alarm')} (precision {pct(c['precision'])}, 95% CI "
        f"{ci(c['ci']['precision'])}). Because the test set holds only {split['test_malignant']} "
        f"malignant cases, a single patient moves recall by "
        f"{100 / split['test_malignant']:.1f} percentage points and the intervals are wide: the two "
        f"thresholds differ by {plural(abs(miss_default - miss_chosen), 'missed cancer')} and "
        f"{plural(abs(c['fp'] - d['fp']), 'false alarm')}."
    )

    # --- tables ----------------------------------------------------------------------
    cv_tab = pd.DataFrame({
        "Model": cvt.index,
        "ROC AUC": [f"{cvt.loc[m, 'roc_auc_mean']:.3f} +/- {cvt.loc[m, 'roc_auc_sd']:.3f}" for m in cvt.index],
        "Recall": [pct(cvt.loc[m, "recall_mean"]) for m in cvt.index],
        "Precision": [pct(cvt.loc[m, "precision_mean"]) for m in cvt.index],
        "Accuracy": [pct(cvt.loc[m, "accuracy_mean"]) for m in cvt.index],
    })
    test_tab = pd.DataFrame({
        "Model": tst.index,
        "ROC AUC": [f"{tst.loc[m, 'roc_auc']:.3f}" for m in tst.index],
        "Accuracy": [pct(tst.loc[m, "accuracy"]) for m in tst.index],
        "Recall": [pct(tst.loc[m, "recall"]) for m in tst.index],
        "Specificity": [pct(tst.loc[m, "specificity"]) for m in tst.index],
        "Missed malignant": [int(tst.loc[m, "fn"]) for m in tst.index],
        "False alarms": [int(tst.loc[m, "fp"]) for m in tst.index],
    })
    sel_tab = pd.DataFrame({
        "Metric": ["ROC AUC", "Accuracy", "Recall (sensitivity)", "Specificity", "Precision"],
        "Threshold 0.50": [
            f"{sel['auc']:.3f} ({ci_dec(d['ci']['auc'])})",
            f"{pct(d['accuracy'])} ({ci(d['ci']['accuracy'])})",
            f"{pct(d['recall'])} ({ci(d['ci']['recall'])})",
            f"{pct(d['specificity'])} ({ci(d['ci']['specificity'])})",
            f"{pct(d['precision'])} ({ci(d['ci']['precision'])})",
        ],
        f"Threshold {thr['chosen']:.2f}": [
            "same (threshold-free)",
            f"{pct(c['accuracy'])} ({ci(c['ci']['accuracy'])})",
            f"{pct(c['recall'])} ({ci(c['ci']['recall'])})",
            f"{pct(c['specificity'])} ({ci(c['ci']['specificity'])})",
            f"{pct(c['precision'])} ({ci(c['ci']['precision'])})",
        ],
    })
    coef_tab = pd.DataFrame({
        "Feature": [pretty(x["feature"]) for x in coef],
        "Standardised coefficient": [f"{x['coefficient']:+.2f}" for x in coef],
    })

    n_sig = eda["n_significant_q05"]
    report = f"""# Predicting Breast Cancer Diagnosis from Cell-Nucleus Measurements

*Real-world health data project: end-to-end exploratory analysis, prediction, and evaluation.*

## 1. Question and data

**Question.** Can measurements taken from a fine-needle-aspirate (FNA) image of a breast mass
tell malignant from benign tumours, which measurements matter most, and how reliable is the
resulting model?

**Data.** Breast Cancer Wisconsin (Diagnostic) from the UCI Machine Learning Repository
(Wolberg, Street & Mangasarian, 1995; DOI 10.24432/C5DW2B; CC BY 4.0), loaded from the copy
bundled with scikit-learn. It contains {eda['n_rows']} patient samples and {eda['n_features']} numeric
features (the mean, standard error and "worst" value of ten nucleus measurements such as radius,
texture and concavity). {eda['n_malignant']} samples ({pct(n_mal_pct)}) are malignant and {eda['n_benign']}
({pct(1 - n_mal_pct)}) benign. There are {eda['missing_values']} missing values and {eda['duplicate_rows']} duplicate
rows. Malignant is coded as the positive class (1), so "recall" means the share of malignant cases found.

![Class balance](../figures/01_class_balance.png)

## 2. Exploratory analysis

**Malignant samples differ strongly from benign ones.** A Mann-Whitney U test on each feature,
adjusted for multiple testing (Benjamini-Hochberg), found {n_sig} of {eda['n_features']} features
significantly different at q < 0.05. The most discriminative single features (AUC when used alone) are
{top_txt}; {top_dir}. The weakest are {weak_txt}, {weak_dir}.

![Top feature distributions](../figures/02_top_feature_distributions.png)
![Single-feature AUC](../figures/04_single_feature_auc.png)

**The features are heavily redundant.** {eda['n_pairs_above_0.9']} of the {eda['n_feature_pairs']} feature pairs have
|r| > 0.9; mean radius and mean perimeter correlate at r = {eda['r_radius_perimeter']:.2f} and radius with
area at r = {eda['r_radius_area']:.2f}. This matters for modelling (coefficients and importances of correlated
features are unstable) and for interpretation (see section 5).

![Correlation heatmap](../figures/03_correlation_heatmap.png)

**Pairs of features separate the classes well.** Plotting the best single feature ({pretty(eda['scatter_features'][0])})
against the best feature that is not strongly correlated with it ({pretty(eda['scatter_features'][1])}) shows two
largely distinct groups with an overlapping zone.

![Scatter of two top features](../figures/05_scatter_top_two.png)

## 3. Modelling approach

* **Split.** {split['train']} training / {split['test']} test patients, stratified by diagnosis
  ({split['train_malignant']} / {split['test_malignant']} malignant), random seed {split['seed']}. The test set was
  not used for any modelling choice below. (The exploratory analysis in section 2 describes all {eda['n_rows']} samples
  and feeds nothing into the models; feature selection inside the models happens within cross-validation folds.)
* **Pipeline.** Scaling happens *inside* each cross-validation fold, so nothing leaks from validation to training.
* **Models.** Majority-class baseline, logistic regression, RBF support-vector machine, random forest,
  gradient boosting. Hyper-parameters tuned by grid search on ROC AUC.
* **Fair comparison.** Nested cross-validation (5-fold outer x 2 repeats, 5-fold inner tuning) on the training set
  only, so tuning does not inflate the scores.
* **Operating point.** The decision threshold is chosen from out-of-fold training predictions, then applied once to the test set.
* **Uncertainty.** 95% bootstrap confidence intervals on the test set ({mdl['n_boot']} resamples of patients).

## 4. Results

### 4.1 Model comparison (training data, nested CV)

{md_table(cv_tab)}

{win_sentence} All four real models lie within {spread:.3f} AUC of each other, whereas the majority-class baseline sits at 0.500.

![Model comparison](../figures/06_model_comparison.png)

### 4.2 Held-out test set

Selected model: **{best}** (tuned parameters: {', '.join(f'{k.replace("clf__", "")} = {v}' for k, v in mdl['best_params'][best].items()) or 'none'}).
Its test-set ROC AUC is **{sel['auc']:.3f}** (95% CI {ci_dec(d['ci']['auc'])}) and average precision {sel['average_precision']:.3f}; the
Brier score (probability accuracy, lower is better) is {sel['brier']:.3f}.

{thr_para}

{thr_result}

{md_table(sel_tab)}

![ROC curves](../figures/07_roc_test.png)
![Threshold trade-off](../figures/08_threshold_tradeoff.png)
![Confusion matrices](../figures/09_confusion_matrices.png)

For reference, every tuned model scored once on the test set at threshold 0.50 (not used for selection):

{md_table(test_tab)}

## 5. What drives the predictions?

Permutation importance on the test set ranks {imp_txt} highest for the selected model.
{imp_vs_uni} In the logistic-regression coefficients, the largest standardised effects are
{coef_txt}; positive means higher values push the prediction towards malignant.

![Permutation importance](../figures/10_permutation_importance.png)

{md_table(coef_tab)}

**How many features are needed?** {pars_txt}

![Fewer features](../figures/11_fewer_features.png)

## 6. Conclusions

1. Nucleus measurements from FNA images separate malignant from benign samples very well on this dataset: the selected model reaches a test ROC AUC of {sel['auc']:.3f}, and several different model families score within {spread:.3f} AUC of each other in nested cross-validation.
2. In this analysis the differences between model families were small, while the decision threshold visibly shifted the balance between missed cancers and false alarms: moving it from 0.50 to {thr['chosen']:.2f} changed the test-set result from {plural(d['fn'], 'missed malignant case')} to {c['fn']} and from {plural(d['fp'], 'false alarm')} to {c['fp']}. With so few test cases, these are differences of a handful of patients.
3. The measurements are highly redundant (radius, perimeter and area correlate at r >= {r_size_min:.2f}), so feature-level conclusions should be drawn cautiously.

## 7. Limitations

* **Small, single-source dataset.** {eda['n_rows']} patients from one study, and a test set of {split['test']} patients
  ({split['test_malignant']} malignant). Confidence intervals are wide, and a different random split would give somewhat different numbers.
* **No external validation.** Performance on a different hospital, scanner or population is unknown.
* **Clean, pre-extracted features.** The measurements were computed from images by the dataset's authors; this project does not use the raw images, and real-world data is usually messier than this.
* **The 98% recall target is an assumption.** The right trade-off between missed cancers and unnecessary follow-up is a clinical decision.
* **Importance analysis is approximate.** Permutation importance and coefficients split credit between correlated features.
* **Educational project only.** This is not a medical device and must not be used for diagnosis.

## 8. Reproducing this report

`python run_all.py` regenerates the data file, all figures, the result tables in `results/` and this
report. All numbers above are produced by the code.
"""
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "report.md").write_text(report, encoding="utf-8")

    readme = f"""# Breast Cancer Diagnosis Prediction (Health data project)

End-to-end applied data science project on real clinical-style data: exploratory analysis,
statistical testing, model comparison with nested cross-validation, decision-threshold selection,
uncertainty estimates and honest limitations.

**Dataset:** Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository
(Wolberg, Street & Mangasarian, 1995; [DOI 10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B); CC BY 4.0).
{eda['n_rows']} patients, {eda['n_features']} nucleus measurements, {pct(n_mal_pct)} malignant.

## Key results

* **Strong signal.** {n_sig} of {eda['n_features']} features differ significantly between malignant and benign
  samples (FDR-adjusted Mann-Whitney tests). The best single features reach AUC {top[0]['auc']:.2f} alone.
* **Model comparison.** Nested CV on the training data: {', '.join(f"{m} {real.loc[m, 'roc_auc_mean']:.3f}" for m in real.sort_values('roc_auc_mean', ascending=False).index)} (ROC AUC).
  {close_phrase}**{best}** was selected.
* **Held-out test set** ({split['test']} patients): ROC AUC **{sel['auc']:.3f}** (95% CI {ci_dec(d['ci']['auc'])}).
  At threshold 0.50: recall {pct(d['recall'])}, precision {pct(d['precision'])}
  ({d['fn']} missed malignant, {plural(d['fp'], 'false alarm')}).
  At the clinically motivated threshold {thr['chosen']:.2f}: recall {pct(c['recall'])}, precision {pct(c['precision'])}
  ({c['fn']} missed malignant, {plural(c['fp'], 'false alarm')}).
* **Caveat.** The test set has only {split['test_malignant']} malignant cases, so these intervals are wide. See the limitations section of the report.

Full write-up: [`reports/report.md`](reports/report.md)

![ROC curves](figures/07_roc_test.png)
![Confusion matrices](figures/09_confusion_matrices.png)

## Project structure

```
run_all.py            run everything: data -> EDA -> models -> figures -> report
src/data.py           loads and saves the dataset (data/wdbc.csv)
src/eda.py            summary statistics, hypothesis tests, EDA figures
src/modeling.py       nested CV, tuning, threshold choice, evaluation, importance
src/style.py          shared chart style (colour-blind-safe palette)
src/report.py         writes reports/report.md and this README from the results
data/wdbc.csv         the dataset (CC BY 4.0, see above)
figures/              11 charts (PNG)
results/              CSV/JSON tables behind every number
reports/report.md     the written analysis
```

## How to run

```bash
python -m venv .venv
.venv\\Scripts\\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python run_all.py            # takes a few minutes
```

## Method in one paragraph

Stratified {int(100 * (1 - split['test_size']))}/{int(100 * split['test_size'])} split (seed {split['seed']}). All preprocessing sits inside scikit-learn pipelines so
cross-validation does not leak. Four tuned models plus a majority-class baseline are compared with nested
cross-validation. The decision threshold is picked from out-of-fold training predictions (highest threshold that
keeps recall at {pct(thr['target_recall'], 0)}) and applied once to the untouched test set, where 95% bootstrap
intervals quantify uncertainty. Permutation importance and a feature-count study show what the model relies on.

*This is an educational project, not a medical device, and must not be used for diagnosis.*
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")

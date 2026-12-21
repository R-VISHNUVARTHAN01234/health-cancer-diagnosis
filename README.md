# Breast Cancer Diagnosis Prediction (Health data project)

End-to-end applied data science project on real clinical-style data: exploratory analysis,
statistical testing, model comparison with nested cross-validation, decision-threshold selection,
uncertainty estimates and honest limitations.

**Dataset:** Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository
(Wolberg, Street & Mangasarian, 1995; [DOI 10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B); CC BY 4.0).
569 patients, 30 nucleus measurements, 37.3% malignant.

## Key results

* **Strong signal.** 27 of 30 features differ significantly between malignant and benign
  samples (FDR-adjusted Mann-Whitney tests). The best single features reach AUC 0.98 alone.
* **Model comparison.** Nested CV on the training data: Logistic regression 0.995, SVM (RBF) 0.995, Gradient boosting 0.992, Random forest 0.988 (ROC AUC).
  The top two models are within one fold-to-fold standard deviation of each other; **Logistic regression** was selected.
* **Held-out test set** (114 patients): ROC AUC **0.996** (95% CI 0.986-1.000).
  At threshold 0.50: recall 92.9%, precision 97.5%
  (3 missed malignant, 1 false alarm).
  At the clinically motivated threshold 0.20: recall 97.6%, precision 91.1%
  (1 missed malignant, 4 false alarms).
* **Caveat.** The test set has only 42 malignant cases, so these intervals are wide. See the limitations section of the report.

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
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python run_all.py            # takes a few minutes
```

## Method in one paragraph

Stratified 80/20 split (seed 42). All preprocessing sits inside scikit-learn pipelines so
cross-validation does not leak. Four tuned models plus a majority-class baseline are compared with nested
cross-validation. The decision threshold is picked from out-of-fold training predictions (highest threshold that
keeps recall at 98%) and applied once to the untouched test set, where 95% bootstrap
intervals quantify uncertainty. Permutation importance and a feature-count study show what the model relies on.

*This is an educational project, not a medical device, and must not be used for diagnosis.*

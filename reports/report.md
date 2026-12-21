# Predicting Breast Cancer Diagnosis from Cell-Nucleus Measurements

*Real-world health data project: end-to-end exploratory analysis, prediction, and evaluation.*

## 1. Question and data

**Question.** Can measurements taken from a fine-needle-aspirate (FNA) image of a breast mass
tell malignant from benign tumours, which measurements matter most, and how reliable is the
resulting model?

**Data.** Breast Cancer Wisconsin (Diagnostic) from the UCI Machine Learning Repository
(Wolberg, Street & Mangasarian, 1995; DOI 10.24432/C5DW2B; CC BY 4.0), loaded from the copy
bundled with scikit-learn. It contains 569 patient samples and 30 numeric
features (the mean, standard error and "worst" value of ten nucleus measurements such as radius,
texture and concavity). 212 samples (37.3%) are malignant and 357
(62.7%) benign. There are 0 missing values and 0 duplicate
rows. Malignant is coded as the positive class (1), so "recall" means the share of malignant cases found.

![Class balance](../figures/01_class_balance.png)

## 2. Exploratory analysis

**Malignant samples differ strongly from benign ones.** A Mann-Whitney U test on each feature,
adjusted for multiple testing (Benjamini-Hochberg), found 27 of 30 features
significantly different at q < 0.05. The most discriminative single features (AUC when used alone) are
worst perimeter (0.975), worst radius (0.970), worst area (0.970), worst concave points (0.967), mean concave points (0.964); each is higher in malignant samples. The weakest are smoothness error, mean fractal dimension and texture error, which barely separate the classes.

![Top feature distributions](../figures/02_top_feature_distributions.png)
![Single-feature AUC](../figures/04_single_feature_auc.png)

**The features are heavily redundant.** 21 of the 435 feature pairs have
|r| > 0.9; mean radius and mean perimeter correlate at r = 1.00 and radius with
area at r = 0.99. This matters for modelling (coefficients and importances of correlated
features are unstable) and for interpretation (see section 5).

![Correlation heatmap](../figures/03_correlation_heatmap.png)

**Pairs of features separate the classes well.** Plotting the best single feature (worst perimeter)
against the best feature that is not strongly correlated with it (mean concavity) shows two
largely distinct groups with an overlapping zone.

![Scatter of two top features](../figures/05_scatter_top_two.png)

## 3. Modelling approach

* **Split.** 455 training / 114 test patients, stratified by diagnosis
  (170 / 42 malignant), random seed 42. The test set was
  not used for any modelling choice below. (The exploratory analysis in section 2 describes all 569 samples
  and feeds nothing into the models; feature selection inside the models happens within cross-validation folds.)
* **Pipeline.** Scaling happens *inside* each cross-validation fold, so nothing leaks from validation to training.
* **Models.** Majority-class baseline, logistic regression, RBF support-vector machine, random forest,
  gradient boosting. Hyper-parameters tuned by grid search on ROC AUC.
* **Fair comparison.** Nested cross-validation (5-fold outer x 2 repeats, 5-fold inner tuning) on the training set
  only, so tuning does not inflate the scores.
* **Operating point.** The decision threshold is chosen from out-of-fold training predictions, then applied once to the test set.
* **Uncertainty.** 95% bootstrap confidence intervals on the test set (2000 resamples of patients).

## 4. Results

### 4.1 Model comparison (training data, nested CV)

| Model | ROC AUC | Recall | Precision | Accuracy |
|---|---|---|---|---|
| Majority-class baseline | 0.500 +/- 0.000 | 0.0% | 0.0% | 62.6% |
| Logistic regression | 0.995 +/- 0.006 | 95.0% | 98.5% | 97.6% |
| SVM (RBF) | 0.995 +/- 0.006 | 94.7% | 98.2% | 97.4% |
| Random forest | 0.988 +/- 0.010 | 92.9% | 94.8% | 95.4% |
| Gradient boosting | 0.992 +/- 0.008 | 93.5% | 97.3% | 96.6% |

**Logistic regression** had the highest mean AUC (0.995), but SVM (RBF) was only 0.0004 behind - much less than the fold-to-fold standard deviation (0.006). The top models are effectively tied; Logistic regression was selected because it scored highest and is the simplest and most interpretable. All four real models lie within 0.007 AUC of each other, whereas the majority-class baseline sits at 0.500.

![Model comparison](../figures/06_model_comparison.png)

### 4.2 Held-out test set

Selected model: **Logistic regression** (tuned parameters: C = 1.0).
Its test-set ROC AUC is **0.996** (95% CI 0.986-1.000) and average precision 0.994; the
Brier score (probability accuracy, lower is better) is 0.021.

Missing a cancer (false negative) is usually considered worse than an unnecessary follow-up (false positive). So, using **out-of-fold predictions on the training set only**, the threshold was lowered to the highest value that still found at least 98% of malignant cases: **0.20** (training out-of-fold recall 98.2%, precision 92.3%; at 0.50 it was 95.3% and 97.6%). The 98% target is an assumption made for this project, not a clinical standard.

On the test set, the default threshold (0.50) missed 3 of 42 malignant cases (recall 92.9%, 95% CI 84.1-100.0%) with 1 false alarm (precision 97.5%). At the chosen threshold 0.20 it missed 1 (recall 97.6%, 95% CI 92.1-100.0%) at the price of 4 false alarms (precision 91.1%, 95% CI 82.5-98.0%). Because the test set holds only 42 malignant cases, a single patient moves recall by 2.4 percentage points and the intervals are wide: the two thresholds differ by 2 missed cancers and 3 false alarms.

| Metric | Threshold 0.50 | Threshold 0.20 |
|---|---|---|
| ROC AUC | 0.996 (0.986-1.000) | same (threshold-free) |
| Accuracy | 96.5% (93.0-99.1%) | 95.6% (92.1-99.1%) |
| Recall (sensitivity) | 92.9% (84.1-100.0%) | 97.6% (92.1-100.0%) |
| Specificity | 98.6% (95.2-100.0%) | 94.4% (88.9-98.7%) |
| Precision | 97.5% (91.2-100.0%) | 91.1% (82.5-98.0%) |

![ROC curves](../figures/07_roc_test.png)
![Threshold trade-off](../figures/08_threshold_tradeoff.png)
![Confusion matrices](../figures/09_confusion_matrices.png)

For reference, every tuned model scored once on the test set at threshold 0.50 (not used for selection):

| Model | ROC AUC | Accuracy | Recall | Specificity | Missed malignant | False alarms |
|---|---|---|---|---|---|---|
| Majority-class baseline | 0.500 | 63.2% | 0.0% | 100.0% | 42 | 0 |
| Logistic regression | 0.996 | 96.5% | 92.9% | 98.6% | 3 | 1 |
| SVM (RBF) | 0.996 | 97.4% | 92.9% | 100.0% | 3 | 0 |
| Random forest | 0.995 | 96.5% | 90.5% | 100.0% | 4 | 0 |
| Gradient boosting | 0.993 | 96.5% | 90.5% | 100.0% | 4 | 0 |

## 5. What drives the predictions?

Permutation importance on the test set ranks worst texture, worst symmetry, worst concavity highest for the selected model.
This ranking differs from the single-feature ranking above, where size measurements (radius, perimeter, area) led. A likely reason is redundancy: those measurements are almost interchangeable (r >= 0.98), so when one is shuffled the model can still read the same information from the others and no single one gets much credit. Features whose information is not duplicated elsewhere can rank higher. In the logistic-regression coefficients, the largest standardised effects are
worst texture, radius error, worst symmetry, mean concave points; positive means higher values push the prediction towards malignant.

![Permutation importance](../figures/10_permutation_importance.png)

| Feature | Standardised coefficient |
|---|---|
| worst texture | +1.43 |
| radius error | +1.23 |
| worst symmetry | +1.06 |
| mean concave points | +0.95 |
| worst concavity | +0.91 |
| area error | +0.91 |

**How many features are needed?** With only 3 features the cross-validated AUC is 0.984; with all 30 it is 0.996. Getting within 0.005 AUC of the best score took 20 features, so a very small model is decent but gives up a little discrimination.

![Fewer features](../figures/11_fewer_features.png)

## 6. Conclusions

1. Nucleus measurements from FNA images separate malignant from benign samples very well on this dataset: the selected model reaches a test ROC AUC of 0.996, and several different model families score within 0.007 AUC of each other in nested cross-validation.
2. In this analysis the differences between model families were small, while the decision threshold visibly shifted the balance between missed cancers and false alarms: moving it from 0.50 to 0.20 changed the test-set result from 3 missed malignant cases to 1 and from 1 false alarm to 4. With so few test cases, these are differences of a handful of patients.
3. The measurements are highly redundant (radius, perimeter and area correlate at r >= 0.98), so feature-level conclusions should be drawn cautiously.

## 7. Limitations

* **Small, single-source dataset.** 569 patients from one study, and a test set of 114 patients
  (42 malignant). Confidence intervals are wide, and a different random split would give somewhat different numbers.
* **No external validation.** Performance on a different hospital, scanner or population is unknown.
* **Clean, pre-extracted features.** The measurements were computed from images by the dataset's authors; this project does not use the raw images, and real-world data is usually messier than this.
* **The 98% recall target is an assumption.** The right trade-off between missed cancers and unnecessary follow-up is a clinical decision.
* **Importance analysis is approximate.** Permutation importance and coefficients split credit between correlated features.
* **Educational project only.** This is not a medical device and must not be used for diagnosis.

## 8. Reproducing this report

`python run_all.py` regenerates the data file, all figures, the result tables in `results/` and this
report. All numbers above are produced by the code.

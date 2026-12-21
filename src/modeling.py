"""Predict malignant vs benign: model comparison, threshold choice, evaluation, importance."""
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, make_scorer,
    precision_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict,
    cross_validate, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import TARGET, feature_columns, pretty
from style import (
    AXIS, BLUE, INK, INK2, ORANGE, SEQ_BLUE, SERIES, apply_style, drop_grid, finish,
)

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SEED = 42
TEST_SIZE = 0.2
TARGET_RECALL = 0.98  # clinical goal: find at least 98% of malignant cases (out-of-fold)
N_BOOT = 2000


# ----------------------------------------------------------------------------- setup
def make_models() -> dict:
    """name -> (pipeline, hyper-parameter grid). Everything scaled inside the pipeline."""
    scale = ("scale", StandardScaler())
    return {
        "Majority-class baseline": (
            Pipeline([("clf", DummyClassifier(strategy="prior"))]), {}),
        "Logistic regression": (
            Pipeline([scale, ("clf", LogisticRegression(max_iter=5000))]),
            {"clf__C": [0.01, 0.1, 1, 10, 100]}),
        "SVM (RBF)": (
            Pipeline([scale, ("clf", SVC(probability=True, random_state=SEED))]),
            {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.001]}),
        "Random forest": (
            Pipeline([("clf", RandomForestClassifier(n_estimators=300, random_state=SEED))]),
            {"clf__max_depth": [None, 5, 10], "clf__min_samples_leaf": [1, 3]}),
        "Gradient boosting": (
            Pipeline([("clf", GradientBoostingClassifier(random_state=SEED))]),
            {"clf__n_estimators": [100, 300], "clf__learning_rate": [0.05, 0.1],
             "clf__max_depth": [2, 3]}),
    }


def prob(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def metrics_at(y, p, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": (tp + tn) / len(y),
        "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
    }


def bootstrap_ci(y, p, thr: float, n_boot=N_BOOT, seed=SEED) -> dict:
    """Percentile bootstrap 95% CIs for the test-set metrics (resampling patients)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    keys = ["auc", "accuracy", "recall", "specificity", "precision"]
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb, pb = y[idx], p[idx]
        if yb.min() == yb.max():
            continue
        m = metrics_at(yb, pb, thr)
        draws["auc"].append(roc_auc_score(yb, pb))
        for k in keys[1:]:
            draws[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
            for k, v in draws.items()}


# ----------------------------------------------------------------------------- charts
def chart_model_comparison(cv_table: pd.DataFrame) -> None:
    d = cv_table[cv_table.index != "Majority-class baseline"].sort_values("roc_auc_mean")
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.errorbar(d["roc_auc_mean"], range(len(d)), xerr=d["roc_auc_sd"], fmt="o", color=BLUE,
                ecolor=AXIS, elinewidth=1.5, capsize=3, markersize=7)
    ax.set_yticks(range(len(d)), d.index)
    for y, (m, s) in enumerate(zip(d["roc_auc_mean"], d["roc_auc_sd"])):
        ax.text(m, y + 0.28, f"{m:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
    lo = float((d["roc_auc_mean"] - d["roc_auc_sd"]).min()) - 0.004
    ax.set_xlim(lo, 1.0)
    ax.set_ylim(-0.6, len(d) - 0.2)
    ax.set_xlabel("Nested cross-validated ROC AUC (mean, bar = +/- 1 SD across outer folds)")
    drop_grid(ax, "y")
    finish(fig, "06_model_comparison", "Model comparison on the training data",
           "Nested CV: hyper-parameters tuned inside each fold, so the scores are not inflated by tuning")


def chart_roc(y_test, probs: dict, aucs: dict) -> None:
    styles = ["-", "--", "-.", ":"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    for ax, zoom in zip(axes, (False, True)):
        for i, (name, p) in enumerate(probs.items()):
            fpr, tpr, _ = roc_curve(y_test, p)
            ax.plot(fpr, tpr, color=SERIES[i], linestyle=styles[i], linewidth=2,
                    label=f"{name} (AUC {aucs[name]:.3f})")
        if not zoom:
            ax.plot([0, 1], [0, 1], color=AXIS, linestyle="--", linewidth=1)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.legend(loc="lower right")
            ax.set_title("Full range")
        else:
            ax.set_xlim(0, 0.2)
            ax.set_ylim(0.8, 1.01)
            ax.set_title("Zoom: low false-positive region")
        ax.set_xlabel("False-positive rate (1 - specificity)")
        ax.set_ylabel("True-positive rate (recall)")
    finish(fig, "07_roc_test", "ROC curves on the held-out test set",
           f"{len(y_test)} patients never used for training, tuning or threshold choice")


def chart_threshold(curve: pd.DataFrame, thr: float) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(curve["threshold"], curve["recall"], color=ORANGE, label="Recall (malignant cases found)")
    ax.plot(curve["threshold"], curve["precision"], color=BLUE, linestyle="--",
            label="Precision (flagged cases that are malignant)")
    ax.axvline(0.5, color=AXIS, linewidth=1)
    ax.axvline(thr, color=INK2, linewidth=1, linestyle=":")
    ax.text(0.5, 0.64, " default 0.50", color=INK2, fontsize=8.5, va="bottom")
    ax.text(thr, 0.64, f"chosen {thr:.2f} ", color=INK, fontsize=8.5, va="bottom", ha="right")
    ax.set_xlabel("Decision threshold on predicted probability of malignancy")
    ax.set_ylabel("Out-of-fold score (training data)")
    ax.set_ylim(0.5, 1.02)
    ax.set_xlim(0, 1)
    ax.legend(loc="lower center")
    finish(fig, "08_threshold_tradeoff", "Choosing the decision threshold",
           f"Highest threshold that keeps out-of-fold recall at or above {TARGET_RECALL:.0%}; "
           "chosen on training data only")


def chart_confusion(y_test, p, thresholds: list) -> None:
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ_BLUE)
    fig, axes = plt.subplots(1, len(thresholds), figsize=(4.9 * len(thresholds), 4.4))
    for ax, thr in zip(np.atleast_1d(axes), thresholds):
        cm = confusion_matrix(y_test, (p >= thr).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=cm.max() * 1.05)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=18,
                        fontweight="bold", color="white" if cm[i, j] > cm.max() * 0.5 else INK)
        ax.set_xticks([0, 1], ["Benign", "Malignant"])
        ax.set_yticks([0, 1], ["Benign", "Malignant"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Threshold {thr:.2f}")
    finish(fig, "09_confusion_matrices", "Test-set confusion matrices for the selected model",
           "Counts of patients; the off-diagonal cells are the model's mistakes")


def chart_importance(imp: pd.DataFrame, scoring_note: str) -> None:
    d = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.barh([pretty(f) for f in d["feature"]], d["importance_mean"], xerr=d["importance_sd"],
            color=BLUE, height=0.62, error_kw={"ecolor": AXIS, "elinewidth": 1.2, "capsize": 2})
    ax.set_xlabel(scoring_note)
    drop_grid(ax, "y")
    finish(fig, "10_permutation_importance", "Which features does the selected model rely on?",
           "Permutation importance on the test set (30 shuffles per feature); correlated features share credit")


def chart_parsimony(pars: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.fill_between(pars["k"], pars["auc_mean"] - pars["auc_sd"], pars["auc_mean"] + pars["auc_sd"],
                    color=BLUE, alpha=0.15, linewidth=0)
    ax.plot(pars["k"], pars["auc_mean"], color=BLUE, marker="o")
    for k, v in zip(pars["k"], pars["auc_mean"]):
        if k <= 3:  # steep part of the curve: put the label to the lower right of the point
            ax.text(k + 0.6, v - 0.003, f"{v:.3f}", ha="left", va="top", fontsize=8, color=INK)
        else:
            ax.text(k, v + 0.0035, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xlabel("Number of features kept (chosen inside each CV fold)")
    ax.set_ylabel("Cross-validated ROC AUC")
    lo = float((pars["auc_mean"] - pars["auc_sd"]).min())
    ax.set_ylim(max(0, np.floor(lo * 50) / 50), 1.01)
    finish(fig, "11_fewer_features", "How many features does the model really need?",
           "Logistic regression, top-k features by ANOVA F-score; band = +/- 1 SD over 15 CV folds")


# ----------------------------------------------------------------------------- driver
def run_modeling(df: pd.DataFrame) -> dict:
    apply_style()
    warnings.filterwarnings("ignore")
    RESULTS.mkdir(exist_ok=True)
    feats = feature_columns(df)
    X, y = df[feats], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                                              random_state=SEED)
    models = make_models()

    # 1) nested CV on the training set: fair comparison of tuned models --------------
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {
        "roc_auc": "roc_auc", "average_precision": "average_precision",
        "accuracy": "accuracy", "recall": "recall",
        "precision": make_scorer(precision_score, zero_division=0), "f1": "f1",
    }
    rows = {}
    for name, (pipe, grid) in models.items():
        est = GridSearchCV(pipe, grid, cv=inner, scoring="roc_auc", n_jobs=1) if grid else pipe
        cv = cross_validate(est, X_tr, y_tr, cv=outer, scoring=scoring, n_jobs=-1)
        rows[name] = {}
        for m in scoring:
            rows[name][f"{m}_mean"] = float(np.mean(cv[f"test_{m}"]))
            rows[name][f"{m}_sd"] = float(np.std(cv[f"test_{m}"], ddof=1))
        print(f"  nested CV  {name:26s} AUC {rows[name]['roc_auc_mean']:.4f}")
    cv_table = pd.DataFrame(rows).T
    cv_table.to_csv(RESULTS / "nested_cv_metrics.csv", index_label="model")
    chart_model_comparison(cv_table)

    real = cv_table.drop(index="Majority-class baseline")
    best_name = real["roc_auc_mean"].idxmax()
    runner_up = real["roc_auc_mean"].drop(best_name).idxmax()

    # 2) fit tuned models on the full training set, score the test set once ----------
    fitted, test_probs, test_rows, best_params = {}, {}, [], {}
    for name, (pipe, grid) in models.items():
        if grid:
            gs = GridSearchCV(pipe, grid, cv=inner, scoring="roc_auc", n_jobs=-1).fit(X_tr, y_tr)
            fitted[name], best_params[name] = gs.best_estimator_, gs.best_params_
        else:
            fitted[name], best_params[name] = clone(pipe).fit(X_tr, y_tr), {}
        p = prob(fitted[name], X_te)
        test_probs[name] = p
        m = metrics_at(y_te, p, 0.5)
        test_rows.append({
            "model": name, "roc_auc": roc_auc_score(y_te, p),
            "average_precision": average_precision_score(y_te, p),
            "accuracy": m["accuracy"], "recall": m["recall"], "precision": m["precision"],
            "specificity": m["specificity"], "fn": m["fn"], "fp": m["fp"],
        })
    test_table = pd.DataFrame(test_rows).set_index("model")
    test_table.to_csv(RESULTS / "test_metrics_all_models.csv")
    roc_models = {k: v for k, v in test_probs.items() if k != "Majority-class baseline"}
    chart_roc(y_te, roc_models, {k: test_table.loc[k, "roc_auc"] for k in roc_models})

    # 3) threshold chosen on out-of-fold training predictions only -------------------
    best_model = fitted[best_name]
    oof = cross_val_predict(clone(best_model), X_tr, y_tr, cv=inner, method="predict_proba")[:, 1]
    grid_t = np.round(np.arange(0.01, 1.0, 0.01), 2)
    curve = pd.DataFrame([
        {"threshold": t, "recall": metrics_at(y_tr, oof, t)["recall"],
         "precision": metrics_at(y_tr, oof, t)["precision"]} for t in grid_t])
    curve.to_csv(RESULTS / "oof_threshold_curve.csv", index=False)
    ok = curve[curve["recall"] >= TARGET_RECALL]
    thr = float(ok["threshold"].max()) if len(ok) else 0.5
    chart_threshold(curve, thr)

    p_best = test_probs[best_name]
    ci_default = bootstrap_ci(y_te, p_best, 0.5)
    ci_chosen = bootstrap_ci(y_te, p_best, thr)
    chart_confusion(y_te, p_best, [0.5, thr] if abs(thr - 0.5) > 1e-9 else [0.5])
    pd.DataFrame({"y_true": y_te.values, "prob_malignant": p_best}, index=y_te.index).to_csv(
        RESULTS / "test_predictions_selected_model.csv", index_label="row")

    # 4) which features matter? -------------------------------------------------------
    pi = permutation_importance(best_model, X_te, y_te, scoring="neg_log_loss", n_repeats=30,
                                random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"feature": feats, "importance_mean": pi.importances_mean,
                        "importance_sd": pi.importances_std}).sort_values(
        "importance_mean", ascending=False).reset_index(drop=True)
    imp.to_csv(RESULTS / "permutation_importance.csv", index=False)
    chart_importance(imp, "Increase in test log-loss when the feature is shuffled")

    lr = fitted["Logistic regression"]
    coefs = pd.DataFrame({"feature": feats, "coefficient": lr.named_steps["clf"].coef_[0]})
    coefs["abs"] = coefs["coefficient"].abs()
    coefs = coefs.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)
    coefs.to_csv(RESULTS / "logistic_regression_coefficients.csv", index=False)

    # 5) parsimony: how many features are enough? (selection happens inside each fold) --
    ks = [1, 2, 3, 5, 10, 15, 20, 30]
    cv15 = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    prow = []
    for k in ks:
        pipe = Pipeline([("scale", StandardScaler()), ("sel", SelectKBest(f_classif, k=k)),
                         ("clf", LogisticRegression(max_iter=5000))])
        r = cross_validate(pipe, X_tr, y_tr, cv=cv15, scoring={"auc": "roc_auc", "recall": "recall"},
                           n_jobs=-1)
        prow.append({"k": k, "auc_mean": r["test_auc"].mean(), "auc_sd": r["test_auc"].std(ddof=1),
                     "recall_mean": r["test_recall"].mean()})
    pars = pd.DataFrame(prow)
    pars.to_csv(RESULTS / "fewer_features.csv", index=False)
    chart_parsimony(pars)
    best_auc = pars["auc_mean"].max()
    k_enough = int(pars.loc[pars["auc_mean"] >= best_auc - 0.005, "k"].min())

    # collect ---------------------------------------------------------------------------
    brier = float(brier_score_loss(y_te, p_best))
    out = {
        "split": {"train": int(len(X_tr)), "test": int(len(X_te)),
                  "train_malignant": int(y_tr.sum()), "test_malignant": int(y_te.sum()),
                  "seed": SEED, "test_size": TEST_SIZE},
        "n_boot": N_BOOT,
        "best_model": best_name, "runner_up": runner_up, "best_params": {k: {a: (b if b is None or isinstance(b, str) else float(b)) for a, b in v.items()} for k, v in best_params.items()},
        "nested_cv": cv_table.to_dict("index"),
        "test_all": test_table.to_dict("index"),
        "threshold": {"target_recall": TARGET_RECALL, "chosen": thr,
                      "oof_recall_at_chosen": float(curve.loc[curve.threshold == thr, "recall"].iloc[0]),
                      "oof_precision_at_chosen": float(curve.loc[curve.threshold == thr, "precision"].iloc[0]),
                      "oof_recall_at_default": float(curve.loc[curve.threshold == 0.5, "recall"].iloc[0]),
                      "oof_precision_at_default": float(curve.loc[curve.threshold == 0.5, "precision"].iloc[0])},
        "test_selected": {
            "auc": float(roc_auc_score(y_te, p_best)),
            "average_precision": float(average_precision_score(y_te, p_best)),
            "brier": brier,
            "default": {**metrics_at(y_te, p_best, 0.5), "ci": ci_default},
            "chosen": {**metrics_at(y_te, p_best, thr), "ci": ci_chosen},
        },
        "top_importance": imp.head(5)[["feature", "importance_mean"]].to_dict("records"),
        "lr_top_coefficients": coefs.head(6).to_dict("records"),
        "parsimony": {"rows": pars.to_dict("records"), "best_auc": float(best_auc),
                      "k_enough": k_enough, "tolerance": 0.005},
    }
    return out


def save_json(obj: dict, name: str) -> None:
    with open(RESULTS / name, "w") as fh:
        json.dump(obj, fh, indent=2, default=float)

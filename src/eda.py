"""Exploratory data analysis: summary statistics, univariate tests, correlations, charts."""
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from data import TARGET, feature_columns, pretty
from style import BENIGN, BLUE, INK, INK2, MALIGNANT, apply_style, drop_grid, finish
import matplotlib.pyplot as plt

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def benjamini_hochberg(p) -> np.ndarray:
    """Benjamini-Hochberg false-discovery-rate adjusted p-values (q-values)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def summary_by_class(df: pd.DataFrame) -> pd.DataFrame:
    feats = feature_columns(df)
    g = df.groupby(TARGET)[feats]
    out = pd.concat(
        {
            "benign_mean": g.mean().loc[0],
            "benign_sd": g.std().loc[0],
            "malignant_mean": g.mean().loc[1],
            "malignant_sd": g.std().loc[1],
        },
        axis=1,
    )
    out.index.name = "feature"
    return out


def univariate_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Mann-Whitney U test + effect sizes for every feature, FDR-corrected."""
    m = df[df[TARGET] == 1]
    b = df[df[TARGET] == 0]
    rows = []
    for f in feature_columns(df):
        u, p = stats.mannwhitneyu(m[f], b[f], alternative="two-sided")
        auc = u / (len(m) * len(b))  # P(malignant value > benign value)
        pooled_sd = np.sqrt(
            ((len(m) - 1) * m[f].var() + (len(b) - 1) * b[f].var()) / (len(m) + len(b) - 2)
        )
        rows.append(
            {
                "feature": f,
                "benign_median": b[f].median(),
                "malignant_median": m[f].median(),
                "higher_in": "malignant" if auc > 0.5 else "benign",
                "auc": max(auc, 1 - auc),  # direction-free single-feature AUC
                "cohens_d": (m[f].mean() - b[f].mean()) / pooled_sd,
                "p_value": p,
            }
        )
    out = pd.DataFrame(rows)
    out["q_value"] = benjamini_hochberg(out["p_value"])
    return out.sort_values("auc", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------- charts
def chart_class_balance(df: pd.DataFrame) -> None:
    n_b, n_m = int((df[TARGET] == 0).sum()), int((df[TARGET] == 1).sum())
    n = n_b + n_m
    fig, ax = plt.subplots(figsize=(5.6, 4))
    bars = ax.bar(["Benign", "Malignant"], [n_b, n_m], color=[BENIGN, MALIGNANT], width=0.55)
    for bar, k in zip(bars, [n_b, n_m]):
        ax.text(bar.get_x() + bar.get_width() / 2, k + n * 0.012, f"{k}  ({k / n:.1%})",
                ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_ylabel("Patients")
    ax.set_ylim(0, max(n_b, n_m) * 1.15)
    drop_grid(ax, "x")
    finish(fig, "01_class_balance", "Class balance", f"{n} patients; malignant is the minority class")


def chart_distributions(df: pd.DataFrame, tests: pd.DataFrame) -> list:
    top = list(tests["feature"].head(6))
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6))
    for ax, f in zip(axes.ravel(), top):
        edges = np.histogram_bin_edges(df[f], bins=28)
        for cls, colour in ((0, BENIGN), (1, MALIGNANT)):
            ax.hist(df.loc[df[TARGET] == cls, f], bins=edges, density=True, color=colour,
                    alpha=0.6, edgecolor="white", linewidth=0.5)
        ax.set_title(pretty(f), fontsize=10)
        ax.set_yticks([])
        ax.grid(False)
        ax.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BENIGN, alpha=0.6),
               plt.Rectangle((0, 0), 1, 1, color=MALIGNANT, alpha=0.6)]
    fig.legend(handles, ["Benign", "Malignant"], loc="upper right", ncol=2,
               bbox_to_anchor=(0.99, 0.985))
    finish(fig, "02_top_feature_distributions", "Distributions of the six most discriminative features",
           "Ranked by single-feature AUC; histograms are density-scaled so the classes are comparable")
    return top


def chart_correlation(df: pd.DataFrame) -> dict:
    mean_cols = [c for c in feature_columns(df) if c.startswith("mean_")]
    corr = df[mean_cols].corr()
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#efefef", "#ec4647"])
    fig, ax = plt.subplots(figsize=(8.4, 7))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    labels = [pretty(c.replace("mean_", "")) for c in mean_cols]
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.75 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("Pearson correlation")
    r_rp = corr.loc["mean_radius", "mean_perimeter"]
    r_ra = corr.loc["mean_radius", "mean_area"]
    finish(fig, "03_correlation_heatmap", "Correlation between the 10 'mean' features",
           f"Radius, perimeter and area measure nearly the same thing "
           f"(radius-perimeter r = {r_rp:.2f}, radius-area r = {r_ra:.2f})")
    r_pa = corr.loc["mean_perimeter", "mean_area"]
    return {"r_radius_perimeter": float(r_rp), "r_radius_area": float(r_ra),
            "r_perimeter_area": float(r_pa)}


def chart_auc_ranking(tests: pd.DataFrame) -> None:
    top = tests.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    ax.barh([pretty(f) for f in top["feature"]], top["auc"], color=BLUE, height=0.62)
    for y, v in enumerate(top["auc"]):
        ax.text(v + 0.002, y, f"{v:.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Single-feature AUC (0.5 = no separation, 1.0 = perfect)")
    drop_grid(ax, "y")
    finish(fig, "04_single_feature_auc", "Which measurements separate malignant from benign?",
           "Each feature used on its own; top 15 of 30 features")


def chart_scatter(df: pd.DataFrame, tests: pd.DataFrame) -> tuple:
    """Plot the best feature against the best feature that is NOT strongly correlated with it."""
    corr = df[feature_columns(df)].corr().abs()
    f1 = tests.loc[0, "feature"]
    f2 = next(f for f in tests["feature"] if f != f1 and corr.loc[f1, f] < 0.8)
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    for cls, colour, name in ((0, BENIGN, "Benign"), (1, MALIGNANT, "Malignant")):
        d = df[df[TARGET] == cls]
        ax.scatter(d[f1], d[f2], s=26, color=colour, alpha=0.75, edgecolor="white",
                   linewidth=0.5, label=name)
    ax.set_xlabel(pretty(f1))
    ax.set_ylabel(pretty(f2))
    ax.legend(loc="upper left", markerscale=1.3)
    finish(fig, "05_scatter_top_two", "Two complementary features separate the groups, with some overlap",
           f"{pretty(f1)} vs {pretty(f2)} (correlation between them: {corr.loc[f1, f2]:.2f})")
    return f1, f2


# ----------------------------------------------------------------------------- driver
def run_eda(df: pd.DataFrame) -> dict:
    apply_style()
    RESULTS.mkdir(exist_ok=True)
    feats = feature_columns(df)

    summary = summary_by_class(df)
    summary.to_csv(RESULTS / "summary_by_class.csv")
    tests = univariate_tests(df)
    tests.to_csv(RESULTS / "feature_tests.csv", index=False)

    chart_class_balance(df)
    top6 = chart_distributions(df, tests)
    corr_stats = chart_correlation(df)
    chart_auc_ranking(tests)
    f1, f2 = chart_scatter(df, tests)

    corr = df[feats].corr().abs().values
    iu = np.triu_indices(len(feats), k=1)
    n_pairs = len(iu[0])
    n_high = int((corr[iu] > 0.9).sum())

    n_m = int(df[TARGET].sum())
    return {
        "n_rows": int(len(df)),
        "n_features": len(feats),
        "n_malignant": n_m,
        "n_benign": int(len(df) - n_m),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "n_significant_q05": int((tests["q_value"] < 0.05).sum()),
        "top_features": tests.head(6)[["feature", "auc", "cohens_d", "higher_in"]].to_dict("records"),
        "weakest_features": tests.tail(3)[["feature", "auc", "q_value"]].to_dict("records"),
        "top6_plotted": top6,
        "scatter_features": [f1, f2],
        "n_feature_pairs": n_pairs,
        "n_pairs_above_0.9": n_high,
        **corr_stats,
    }

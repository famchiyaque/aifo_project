"""
Task: predict infestation probability for every district tree.
Steps 0-2 are implemented; steps 3+ are still pseudocode comments.
"""

# ---------------------------------------------------------------
# STEP 0: Setup
# ---------------------------------------------------------------
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.calibration import calibration_curve

root = Path(__file__).resolve().parent.parent
figures_dir = root / "figures"

# All numeric tree/site columns: used for the exploration plots (steps 1-2).
NUMERIC_CANDIDATES = [
    "east",
    "north",
    "altitude_m",
    "spruce_share",
    "water_deficit_mm",
    "diameter_cm",
    "height_m",
]
# Numeric columns the model uses. height_m is dropped: it is 0.93 correlated
# with diameter_cm and adds nothing (see decisions_and_interpretations.md).
NUMERIC_FEATURES = [f for f in NUMERIC_CANDIDATES if f != "height_m"]
CATEGORICAL_FEATURES = ["aspect"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "infested"
# Excluded on purpose: tree_id (identifier), crew / survey_batch (not tree or
# site properties), bore_dust (only exists for district trees), height_m.
RANDOM_STATE = 42


# ---------------------------------------------------------------
# STEP 1: Load data
# ---------------------------------------------------------------
def load_data():
    inspected = pd.read_csv(root / "cleaned" / "train" / "inspected_trees.csv")
    district = pd.read_csv(root / "cleaned" / "train" / "district_trees.csv")
    y = inspected[TARGET].astype(int)
    return inspected, district, y


# ---------------------------------------------------------------
# STEP 2: Sanity checks (document findings for the report)
# ---------------------------------------------------------------
def check_features_exist(inspected, district):
    missing_in_inspected = [c for c in FEATURES if c not in inspected.columns]
    missing_in_district = [c for c in FEATURES if c not in district.columns]
    print("Features missing in inspected:", missing_in_inspected or "none")
    print("Features missing in district: ", missing_in_district or "none")
    assert not missing_in_inspected and not missing_in_district


def check_infested_share(y):
    print(f"\nInspected trees: {len(y)}, infested share: {y.mean():.3f}")


def check_missing_values(inspected, district):
    print("\nMissing values per feature (inspected | district):")
    table = pd.DataFrame(
        {
            "inspected": inspected[FEATURES].isna().sum(),
            "district": district[FEATURES].isna().sum(),
        }
    )
    print(table)


def compare_distributions(inspected, district):
    print("\nNumeric feature summary, inspected vs district:")
    summary = pd.concat(
        {
            "inspected": inspected[NUMERIC_CANDIDATES].describe().T,
            "district": district[NUMERIC_CANDIDATES].describe().T,
        },
        axis=1,
    )
    print(summary[[("inspected", "mean"), ("district", "mean"),
                   ("inspected", "std"), ("district", "std")]])

    print("\nAspect share (inspected vs district):")
    print(
        pd.concat(
            {
                "inspected": inspected["aspect"].value_counts(normalize=True),
                "district": district["aspect"].value_counts(normalize=True),
            },
            axis=1,
        )
    )

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.ravel(), NUMERIC_CANDIDATES):
        ax.hist(district[col], bins=30, density=True, alpha=0.5, label="district")
        ax.hist(inspected[col], bins=30, density=True, alpha=0.5, label="inspected")
        ax.set_title(col)
    axes.ravel()[0].legend()
    axes.ravel()[-1].axis("off")
    fig.tight_layout()
    fig.savefig(figures_dir / "distributions_inspected_vs_district.png", dpi=150)


def check_infested_share_by_group(inspected):
    # Check only: crew and survey_batch are NOT model inputs.
    for col in ["crew", "survey_batch"]:
        print(f"\nInfested share by {col}:")
        print(inspected.groupby(col)[TARGET].agg(["mean", "count"]))


def check_correlations(inspected):
    corr = inspected[NUMERIC_CANDIDATES].corr()
    print("\nCorrelation of numeric features (watch height_m vs diameter_cm):")
    print(corr.round(2))

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(NUMERIC_CANDIDATES)), NUMERIC_CANDIDATES, rotation=45, ha="right")
    ax.set_yticks(range(len(NUMERIC_CANDIDATES)), NUMERIC_CANDIDATES)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(figures_dir / "correlations.png", dpi=150)


def plot_infestation_map(inspected, district):
    """Bird's-eye map: all district trees in grey, inspected trees on top,
    coloured by infested / healthy, to spot possible infestation centres."""
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.scatter(district["east"], district["north"], s=6, c="lightgrey",
               label=f"district trees ({len(district)})")

    healthy = inspected[inspected[TARGET] == False]  # noqa: E712
    infested = inspected[inspected[TARGET] == True]  # noqa: E712
    ax.scatter(healthy["east"], healthy["north"], s=25, c="tab:green",
               edgecolor="k", linewidth=0.3, label=f"inspected, healthy ({len(healthy)})")
    ax.scatter(infested["east"], infested["north"], s=25, c="tab:red",
               edgecolor="k", linewidth=0.3, label=f"inspected, infested ({len(infested)})")

    ax.set_xlabel("east")
    ax.set_ylabel("north")
    ax.set_aspect("equal")
    ax.set_title("Infested vs healthy inspected trees within the district")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "infestation_map.png", dpi=150)


def run_sanity_checks(inspected, district, y):
    figures_dir.mkdir(exist_ok=True)
    check_features_exist(inspected, district)
    check_infested_share(y)
    check_missing_values(inspected, district)
    compare_distributions(inspected, district)
    check_infested_share_by_group(inspected)
    check_correlations(inspected)
    plot_infestation_map(inspected, district)


# ---------------------------------------------------------------
# STEP 3: Build the pipeline
# ---------------------------------------------------------------
def build_pipeline():
    """Preprocessing + logistic regression in one object.

    numeric columns: StandardScaler (mean 0, std 1)
    aspect         : one-hot, first level dropped ("east" becomes the reference)
    The scaler lives inside the pipeline, so cross-validation refits it on
    each training fold only (no leakage).
    """
    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("aspect", OneHotEncoder(drop="first"), CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    # C=np.inf: no penalty = plain logistic regression, the weights/odds ratios
    # are the ones from the class definition. (penalty=None is deprecated in
    # newer sklearn versions.)
    # No class_weight: the probabilities must stay calibrated (Task 4).
    model = LogisticRegression(C=np.inf, max_iter=10000)
    return Pipeline([("preprocessing", preprocessing), ("model", model)])


# ---------------------------------------------------------------
# STEP 4: Fit on all inspected trees + odds ratios
# ---------------------------------------------------------------
def weights_table(pipeline):
    names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    weights = pipeline.named_steps["model"].coef_[0]
    table = pd.DataFrame({"weight": weights, "odds_ratio": np.exp(weights)}, index=names)
    # Sort by distance of the odds ratio from 1 (= |weight|)
    return table.reindex(table["weight"].abs().sort_values(ascending=False).index)


def print_model(pipeline, title):
    model = pipeline.named_steps["model"]
    table = weights_table(pipeline)
    print(f"\n=== {title} ===")
    print(f"intercept b = {model.intercept_[0]:.6g}")
    print(table.to_string(float_format=lambda v: f"{v:.6g}"))
    terms = " ".join(f"{w:+.4g}*{n}" for n, w in table["weight"].items())
    print(f"\nscore z = {model.intercept_[0]:.4g} {terms}")
    print("p = 1 / (1 + exp(-z))")


def bootstrap_odds_ratio_ci(X, y, n_boot=500, level=95):
    """Percentile bootstrap interval of the odds ratios.

    Refit the model on n_boot resamples of the trees (drawn with replacement).
    If the interval of a feature lies completely above (below) 1, the data
    support "raises (lowers) the risk"; if it contains 1, the data cannot tell.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    weights = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        pipe = build_pipeline().fit(X.iloc[idx], y.iloc[idx])
        weights.append(pipe.named_steps["model"].coef_[0])
    low, high = np.percentile(weights, [(100 - level) / 2, 100 - (100 - level) / 2], axis=0)
    names = pipe.named_steps["preprocessing"].get_feature_names_out()
    return pd.DataFrame({"or_low": np.exp(low), "or_high": np.exp(high)}, index=names)


def plot_odds_ratios(table, title, filename):
    """Odds ratio per 1 SD with 95% bootstrap interval.

    Red  = interval above 1  -> clearly raises the risk
    Blue = interval below 1  -> clearly lowers the risk
    Grey = interval contains 1 -> the data cannot tell
    Log axis, so an odds ratio of 0.5 and of 2 are equally far from 1.
    """
    table = table.sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, (name, row) in enumerate(table.iterrows()):
        if row["or_low"] > 1:
            color = "tab:red"
        elif row["or_high"] < 1:
            color = "tab:blue"
        else:
            color = "grey"
        ax.plot([row["or_low"], row["or_high"]], [i, i], color=color, linewidth=2)
        ax.scatter(row["odds_ratio"], i, color=color, s=60, zorder=3)
        ax.annotate(f"{row['odds_ratio']:.2f}", (row["or_high"], i),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    ax.axvline(1, color="k", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(table)), table.index)
    ax.set_xscale("log")
    ticks = [0.1, 0.25, 0.5, 1, 2, 4, 8]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlabel("odds ratio (per 1 SD; aspect vs. east), 95% bootstrap interval")
    ax.set_title(title)
    ax.text(0.99, 0.02, "right of 1: raises risk | left of 1: lowers risk\n"
            "red/blue: clearly different from 1, grey: not clear",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / filename, dpi=150)


def fit_and_print_model(inspected, y):
    X = inspected[FEATURES]

    pipeline = build_pipeline().fit(X, y)
    print_model(pipeline, "Scaled logistic regression (odds ratios per 1 SD)")

    table = weights_table(pipeline).join(bootstrap_odds_ratio_ci(X, y))
    print("\n95% bootstrap intervals of the odds ratios:")
    print(table[["odds_ratio", "or_low", "or_high"]].to_string(float_format=lambda v: f"{v:.3f}"))
    plot_odds_ratios(table, "Odds ratios (scaled logistic regression, height_m dropped)",
                     "odds_ratios.png")
    return pipeline


# ---------------------------------------------------------------
# STEP 5: Cross-validated performance
# ---------------------------------------------------------------
def cross_validated_probabilities(pipeline, X, y):
    """Out-of-fold p for every inspected tree: each tree is predicted by a
    model that never saw it (the pipeline is refit inside every fold)."""
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]


def cross_validated_performance(inspected, y):
    p_cv = cross_validated_probabilities(build_pipeline(), inspected[FEATURES], y)
    print("\n=== 5-fold cross-validated performance ===")
    print(f"AUC      {roc_auc_score(y, p_cv):.4f}   (ranking: 0.5 = random, 1 = perfect)")
    print(f"log-loss {log_loss(y, p_cv):.4f}   (lower is better; 0.693 = always saying p=0.5)")
    return p_cv


# ---------------------------------------------------------------
# STEP 6: Calibration check (inspected trees only, do NOT modify p)
# ---------------------------------------------------------------
def check_calibration(y, p_cv, n_bins=5):
    """Do the probabilities match how often trees are really infested?

    5 equal bins of p (0-0.2, ..., 0.8-1.0); per bin: mean predicted p, share of
    infested trees and number of trees. calibration_curve skips empty bins, so
    the counts are filtered the same way.
    """
    frac_infested, mean_pred = calibration_curve(y, p_cv, n_bins=n_bins, strategy="uniform")
    counts, _ = np.histogram(p_cv, bins=np.linspace(0, 1, n_bins + 1))
    counts = counts[counts > 0]

    table = pd.DataFrame(
        {
            "mean_pred_p": mean_pred,
            "share_infested": frac_infested,
            "difference": frac_infested - mean_pred,
            "n_trees": counts,
        }
    )
    # Chance variation of the share in a bin if the model were calibrated:
    # roughly 1.96 * sqrt(p * (1 - p) / n).
    table["chance_95%"] = 1.96 * np.sqrt(mean_pred * (1 - mean_pred) / counts)
    table["off_diagonal"] = np.where(
        table["difference"].abs() <= 0.1, "close (<= 0.1)",
        np.where(table["difference"] < 0, "BELOW: p too high", "ABOVE: p too low"),
    )
    print("\n=== Calibration (cross-validated p, inspected trees) ===")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    print("Below the diagonal: p too high (list too long). "
          "Above: p too low (list too short).")
    print("Bins with few trees vary more by chance; judge mainly the large bins.")

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
    ax.errorbar(mean_pred, frac_infested, yerr=table["chance_95%"], fmt="o-",
                color="tab:red", capsize=4, label="model (bars: chance variation, 95%)")
    for x, yv, n in zip(mean_pred, frac_infested, counts):
        ax.annotate(f"n={n}", (x, yv), xytext=(6, -14), textcoords="offset points", fontsize=9)
    ax.set_xlabel("mean predicted probability p (per bin)")
    ax.set_ylabel("share of infested trees (per bin)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_title("Calibration of the logistic regression (5-fold CV, inspected trees)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / "calibration.png", dpi=150)
    return table


# ---------------------------------------------------------------
# STEP 7: Compare alternative models (same CV, same metrics)
# ---------------------------------------------------------------
# candidates, e.g.:
#   A: full logistic regression (above)
#   B: logistic without raw east/north
#   C: another model (e.g. gradient boosting / random forest)
# for each: AUC, log-loss, calibration plot
# rule: switch from A only if better calibrated AND about as good in AUC/log-loss
# keep final choice + justification for the report


# ---------------------------------------------------------------
# STEP 8: Predict for all district trees
# ---------------------------------------------------------------
# final_model fit on ALL inspected trees
# district["p_model"] = final_model.predict_proba(district[FEATURES])[:, 1]
# NOTE: probabilities are NOT corrected for the lower infestation rate in the
#       district - that is Task 4.
# sanity: distribution of p_model, no NaNs, one row per tree_id
# save district[["tree_id", "p_model"]] to output csv


# ---------------------------------------------------------------
# STEP 9: Main
# ---------------------------------------------------------------
if __name__ == "__main__":
    inspected, district, y = load_data()
    run_sanity_checks(inspected, district, y)
    model = fit_and_print_model(inspected, y)
    p_cv = cross_validated_performance(inspected, y)
    check_calibration(y, p_cv)
    # steps 7-8 still to be implemented
    plt.show()

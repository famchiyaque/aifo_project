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

# later steps will also need (sklearn): Pipeline, ColumnTransformer,
# StandardScaler, OneHotEncoder, LogisticRegression, cross_val_predict,
# StratifiedKFold, calibration_curve, roc_auc_score, log_loss

root = Path(__file__).resolve().parent.parent
figures_dir = root / "figures"

NUMERIC_FEATURES = [
    "east",
    "north",
    "altitude_m",
    "spruce_share",
    "water_deficit_mm",
    "diameter_cm",
    "height_m",
]
CATEGORICAL_FEATURES = ["aspect"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "infested"
# Excluded on purpose: tree_id (identifier), crew / survey_batch (not tree or
# site properties), bore_dust (only exists for district trees).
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
            "inspected": inspected[NUMERIC_FEATURES].describe().T,
            "district": district[NUMERIC_FEATURES].describe().T,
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
    for ax, col in zip(axes.ravel(), NUMERIC_FEATURES):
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
    corr = inspected[NUMERIC_FEATURES].corr()
    print("\nCorrelation of numeric features (watch height_m vs diameter_cm):")
    print(corr.round(2))

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(NUMERIC_FEATURES)), NUMERIC_FEATURES, rotation=45, ha="right")
    ax.set_yticks(range(len(NUMERIC_FEATURES)), NUMERIC_FEATURES)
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
    plt.show()


# ---------------------------------------------------------------
# STEP 3: Build the pipeline
# ---------------------------------------------------------------
# preprocessing = ColumnTransformer:
#     numeric     -> StandardScaler
#     categorical -> OneHotEncoder(drop first level)
# model = LogisticRegression(NO class_weight, default/no heavy regularization
#                            so weights stay interpretable; decide C explicitly)
# pipeline = Pipeline([preprocessing, model])
# (scaler lives inside the pipeline so it is refit in each CV fold -> no leakage)


# ---------------------------------------------------------------
# STEP 4: Fit on all inspected trees + odds ratios
# ---------------------------------------------------------------
# X = inspected[FEATURES]
# pipeline.fit(X, y)
# get feature names after preprocessing
# weights = model.coef_
# odds_ratio = exp(weights)
# table: feature | weight | odds ratio, sorted by |weight| (distance from 1)
# interpret: >1 raises risk, <1 lowers risk (per 1 SD for numeric features,
#            vs. the dropped reference level for aspect)
# optional: confidence intervals (e.g. statsmodels Logit or bootstrap)
# check: do east/north/altitude/spruce_share stand out as hypothesised?


# ---------------------------------------------------------------
# STEP 5: Cross-validated performance
# ---------------------------------------------------------------
# cv = StratifiedKFold(5, shuffle=True, random_state)
# p_cv = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
# report AUC = roc_auc_score(y, p_cv)
# report log-loss = log_loss(y, p_cv)


# ---------------------------------------------------------------
# STEP 6: Calibration check (inspected trees only, do NOT modify p)
# ---------------------------------------------------------------
# frac_infested, mean_pred = calibration_curve(y, p_cv, n_bins=5, strategy="uniform")
# count trees per bin (np.histogram of p_cv over bins 0-0.2, ..., 0.8-1.0)
# plot: frac_infested (y) vs mean_pred (x), plus diagonal, annotate bin counts
# interpret:
#   within ~0.1 of diagonal (bins with many trees) -> fine
#   below diagonal -> p too high -> list too long
#   above diagonal -> p too low  -> list too short
# save figure for report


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
    # steps 3-8 still to be implemented

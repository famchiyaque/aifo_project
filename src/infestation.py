"""
Task: predict infestation probability for every district tree.
Steps: load + checks, logistic regression (odds ratios), cross-validation,
calibration, kNN on the coordinates, kNN feature for the logistic regression,
model evaluation, district predictions. Choosing the final model is left open.
"""

# ---------------------------------------------------------------
# STEP 0: Setup
# ---------------------------------------------------------------
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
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
class NeighbourShare(BaseEstimator, TransformerMixin):
    """Share of infested trees among a tree's k nearest inspected trees.

    fit_transform (used on the training trees): out-of-fold values from
        cross_val_predict, so a tree is never its own neighbour.
    transform (used on new trees: validation fold or district trees): kNN fit
        on ALL training trees with their labels.
    Because it lives inside the pipeline, cross-validation redoes both parts
    inside every fold, so the validation trees' labels are never used.
    """

    def __init__(self, k=50, weights="uniform"):
        self.k = k
        self.weights = weights

    def fit(self, X, y):
        self.knn_ = KNeighborsClassifier(n_neighbors=self.k, weights=self.weights).fit(X, y)
        return self

    def transform(self, X):
        return self.knn_.predict_proba(X)[:, 1].reshape(-1, 1)

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
        p = cross_val_predict(KNeighborsClassifier(n_neighbors=self.k, weights=self.weights),
                              X, y, cv=cv, method="predict_proba")[:, 1]
        return p.reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["neighbour_share"])


def build_pipeline(neighbour=None):
    """Preprocessing + logistic regression in one object.

    numeric columns: StandardScaler (mean 0, std 1)
    aspect         : one-hot, first level dropped ("east" becomes the reference)
    neighbour      : if given as (k, weights), adds the feature "neighbour_share"
                     (kNN on the coordinates, scaled like the other numeric ones)
    The scaler lives inside the pipeline, so cross-validation refits it on
    each training fold only (no leakage).
    """
    transformers = [
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("aspect", OneHotEncoder(drop="first"), CATEGORICAL_FEATURES),
    ]
    if neighbour is not None:
        transformers.append((
            "neighbour_share",
            Pipeline([("share", NeighbourShare(*neighbour)), ("scale", StandardScaler())]),
            COORDINATES,
        ))
    preprocessing = ColumnTransformer(transformers, verbose_feature_names_out=False)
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


def print_neighbour_model(inspected, y, knn):
    """Logistic regression + neighbour_share: weights and odds ratios only.

    No bootstrap interval here: a resample contains the same tree several
    times, so inside the feature a tree could be its own neighbour and the
    interval of neighbour_share would be too optimistic.
    """
    pipeline = build_pipeline(knn).fit(inspected[FEATURES], y)
    print_model(pipeline, f"Logistic regression + neighbour_share (k={knn[0]}, {knn[1]}), "
                          "odds ratios per 1 SD")
    return pipeline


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
N_RUNS = 10  # as in biomass.py: 10 runs of 5-fold CV, each with a different shuffle
SEEDS = list(range(N_RUNS))  # seeds 0-9, the same for every model -> the same folds


def stratified_cv(seed):
    return StratifiedKFold(5, shuffle=True, random_state=seed)


def cross_validated_probabilities(pipeline, X, y, seed=RANDOM_STATE):
    """Out-of-fold p for every inspected tree (one 5-fold run): each tree is
    predicted by a model that never saw it (the pipeline is refit in every fold)."""
    return cross_val_predict(pipeline, X, y, cv=stratified_cv(seed), method="predict_proba")[:, 1]


def repeated_cv_probabilities(pipeline, X, y):
    """Out-of-fold p of the 10 runs: a list with one array (one p per tree) per run."""
    return [cross_validated_probabilities(pipeline, X, y, seed) for seed in SEEDS]


def cross_validated_performance(inspected, y):
    p_runs = repeated_cv_probabilities(build_pipeline(), inspected[FEATURES], y)
    aucs = np.array([roc_auc_score(y, p) for p in p_runs])
    losses = np.array([log_loss(y, p) for p in p_runs])
    print(f"\n=== Cross-validated performance ({N_RUNS} runs of 5-fold CV, average) ===")
    print(f"AUC      {aucs.mean():.4f}  (std over runs {aucs.std():.4f})   "
          "(ranking: 0.5 = random, 1 = perfect)")
    print(f"log-loss {losses.mean():.4f}  (std over runs {losses.std():.4f})   "
          "(lower is better; 0.693 = always saying p=0.5)")
    return p_runs


# ---------------------------------------------------------------
# STEP 6: Calibration check (inspected trees only, do NOT modify p)
# ---------------------------------------------------------------
def check_calibration(y, p_runs, n_bins=5, name="logistic regression", filename="calibration.png"):
    """Do the probabilities match how often trees are really infested?

    5 equal bins of p (0-0.2, ..., 0.8-1.0); per bin: mean predicted p, share of
    infested trees and number of trees. The out-of-fold p of all 10 CV runs are
    pooled (every tree appears once per run); n_trees is the average number of
    trees per bin in one run. calibration_curve skips empty bins, so the counts
    are filtered the same way.
    """
    n_runs = len(p_runs)
    y_all = np.tile(np.asarray(y), n_runs)
    p_all = np.concatenate(p_runs)
    frac_infested, mean_pred = calibration_curve(y_all, p_all, n_bins=n_bins, strategy="uniform")
    counts, _ = np.histogram(p_all, bins=np.linspace(0, 1, n_bins + 1))
    counts = counts[counts > 0] / n_runs

    table = pd.DataFrame(
        {
            "mean_pred_p": mean_pred,
            "share_infested": frac_infested,
            "difference": frac_infested - mean_pred,
            "n_trees": counts,
        }
    )
    # Chance variation of the share in a bin if the model were calibrated:
    # roughly 1.96 * sqrt(p * (1 - p) / n), n = trees per bin in one run.
    table["chance_95%"] = 1.96 * np.sqrt(mean_pred * (1 - mean_pred) / counts)
    table["off_diagonal"] = np.where(
        table["difference"].abs() <= 0.1, "close (<= 0.1)",
        np.where(table["difference"] < 0, "BELOW: p too high", "ABOVE: p too low"),
    )
    print(f"\n=== Calibration of {name} ({n_runs} CV runs pooled, inspected trees) ===")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    print("Below the diagonal: p too high (list too long). "
          "Above: p too low (list too short).")
    print("Bins with few trees vary more by chance; judge mainly the large bins.")

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
    ax.errorbar(mean_pred, frac_infested, yerr=table["chance_95%"], fmt="o-",
                color="tab:red", capsize=4, label="model (bars: chance variation, 95%)")
    for x, yv, n in zip(mean_pred, frac_infested, counts):
        ax.annotate(f"n={n:.0f}", (x, yv), xytext=(6, -14), textcoords="offset points", fontsize=9)
    ax.set_xlabel("mean predicted probability p (per bin)")
    ax.set_ylabel("share of infested trees (per bin)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_title(f"Calibration of {name}\n({n_runs} x 5-fold CV, inspected trees)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / filename, dpi=150)
    return table


# ---------------------------------------------------------------
# STEP 6b: kNN on the coordinates (do neighbours help?)
# ---------------------------------------------------------------
# Beetles attack nearby trees, so a tree's neighbours may tell us about its risk.
# kNN predicts p = share of infested trees among the k nearest inspected trees.
# east and north are both in metres, so the plain (unscaled) distance is right:
# scaling them separately would stretch one direction and distort "nearby".
# First a coarse grid (1-100), then a fine grid around the best k of the coarse
# grid (k = 50): every second value from 36 to 70. Larger k (80-150) are added
# because the distance-weighted kNN is still good there.
K_VALUES = sorted(set([1, 3, 5, 7, 10, 15, 20, 30, 75, 80, 90, 100, 120, 150]
                      + list(range(36, 71, 2))))
COORDINATES = ["east", "north"]
# "uniform": every neighbour counts the same (p = share of infested neighbours).
# "distance": a neighbour counts 1 / distance, so closer trees weigh more.
WEIGHTINGS = ["uniform", "distance"]


def build_knn_pipeline(k, weights="uniform"):
    """kNN that only looks at the coordinates (the other columns are ignored)."""
    coords = ColumnTransformer([("coordinates", "passthrough", COORDINATES)])
    knn = KNeighborsClassifier(n_neighbors=k, weights=weights)
    return Pipeline([("coordinates", coords), ("model", knn)])


def repeated_fold_log_loss(pipeline, X, y):
    """One value per CV run: the mean log-loss over the 5 folds of that run."""
    return np.array([
        -cross_val_score(pipeline, X, y, cv=stratified_cv(seed), scoring="neg_log_loss").mean()
        for seed in SEEDS
    ])


def choose_k_for_knn(inspected, y):
    """Try several k with uniform and with distance weights; keep the combination
    with the lowest log-loss (mean over the 5 folds, averaged over the 10 CV runs).
    Returns (k, weights)."""
    X = inspected[FEATURES]
    rows = []
    for weights in WEIGHTINGS:
        for k in K_VALUES:
            runs = repeated_fold_log_loss(build_knn_pipeline(k, weights), X, y)
            rows.append({"weights": weights, "k": k,
                         "mean_log_loss": runs.mean(), "std_over_runs": runs.std()})
    long = pd.DataFrame(rows)
    table = long.pivot(index="k", columns="weights", values=["mean_log_loss", "std_over_runs"])
    best = long.loc[long["mean_log_loss"].idxmin()]
    best_k, best_weights = int(best["k"]), best["weights"]

    # Reference: logistic regression, same folds, same way of averaging.
    lr_runs = repeated_fold_log_loss(build_pipeline(), X, y)

    print(f"\n=== kNN on the coordinates: log-loss per k and weighting "
          f"({N_RUNS} runs of 5-fold CV, average) ===")
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))
    for weights in WEIGHTINGS:
        part = long[long["weights"] == weights].set_index("k")["mean_log_loss"]
        print(f"best for {weights:8s}: k = {part.idxmin()} (log-loss {part.min():.4f}); "
              "five best k: " + ", ".join(f"{k} ({v:.4f})" for k, v in part.nsmallest(5).items()))
    print(f"overall best: k = {best_k}, weights = {best_weights} "
          f"(mean log-loss {best['mean_log_loss']:.4f})")
    print(f"reference: logistic regression {lr_runs.mean():.4f} (std over runs {lr_runs.std():.4f})")

    colors = {"uniform": "tab:blue", "distance": "tab:green"}
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(13, 4.8))
    for a in (ax, zoom):
        for weights in WEIGHTINGS:
            part = long[long["weights"] == weights].set_index("k")
            a.errorbar(part.index, part["mean_log_loss"], yerr=part["std_over_runs"],
                       fmt="o-", capsize=3, color=colors[weights], markersize=4,
                       label=f"kNN, {weights} weights (bars: std over runs)")
        a.axhline(lr_runs.mean(), color="tab:red", linestyle="--", label="logistic regression")
        a.axvline(best_k, color="k", linewidth=0.8, alpha=0.5)
        a.set_xlabel("k (number of neighbours)")
        a.set_ylabel(f"log-loss, average of {N_RUNS} runs of 5-fold CV")
    ax.axhline(np.log(2), color="grey", linestyle=":", label="always p = 0.5 (0.693)")
    ax.set_xscale("log")
    ticks = [1, 3, 5, 10, 20, 30, 50, 75, 100, 150]
    ax.set_xticks(ticks, [str(k) for k in ticks])
    # Small k gives p = 0 or 1 for many trees, so the log-loss explodes. Cut the
    # axis so the interesting range is readable.
    ax.set_ylim(0.4, 1.2)
    ax.text(0.02, 0.02, "small k (below about 10-15) are above the plot", transform=ax.transAxes,
            va="bottom", fontsize=8)
    ax.set_title("kNN on the coordinates: choice of k")
    ax.legend(loc="upper right", fontsize=8)
    zoom.set_xlim(30, 155)
    zoom.set_ylim(0.46, 0.65)
    zoom.set_title("zoom: k from 30 to 150")
    fig.tight_layout()
    fig.savefig(figures_dir / "knn_k_choice.png", dpi=150)
    return best_k, best_weights


# ---------------------------------------------------------------
# STEP 6c: kNN feature for the logistic regression
# ---------------------------------------------------------------
# neighbour_share = share of infested trees among a tree's k nearest inspected
# trees (k and weights = best of step 6b). It is the class NeighbourShare (step 3)
# and is switched on with build_pipeline((k, weights)):
#   inspected trees: values come from cross_val_predict, so a tree is never its
#                    own neighbour
#   district trees : kNN fit on ALL inspected trees (labels known)
# Inside cross-validation the same happens within each fold, so the validation
# trees never see their own labels. Printed by print_neighbour_model (step 4).


# ---------------------------------------------------------------
# STEP 7: Evaluate the models with cross-validation
# ---------------------------------------------------------------
# Models: baseline (every tree gets the sample share), logistic regression,
# kNN on the coordinates, logistic regression + neighbour_share.
# All use the same folds: 10 runs of 5-fold CV (seeds 0-9), results averaged. Per model: confusion matrix and precision/recall at
# threshold 0.5, ROC/AUC, log-loss, calibration check (only checking, p is never
# adjusted). The choice of the final model is made in step 7b.
THRESHOLD = 0.5


def per_fold_log_loss(y, p, seed):
    """Mean and std of the log-loss over the 5 folds of one run (to judge differences)."""
    scores = [log_loss(y.iloc[test], p[test], labels=[0, 1])
              for _, test in stratified_cv(seed).split(np.zeros(len(y)), y)]
    return np.mean(scores), np.std(scores)


def evaluate_one(y, p, seed):
    """All metrics of one CV run (p = out-of-fold probabilities of that run)."""
    pred = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fold_mean, fold_std = per_fold_log_loss(y, p, seed)
    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "AUC": roc_auc_score(y, p),
        "log_loss": log_loss(y, p),
        "log_loss_fold_mean": fold_mean,
        "log_loss_fold_std": fold_std,
    }


def evaluate_runs(y, p_runs):
    """Average of the metrics over the 10 CV runs (run i used seed i)."""
    runs = pd.DataFrame([evaluate_one(y, p, seed) for seed, p in enumerate(p_runs)])
    result = runs.mean().to_dict()
    result["AUC_std_runs"] = runs["AUC"].std(ddof=0)
    result["log_loss_std_runs"] = runs["log_loss"].std(ddof=0)
    return result


def summarize_calibration(table, big_bin=50):
    """Numbers behind the calibration plot (the judgement is up to the reader)."""
    diff = table["difference"].abs()
    big = table["n_trees"] >= big_bin
    return {
        "max_abs_diff_all_bins": diff.max(),
        "max_abs_diff_bins_n>=50": diff[big].max() if big.any() else np.nan,
        "bins_more_than_0.1_off": int((diff > 0.1).sum()),
        "bins_off_and_n>=50": int(((diff > 0.1) & big).sum()),
    }


def plot_roc_curves(y, probabilities, results):
    """Mean ROC curve over the 10 runs (TPR averaged on a common FPR grid)."""
    grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for name, p_runs in probabilities.items():
        if name.startswith("baseline"):
            continue
        tprs = []
        for p in p_runs:
            fpr, tpr, _ = roc_curve(y, p)
            tprs.append(np.interp(grid, fpr, tpr))
        ax.plot(grid, np.mean(tprs, axis=0), label=f"{name} (AUC {results.loc[name, 'AUC']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="baseline: sample share (AUC 0.500)")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate (recall)")
    ax.set_aspect("equal")
    ax.set_title(f"ROC curves ({N_RUNS} x 5-fold CV, average, inspected trees)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "roc_curves.png", dpi=150)


def plot_confusion_matrices(results):
    """Average confusion matrix over the 10 runs (so the counts are not whole numbers)."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, name in zip(axes.ravel(), results.index):
        matrix = results.loc[name, ["TN", "FP", "FN", "TP"]].to_numpy(dtype=float).reshape(2, 2)
        ConfusionMatrixDisplay(matrix, display_labels=["healthy", "infested"]).plot(
            ax=ax, colorbar=False, values_format=".1f")
        ax.set_title(name, fontsize=9)
    fig.suptitle(f"Confusion matrices at threshold {THRESHOLD} "
                 f"(average over {N_RUNS} x 5-fold CV)")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrices.png", dpi=150)


def plot_calibration_overlay(calibrations):
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
    for name, table in calibrations.items():
        ax.plot(table["mean_pred_p"], table["share_infested"], "o-", label=name)
    ax.set_xlabel("mean predicted probability p (per bin)")
    ax.set_ylabel("share of infested trees (per bin)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_title(f"Calibration of all models ({N_RUNS} x 5-fold CV)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "calibration_all_models.png", dpi=150)


def model_names(knn):
    """The three model names, used as row names of the results table."""
    k, weights = knn
    return (
        "logistic regression",
        f"kNN on coordinates (k={k}, {weights})",
        f"{FINAL_MODEL_NAME} (k={k}, {weights})",
    )


def evaluate_models(inspected, y, knn, p_lr_runs):
    X = inspected[FEATURES]
    lr_name, knn_name, lr_knn_name = model_names(knn)
    k, weights = knn
    base_name = "baseline (sample share)"

    # Out-of-fold p of the 10 runs for every model (same seeds -> same folds).
    probabilities = {
        base_name: [np.full(len(y), y.mean())] * N_RUNS,  # the same p for every tree
        lr_name: p_lr_runs,
        knn_name: repeated_cv_probabilities(build_knn_pipeline(k, weights), X, y),
        lr_knn_name: repeated_cv_probabilities(build_pipeline(knn), X, y),
    }
    print(f"\nBaseline: every tree gets p = {y.mean():.3f} (sample share)")

    results = pd.DataFrame({name: evaluate_runs(y, p_runs)
                            for name, p_runs in probabilities.items()}).T

    # Calibration of every model (the baseline has a single value, nothing to bin).
    filenames = {
        lr_name: "calibration.png",
        knn_name: "calibration_knn.png",
        lr_knn_name: "calibration_lr_neighbour_share.png",
    }
    calibrations = {}
    for name, filename in filenames.items():
        calibrations[name] = check_calibration(y, probabilities[name], name=name, filename=filename)
        for key, value in summarize_calibration(calibrations[name]).items():
            results.loc[name, key] = value

    print(f"\n=== Model comparison (average of {N_RUNS} runs of 5-fold CV, threshold {THRESHOLD}) ===")
    count_cols = ["TN", "FP", "FN", "TP"]
    results[count_cols] = results[count_cols].round(1)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(results.to_string(float_format=lambda v: f"{v:.3f}"))
    print("TN/FP/FN/TP: average counts per run; 'infested' = positive. "
          "Precision of the baseline is 0 by convention (it never predicts 'infested').")
    print("*_std_runs: std over the 10 runs (dependence on the shuffle). "
          "log_loss_fold_std: spread over the 5 folds, averaged over the runs; "
          "differences smaller than this are not clear.")

    results.to_csv(root / "work" / "model_comparison.csv")
    plot_roc_curves(y, probabilities, results)
    plot_confusion_matrices(results)
    plot_calibration_overlay(calibrations)
    return results, probabilities


# ---------------------------------------------------------------
# STEP 7b: Choose the final model
# ---------------------------------------------------------------
# Rule (task: Task 4 needs calibrated probabilities, so calibration comes first):
#   1. keep the models that are calibrated: no bin with at least 50 trees is more
#      than 0.1 away from the diagonal
#   2. among those take the lowest log-loss (AUC is shown as a second check)
# Result with the current data: logistic regression + neighbour_share. It has the
# best log-loss and AUC of all models, it is calibrated, and its kNN feature uses
# the beetles' tendency to attack nearby trees. The kNN alone is better than the
# plain logistic regression in log-loss but not calibrated in the middle bin.
# For "which properties raise the risk" (odds ratios with intervals) we still use
# the plain logistic regression, because the neighbour share takes over much of
# the site effects in the final model.
FINAL_MODEL_NAME = "logistic regression + neighbour_share"


def choose_model(results, knn):
    """Apply the rule above and return the name of the chosen model."""
    lr_name, knn_name, lr_knn_name = model_names(knn)
    candidates = results.drop(index="baseline (sample share)").copy()
    candidates["calibrated"] = candidates["bins_off_and_n>=50"] == 0
    print("\n=== Choice of the final model ===")
    print(candidates[["calibrated", "max_abs_diff_bins_n>=50", "log_loss", "AUC",
                      "precision", "recall"]].to_string(float_format=lambda v: f"{v:.3f}"))
    calibrated = candidates[candidates["calibrated"]]
    chosen = calibrated["log_loss"].idxmin()
    print(f"Chosen: {chosen} (lowest log-loss among the calibrated models)")
    assert chosen == lr_knn_name, "the final model changed; update the notes and FINAL_MODEL_NAME"
    return chosen


# ---------------------------------------------------------------
# STEP 8: Predict for all district trees
# ---------------------------------------------------------------
# The chosen model is fit on ALL inspected trees and predicts p_model for every
# district tree (the neighbour_share of a district tree comes from all inspected
# trees and their labels). The other two models are saved as comparison columns.
# The probabilities are NOT corrected for the lower infestation rate in the
# district - that is Task 4. The calibration above holds for trees like the
# inspected ones only.
def predict_district(inspected, district, y, knn, chosen):
    X = inspected[FEATURES]
    lr_name, knn_name, lr_knn_name = model_names(knn)
    pipelines = {
        lr_knn_name: build_pipeline(knn),
        lr_name: build_pipeline(),
        knn_name: build_knn_pipeline(*knn),
    }
    columns = {lr_knn_name: "p_model", lr_name: "p_logistic", knn_name: "p_knn"}
    assert chosen == lr_knn_name

    out = district[["tree_id"]].copy()
    for name, pipeline in pipelines.items():
        pipeline.fit(X, y)  # the kNN feature of the district comes from all inspected trees
        out[columns[name]] = pipeline.predict_proba(district[FEATURES])[:, 1]

    # Sanity checks
    p_columns = list(columns.values())
    assert len(out) == len(district)
    assert out["tree_id"].is_unique, "tree_id is not unique"
    assert not out[p_columns].isna().any().any(), "NaN in the probabilities"
    assert out[p_columns].ge(0).all().all() and out[p_columns].le(1).all().all()
    print(f"\n=== District predictions ({len(out)} trees, uncorrected) ===")
    print(out[p_columns].describe().round(3).to_string())
    print(f"Mean p per model (inspected trees are {y.mean():.3f} infested): "
          + ", ".join(f"{c} {out[c].mean():.3f}" for c in p_columns))
    print("Correlation between the models' p:")
    print(out[p_columns].corr().round(3).to_string())

    path = root / "cleaned" / "train" / "district_infestation_probabilities.csv"
    out.to_csv(path, index=False)
    print(f"saved {path} (p_model = final model, the other columns for comparison)")

    # Map of the final model, and its distribution
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.3, 1]})
    sc = ax.scatter(district["east"], district["north"], c=out["p_model"], s=8,
                    cmap="coolwarm", vmin=0, vmax=1)
    ax.set_aspect("equal")
    ax.set_title(f"p_model of every district tree\n({FINAL_MODEL_NAME}, uncorrected)")
    fig.colorbar(sc, ax=ax, label="predicted p (uncorrected)", shrink=0.8)
    hist.hist(out["p_model"], bins=20, range=(0, 1), color="tab:blue", edgecolor="white")
    hist.set_xlabel("p_model")
    hist.set_ylabel("number of district trees")
    hist.set_title("distribution of p_model")
    fig.tight_layout()
    fig.savefig(figures_dir / "district_probabilities_map.png", dpi=150)
    return out


# ---------------------------------------------------------------
# STEP 9: Main
# ---------------------------------------------------------------
if __name__ == "__main__":
    inspected, district, y = load_data()
    run_sanity_checks(inspected, district, y)
    model = fit_and_print_model(inspected, y)  # odds ratios of the plain logistic regression
    p_lr_runs = cross_validated_performance(inspected, y)
    knn = choose_k_for_knn(inspected, y)  # (k, weights)
    print_neighbour_model(inspected, y, knn)
    results, probabilities = evaluate_models(inspected, y, knn, p_lr_runs)
    chosen = choose_model(results, knn)
    district_p = predict_district(inspected, district, y, knn, chosen)
    plt.show()

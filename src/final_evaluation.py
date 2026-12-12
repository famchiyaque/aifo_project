"""
Last stage of the pipeline: the one and only look at test/ (the "new data from the office").

How train/ and test/ are used:
  - Everything was built, compared, chosen and fitted on train/ only (5-fold CV, see biomass.py and
    infestation.py). This script changes nothing: it re-derives the chosen models from train/, fits them
    on ALL of train/ and uses test/ once, without any refit afterwards.
  - Compares three numbers: biomass RMSE in kg (Task 2), AUC and log-loss (Task 3).
      train/: 5-fold CV repeated 10 times -> 50 folds -> mean and standard deviation
      test/ : each number computed once, with the models fitted on all of train/
      distance in SD = (test value - mean) / SD
    A test value more than about 2 SD from the mean needs an explanation, more than 3 SD may be a bug.
  - Saves the fitted models to models/ (biomass_model.joblib, infestation_model.joblib, sample_share.json),
    which predict.py loads. This is the code that fits the final models.
  - Runs the final script (pipeline.run) on test/district_trees.csv. The felling list and check list
    go to output_test/ (so the files of train/ in this folder are not overwritten).

Run (cleaner.py first, it writes cleaned/train and cleaned/test):  python src/final_evaluation.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import biomass as bm  # noqa: E402  (src/biomass.py: Task 2 stage script)
import infestation as inf  # noqa: E402  (src/infestation.py: Task 3 stage script)
from pipeline import biomass as pipeline_biomass  # noqa: E402
from pipeline import infestation as pipeline_infestation  # noqa: E402
from pipeline.run import run  # noqa: E402

N_REPEATS = 10  # 10 x 5-fold CV = 50 folds (seeds 0-9, the same shuffles as in biomass.py / infestation.py)
figures_dir = root / "figures"


# ---------------------------------------------------------------
# STEP 1: Rebuild the chosen models from train/ (same rules as in the stage scripts)
# ---------------------------------------------------------------
def choose_models(felled, inspected, y):
    best_site_columns, _ = bm.compare_site_properties(felled, bm.SITE_COLUMNS)  # Task 2: log model + site property
    knn = inf.choose_k_for_knn(inspected, y)                                    # Task 3: (k, weights)
    print(f"\nchosen biomass model: log model + {best_site_columns or 'no site property'}")
    print(f"chosen infestation model: {inf.FINAL_MODEL_NAME}, k = {knn[0]}, weights = {knn[1]}")
    # pipeline/biomass.py (predict.py) expects exactly this model
    assert best_site_columns == ["altitude_m"], "the chosen biomass model changed: update pipeline/biomass.py"
    return best_site_columns, knn


# ---------------------------------------------------------------
# STEP 2: train/: 10 x 5-fold CV -> 50 values per number
# ---------------------------------------------------------------
def train_biomass_rmse(felled, site_columns):
    # RMSE in kg of each validation fold
    return np.concatenate([bm.cross_validate_rmse(felled, site_columns, seed=seed) for seed in range(N_REPEATS)])


def train_infestation_metrics(inspected, y, make_pipeline):
    # AUC and log-loss of each validation fold (the pipeline is refit on the training part of every fold,
    # including the neighbour_share feature, so the validation labels are never used)
    X = inspected[inf.FEATURES]
    aucs, losses = [], []
    for seed in range(N_REPEATS):
        for fit_index, validation_index in inf.stratified_cv(seed).split(X, y):
            pipeline = make_pipeline().fit(X.iloc[fit_index], y.iloc[fit_index])
            p = pipeline.predict_proba(X.iloc[validation_index])[:, 1]
            aucs.append(roc_auc_score(y.iloc[validation_index], p))
            losses.append(log_loss(y.iloc[validation_index], p, labels=[0, 1]))
    return np.array(aucs), np.array(losses)


# ---------------------------------------------------------------
# STEP 3: test/: fit on all of train/, compute each number once
# ---------------------------------------------------------------
def fit_final_models(felled, inspected, y, knn):
    # the models of pipeline/: fitted on ALL of train/, saved to models/ for predict.py
    biomass_model = pipeline_biomass.fit_model(felled)
    infestation_model = pipeline_infestation.fit_model(inspected, knn)
    pipeline_biomass.save_model(biomass_model)
    pipeline_infestation.save_model(infestation_model, y.mean(), knn)
    print(f"\nmodels saved to {pipeline_biomass.MODELS_DIR}")
    return biomass_model, infestation_model


def load_test_inspected():
    test_inspected = pd.read_csv(root / "cleaned" / "test" / "inspected_trees.csv")
    return test_inspected, test_inspected[inf.TARGET].astype(int)


def test_numbers(biomass_model, infestation_model):
    test_felled = bm.load_felled_trees("test")
    predicted_kg = pipeline_biomass.predict_biomass_kg(biomass_model, test_felled)
    rmse = np.sqrt(mean_squared_error(test_felled[bm.TARGET], predicted_kg))

    test_inspected, y_test = load_test_inspected()
    p = infestation_model.predict_proba(test_inspected[inf.FEATURES])[:, 1]
    print(f"\ntest/: {len(test_felled)} felled trees, {len(test_inspected)} inspected trees "
          f"({y_test.mean():.3f} infested)")
    return rmse, roc_auc_score(y_test, p), log_loss(y_test, p, labels=[0, 1])


def other_models_check(inspected, y, knn):
    """Same comparison for the two models without the neighbour feature (not part of the table).
    Used in the report to explain why the final model does better on test/ than in CV."""
    test_inspected, y_test = load_test_inspected()
    models = {
        "logistic regression": lambda: inf.build_pipeline(),
        "kNN on coordinates": lambda: inf.build_knn_pipeline(*knn),
    }
    print("\n=== the same comparison for the models without the neighbour feature ===")
    for name, make in models.items():
        aucs, losses = train_infestation_metrics(inspected, y, make)
        p = make().fit(inspected[inf.FEATURES], y).predict_proba(test_inspected[inf.FEATURES])[:, 1]
        auc, loss = roc_auc_score(y_test, p), log_loss(y_test, p, labels=[0, 1])
        print(f"{name:20s} AUC {aucs.mean():.3f} +- {aucs.std(ddof=1):.3f}, test {auc:.3f} "
              f"({(auc - aucs.mean()) / aucs.std(ddof=1):+.1f} SD); log-loss {losses.mean():.3f} +- "
              f"{losses.std(ddof=1):.3f}, test {loss:.3f} ({(loss - losses.mean()) / losses.std(ddof=1):+.1f} SD)")


# ---------------------------------------------------------------
# STEP 4: Comparison table and figure
# ---------------------------------------------------------------
def comparison_table(train_values, test_values):
    rows = []
    for name, folds in train_values.items():
        mean, sd = folds.mean(), folds.std(ddof=1)
        rows.append({"number": name, "train_mean": mean, "train_sd": sd, "test": test_values[name],
                     "distance_in_sd": (test_values[name] - mean) / sd})
    return pd.DataFrame(rows)


def verdict(distance):
    if abs(distance) > 3:
        return "more than 3 SD: very unlikely, look for a bug"
    if abs(distance) > 2:
        return "more than 2 SD: needs an explanation"
    return "within 2 SD"


def print_table(table):
    units = {"Biomass RMSE": " kg", "AUC": "", "Log-loss": ""}
    digits = {"Biomass RMSE": 1, "AUC": 3, "Log-loss": 3}
    print(f"\n=== train/ ({N_REPEATS} x 5-fold CV = {N_REPEATS * 5} folds) against test/ (once) ===")
    print(f"{'number':14s} {'train/: mean +- SD (50 folds)':32s} {'test/':>10s} {'distance in SD':>15s}")
    for _, row in table.iterrows():
        d, u = digits[row["number"]], units[row["number"]]
        train = f"{row['train_mean']:.{d}f} +- {row['train_sd']:.{d}f}{u}"
        test = f"{row['test']:.{d}f}{u}"
        print(f"{row['number']:14s} {train:32s} {test:>10s} {row['distance_in_sd']:>+15.1f}   "
              f"{verdict(row['distance_in_sd'])}")
    print("SD = standard deviation over the 50 folds (n - 1). "
          "Distance in SD = (test value - mean) / SD.")


def plot_comparison(train_values, test_values, table):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, folds) in zip(axes, train_values.items()):
        row = table.set_index("number").loc[name]
        ax.hist(folds, bins=15, color="tab:blue", alpha=0.6, label="50 folds of train/")
        ax.axvline(row["train_mean"], color="tab:blue", lw=1.5, label="mean of the folds")
        ax.axvspan(row["train_mean"] - 2 * row["train_sd"], row["train_mean"] + 2 * row["train_sd"],
                   color="tab:blue", alpha=0.12, label="mean +- 2 SD")
        ax.axvline(test_values[name], color="tab:red", lw=2, label="test/")
        ax.set_title(f"{name}: test/ is {row['distance_in_sd']:+.1f} SD from the mean")
        ax.set_xlabel(name + (" (kg)" if name == "Biomass RMSE" else ""))
        ax.set_ylabel("number of folds")
    axes[0].legend(fontsize=8)
    fig.suptitle("train/ (10 x 5-fold CV) against test/ (once)")
    fig.tight_layout()
    figures_dir.mkdir(exist_ok=True)
    fig.savefig(figures_dir / "final_train_vs_test.png", dpi=150)


# ---------------------------------------------------------------
# STEP 5: Main
# ---------------------------------------------------------------
def main():
    # everything below is derived from train/ only
    felled = bm.load_felled_trees("train")
    inspected, _district, y = inf.load_data()
    site_columns, knn = choose_models(felled, inspected, y)

    print(f"\nrepeating the 5-fold CV {N_REPEATS} times on train/ ...")
    train_rmse = train_biomass_rmse(felled, site_columns)
    train_auc, train_loss = train_infestation_metrics(inspected, y, lambda: inf.build_pipeline(knn))
    train_values = {"Biomass RMSE": train_rmse, "AUC": train_auc, "Log-loss": train_loss}

    # the pipeline is final: fit once on all of train/, then open test/ (no refit afterwards)
    biomass_model, infestation_model = fit_final_models(felled, inspected, y, knn)
    test_rmse, test_auc, test_loss = test_numbers(biomass_model, infestation_model)
    test_values = {"Biomass RMSE": test_rmse, "AUC": test_auc, "Log-loss": test_loss}

    table = comparison_table(train_values, test_values)
    print_table(table)
    table.to_csv(root / "final_evaluation.csv", index=False)
    plot_comparison(train_values, test_values, table)

    other_models_check(inspected, y, knn)

    # the final script on the district of test/, with exactly the models fitted on train/
    out_dir = root / "output_test"
    out_dir.mkdir(exist_ok=True)
    print("\n=== final script on test/district_trees.csv ===")
    run(root / "test" / "district_trees.csv", root / "facts.yaml", out_dir=out_dir,
        biomass_model=biomass_model, infestation_model=infestation_model, sample_share=float(y.mean()))
    print(f"felling_list.csv, check_list.csv, ... written to {out_dir}")
    plt.show()


if __name__ == "__main__":
    main()

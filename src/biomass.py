import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

# path to the team13 root
root = Path(__file__).resolve().parent.parent

INPUTS = ["diameter_cm", "height_m"]
TARGET = "biomass_kg"
# site properties that could improve the model (crew and survey_batch are measurement metadata, not site properties)
SITE_COLUMNS = ["east", "north", "altitude_m", "spruce_share", "water_deficit_mm", "aspect"]


def load_felled_trees(folder="train"):
    # cleaned/train/ and cleaned/test/ are written by cleaner.py (run it first)
    df = pd.read_csv(root / "cleaned" / folder / "felled_trees.csv")
    # rows the models can not use (missing values, or non-positive values the log can't handle)
    df = df.dropna(subset=INPUTS + [TARGET])
    return df[(df[INPUTS + [TARGET]] > 0).all(axis=1)].reset_index(drop=True)


def get_linear_model(df, input_columns, output_column):
    # sklearn finds the weights (least squares)
    return LinearRegression().fit(df[input_columns], df[output_column])


def add_site_columns(features, df, site_columns):
    # optional site properties are added as they are (not logged)
    for column in site_columns:
        if column == "aspect":
            # text column: one 0/1 column per aspect (one is left out, it is implied by the others)
            dummies = pd.get_dummies(df["aspect"], prefix="aspect", drop_first=True, dtype=float)
            features = features.join(dummies)
        else:
            features[column] = df[column]
    return features


def get_log_columns(df, site_columns=()):
    # power law: biomass = a * d^b * h^c  ->  log(biomass) = log(a) + b*log(d) + c*log(h)
    log_df = pd.DataFrame(
        {
            "log_diameter": np.log(df["diameter_cm"]),
            "log_height": np.log(df["height_m"]),
        }
    )
    if TARGET in df:  # the district trees have no biomass
        log_df["log_biomass"] = np.log(df[TARGET])
    return add_site_columns(log_df, df, site_columns)


def get_forest_features(df, site_columns=()):
    # the forest works on the plain values: trees split on thresholds, no logarithms needed
    return add_site_columns(df[INPUTS].copy(), df, site_columns)


def get_cv_splitter(n_splits=5):
    # same seed -> every call gets exactly the same folds, so comparisons are fair
    return KFold(n_splits=n_splits, shuffle=True, random_state=0)


def cross_validate_rmse(df, site_columns=(), n_splits=5):
    # RMSE in kg of the log model on each validation fold (5-fold CV on the training data)
    features = get_log_columns(df, site_columns)
    input_columns = [c for c in features.columns if c != "log_biomass"]
    cv = get_cv_splitter(n_splits)
    fold_rmses = []
    for train_index, validation_index in cv.split(features):
        model = get_linear_model(features.iloc[train_index], input_columns, "log_biomass")
        predicted_kg = predict_kg(model, features.iloc[validation_index][input_columns], log=True)
        real_kg = df[TARGET].iloc[validation_index]
        fold_rmses.append(np.sqrt(mean_squared_error(real_kg, predicted_kg)))
    return np.array(fold_rmses)


def compare_site_properties(df, candidates):
    # does adding ONE site property lower the mean CV RMSE?
    # returns the columns of the best model and the fold RMSEs of every model (for the plot)
    baseline = cross_validate_rmse(df)
    print(f"without site property: mean RMSE {baseline.mean():.1f} kg (std over folds {baseline.std():.1f})")

    results = {"none": baseline}
    best_columns, best_mean = [], baseline.mean()
    for column in candidates:
        folds = cross_validate_rmse(df, [column])
        results[column] = folds
        better_folds = int((folds < baseline).sum())
        change = folds.mean() - baseline.mean()
        print(
            f"with {column}: mean RMSE {folds.mean():.1f} kg ({change:+.1f} kg, {change / baseline.mean():+.1%}), "
            f"lower than without in {better_folds} of {len(folds)} folds"
        )
        if folds.mean() < best_mean:
            best_columns, best_mean = [column], folds.mean()

    print(f"best model: log model with {best_columns if best_columns else 'no site property'}")
    return best_columns, results


def plot_site_property_comparison(results, best_columns):
    # one dot per model = mean CV RMSE, bar = std over the 5 folds, small dots = the single folds
    names = list(results)
    baseline_mean = results["none"].mean()
    best = best_columns[0] if best_columns else "none"

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.axhline(baseline_mean, color="gray", ls="--", lw=1, label="mean without site property")
    for i, name in enumerate(names):
        folds = results[name]
        color = "tab:green" if name == best else "tab:blue"
        ax.scatter([i] * len(folds), folds, s=14, color=color, alpha=0.35)
        ax.errorbar(i, folds.mean(), yerr=folds.std(), fmt="o", color=color, capsize=5, ms=8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(["no site\nproperty" if n == "none" else n for n in names])
    ax.set_ylabel("5-fold CV RMSE (kg)")
    ax.set_title("Log model with one site property added (green = lowest mean RMSE)")
    ax.legend()
    fig.tight_layout()

    # saved for the report
    figures_dir = root / "figures"
    figures_dir.mkdir(exist_ok=True)
    fig.savefig(figures_dir / "site_property_cv_rmse.png", dpi=150)


def cross_validate_baseline_rmse(df, n_splits=5):
    # baseline: every validation tree is predicted with the mean biomass of the training part of the fold
    cv = get_cv_splitter(n_splits)
    fold_rmses = []
    for train_index, validation_index in cv.split(df):
        mean_kg = df[TARGET].iloc[train_index].mean()
        real_kg = df[TARGET].iloc[validation_index]
        predicted_kg = np.full(len(real_kg), mean_kg)
        fold_rmses.append(np.sqrt(mean_squared_error(real_kg, predicted_kg)))
    return np.array(fold_rmses)


def plot_cv_rmse_comparison(results, title, filename):
    # same style as the site property figure: dot = mean CV RMSE, bar = std over folds, small dots = single folds
    colors = ["tab:gray", "tab:green", "tab:orange"]
    fig, ax = plt.subplots(figsize=(3 + 1.6 * len(results), 4.5))
    for i, (name, folds) in enumerate(results.items()):
        color = colors[i]
        ax.scatter([i] * len(folds), folds, s=14, color=color, alpha=0.35)
        ax.errorbar(i, folds.mean(), yerr=folds.std(), fmt="o", color=color, capsize=5, ms=8)
        ax.annotate(f"{folds.mean():.0f} kg", (i, folds.mean()), textcoords="offset points", xytext=(14, -3))
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels(list(results))
    ax.set_xlim(-0.5, len(results) - 0.5)
    ax.set_ylabel("5-fold CV RMSE (kg)")
    ax.set_title(title)
    fig.tight_layout()

    figures_dir = root / "figures"
    figures_dir.mkdir(exist_ok=True)
    fig.savefig(figures_dir / filename, dpi=150)


def make_forest():
    # settings from the week 12 exercise
    return RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1)


def cross_validate_forest_rmse(df, site_columns=(), n_splits=5):
    # RMSE in kg of the random forest on each validation fold, same folds as the log model
    features = get_forest_features(df, site_columns)
    cv = get_cv_splitter(n_splits)
    fold_rmses = []
    for train_index, validation_index in cv.split(features):
        forest = make_forest().fit(features.iloc[train_index], df[TARGET].iloc[train_index])
        predicted_kg = forest.predict(features.iloc[validation_index])
        real_kg = df[TARGET].iloc[validation_index]
        fold_rmses.append(np.sqrt(mean_squared_error(real_kg, predicted_kg)))
    return np.array(fold_rmses)


def predict_district_biomass(felled, district, site_columns=()):
    # fit both models on ALL felled trees, predict the biomass (kg) of every district tree
    log_felled = get_log_columns(felled, site_columns)
    log_inputs = [c for c in log_felled.columns if c != "log_biomass"]
    log_model = get_linear_model(log_felled, log_inputs, "log_biomass")
    # reindex: the district trees must have exactly the columns the model was fitted on
    log_district = get_log_columns(district, site_columns).reindex(columns=log_inputs, fill_value=0.0)
    log_predicted = predict_kg(log_model, log_district, log=True)

    forest_felled = get_forest_features(felled, site_columns)
    forest = make_forest().fit(forest_felled, felled[TARGET])
    forest_district = get_forest_features(district, site_columns).reindex(columns=forest_felled.columns, fill_value=0.0)
    forest_predicted = forest.predict(forest_district)
    return log_predicted, forest_predicted


def plot_predictions_vs_diameter(felled, district, log_predicted, forest_predicted, model_name):
    # the dashed line is the thickest tree we ever felled: to its right both models have to extrapolate
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(district["diameter_cm"], log_predicted, s=5, color="tab:green", alpha=0.5, label=model_name)
    ax.scatter(district["diameter_cm"], forest_predicted, s=5, color="tab:orange", alpha=0.5, label="random forest")
    ax.scatter(felled["diameter_cm"], felled[TARGET], s=8, color="black", alpha=0.6, label="felled trees (real biomass)")
    ax.axvline(felled["diameter_cm"].max(), color="tab:blue", ls="--", lw=1, label="thickest felled tree")
    ax.set_xlabel("diameter_cm")
    ax.set_ylabel("biomass_kg")
    ax.set_title("Predicted biomass of the district trees")
    ax.legend(markerscale=3)
    fig.tight_layout()

    figures_dir = root / "figures"
    figures_dir.mkdir(exist_ok=True)
    fig.savefig(figures_dir / "predictions_vs_diameter.png", dpi=150)


def load_district_trees(folder="train"):
    return pd.read_csv(root / "cleaned" / folder / "district_trees.csv")


def get_extrapolation_mask(felled, district):
    # True for district trees whose diameter OR height lies outside the range of the felled trees
    outside = pd.Series(False, index=district.index)
    for column in INPUTS:
        outside |= (district[column] < felled[column].min()) | (district[column] > felled[column].max())
    return outside


def compare_district_with_felled(felled, district):
    # prints how many district trees are smaller/larger than anything we felled
    for column in INPUTS:
        low, high = felled[column].min(), felled[column].max()
        below = int((district[column] < low).sum())
        above = int((district[column] > high).sum())
        print(
            f"{column}: felled trees {low:.1f} to {high:.1f}, district trees {district[column].min():.1f} to "
            f"{district[column].max():.1f}; below the felled range: {below}, above: {above}"
        )
    outside = get_extrapolation_mask(felled, district)
    print(f"district trees the model must extrapolate for: {int(outside.sum())} of {len(district)} ({outside.mean():.1%})")


def plot_district_vs_felled(felled, district):
    # left: every tree as a point (diameter vs height); right: how the diameters and heights are distributed
    outside = get_extrapolation_mask(felled, district)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    ax.scatter(district.loc[~outside, "diameter_cm"], district.loc[~outside, "height_m"], s=6, color="lightgray",
               label=f"district trees inside the felled range ({int((~outside).sum())})")
    ax.scatter(district.loc[outside, "diameter_cm"], district.loc[outside, "height_m"], s=10, color="tab:red",
               label=f"district trees outside it ({int(outside.sum())})")
    ax.scatter(felled["diameter_cm"], felled["height_m"], s=8, color="tab:blue", label=f"felled trees ({len(felled)})")
    ax.set_xlabel("diameter_cm")
    ax.set_ylabel("height_m")
    ax.legend(fontsize=8)

    for ax, column in zip(axes[1:], INPUTS):
        low, high = felled[column].min(), felled[column].max()
        bins = np.linspace(min(low, district[column].min()), max(high, district[column].max()), 40)
        ax.hist(district[column], bins=bins, density=True, alpha=0.5, color="gray", label="district trees")
        ax.hist(felled[column], bins=bins, density=True, alpha=0.5, color="tab:blue", label="felled trees")
        ax.axvline(low, color="tab:blue", ls="--", lw=1)
        ax.axvline(high, color="tab:blue", ls="--", lw=1, label="range of felled trees")
        ax.set_xlabel(column)
        ax.set_ylabel("share of trees")
        ax.legend(fontsize=8)
    # the felled range is also drawn in the scatter plot
    axes[0].axvline(felled["diameter_cm"].min(), color="tab:blue", ls="--", lw=1)
    axes[0].axvline(felled["diameter_cm"].max(), color="tab:blue", ls="--", lw=1)
    axes[0].axhline(felled["height_m"].min(), color="tab:blue", ls="--", lw=1)
    axes[0].axhline(felled["height_m"].max(), color="tab:blue", ls="--", lw=1)
    fig.suptitle("District trees vs felled trees: where the model has seen no data")
    fig.tight_layout()

    figures_dir = root / "figures"
    figures_dir.mkdir(exist_ok=True)
    fig.savefig(figures_dir / "district_vs_felled.png", dpi=150)


def predict_kg(model, X, log=False):
    # a model fitted on logarithms predicts log(biomass): exp brings it back to kg
    prediction = model.predict(X)
    return np.exp(prediction) if log else prediction


def get_residuals(real_kg, predicted_kg):
    # residual = real - predicted, always in kg
    return real_kg - predicted_kg


def rmse_in_context(name, rmse_kg, biomass_kg):
    # an RMSE in kg only means something next to the size of the trees it is predicting
    mean = biomass_kg.mean()
    relative = rmse_kg / mean
    print(
        f"{name}: RMSE {rmse_kg:.1f} kg = {relative:.0%} of the mean biomass ({mean:.0f} kg). "
        f"Guessing the mean for every tree would be off by {biomass_kg.std():.0f} kg (the std)."
    )
    return relative


def plot_errors(raw_residuals, log_residuals):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(raw_residuals, bins=30, ax=ax1)
    ax1.set_title("raw values model")
    ax1.set_xlabel("residual (kg)")
    sns.histplot(log_residuals, bins=30, ax=ax2)
    ax2.set_title("log values model (power law)")
    ax2.set_xlabel("residual (kg)")
    fig.tight_layout()


def plot_residuals_vs_columns(df, residuals, title):
    # a pattern in any of these plots means the model misses something
    columns = [c for c in df.columns if c not in ("tree_id", TARGET)]
    data = df[columns].copy()
    data["residual"] = residuals.to_numpy()

    ncols = 3
    nrows = -(-len(columns) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows), squeeze=False)
    axes = axes.flatten()
    for ax, name in zip(axes, columns):
        if pd.api.types.is_numeric_dtype(data[name]) and data[name].nunique() > 6:
            sns.scatterplot(data=data, x=name, y="residual", s=12, ax=ax)
        else:
            # categorical-like column (crew, aspect, survey_batch): one box per category
            sns.boxplot(data=data, x=name, y="residual", ax=ax)
        ax.axhline(0, color="gray", lw=1)
    for ax in axes[len(columns):]:
        ax.set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()


def main():
    # 1: Models and Errors
    # define get_linear_model func- takes in file, input columns, output column, and uses sklearn's linearREgression to find weights
    # above func returns model
    # hardcode power fun as logarithms (as pdf asks)
    # define mean_squared_error func
    # define plot_errors func: plots histograms of errors
    # call get_linear_model func and pass file, height/diameter columns as input var, biomass as output var
    # pass both models to mean_squared error func
    # pass results of both calls to a plot_errors func and print RMSEs as well
    # also plot the residuals of both models against every other column (pdf: a pattern means the model misses something)
    train = load_felled_trees()

    raw_model = get_linear_model(train, INPUTS, TARGET)
    raw_predicted = predict_kg(raw_model, train[INPUTS])

    log_train = get_log_columns(train)
    log_inputs = ["log_diameter", "log_height"]
    log_model = get_linear_model(log_train, log_inputs, "log_biomass")
    log_predicted = predict_kg(log_model, log_train[log_inputs], log=True)

    # both residuals and RMSEs are in kg, so the models are comparable
    raw_residuals = get_residuals(train[TARGET], raw_predicted)
    log_residuals = get_residuals(train[TARGET], log_predicted)
    raw_rmse = np.sqrt(mean_squared_error(train[TARGET], raw_predicted))
    log_rmse = np.sqrt(mean_squared_error(train[TARGET], log_predicted))
    print(f"raw model: weights {raw_model.coef_}, intercept {raw_model.intercept_:.2f}, RMSE {raw_rmse:.2f} kg")
    print(f"log model: weights {log_model.coef_}, intercept {log_model.intercept_:.3f}, RMSE {log_rmse:.2f} kg")

    plot_errors(raw_residuals, log_residuals)
    plot_residuals_vs_columns(train, raw_residuals, "raw values model: residuals (kg)")
    plot_residuals_vs_columns(train, log_residuals, "log values model: residuals (kg)")

    # 2: Put errors in context
    # define rmse_in_context func- prints and returns the RMSE (kg) relative to the mean biomass
    rmse_in_context("raw model", raw_rmse, train[TARGET])
    rmse_in_context("log model", log_rmse, train[TARGET])

    # 3: Extend the log model with a site property and cross-validate
    # the log model won steps 1-2, so it is the one we extend
    # define cross_validate_rmse func. 5-fold on the training data, RMSE in kg for each fold (exp of the predictions), returns the 5 values
    # (same seed every call, so with and without get identical folds)
    # define compare_site_properties func: runs cross_validate_rmse without any site property, then with each site column on its own
    # (CV RMSE decides, NOT training RMSE: training RMSE can only go down when a column is added)
    # print mean RMSE (and std over the folds) of each, and in how many folds it beats the model without
    # the func returns the columns of the model with the lowest mean RMSE: [] (no site property) or one column
    # mark best_site_columns as that result
    best_site_columns, site_results = compare_site_properties(train, SITE_COLUMNS)
    # define plot_site_property_comparison func: mean RMSE of each model as a dot, std over the folds as a bar, plus the single folds
    plot_site_property_comparison(site_results, best_site_columns)

    # 4: How well does the model predict unseen trees? Compare with a baseline
    # define cross_validate_baseline_rmse func: same 5 folds as the model, every validation tree gets the mean biomass of the fold's training part
    # the going best model is the log model with best_site_columns: its fold RMSEs come from cross_validate_rmse
    # print both mean RMSEs and plot them next to each other (plot_baseline_comparison)
    model_folds = cross_validate_rmse(train, best_site_columns)
    baseline_folds = cross_validate_baseline_rmse(train)
    print(f"baseline (mean biomass): mean CV RMSE {baseline_folds.mean():.1f} kg (std over folds {baseline_folds.std():.1f})")
    print(f"best model so far:       mean CV RMSE {model_folds.mean():.1f} kg (std over folds {model_folds.std():.1f})")
    model_name = "log model" + (f" + {best_site_columns[0]}" if best_site_columns else "")
    plot_cv_rmse_comparison(
        {"mean baseline": baseline_folds, model_name: model_folds},
        "Predicting unseen trees: model vs mean baseline",
        "baseline_vs_model_cv_rmse.png",
    )

    # 5: Extrapolate to the district trees
    # load the district trees and compare their diameters and heights with the felled trees
    # compare_district_with_felled prints the ranges and how many district trees lie outside the felled range
    # plot_district_vs_felled graphs both data sources against each other
    district = load_district_trees()
    compare_district_with_felled(train, district)
    plot_district_vs_felled(train, district)

    # 6: Random forest
    # fit RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1) like in the week 12 exercise
    # same inputs as the best log model (diameter, height + best_site_columns), target biomass_kg
    # cross_validate_forest_rmse: same 5 folds as the log model, RMSE in kg per fold
    forest_folds = cross_validate_forest_rmse(train, best_site_columns)
    print(f"random forest:           mean CV RMSE {forest_folds.mean():.1f} kg (std over folds {forest_folds.std():.1f})")
    plot_cv_rmse_comparison(
        {"mean baseline": baseline_folds, model_name: model_folds, "random forest": forest_folds},
        "Cross-validated RMSE of all models",
        "all_models_cv_rmse.png",
    )
    # predict_district_biomass: fit both models on all felled trees, predict every district tree
    # plot_predictions_vs_diameter: both predictions against diameter, dashed line at the thickest felled tree
    log_predicted, forest_predicted = predict_district_biomass(train, district, best_site_columns)
    plot_predictions_vs_diameter(train, district, log_predicted, forest_predicted, model_name)

    plt.show()

    # 7: Final check on the test data (do this last, after step 6)
    # fit the chosen model on all of cleaned/train/felled_trees.csv, compute its RMSE on load_felled_trees("test")
    # and the RMSE of the mean baseline on the same trees


if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path
from matplotlib import pyplot as plt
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


def get_log_columns(df, site_columns=()):
    # power law: biomass = a * d^b * h^c  ->  log(biomass) = log(a) + b*log(d) + c*log(h)
    log_df = pd.DataFrame(
        {
            "log_diameter": np.log(df["diameter_cm"]),
            "log_height": np.log(df["height_m"]),
            "log_biomass": np.log(df[TARGET]),
        }
    )
    # optional site properties are added as they are (not logged)
    for column in site_columns:
        if column == "aspect":
            # text column: one 0/1 column per aspect (one is left out, it is implied by the others)
            dummies = pd.get_dummies(df["aspect"], prefix="aspect", drop_first=True, dtype=float)
            log_df = log_df.join(dummies)
        else:
            log_df[column] = df[column]
    return log_df


def cross_validate_rmse(df, site_columns=(), n_splits=5):
    # RMSE in kg of the log model on each validation fold (5-fold CV on the training data)
    features = get_log_columns(df, site_columns)
    input_columns = [c for c in features.columns if c != "log_biomass"]
    # same seed -> every call gets exactly the same folds, so the comparison is fair
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=0)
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

    plt.show()

    # 4: Compare with test data and baseline
    # define baseline as mean of biomasses from training data
    # define func to return RMSE of just a single passed number and dataset
    # define test_rmse func- you pass the test_data and a model to return rmse
    # call test_rmse func and pass the best_model and the test file of felled trees
    # call get_rmse_of_baseline func
    # print resulting RMSEs

    # 5: Extrapolate to bigger data of district trees (Todo)
    # 

    # 6: Random Forest (Todo)
    # 


if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# path to the team13 root
root = Path(__file__).resolve().parent.parent

INPUTS = ["diameter_cm", "height_m"]
TARGET = "biomass_kg"


def load_felled_trees(folder="cleaned"):
    # cleaned/ is written by cleaner.py (run it first)
    df = pd.read_csv(root / folder / "felled_trees.csv")
    # rows the models can not use (missing values, or non-positive values the log can't handle)
    df = df.dropna(subset=INPUTS + [TARGET])
    return df[(df[INPUTS + [TARGET]] > 0).all(axis=1)].reset_index(drop=True)


def get_linear_model(df, input_columns, output_column):
    # sklearn finds the weights (least squares)
    return LinearRegression().fit(df[input_columns], df[output_column])


def get_log_columns(df):
    # power law: biomass = a * d^b * h^c  ->  log(biomass) = log(a) + b*log(d) + c*log(h)
    log_df = pd.DataFrame(
        {
            "log_diameter": np.log(df["diameter_cm"]),
            "log_height": np.log(df["height_m"]),
            "log_biomass": np.log(df[TARGET]),
        }
    )
    return log_df


def predict_kg(model, X, log=False):
    # a model fitted on logarithms predicts log(biomass): exp brings it back to kg
    prediction = model.predict(X)
    return np.exp(prediction) if log else prediction


def get_residuals(real_kg, predicted_kg):
    # residual = real - predicted, always in kg
    return real_kg - predicted_kg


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
    plt.show()

    # 2: Put errors in context
    # define rmse_to_biomass func- to print and return errors in kg:
    # print results
    # 
    # 3: Extend raw-values model and cross-validate
    # call raw values prediction func but iteratively, trying all combs of the raw model and site columns and picking the best off pure RMSE
    # the above step is a function that returns the set of columns with best predictions
    # define cross_validation func. 5-fold, computes RMSE for each fold, and averages them. pass both models: the original solo height/diamter and the model produced in the previous step.
    # print comparison of resulting mean RMSEs.
    # mark best_model as the one with the lowest mean RMSE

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

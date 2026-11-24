import pandas as pd
import numpy as np
from pandas.io.stata import is_numeric_dtype
import seaborn as sns
import matplotlib.pyplot as plt
# import sklearn 
from pathlib import Path


# path to the team13 root
root = Path(__file__).resolve().parent.parent
csv_path = root / "train" / "inspected_trees.csv"


# Plot:
# a histogram of each numeric column,
# biomass against diameter and against height,
# a map of the inspected trees (east against north ), coloured by infested,
# the correlations between the numeric columns of inspected_trees.csv (you need them to read the odds ratios in Task 3),
# each tree and site property for infested and for healthy trees, for example as box plots.

def summarize(df, column):
    series = df[column]
    print()
    print(series.name)
    print("missing", series.isna().sum())
    if pd.api.types.is_numeric_dtype(series):
        print("mean", series.mean())
        print("median", series.median())
        print("min", series.min())
        print("max", series.max())
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        outside = df[series.lt(low) | series.gt(high)]
        print("outside", low, high, "count", len(outside))
        if len(outside):
            print(outside[["tree_id", column]].to_string(index=False))
    else:
        print(series.value_counts(dropna=False))


def plot_numeric_columns(filename):
    df = pd.read_csv(root / "train" / filename)
    numeric = df.select_dtypes("number")
    ncols = 3
    nrows = -(-len(numeric.columns) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3 * nrows), squeeze=False)
    axes = axes.flatten()

    for ax, name in zip(axes, numeric.columns):
        sns.histplot(data=df, x=name, ax=ax)

    for ax in axes[len(numeric.columns):]:
        ax.set_visible(False)

    fig.suptitle(filename)
    fig.tight_layout()
    plt.show()


def plot_biomass():
    file = "felled_trees.csv"
    df = pd.read_csv(root / "train" / file)

    plt.figure()
    sns.scatterplot(df, x='diameter_cm', y='biomass_kg')
    plt.figure()
    sns.scatterplot(df, x='height_m', y='biomass_kg')
    plt.show()

def map_inspected_trees():
    file = "inspected_trees.csv"
    df = pd.read_csv(root / "train" / file)

    plt.figure()
    sns.scatterplot(
        data=df,
        x="east",
        y="north",
        hue="infested",
        palette="Set1"
    )
    plt.show()

def plot_infested_correlations():
    file = "inspected_trees.csv"
    df = pd.read_csv(root / "train" / file)
    corr = df.select_dtypes("number").corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="vlag", vmin=-1, vmax=1)
    plt.title(file)
    plt.tight_layout()
    plt.show()

def plot_infested_boxplots():
    df = pd.read_csv(root / "train" / "inspected_trees.csv")
    cols = ["diameter_cm", "height_m", "altitude_m", "spruce_share", "water_deficit_mm"]
    ncols = 3
    nrows = -(-len(cols) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3 * nrows), squeeze=False)
    axes = axes.flatten()

    for ax, name in zip(axes, cols):
        sns.boxplot(data=df, x="infested", y=name, order=["no", "yes"], ax=ax)

    for ax in axes[len(cols):]:
        ax.set_visible(False)

    fig.tight_layout()
    plt.show()

def main():
    files = ['inspected_trees.csv', 'district_trees.csv', 'felled_trees.csv']
    for file in files:
        df = pd.read_csv(root / "train" / file)
        print(file, "rows", len(df))
        for column in df.columns:
            summarize(df, column)

    for file in files:
        plot_numeric_columns(file)

    # plot_biomass()
    # map_inspected_trees()
    # plot_infested_correlations()
    # plot_infested_boxplots()

main()
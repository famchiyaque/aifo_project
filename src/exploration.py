import pandas as pd
import numpy as np
from pandas.io.stata import is_numeric_dtype
import seaborn as sns
import matplotlib
matplotlib.use("Agg")  # save the figures to files instead of opening windows
import matplotlib.pyplot as plt
# import sklearn 
from pathlib import Path


# path to the project root
root = Path(__file__).resolve().parent.parent
# cleaned data, written by src/cleaner.py (run it first)
data_dir = root / "cleaned" / "train"
figures_dir = root / "figures"
figures_dir.mkdir(exist_ok=True)

# axis labels with units
labels = {
    "east": "East (m)",
    "north": "North (m)",
    "altitude_m": "Altitude (m)",
    "spruce_share": "Spruce share (%)",
    "water_deficit_mm": "Water deficit (mm)",
    "diameter_cm": "Diameter (cm)",
    "height_m": "Height (m)",
    "biomass_kg": "Biomass (kg)",
    "survey_batch": "Survey batch",
}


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
    print("count", series.count())
    print("missing", series.isna().sum())
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        print("mean", series.mean())
        print("std", series.std())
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
    df = pd.read_csv(data_dir / filename)
    # survey_batch is a category, not a number
    numeric = df.select_dtypes("number").drop(columns="survey_batch")
    ncols = 3
    nrows = -(-len(numeric.columns) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3 * nrows), squeeze=False)
    axes = axes.flatten()

    for ax, name in zip(axes, numeric.columns):
        sns.histplot(data=df, x=name, ax=ax)
        ax.set_xlabel(labels[name])
        ax.set_ylabel("Number of trees")
        if name in ("east", "north"):
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
            ax.tick_params(axis="x", labelrotation=30)

    for ax in axes[len(numeric.columns):]:
        ax.set_visible(False)

    fig.suptitle(filename)
    fig.tight_layout()
    fig.savefig(figures_dir / f"histograms_{filename.removesuffix('.csv')}.png", dpi=200)
    plt.close(fig)


def plot_biomass():
    file = "felled_trees.csv"
    df = pd.read_csv(data_dir / file)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, x in zip(axes, ["diameter_cm", "height_m"]):
        sns.scatterplot(df, x=x, y="biomass_kg", s=15, ax=ax)
        ax.set_xlabel(labels[x])
        ax.set_ylabel(labels["biomass_kg"])
    fig.tight_layout()
    fig.savefig(figures_dir / "biomass_vs_diameter_height.png", dpi=200)
    plt.close(fig)

def map_inspected_trees():
    file = "inspected_trees.csv"
    df = pd.read_csv(data_dir / file)

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.scatterplot(
        data=df,
        x="east",
        y="north",
        hue="infested",
        palette={False: "tab:blue", True: "tab:orange"},
        s=20,
        ax=ax,
    )
    ax.set_xlabel(labels["east"])
    ax.set_ylabel(labels["north"])
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.set_aspect("equal")  # 1 m east = 1 m north
    fig.tight_layout()
    fig.savefig(figures_dir / "map_inspected_trees.png", dpi=200)
    plt.close(fig)

def plot_infested_correlations():
    file = "inspected_trees.csv"
    df = pd.read_csv(data_dir / file)
    corr = df.select_dtypes("number").drop(columns="survey_batch").corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, ax=ax,
                cbar_kws={"label": "Pearson correlation"})
    ax.set_title(file)
    fig.tight_layout()
    fig.savefig(figures_dir / "correlations_inspected.png", dpi=200)
    plt.close(fig)

def plot_infested_boxplots():
    df = pd.read_csv(data_dir / "inspected_trees.csv")
    cols = ["east", "north", "diameter_cm", "height_m", "altitude_m", "spruce_share", "water_deficit_mm"]
    ncols = 3
    nrows = -(-(len(cols) + 1) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3 * nrows), squeeze=False)
    axes = axes.flatten()

    for ax, name in zip(axes, cols):
        # after cleaning, infested is True / False
        sns.boxplot(data=df, x="infested", y=name, order=[False, True], hue="infested",
                    palette={False: "tab:blue", True: "tab:orange"}, legend=False, ax=ax)
        ax.set_xlabel("Infested")
        ax.set_ylabel(labels[name])
        if name in ("east", "north"):
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)

    # aspect is a category: number of healthy and infested trees per aspect
    ax = axes[len(cols)]
    sns.countplot(data=df, x="aspect", hue="infested", order=["north", "east", "south", "west"],
                  palette={False: "tab:blue", True: "tab:orange"}, ax=ax)
    ax.set_xlabel("Aspect")
    ax.set_ylabel("Number of trees")

    for ax in axes[len(cols) + 1:]:
        ax.set_visible(False)

    fig.tight_layout()
    fig.savefig(figures_dir / "boxplots_infested_vs_healthy.png", dpi=200)
    plt.close(fig)

def main():
    files = ['inspected_trees.csv', 'district_trees.csv', 'felled_trees.csv']
    for file in files:
        df = pd.read_csv(data_dir / file)
        print(file, "rows", len(df))
        for column in df.columns:
            summarize(df, column)

    for file in files:
        plot_numeric_columns(file)

    plot_biomass()
    map_inspected_trees()
    plot_infested_correlations()
    plot_infested_boxplots()


if __name__ == "__main__":
    main()
from multiprocessing import Value
import pandas as pd
import numpy as np
from pandas.api.types import is_string_dtype
from pandas.io.stata import is_numeric_dtype
# import sklearn 
from pathlib import Path


# path to the team13 root
root = Path(__file__).resolve().parent.parent
csv_path = root / "train" / "inspected_trees.csv"
cleaned_dir = root / "cleaned"

"""
Strategy
For each file:
1. Normalize categorical columns
    a. crews, survey batches, aspects, and yes/no fields to one spelling
2. Scale unit mistakes
    a. fence from the main cluster, not the standard deviation
    b. diameter above 100 cm and height above 60 m are divided by 10
       diameter and height above 0 but below 10 are multiplied by 10
    c. water deficit, spruce share, and altitude have no second cluster
3. Mark values that are still impossible as missing
    a. physical ranges, such as spruce share from 0 to 100
    b. placeholders such as a height of 0 become missing
4. Remove duplicate rows
    a. same tree_id
    b. keep the copy with more real measurements
5. Estimate the remaining missing values
    a. fit on the trusted rows only
    b. predict the held-out cells from a related column
    c. column median when no related column is available (never for biomass_kg or bore_dust)
    d. on felled trees, diameter and height can predict each other; biomass stays the target
"""

normalized_bools = [True, False]
normalized_crews = ['A', 'B', 'C', 'D']
normalized_survey_batches = ['1', '2', '3', '4']
normalized_aspects = ['north', 'east', 'south', 'west']

measurement_caps = {
    "diameter_cm": 100,
    "height_m": 60,
}

# values below the floor (but above 0) are the opposite unit mistake and are multiplied by 10
measurement_floors = {
    "diameter_cm": 10,
    "height_m": 10,
}

# never estimated: biomass is the target we predict; bore_dust is mostly missing (not measured on most trees)
keep_missing = ["biomass_kg", "bore_dust"]

numeric_ranges = {
    "east": {"min": 2750000, "max": 2754000},
    "north": {"min": 1210000, "max": 1213000},
    "altitude_m": {"min": 500, "max": 2000},
    "spruce_share": {"min": 0, "max": 100},
    "water_deficit_mm": {"min": 0, "max": 1000},
    "diameter_cm": {"min": 0, "max": 100},
    "height_m": {"min": 0, "max": 60},
    "biomass_kg": {"min": 0, "max": 10000},
}

# TODO: these files have no missing category values. If some appear, predict the category from the other columns instead of dropping the row.
def drop_unlisted_rows(df, column, allowed):
    return df.loc[df[column].isin(allowed)].copy()

def normalize_infested(df):
    if "infested" not in df:
        return df
    labels = df["infested"].astype("string").str.strip().str.lower()
    df["infested"] = labels.map({"yes": True, "no": False})
    return drop_unlisted_rows(df, "infested", normalized_bools)

def normalize_crew(df):
    if "crew" not in df:
        return df
    df["crew"] = df["crew"].astype("string").str.strip().str.upper()
    return drop_unlisted_rows(df, "crew", normalized_crews)

def normalize_survey_batch(df):
    if "survey_batch" not in df:
        return df
    df["survey_batch"] = df["survey_batch"].astype("string").str.strip()
    return drop_unlisted_rows(df, "survey_batch", normalized_survey_batches)

def normalize_aspect(df):
    if "aspect" not in df:
        return df
    letter_to_aspect = {"n": "north", "e": "east", "s": "south", "w": "west"}
    first_letter = df["aspect"].astype("string").str.strip().str.lower().str[0]
    df["aspect"] = first_letter.map(letter_to_aspect)
    return drop_unlisted_rows(df, "aspect", normalized_aspects)

def normalize_data(df):
    df = df.copy()
    df = normalize_crew(df)
    df = normalize_survey_batch(df)
    df = normalize_aspect(df)
    df = normalize_infested(df)
    return df

def scale_unit_mistakes(df):
    for column, cap in measurement_caps.items():
        if column not in df:
            continue
        too_large = df[column] > cap
        df.loc[too_large, column] = df.loc[too_large, column] / 10
    for column, floor in measurement_floors.items():
        if column not in df:
            continue
        # above 0: a 0 is a placeholder, handled later
        too_small = (df[column] > 0) & (df[column] < floor)
        df.loc[too_small, column] = df.loc[too_small, column] * 10
    return df

def mark_missing_values(df):
    for column, limits in numeric_ranges.items():
        if column not in df:
            continue
        impossible = (df[column] < limits["min"]) | (df[column] > limits["max"])
        df.loc[impossible, column] = np.nan
    
    return df

def remove_duplicate_rows(df):
    def keep_most_complete(df, subset):
        numbers = df.select_dtypes("number")
        incomplete = numbers.isna() | numbers.eq(0)
        ranked = df.assign(
            _incomplete=incomplete.sum(axis=1),
            _order=range(len(df)),
        )
        ranked = ranked.sort_values([*subset, "_incomplete", "_order"])
        ranked = ranked.drop_duplicates(subset=subset, keep="first")
        ranked = ranked.sort_values("_order")
        return ranked.drop(columns=["_incomplete", "_order"])

    df = keep_most_complete(df, ["tree_id"])
    same_place = ["east", "north", "altitude_m", "aspect"]
    return keep_most_complete(df, same_place)

def usable_values(series, column):
    low = numeric_ranges[column]["min"]
    high = numeric_ranges[column]["max"]
    above_floor = series > low if low == 0 else series >= low
    return series.notna() & above_floor & (series <= high)

def estimate_by_regression(df, target, predictor):
    target_ok = usable_values(df[target], target)
    predictor_ok = usable_values(df[predictor], predictor)
    train = target_ok & predictor_ok
    holes = ~target_ok & predictor_ok
    if train.sum() < 2 or not holes.any():
        return df
    slope, intercept = np.polyfit(df.loc[train, predictor], df.loc[train, target], 1)
    df.loc[holes, target] = intercept + slope * df.loc[holes, predictor]
    return df

def fill_with_median(df, column):
    df[column] = df[column].fillna(df[column].median())
    return df

neighbor_count = 5

def estimate_from_neighbors(df, k=neighbor_count):
    # trees with neither diameter nor height: average the k nearest trees (by east/north) that have both
    needed = ["diameter_cm", "height_m", "east", "north"]
    if any(column not in df for column in needed):
        return df
    has_both = usable_values(df["diameter_cm"], "diameter_cm") & usable_values(df["height_m"], "height_m")
    has_place = df["east"].notna() & df["north"].notna()
    has_neither = ~usable_values(df["diameter_cm"], "diameter_cm") & ~usable_values(df["height_m"], "height_m")
    holes = has_neither & has_place
    donors = has_both & has_place
    if not holes.any() or not donors.any():
        return df
    donor_xy = df.loc[donors, ["east", "north"]].to_numpy()
    donor_values = df.loc[donors, ["diameter_cm", "height_m"]].to_numpy()
    for idx in df.index[holes]:
        distances = np.hypot(donor_xy[:, 0] - df.at[idx, "east"], donor_xy[:, 1] - df.at[idx, "north"])
        nearest = np.argsort(distances)[:k]
        df.loc[idx, ["diameter_cm", "height_m"]] = donor_values[nearest].mean(axis=0)
    return df

def replace_invalid_numeric_data(df):
    for column in df.columns:
        if column == "height_m":
            df = estimate_by_regression(df, "height_m", "diameter_cm")
        if column == "diameter_cm":
            df = estimate_by_regression(df, "diameter_cm", "height_m")
    # both missing: regression can't help, so borrow from the nearest trees
    df = estimate_from_neighbors(df)
    # whatever is still missing and has no related column: use the column median
    for column in df.select_dtypes("number").columns:
        if column not in keep_missing:
            df = fill_with_median(df, column)
    return df

# clean data and write it to new cleaned csv file
def clean_data(filename, folder="train"):
    df = pd.read_csv(root / folder / filename)
    df = normalize_data(df)
    df = scale_unit_mistakes(df)
    df = mark_missing_values(df)
    df = remove_duplicate_rows(df)
    df = replace_invalid_numeric_data(df)

    return df

def write_clean_data(data, filename, folder="train"):
    # cleaned/train/ and cleaned/test/ mirror the raw train/ and test/ folders
    target_dir = cleaned_dir / folder
    target_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(target_dir / filename, index=False)
    print(f"wrote {len(data)} rows to {target_dir / filename}")


def main():
    files = ['district_trees.csv', 'felled_trees.csv', 'inspected_trees.csv']

    for folder in ['train', 'test']:
        for file in files:
            cleaned_data = clean_data(file, folder)
            write_clean_data(cleaned_data, file, folder)


if __name__ == "__main__":
    main()

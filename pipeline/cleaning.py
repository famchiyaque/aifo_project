"""
Task 1: cleaning. Works on DataFrames, so it serves every file (train, test, new data).
Entry points: clean_dataframe(df), clean_district(path).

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
import numpy as np
import pandas as pd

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

neighbor_count = 5


# ---------------------------------------------------------------
# 1. Categories
# ---------------------------------------------------------------
# A value outside the allowed list gets the most common value of its column, so that no tree disappears
# from felling_list.csv. Only an unclear infested label drops the row: that is the target, and the file
# it is in (inspected_trees.csv) is not a list of trees to decide on. train/ and test/ have no such values.
def drop_unlisted_rows(df, column, allowed):
    return df.loc[df[column].isin(allowed)].copy()

def fill_unlisted_with_most_common(df, column, allowed):
    valid = df[column].isin(allowed)
    if valid.any() and not valid.all():
        df[column] = df[column].astype("object")
        df.loc[~valid, column] = df.loc[valid, column].mode().iat[0]
    return df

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
    return fill_unlisted_with_most_common(df, "crew", normalized_crews)

def normalize_survey_batch(df):
    if "survey_batch" not in df:
        return df
    df["survey_batch"] = df["survey_batch"].astype("string").str.strip()
    return fill_unlisted_with_most_common(df, "survey_batch", normalized_survey_batches)

def normalize_aspect(df):
    if "aspect" not in df:
        return df
    letter_to_aspect = {"n": "north", "e": "east", "s": "south", "w": "west"}
    first_letter = df["aspect"].astype("string").str.strip().str.lower().str[0]
    df["aspect"] = first_letter.map(letter_to_aspect)
    return fill_unlisted_with_most_common(df, "aspect", normalized_aspects)

def normalize_bore_dust(df):
    # one spelling: "found" / "not found". Empty means "not checked" and is valid, so rows are never
    # dropped here; any other text is treated as not checked too (it cannot be trusted).
    if "bore_dust" not in df:
        return df
    labels = df["bore_dust"].astype("string").str.strip().str.lower()
    df["bore_dust"] = labels.where(labels.isin(["found", "not found"])).astype("object")
    return df

def normalize_data(df):
    df = df.copy()
    df = normalize_crew(df)
    df = normalize_survey_batch(df)
    df = normalize_aspect(df)
    df = normalize_infested(df)
    df = normalize_bore_dust(df)
    return df


# ---------------------------------------------------------------
# 2-3. Unit mistakes and impossible values
# ---------------------------------------------------------------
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


# ---------------------------------------------------------------
# 4. Duplicates
# ---------------------------------------------------------------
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


# ---------------------------------------------------------------
# 5. Missing values
# ---------------------------------------------------------------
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


# ---------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------
def clean_dataframe(df):
    # all cleaning steps, in order, for any file
    df = normalize_data(df)
    df = scale_unit_mistakes(df)
    df = mark_missing_values(df)
    df = remove_duplicate_rows(df)
    df = replace_invalid_numeric_data(df)
    return df.reset_index(drop=True)

def encode_bore_dust(df):
    # for the Bayes step: "found" -> True, "not found" -> False, not checked -> NaN.
    # Adds the column (all NaN) if the file has none. Not part of the cleaned csv files, which keep the text.
    df = df.copy()
    if "bore_dust" not in df:
        df["bore_dust"] = np.nan
    df["bore_dust"] = df["bore_dust"].map({"found": True, "not found": False}).astype("object")
    return df

def clean_district(path):
    # no tree_id is lost: only exact duplicates (same tree_id or same place) are removed
    return encode_bore_dust(clean_dataframe(pd.read_csv(path)))

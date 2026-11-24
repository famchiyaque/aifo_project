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

"""
Strategy
For each file:
1. Normalize categorical columns
    a. crews, survey batches, aspects, and yes/no fields to one spelling
2. Scale unit mistakes
    a. fence from the main cluster, not the standard deviation
    b. diameter above 100 cm and height above 60 m are divided by 10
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
    c. column median when no related column is available
    d. on felled trees, diameter and height can predict each other; biomass stays the target
"""

# Remove empty categorical data
# Remove empty boolean data
# Replace invalid numerical data with series median

normalized_bools = [True, False]
normalized_crews = ['A', 'B', 'C', 'D']
normalized_survey_batches = ['1', '2', '3', '4']
normalized_aspects = ['north', 'east', 'south', 'west']

measurement_caps = {
    "diameter_cm": 100,
    "height_m": 60,
}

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
    return df

def mark_missing_values(df):
    for column, range in numeric_ranges:
        if column not in df:
            continue
        impossible = df[column] < range["min"] or df[column] > range["max"]
        df.loc[impossible, column] = 0
    
    return df

# keep the most complete row when tree_id or location is repeated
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

# def clean_numeric_series():
#     print("")


def clean_numeric_data(series):
    print("")
    series_min = numeric_ranges[series]["min"]
    series_max = numeric_ranges[series]["max"]

    for index, value in series:
        if not value:

        # catch values that can't be true, placeholders, outliers, and missing values
        if value < series_min or value > series_max or not value:
            # fix mixed up metrics 
            if series["name"] == "water_deficit_mm" or series["name"] == "diameter_cm" or series["name"] == "height_m":
                # assume wrong unit was applied
        # take care of 
        elif 
            

    # calculate min and max acceptable value for 

    # possible invalid data: values that can't be true
    # placeholders like 0 or -999 which mean 'not measured'
    # missing data/null
    # mixed units
    # outliers
    # for any of these problems, simply replace with 

        

def replace_invalid_numeric_data(df):
    # for each series of df, replace invalid data with the median of that column

    for name, series in df.items():
        # replace only invalid numerical data with median
        if pd.api.types.is_numeric_dtype(series):
            if name == "bore_dust" or name == "biomass_kg":
                pass
            df[name] = clean_numeric_data(series)

    return df

# clean data and write it to new cleaned csv file
def clean_data(filename):
    print("")
    # for each data file clean using all methods and return cleaned df
    df = pd.read_csv(root / "train" / filename)
    df = normalize_data(df)
    df = scale_unit_mistakes(df)
    # mark remaining impossible values as missing
    df = remove_duplicate_rows(df)
    df = replace_invalid_numeric_data(df)

    return df

def write_clean_data(data, filename):
    print("")
    # should take in clean dataframes and write it to train/cleaned/filename.csv as csv file


def main():
    files = ['district_trees.csv', 'felled_trees.csv', 'inspected_trees.csv']

    for file in files:
        cleaned_data = clean_data(file)
        write_clean_data(cleaned_data, file)

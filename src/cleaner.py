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
1. Normalization of categorical columns
    a. convert crews, survey_batches, and aspects to normalized strings
2. Remove duplicate rows
    a. keep row with more complete data or first found
3. Numeric data cleansing
    a. detect unit entry mistakes and scale them
       i. values outside 3 standard deviations 
       ii. multiple or divide by 10 or 100. if then fits in distribution, keep that new value
    b. define acceptable range for data
       i. maybe
    c. replace unacceptable data with estimation
       i. remove these from table
       ii. detect most correlated other column in file
       iii. remove rows with unacceptable data in that column
       iv. use linear regression to predict correct value for invalid data
"""

"""
Strategy
For each column:


"""

# Remove empty categorical data
# Remove empty boolean data
# Replace invalid numerical data with series median

normalized_bools = [True, False]
normalized_crews = ['A', 'B', 'C', 'D']
normalized_survey_batches = ['1', '2', '3', '4']
normalized_aspects = ['north', 'east', 'south', 'west']

numeric_ranges = {
    "east": { min: 0, max: 0 },
    "north": { min: 0, max: 0 },
    "altitude": { min: 0, max: 0 },
    "spruce_share": { min: 0, max: 0 },
    "water_deficit_mm": { min: 0, max: 0 },
    "diameter_cm": { min: 0, max: 0 },
    "height_m": { min: 0, max: 0 },
    "north": { min: 0, max: 0 },
}

def normalize_infested(series):
    for index, value in series:
        if not value:
            # remove
            print("")
        # logic to turn 'yes'/'no' strings into bools True/False

    return series

def normalize_crew(series):
    for index, value in series:
        if not value:
            # remove row from series
            # Todo: find a way to find most likely category given other row data instead of removal
            print("")
        value.toUpperCase()
        if value not in normalized_crews:
            print("")
            # remove row

    return series

def normalize_survey_batch(series):
    for index, value in series:
        if not value:
            print("")
            # remove row
        series.value() = value.toChar()
        if value not in normalized_survey_batches:
            print("")
            # remove row

    return series
        
def normalize_aspect(series):
    for index, value in series:
        if not value:
            print("")
            # remove row
        series.value() = value.toLowerCase()
        # match to normalized using first lower case letter

    return series

# normalize non-numerical data
def normalize_data(df):
    # normalize series by name; only categorical and boolean columns

    for name, series in df.items():
        if name == "crew":
            df["crew"] = normalize_crew(series)
        elif name == "survey_batch":
            df["survey_batch"] = normalize_survey_batch(series)
        elif name == "aspect":
            df["aspect"] = normalize_aspect(series)
        elif name == "infested":
            df["infested"] = normalize_infested(series)
        else:
            pass

    return df

# remove tree reported multiple times by tree_id and also reported location
def remove_duplicate_rows(df):
    # Todo: count number of rows deleted 
    df["tree_id"].drop_duplicates(keep="first")
    df.drop_duplicates(subset=["east, north, altitude_m, aspect"], keep="first")
    return df

# Todo: in future, allow pass 'cleaning_mode' with either removes or replaces invalid data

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

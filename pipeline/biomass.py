"""
Task 2: biomass_kg and timber value V.
The model is a LinearRegression on [log_diameter, log_height, altitude_m] -> log(biomass)
(power law with altitude). Fitted once on the felled trees of train/ by src/final_evaluation.py
(fit_model, save_model); predict.py loads models/biomass_model.joblib.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from . import MODELS_DIR

INPUTS = ["log_diameter", "log_height", "altitude_m"]
TARGET = "biomass_kg"


def _features(trees):
    return pd.DataFrame({
        "log_diameter": np.log(trees["diameter_cm"]),
        "log_height": np.log(trees["height_m"]),
        "altitude_m": trees["altitude_m"],
    })[INPUTS]


def fit_model(felled):
    """Power law fitted on the logs. Rows the logs can not use (missing or non-positive) are skipped."""
    columns = ["diameter_cm", "height_m", "altitude_m", TARGET]
    felled = felled.dropna(subset=columns)
    felled = felled[(felled[["diameter_cm", "height_m", TARGET]] > 0).all(axis=1)]
    return LinearRegression().fit(_features(felled), np.log(felled[TARGET]))


def save_model(model):
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODELS_DIR / "biomass_model.joblib")


def load_model():
    path = MODELS_DIR / "biomass_model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run src/final_evaluation.py once to fit and save the models")
    return joblib.load(path)


def predict_biomass_kg(model, trees):
    """Power law fitted on the logs, transformed back with exp."""
    return np.exp(model.predict(_features(trees)))


def add_biomass_and_value(trees, price_per_kg, model=None):
    """Adds biomass_kg and V = biomass_kg x price per kg."""
    model = model if model is not None else load_model()
    out = trees.copy()
    out["biomass_kg"] = predict_biomass_kg(model, out)
    out["V"] = out["biomass_kg"] * price_per_kg
    return out

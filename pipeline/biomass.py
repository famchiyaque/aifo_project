"""
Task 2: biomass_kg and timber value V from the saved model.
Expected file: models/biomass_model.joblib, a LinearRegression on
[log_diameter, log_height, altitude_m] -> log(biomass). TODO: written by the code that fits it.
"""
import joblib
import numpy as np
import pandas as pd

from . import MODELS_DIR

INPUTS = ["log_diameter", "log_height", "altitude_m"]


def load_model():
    path = MODELS_DIR / "biomass_model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing (TODO: fit and save the biomass model)")
    return joblib.load(path)


def predict_biomass_kg(model, trees):
    """Power law fitted on the logs, transformed back with exp."""
    X = pd.DataFrame({
        "log_diameter": np.log(trees["diameter_cm"]),
        "log_height": np.log(trees["height_m"]),
        "altitude_m": trees["altitude_m"],
    })[INPUTS]
    return np.exp(model.predict(X))


def add_biomass_and_value(trees, price_per_kg, model=None):
    """Adds biomass_kg and V = biomass_kg x price per kg."""
    model = model if model is not None else load_model()
    out = trees.copy()
    out["biomass_kg"] = predict_biomass_kg(model, out)
    out["V"] = out["biomass_kg"] * price_per_kg
    return out

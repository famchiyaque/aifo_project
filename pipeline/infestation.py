"""
Task 3: p_model from the saved model (not corrected for the district share).
Expected files in models/ (TODO: written by the code that fits them):
    infestation_model.joblib  Pipeline: logistic regression + neighbour_share. Its kNN holds the
                              coordinates and labels of the inspected trees of train/.
    sample_share.json         {"sample_share": share of infested trees among the inspected trees of train/}
"""
import json

import joblib

from . import MODELS_DIR

FEATURES = ["east", "north", "altitude_m", "spruce_share", "water_deficit_mm", "diameter_cm", "aspect"]


def _require(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing (TODO: fit and save the infestation model)")
    return path


def load_model():
    return joblib.load(_require(MODELS_DIR / "infestation_model.joblib"))


def load_sample_share():
    return json.loads(_require(MODELS_DIR / "sample_share.json").read_text())["sample_share"]


def add_p_model(trees, model=None):
    model = model if model is not None else load_model()
    out = trees.copy()
    out["p_model"] = model.predict_proba(out[FEATURES])[:, 1]
    return out

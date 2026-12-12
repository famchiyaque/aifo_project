"""
Task 3: the infestation model (logistic regression + neighbour_share) and p_model for new trees.

Fitting (done once on train/ by src/final_evaluation.py): fit_model(), save_model(), save_sample_share().
Prediction (predict.py): load_model(), load_sample_share(), add_p_model().
Files in models/:
    infestation_model.joblib  Pipeline: logistic regression + neighbour_share. Its kNN holds the
                              coordinates and labels of the inspected trees of train/.
    sample_share.json         {"sample_share": share of infested trees among the inspected trees of train/}
The model classes live here (not in src/) so that the saved file can be loaded by predict.py.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import MODELS_DIR

# height_m is dropped: it is 0.93 correlated with diameter_cm and adds nothing.
# tree_id, crew, survey_batch and bore_dust are not model inputs.
NUMERIC_FEATURES = ["east", "north", "altitude_m", "spruce_share", "water_deficit_mm", "diameter_cm"]
CATEGORICAL_FEATURES = ["aspect"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
COORDINATES = ["east", "north"]
RANDOM_STATE = 42


class NeighbourShare(BaseEstimator, TransformerMixin):
    """Share of infested trees among a tree's k nearest inspected trees.

    fit_transform (used on the training trees): out-of-fold values from
        cross_val_predict, so a tree is never its own neighbour.
    transform (used on new trees: validation fold or district trees): kNN fit
        on ALL training trees with their labels.
    Because it lives inside the pipeline, cross-validation redoes both parts
    inside every fold, so the validation trees' labels are never used.
    """

    def __init__(self, k=50, weights="uniform"):
        self.k = k
        self.weights = weights

    def fit(self, X, y):
        self.knn_ = KNeighborsClassifier(n_neighbors=self.k, weights=self.weights).fit(X, y)
        return self

    def transform(self, X):
        return self.knn_.predict_proba(X)[:, 1].reshape(-1, 1)

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
        p = cross_val_predict(KNeighborsClassifier(n_neighbors=self.k, weights=self.weights),
                              X, y, cv=cv, method="predict_proba")[:, 1]
        return p.reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["neighbour_share"])


def build_pipeline(neighbour=None):
    """Preprocessing + logistic regression in one object.

    numeric columns: StandardScaler (mean 0, std 1)
    aspect         : one-hot, first level dropped ("east" becomes the reference)
    neighbour      : if given as (k, weights), adds the feature "neighbour_share"
                     (kNN on the coordinates, scaled like the other numeric ones)
    The scaler lives inside the pipeline, so cross-validation refits it on
    each training fold only (no leakage).
    """
    transformers = [
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("aspect", OneHotEncoder(drop="first"), CATEGORICAL_FEATURES),
    ]
    if neighbour is not None:
        transformers.append((
            "neighbour_share",
            Pipeline([("share", NeighbourShare(*neighbour)), ("scale", StandardScaler())]),
            COORDINATES,
        ))
    preprocessing = ColumnTransformer(transformers, verbose_feature_names_out=False)
    # C=np.inf: no penalty = plain logistic regression, the weights/odds ratios
    # are the ones from the class definition. (penalty=None is deprecated in
    # newer sklearn versions.)
    # No class_weight: the probabilities must stay calibrated (Task 4).
    model = LogisticRegression(C=np.inf, max_iter=10000)
    return Pipeline([("preprocessing", preprocessing), ("model", model)])


# ---------------------------------------------------------------
# Fitting and saving (train/ only)
# ---------------------------------------------------------------
def fit_model(inspected, neighbour):
    """Final model: fitted on all inspected trees of train/. neighbour = (k, weights)."""
    y = inspected["infested"].astype(int)
    return build_pipeline(neighbour).fit(inspected[FEATURES], y)


def save_model(model, sample_share, neighbour):
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODELS_DIR / "infestation_model.joblib")
    (MODELS_DIR / "sample_share.json").write_text(
        json.dumps({"sample_share": float(sample_share), "k": int(neighbour[0]), "weights": neighbour[1]}, indent=2))


# ---------------------------------------------------------------
# Loading and predicting (predict.py)
# ---------------------------------------------------------------
def _require(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run src/final_evaluation.py once to fit and save the models")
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

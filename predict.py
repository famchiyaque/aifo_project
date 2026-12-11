"""
Usage:  uv run predict.py <district file> <facts file>
Example: uv run predict.py ../test/district_trees.csv ../facts.yaml

Writes into this folder:
    felling_list.csv   one row per district tree (Tasks 1-5)
    check_list.csv     the M trees a forester should check next (Task 5)
and, as extras for the report (section 7):
    expected_loss_table.csv
    what_if.csv

STATUS: scaffold. Tasks 4 and 5 (Bayes correction, felling rule, check list,
expected-loss table, what-if) are implemented. Parts that wait for the rest of
the pipeline are marked TODO.

Numbers are written unrounded. All seeds are fixed inside the saved models.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

root = Path(__file__).resolve().parent
models_dir = root / "models"
sys.path.insert(0, str(root / "src"))  # so the cleaning code in src/ can be imported

# columns of felling_list.csv, in this order
FELLING_COLUMNS = ["tree_id", "east", "north", "aspect", "diameter_cm", "height_m",
                   "biomass_kg", "V", "p_model", "p_prior", "p", "fell"]


# ---------------------------------------------------------------
# Inputs: facts.yaml and the district file
# ---------------------------------------------------------------
def load_facts(path):
    facts = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    needed = ["price_per_kg", "L", "S", "F", "K", "M", "district_share", "bore_dust"]
    missing = [key for key in needed if key not in facts]
    if missing:
        raise ValueError(f"facts file lacks: {missing}")
    return facts


def load_and_clean_district(path):
    """Task 1: the same cleaning steps as src/cleaner.py (clean_data), applied to any file.
    TODO: cleaner.py can only read from train/ or test/. Move this sequence into a
    function there that takes a DataFrame, and call it from both places.
    TODO: make sure no tree_id of the input is lost (rows dropped for an unlisted
    category or a duplicate location would be missing in felling_list.csv)."""
    import cleaner

    df = pd.read_csv(path)
    df = cleaner.normalize_data(df)
    df = cleaner.scale_unit_mistakes(df)
    df = cleaner.mark_missing_values(df)
    df = cleaner.remove_duplicate_rows(df)
    df = cleaner.replace_invalid_numeric_data(df)
    df["bore_dust"] = normalize_bore_dust(df["bore_dust"]) if "bore_dust" in df else np.nan
    return df.reset_index(drop=True)


def normalize_bore_dust(series):
    """found -> True, not found -> False, empty or anything else -> NaN (not checked)."""
    labels = series.astype("string").str.strip().str.lower()
    return labels.map({"found": True, "not found": False}).astype("object")


# ---------------------------------------------------------------
# Saved models (made by the code that fits the models, TODO: fit_models.py)
# Expected files in models/:
#   biomass_model.joblib    LinearRegression on [log_diameter, log_height, altitude_m] -> log biomass
#   infestation_model.joblib  Pipeline: logistic regression + neighbour_share (k, weights chosen in
#                           infestation.py). Its kNN holds the coordinates and labels of the inspected trees.
#   sample_share.json       {"sample_share": share of infested trees among the inspected trees of train/}
# ---------------------------------------------------------------
BIOMASS_INPUTS = ["log_diameter", "log_height", "altitude_m"]
INFESTATION_FEATURES = ["east", "north", "altitude_m", "spruce_share",
                        "water_deficit_mm", "diameter_cm", "aspect"]


def load_models():
    import joblib

    paths = [models_dir / "biomass_model.joblib", models_dir / "infestation_model.joblib",
             models_dir / "sample_share.json"]
    absent = [p.name for p in paths if not p.exists()]
    if absent:
        raise FileNotFoundError(f"saved models missing in {models_dir}: {absent} "
                                "(TODO: fit and save them first)")
    return {
        "biomass": joblib.load(paths[0]),
        "infestation": joblib.load(paths[1]),
        "sample_share": json.loads(paths[2].read_text())["sample_share"],
    }


def predict_biomass_kg(model, trees):
    """Task 2: power law fitted on the logs, transformed back with exp."""
    X = pd.DataFrame({
        "log_diameter": np.log(trees["diameter_cm"]),
        "log_height": np.log(trees["height_m"]),
        "altitude_m": trees["altitude_m"],
    })[BIOMASS_INPUTS]
    return np.exp(model.predict(X))


def predict_p_model(model, trees):
    """Task 3: p_model (not corrected for the district share)."""
    return model.predict_proba(trees[INFESTATION_FEATURES])[:, 1]


# ---------------------------------------------------------------
# Task 4: Bayes' rule
# ---------------------------------------------------------------
def compute_p_prior(p_model, sample_share, district_share):
    """Step 1: swap the prior of the model (sample share) for the district share."""
    infested = p_model / sample_share * district_share
    healthy = (1 - p_model) / (1 - sample_share) * (1 - district_share)
    return infested / (infested + healthy)


def compute_p(p_prior, bore_dust, sensitivity, specificity):
    """Step 2: sequential update with the bore-dust result.
    bore_dust: object Series with True (found), False (not found) or NaN (not checked)."""
    found = (sensitivity * p_prior) / (sensitivity * p_prior + (1 - specificity) * (1 - p_prior))
    no_dust = ((1 - sensitivity) * p_prior) / ((1 - sensitivity) * p_prior + specificity * (1 - p_prior))
    p = p_prior.copy()
    checked_found = bore_dust.eq(True)
    checked_none = bore_dust.eq(False)
    p[checked_found] = found[checked_found]
    p[checked_none] = no_dust[checked_none]
    return p


# ---------------------------------------------------------------
# Task 5: felling rule, check list, expected-loss table, what-if
# ---------------------------------------------------------------
def decide(df, facts, sample_share):
    """Tasks 4 + 5 for one set of facts (the models are not refitted).
    df needs: p_model, V, bore_dust. Returns a copy with p_prior, p, loss_standing, net_saving, fell."""
    out = df.copy()
    L, S, F, K = facts["L"], facts["S"], facts["F"], int(facts["K"])
    out["p_prior"] = compute_p_prior(out["p_model"], sample_share, facts["district_share"])
    out["p"] = compute_p(out["p_prior"], out["bore_dust"],
                         facts["bore_dust"]["sensitivity"], facts["bore_dust"]["specificity"])
    # expected loss if the tree stays standing, and the net saving of felling it
    out["loss_standing"] = out["p"] * (L * out["V"] + S)
    out["net_saving"] = out["loss_standing"] - F
    # fell if the rule says so; if more than K qualify, the K with the largest saving
    candidates = out[out["net_saving"] > 0].sort_values(["net_saving", "tree_id"], ascending=[False, True])
    out["fell"] = 0
    out.loc[candidates.index[:K], "fell"] = 1
    return out


def expected_net_saving(decided):
    felled = decided["fell"] == 1
    return float(decided.loc[felled, "net_saving"].sum())


def expected_loss_table(decided, facts):
    """One row per box of the cost table. Each tree counts with weight p (infested) and 1 - p (healthy)."""
    F = facts["F"]
    felled = decided["fell"] == 1
    cost_standing = facts["L"] * decided["V"] + facts["S"]
    boxes = {
        "Fell, infested": (decided["p"][felled], F),
        "Fell, healthy": ((1 - decided["p"])[felled], F),
        "Leave, infested": (decided["p"][~felled], cost_standing[~felled]),
        "Leave, healthy": ((1 - decided["p"])[~felled], 0.0),
    }
    rows = []
    for name, (weight, cost) in boxes.items():
        rows.append({"box": name, "expected_trees": weight.sum(), "expected_loss": (weight * cost).sum()})
    table = pd.DataFrame(rows)
    table["pct_of_trees"] = 100 * table["expected_trees"] / len(decided)
    table["pct_of_loss"] = 100 * table["expected_loss"] / table["expected_loss"].sum()
    total = table[["expected_trees", "pct_of_trees", "expected_loss", "pct_of_loss"]].sum()
    total["box"] = "Total"
    return pd.concat([table, total.to_frame().T], ignore_index=True)[
        ["box", "expected_trees", "pct_of_trees", "expected_loss", "pct_of_loss"]]


def value_of_check(decided, facts):
    """CHF value of a bore-dust check: loss of the best decision now minus the expected
    loss of the best decision after the result (weighted by the probability of each result)."""
    F = facts["F"]
    sens, spec = facts["bore_dust"]["sensitivity"], facts["bore_dust"]["specificity"]
    cost_standing = facts["L"] * decided["V"] + facts["S"]
    p = decided["p"]

    now = np.minimum(F, p * cost_standing)
    prob_found = sens * p + (1 - spec) * (1 - p)
    prob_none = (1 - sens) * p + spec * (1 - p)
    p_found = sens * p / prob_found
    p_none = (1 - sens) * p / prob_none
    after = (prob_found * np.minimum(F, p_found * cost_standing)
             + prob_none * np.minimum(F, p_none * cost_standing))
    return now - after


def make_check_list(decided, facts):
    """The M trees without a bore-dust result with the highest value of a check (K is ignored)."""
    unchecked = decided[decided["bore_dust"].isna()].copy()
    unchecked["value"] = value_of_check(unchecked, facts)
    ranked = unchecked.sort_values(["value", "tree_id"], ascending=[False, True])
    return ranked[["tree_id", "value"]].head(int(facts["M"])).reset_index(drop=True)


def what_if(df, facts, sample_share, base):
    """Task 5 what-if questions: change ONE number, keep the rest (including K), same models."""
    scenarios = {
        "district_share x2": {**facts, "district_share": 2 * facts["district_share"]},
        "F x1.5": {**facts, "F": 1.5 * facts["F"]},
    }
    base_fell = set(base.loc[base["fell"] == 1, "tree_id"])
    rows, changes = [], []
    for name, changed in scenarios.items():
        new = decide(df, changed, sample_share)
        new_fell = set(new.loc[new["fell"] == 1, "tree_id"])
        joined, left = sorted(new_fell - base_fell), sorted(base_fell - new_fell)
        # the old list, judged with the new numbers, shows what the change does to it
        old_list = new.assign(fell=new["tree_id"].isin(base_fell).astype(int))
        rows.append({
            "scenario": name,
            "n_felled": len(new_fell),
            "n_joined": len(joined),
            "n_left": len(left),
            "net_saving_new_list": expected_net_saving(new),
            "net_saving_old_list_under_new_numbers": expected_net_saving(old_list),
        })
        changes += [{"scenario": name, "tree_id": t, "change": "joins"} for t in joined]
        changes += [{"scenario": name, "tree_id": t, "change": "leaves"} for t in left]
    return pd.DataFrame(rows), pd.DataFrame(changes, columns=["scenario", "tree_id", "change"])


# ---------------------------------------------------------------
# Output
# ---------------------------------------------------------------
def write_felling_list(decided):
    out = decided.copy()
    out["aspect"] = out["aspect"].str[0].str.upper()  # N, E, S, W as in the input files
    out[FELLING_COLUMNS].to_csv(root / "felling_list.csv", index=False)  # unrounded


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: uv run predict.py <district file> <facts file>")
    district_path, facts_path = sys.argv[1], sys.argv[2]

    facts = load_facts(facts_path)
    district = load_and_clean_district(district_path)
    models = load_models()

    # Task 2: biomass and timber value
    district["biomass_kg"] = predict_biomass_kg(models["biomass"], district)
    district["V"] = district["biomass_kg"] * facts["price_per_kg"]
    # Task 3: probability of the model
    district["p_model"] = predict_p_model(models["infestation"], district)
    # Tasks 4 and 5
    decided = decide(district, facts, models["sample_share"])

    write_felling_list(decided)
    make_check_list(decided, facts).to_csv(root / "check_list.csv", index=False)
    expected_loss_table(decided, facts).to_csv(root / "expected_loss_table.csv", index=False)
    scenarios, _changes = what_if(district, facts, models["sample_share"], decided)
    scenarios.to_csv(root / "what_if.csv", index=False)
    # TODO: map of felled and checked trees (figure for report section 7)

    print(f"trees: {len(decided)}, felled: {int(decided['fell'].sum())}, "
          f"expected net saving: {expected_net_saving(decided):.2f} CHF")


if __name__ == "__main__":
    main()

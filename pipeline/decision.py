"""Task 5: felling rule, expected-loss table, check list and what-if questions."""
import numpy as np
import pandas as pd

from .bayes import add_corrected_probabilities


def decide(df, facts, sample_share):
    """Tasks 4 + 5 for one set of facts (the models are not refitted).
    df needs: p_model, V, bore_dust. Returns a copy with p_prior, p, loss_standing, net_saving, fell."""
    out = add_corrected_probabilities(df, facts, sample_share)
    # expected loss if the tree stays standing, and the net saving of felling it
    out["loss_standing"] = out["p"] * (facts["L"] * out["V"] + facts["S"])
    out["net_saving"] = out["loss_standing"] - facts["F"]
    # fell if the rule says so; if more than K qualify, the K with the largest saving
    candidates = out[out["net_saving"] > 0].sort_values(["net_saving", "tree_id"], ascending=[False, True])
    out["fell"] = 0
    out.loc[candidates.index[:int(facts["K"])], "fell"] = 1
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
    """What-if questions: change ONE number, keep the rest (including K), same models.
    Returns (one row per scenario, one row per tree that joins or leaves the list)."""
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

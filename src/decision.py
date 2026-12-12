"""
Task 5: decide which trees to fell and which to check (district trees of train/).
The logic lives in pipeline/decision.py (also used by predict.py). This script runs it
on the cleaned train data and prints the numbers for report section 7.

Reads (run cleaner.py, biomass.py, infestation.py and correction.py first):
    cleaned/train/inspected_trees.csv                       for the sample share
    cleaned/train/district_trees.csv                        V, bore_dust
    cleaned/train/district_probabilities_corrected.csv      p_model, p (to cross-check)

Writes:
    figures/decision_map.png

Usage:  python src/decision.py
"""

# ---------------------------------------------------------------
# STEP 0: Setup
# ---------------------------------------------------------------
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent.parent
figures_dir = root / "figures"
cleaned_dir = root / "cleaned" / "train"
sys.path.insert(0, str(root))  # so the pipeline package can be imported

from pipeline.cleaning import encode_bore_dust  # noqa: E402
from pipeline.decision import (  # noqa: E402
    decide, expected_loss_table, expected_net_saving, make_check_list, what_if)
from pipeline.facts import load_facts  # noqa: E402


# ---------------------------------------------------------------
# STEP 1: Load
# ---------------------------------------------------------------
def load_inputs():
    facts = load_facts(root / "facts.yaml")
    inspected = pd.read_csv(cleaned_dir / "inspected_trees.csv")
    district = pd.read_csv(cleaned_dir / "district_trees.csv")
    corrected = pd.read_csv(cleaned_dir / "district_probabilities_corrected.csv")

    if "V" not in district:
        raise SystemExit("cleaned/train/district_trees.csv has no V: run biomass.py after cleaner.py")

    infested = inspected["infested"].astype("string").str.strip().str.lower().isin(["true", "yes", "1"])
    sample_share = infested.mean()

    df = district.merge(corrected[["tree_id", "p_model", "p"]].rename(columns={"p": "p_from_correction"}),
                        on="tree_id", how="left", validate="one_to_one")
    if df["p_model"].isna().any():
        raise ValueError(f"{df['p_model'].isna().sum()} district trees have no p_model")
    df = encode_bore_dust(df)  # text -> True / False / NaN
    return facts, sample_share, df


# ---------------------------------------------------------------
# STEP 2: Print the results
# ---------------------------------------------------------------
def print_felling(decided, facts):
    n = int(decided["fell"].sum())
    felled = decided[decided["fell"] == 1]
    rule_trees = int((decided["net_saving"] > 0).sum())
    print(f"\ntrees that meet the rule p x (L x V + S) > F: {rule_trees}; limit K = {facts['K']}")
    print(f"trees felled: {n}")
    print(f"expected loss of the felled trees if they stayed standing: {felled['loss_standing'].sum():,.2f} CHF")
    print(f"felling costs: {n} x F = {n * facts['F']:,.2f} CHF")
    print(f"expected net saving of the felling list: {expected_net_saving(decided):,.2f} CHF")
    print(f"smallest net saving of a felled tree: {felled['net_saving'].min():.2f} CHF")


def print_loss_table(decided, facts):
    table = expected_loss_table(decided, facts)
    print("\nexpected-loss table:")
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    boxes = table[table["box"] != "Total"]
    top = boxes.loc[boxes["expected_loss"].idxmax()]
    print(f"largest box: {top['box']} with {top['pct_of_loss']:.1f}% of the expected loss")


def print_check_list(check_list):
    print(f"\ncheck list: {len(check_list)} trees, total value of the checks {check_list['value'].sum():,.2f} CHF")
    print(check_list.head(10).to_string(index=False))
    print(f"(for the tree diagram: python src/correction.py {check_list['tree_id'].iloc[0]})")


def print_what_if(scenarios, changes):
    print("\nwhat-if questions (models not refitted, K unchanged):")
    print(scenarios.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    for name, part in changes.groupby("scenario"):
        print(f"  {name}: joins {int((part['change'] == 'joins').sum())}, "
              f"leaves {int((part['change'] == 'leaves').sum())}")


# ---------------------------------------------------------------
# STEP 3: Map
# ---------------------------------------------------------------
def plot_map(decided, check_list):
    checked = decided["tree_id"].isin(check_list["tree_id"])
    felled = decided["fell"] == 1
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.scatter(decided["east"], decided["north"], s=5, c="lightgrey", label="district trees (left standing)")
    ax.scatter(decided.loc[felled, "east"], decided.loc[felled, "north"], s=18, c="tab:red",
               label=f"to fell ({int(felled.sum())})")
    ax.scatter(decided.loc[checked, "east"], decided.loc[checked, "north"], s=40, facecolors="none",
               edgecolors="tab:blue", linewidths=1.5, label=f"to check for bore dust ({int(checked.sum())})")
    ax.set_xlabel("east (m, LV95)")
    ax.set_ylabel("north (m, LV95)")
    ax.set_aspect("equal")
    ax.set_title("Felling list and check list on the district map")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "decision_map.png", dpi=150)


# ---------------------------------------------------------------
# STEP 4: Main
# ---------------------------------------------------------------
if __name__ == "__main__":
    figures_dir.mkdir(exist_ok=True)
    facts, sample_share, district = load_inputs()
    print(f"sample share {sample_share:.4f}, district share {facts['district_share']}, "
          f"F {facts['F']}, K {facts['K']}, M {facts['M']}; {len(district)} district trees")

    decided = decide(district, facts, sample_share)
    # the p computed here must be the p written by correction.py
    assert np.allclose(decided["p"], district["p_from_correction"]), "p differs from correction.py: rerun it"

    print_felling(decided, facts)
    print_loss_table(decided, facts)
    check_list = make_check_list(decided, facts)
    print_check_list(check_list)
    scenarios, changes = what_if(district, facts, sample_share, decided)
    print_what_if(scenarios, changes)

    plot_map(decided, check_list)
    print(f"\nsaved {figures_dir / 'decision_map.png'}")
    plt.show()

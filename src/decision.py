"""
Task 5: decide which trees to fell and which to check (district trees of train/).
The logic lives in pipeline/decision.py (also used by predict.py). This script runs it
on the cleaned train data and prints the numbers for report section 7.

Reads (run cleaner.py, biomass.py, infestation.py and correction.py first):
    cleaned/train/inspected_trees.csv                       for the sample share
    cleaned/train/district_trees.csv                        V, bore_dust
    cleaned/train/district_probabilities_corrected.csv      p_model, p (to cross-check)

Writes:
    felling_list.csv, check_list.csv      in the project root (numbers unrounded)
    expected_loss_table.csv, what_if.csv  in the project root
    figures/decision_map.png

Note: predict.py writes the same files for the district file it is given, so the last run wins.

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
from pipeline.outputs import write_check_list, write_felling_list, write_report_tables  # noqa: E402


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


def print_table(title, columns, rows, rule_before=()):
    """Aligned table: first column left, the others right. rows: lists of strings.
    A line is drawn above every row whose index is in rule_before."""
    widths = [max(len(str(c)), *(len(r[i]) for r in rows)) for i, c in enumerate(columns)]

    def line(cells):
        parts = [str(cells[0]).ljust(widths[0])] + [str(c).rjust(w) for c, w in zip(cells[1:], widths[1:])]
        return "  " + "  ".join(parts)

    rule = "  " + "  ".join("-" * w for w in widths)
    print(f"\n{title}")
    print(line(columns))
    print(rule)
    for i, row in enumerate(rows):
        if i in rule_before:
            print(rule)
        print(line(row))
    print(rule)


def print_loss_table(decided, facts):
    table = expected_loss_table(decided, facts)
    rows = [[r["box"], f"{r['expected_trees']:,.1f}", f"{r['pct_of_trees']:.1f}",
             f"{r['expected_loss']:,.0f}", f"{r['pct_of_loss']:.1f}"] for _, r in table.iterrows()]
    print_table("Expected-loss table of the felling list",
                ["Box", "Expected trees", "% of trees", "Expected loss (CHF)", "% of loss"],
                rows, rule_before={len(rows) - 1})
    boxes = table[table["box"] != "Total"]
    top = boxes.loc[boxes["expected_loss"].idxmax()]
    print(f"  Largest box: {top['box']} with {top['pct_of_loss']:.1f}% of the expected loss.")


def print_check_list(check_list):
    print(f"\ncheck list: {len(check_list)} trees, total value of the checks {check_list['value'].sum():,.2f} CHF")
    rows = [[str(i + 1), r["tree_id"], f"{r['value']:.2f}"] for i, r in check_list.head(10).iterrows()]
    print_table("Top 10 of the check list (full list in check_list.csv)",
                ["Rank", "tree_id", "Value of check (CHF)"], rows)
    print(f"  (for the tree diagram: python src/correction.py {check_list['tree_id'].iloc[0]})")


def print_what_if(decided, scenarios, changes):
    base_saving = expected_net_saving(decided)
    rows = [["Base case (facts.yaml)", f"{int(decided['fell'].sum()):,}", "-", "-",
             f"{base_saving:,.0f}", "-"]]
    for _, r in scenarios.iterrows():
        rows.append([r["scenario"], f"{int(r['n_felled']):,}", f"{int(r['n_joined']):,}",
                     f"{int(r['n_left']):,}", f"{r['net_saving_new_list']:,.0f}",
                     f"{r['net_saving_new_list'] - base_saving:+,.0f}"])
    print_table("What-if questions (models not refitted, K unchanged)",
                ["Scenario", "Trees felled", "Join list", "Leave list", "Net saving (CHF)", "vs base (CHF)"],
                rows, rule_before={1})
    print("  Net saving of each scenario is computed with that scenario's own probabilities.")
    for _, r in scenarios.iterrows():
        print(f"  {r['scenario']}: the base list would only save "
              f"{r['net_saving_old_list_under_new_numbers']:,.0f} CHF under the new numbers.")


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
    print_what_if(decided, scenarios, changes)

    write_felling_list(decided)
    write_check_list(check_list)
    write_report_tables(expected_loss_table(decided, facts), scenarios)
    plot_map(decided, check_list)
    print(f"\nsaved {root / 'felling_list.csv'}, {root / 'check_list.csv'}, "
          f"expected_loss_table.csv, what_if.csv and {figures_dir / 'decision_map.png'}")
    plt.show()

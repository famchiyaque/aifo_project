"""
Task 4: correct p_model with Bayes' rule.
Step 1 swaps the prior of the model (sample share of the inspected trees) for the
district share. Step 2 adds the bore-dust result for the trees that have one.

Reads (run cleaner.py, biomass.py and infestation.py first):
    cleaned/train/inspected_trees.csv                 for the sample share
    cleaned/train/district_trees.csv                  bore_dust, V
    cleaned/train/district_infestation_probabilities.csv   p_model
Writes:
    cleaned/train/district_probabilities_corrected.csv   tree_id, p_model, p_prior, p, bore_dust
    figures/bayes_correction.png
    figures/bore_dust_tree_diagram.png

Usage:  python src/correction.py [tree_id]
The optional tree_id picks the tree for the tree diagram. Task 5 should pass a
tree from the check list. Without it, a placeholder tree is used (see
pick_diagram_tree).

The formulas are not written twice: they are imported from pipeline/bayes.py, so the
final script and this report step always compute the same p_prior and p.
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
sys.path.insert(0, str(root))  # so predict.py can be imported

from pipeline.bayes import compute_p, compute_p_prior  # noqa: E402
from pipeline.cleaning import encode_bore_dust  # noqa: E402
from pipeline.facts import load_facts  # noqa: E402


# ---------------------------------------------------------------
# STEP 1: Load
# ---------------------------------------------------------------
def load_inputs():
    facts = load_facts(root / "facts.yaml")
    inspected = pd.read_csv(cleaned_dir / "inspected_trees.csv")
    district = pd.read_csv(cleaned_dir / "district_trees.csv")
    probs = pd.read_csv(cleaned_dir / "district_infestation_probabilities.csv")

    infested = inspected["infested"].astype("string").str.strip().str.lower().isin(["true", "yes", "1"])
    sample_share = infested.mean()
    print(f"sample share: {infested.sum()} of {len(inspected)} inspected trees infested = {sample_share:.4f}")

    df = district.merge(probs[["tree_id", "p_model"]], on="tree_id", how="left", validate="one_to_one")
    if df["p_model"].isna().any():
        raise ValueError(f"{df['p_model'].isna().sum()} district trees have no p_model")
    df = encode_bore_dust(df)  # text -> True / False / NaN (spelling was fixed by cleaner.py)
    return facts, sample_share, df


# ---------------------------------------------------------------
# STEP 2: Bayes' rule (Step 1 and Step 2 of the task)
# ---------------------------------------------------------------
def correct(df, facts, sample_share):
    out = df.copy()
    sens = facts["bore_dust"]["sensitivity"]
    spec = facts["bore_dust"]["specificity"]
    out["p_prior"] = compute_p_prior(out["p_model"], sample_share, facts["district_share"])
    out["p"] = compute_p(out["p_prior"], out["bore_dust"], sens, spec)
    return out


def print_factors(facts, sample_share):
    """Bayes' rule in odds form: each step multiplies the odds p / (1 - p) by a fixed factor."""
    d = facts["district_share"]
    sens = facts["bore_dust"]["sensitivity"]
    spec = facts["bore_dust"]["specificity"]
    step1 = (d / (1 - d)) / (sample_share / (1 - sample_share))
    print(f"\nStep 1 multiplies the odds by {step1:.4f} (about 1/{1 / step1:.1f})")
    print(f"Step 2, dust found multiplies the odds by {sens / (1 - spec):.3f}"
          f" (sensitivity / (1 - specificity))")
    print(f"Step 2, no dust multiplies the odds by {(1 - sens) / spec:.3f}"
          f" ((1 - sensitivity) / specificity)")


# ---------------------------------------------------------------
# STEP 3: Checks
# ---------------------------------------------------------------
def run_checks(out, facts):
    assert out["tree_id"].is_unique, "tree_id not unique"
    for col in ["p_prior", "p"]:
        assert out[col].notna().all(), f"{col} has missing values"
        assert out[col].between(0, 1).all(), f"{col} outside [0, 1]"
    # Step 1 keeps the ranking: a higher p_model always gives a higher p_prior
    order = out.sort_values("p_model")
    assert order["p_prior"].is_monotonic_increasing, "Step 1 changed the ranking"
    # trees without a check keep p = p_prior
    unchecked = out["bore_dust"].isna()
    assert (out.loc[unchecked, "p"] == out.loc[unchecked, "p_prior"]).all()

    n0 = (out["p_model"] == 0).sum()
    n1 = (out["p_model"] == 1).sum()
    print(f"\nchecks pass: {len(out)} rows, tree_id unique, p_prior and p in [0, 1], ranking kept")
    print(f"p_model exactly 0: {n0} trees, exactly 1: {n1} trees")
    print(f"mean p_prior {out['p_prior'].mean():.4f} vs district share {facts['district_share']}"
          " (close if the model is calibrated and the district looks like the inspected trees)")


def print_summary(out, facts, sample_share):
    print("\nsummary over all district trees:")
    print(out[["p_model", "p_prior", "p"]].describe().round(4).to_string())

    print("\nmean by bore-dust result:")
    groups = out["bore_dust"].map({True: "dust found", False: "no dust"}).fillna("not checked")
    table = out.groupby(groups)[["p_model", "p_prior", "p"]].agg(["count", "mean"]).round(4)
    print(table.to_string())

    print("\nwhat happens at the edges (handout question):")
    sens = facts["bore_dust"]["sensitivity"]
    spec = facts["bore_dust"]["specificity"]
    edges = pd.Series([0.0, out["p_model"].min(), 0.5, out["p_model"].max(), 1.0])
    prior = compute_p_prior(edges, sample_share, facts["district_share"])
    found = compute_p(prior, pd.Series([True] * len(edges), dtype="object"), sens, spec)
    none = compute_p(prior, pd.Series([False] * len(edges), dtype="object"), sens, spec)
    print(pd.DataFrame({"p_model": edges, "p_prior": prior,
                        "p if dust found": found, "p if no dust": none}).to_string(index=False))

    if "V" in out:
        breakeven = facts["F"] / (facts["L"] * out["V"] + facts["S"])
        print("\ntrees that meet the felling rule p x (L x V + S) > F (before the limit K ="
              f" {facts['K']}):")
        for col in ["p_model", "p_prior", "p"]:
            print(f"  with {col:8s}: {(out[col] > breakeven).sum()}")


# ---------------------------------------------------------------
# STEP 4: Figures
# ---------------------------------------------------------------
def plot_correction(out, facts, sample_share):
    fig, (curve, hist) = plt.subplots(1, 2, figsize=(13, 5))
    grid = pd.Series(np.linspace(0, 1, 201))
    curve.plot(grid, compute_p_prior(grid, sample_share, facts["district_share"]), color="black",
               label="Step 1: p_prior")
    curve.plot([0, 1], [0, 1], ls=":", color="grey", label="no correction")
    checked = out["bore_dust"].notna()
    colors = out.loc[checked, "bore_dust"].map({True: "tab:red", False: "tab:blue"})
    curve.scatter(out.loc[checked, "p_model"], out.loc[checked, "p"], c=colors, s=12,
                  label="Step 2: p of checked trees (red: dust, blue: no dust)")
    curve.set_xlabel("p_model")
    curve.set_ylabel("corrected probability")
    curve.set_title("Bayes correction of p_model")
    curve.legend(fontsize=8)

    bins = np.linspace(0, 1, 21)
    hist.hist(out["p_model"], bins=bins, alpha=0.6, label="p_model")
    hist.hist(out["p_prior"], bins=bins, alpha=0.6, label="p_prior")
    hist.set_xlabel("probability")
    hist.set_ylabel("number of district trees")
    hist.set_title("district trees before and after Step 1")
    hist.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "bayes_correction.png", dpi=150)


def pick_diagram_tree(out, facts):
    """Placeholder until Task 5: the unchecked tree whose p_prior is closest to its
    break-even probability F / (L x V + S), where a check is most likely to change
    the decision. Task 5 should replace it by a tree from the check list."""
    unchecked = out[out["bore_dust"].isna()]
    breakeven = facts["F"] / (facts["L"] * unchecked["V"] + facts["S"])
    return unchecked.loc[(unchecked["p_prior"] - breakeven).abs().idxmin(), "tree_id"]


def tree_diagram(out, facts, tree_id):
    """Numbers of the tree diagram for one tree: branches, joint probabilities of the
    four paths, and both posteriors. Printed and drawn."""
    row = out.set_index("tree_id").loc[tree_id]
    prior = row["p_prior"]
    sens = facts["bore_dust"]["sensitivity"]
    spec = facts["bore_dust"]["specificity"]
    paths = {
        ("infested", "dust found"): prior * sens,
        ("infested", "no dust"): prior * (1 - sens),
        ("healthy", "dust found"): (1 - prior) * (1 - spec),
        ("healthy", "no dust"): (1 - prior) * spec,
    }
    p_found = paths[("infested", "dust found")] + paths[("healthy", "dust found")]
    p_none = paths[("infested", "no dust")] + paths[("healthy", "no dust")]
    post_found = paths[("infested", "dust found")] / p_found
    post_none = paths[("infested", "no dust")] / p_none

    print(f"\ntree diagram for {tree_id} (p_model {row['p_model']:.4f}, p_prior {prior:.4f})")
    for (state, result), joint in paths.items():
        print(f"  {state:8s} -> {result:10s} joint {joint:.4f}")
    print(f"  Pr(dust found) = {p_found:.4f}, Pr(no dust) = {p_none:.4f}")
    print(f"  Pr(infested | dust found) = {post_found:.4f}")
    print(f"  Pr(infested | no dust)    = {post_none:.4f}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")
    start, mid, end = (0.05, 0.5), {"infested": (0.4, 0.78), "healthy": (0.4, 0.22)}, 0.75
    leaf_y = {("infested", "dust found"): 0.92, ("infested", "no dust"): 0.64,
              ("healthy", "dust found"): 0.36, ("healthy", "no dust"): 0.08}
    first = {"infested": prior, "healthy": 1 - prior}
    second = {("infested", "dust found"): sens, ("infested", "no dust"): 1 - sens,
              ("healthy", "dust found"): 1 - spec, ("healthy", "no dust"): spec}
    ax.text(*start, f"{tree_id}\np_prior = {prior:.4f}", ha="center", va="center",
            bbox=dict(boxstyle="round", fc="white"))
    for state, (x, y) in mid.items():
        ax.annotate("", (x - 0.05, y), (start[0] + 0.07, start[1]), arrowprops=dict(arrowstyle="->"))
        ax.text((start[0] + x) / 2, (start[1] + y) / 2 + 0.04, f"{first[state]:.4f}", ha="center")
        ax.text(x, y, state, ha="center", va="center", bbox=dict(boxstyle="round", fc="white"))
    for (state, result), ly in leaf_y.items():
        x, y = mid[state]
        ax.annotate("", (end - 0.06, ly), (x + 0.05, y), arrowprops=dict(arrowstyle="->"))
        ax.text((x + end) / 2, (y + ly) / 2 + 0.03, f"{second[(state, result)]:.2f}", ha="center")
        ax.text(end, ly, f"{result}\njoint {paths[(state, result)]:.4f}", ha="left", va="center")
    ax.set_title(f"Pr(infested | dust found) = {post_found:.4f}    "
                 f"Pr(infested | no dust) = {post_none:.4f}")
    fig.tight_layout()
    fig.savefig(figures_dir / "bore_dust_tree_diagram.png", dpi=150)


# ---------------------------------------------------------------
# STEP 5: Main
# ---------------------------------------------------------------
if __name__ == "__main__":
    figures_dir.mkdir(exist_ok=True)
    facts, sample_share, district = load_inputs()
    print_factors(facts, sample_share)
    out = correct(district, facts, sample_share)
    run_checks(out, facts)
    print_summary(out, facts, sample_share)
    plot_correction(out, facts, sample_share)
    tree_id = sys.argv[1] if len(sys.argv) > 1 else pick_diagram_tree(out, facts)
    tree_diagram(out, facts, tree_id)

    path = cleaned_dir / "district_probabilities_corrected.csv"
    out[["tree_id", "p_model", "p_prior", "p", "bore_dust"]].to_csv(path, index=False)
    print(f"\nsaved {path}")
    plt.show()

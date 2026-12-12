"""Orchestrator: runs the phases in order and writes the output files. No domain logic here."""
from . import ROOT, biomass, cleaning, decision, infestation
from .facts import load_facts

# columns of felling_list.csv, in this order
FELLING_COLUMNS = ["tree_id", "east", "north", "aspect", "diameter_cm", "height_m",
                   "biomass_kg", "V", "p_model", "p_prior", "p", "fell"]


def write_outputs(decided, check_list, loss_table, scenarios, out_dir=ROOT):
    felling = decided.copy()
    felling["aspect"] = felling["aspect"].str[0].str.upper()  # N, E, S, W as in the input files
    felling[FELLING_COLUMNS].to_csv(out_dir / "felling_list.csv", index=False)  # unrounded
    check_list.to_csv(out_dir / "check_list.csv", index=False)
    loss_table.to_csv(out_dir / "expected_loss_table.csv", index=False)
    scenarios.to_csv(out_dir / "what_if.csv", index=False)


def run(district_path, facts_path, out_dir=ROOT):
    facts = load_facts(facts_path)

    trees = cleaning.clean_district(district_path)                        # Task 1
    trees = biomass.add_biomass_and_value(trees, facts["price_per_kg"])   # Task 2
    trees = infestation.add_p_model(trees)                                # Task 3
    sample_share = infestation.load_sample_share()

    decided = decision.decide(trees, facts, sample_share)                 # Tasks 4 and 5
    check_list = decision.make_check_list(decided, facts)
    loss_table = decision.expected_loss_table(decided, facts)
    scenarios, _changes = decision.what_if(trees, facts, sample_share, decided)
    # TODO: map of felled and checked trees (figure for report section 7)

    write_outputs(decided, check_list, loss_table, scenarios, out_dir)
    print(f"trees: {len(decided)}, felled: {int(decided['fell'].sum())}, "
          f"expected net saving: {decision.expected_net_saving(decided):.2f} CHF")

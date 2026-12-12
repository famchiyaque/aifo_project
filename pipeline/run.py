"""Orchestrator: runs the phases in order and writes the output files. No domain logic here."""
from . import ROOT, biomass, cleaning, decision, infestation, outputs
from .facts import load_facts


def run(district_path, facts_path, out_dir=ROOT, biomass_model=None, infestation_model=None, sample_share=None):
    """The models default to the saved ones in models/. src/final_evaluation.py passes the models
    it just fitted on train/ instead, so the final script can run on test/ without saved files."""
    facts = load_facts(facts_path)

    trees = cleaning.clean_district(district_path)                        # Task 1
    trees = biomass.add_biomass_and_value(trees, facts["price_per_kg"], biomass_model)   # Task 2
    trees = infestation.add_p_model(trees, infestation_model)             # Task 3
    if sample_share is None:
        sample_share = infestation.load_sample_share()

    decided = decision.decide(trees, facts, sample_share)                 # Tasks 4 and 5
    check_list = decision.make_check_list(decided, facts)
    loss_table = decision.expected_loss_table(decided, facts)
    scenarios, _changes = decision.what_if(trees, facts, sample_share, decided)

    outputs.write_felling_list(decided, out_dir)
    outputs.write_check_list(check_list, out_dir)
    outputs.write_report_tables(loss_table, scenarios, out_dir)
    print(f"trees: {len(decided)}, felled: {int(decided['fell'].sum())}, "
          f"expected net saving: {decision.expected_net_saving(decided):.2f} CHF")

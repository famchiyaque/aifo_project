"""Writing the output files. Numbers are written unrounded."""
from . import ROOT

# columns of felling_list.csv, in this order
FELLING_COLUMNS = ["tree_id", "east", "north", "aspect", "diameter_cm", "height_m",
                   "biomass_kg", "V", "p_model", "p_prior", "p", "fell"]


def write_felling_list(decided, out_dir=ROOT):
    felling = decided.copy()
    felling["aspect"] = felling["aspect"].str[0].str.upper()  # N, E, S, W as in the input files
    felling[FELLING_COLUMNS].to_csv(out_dir / "felling_list.csv", index=False)


def write_check_list(check_list, out_dir=ROOT):
    check_list.to_csv(out_dir / "check_list.csv", index=False)


def write_report_tables(loss_table, scenarios, out_dir=ROOT):
    loss_table.to_csv(out_dir / "expected_loss_table.csv", index=False)
    scenarios.to_csv(out_dir / "what_if.csv", index=False)

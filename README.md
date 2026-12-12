# Team 13 - Forest data pipeline

Goal: a full data science pipeline that goes from the raw datasheets to two output files:

- `felling_list.csv`
- `check_list.csv`

> **Status:** complete. The fitted models are included in `models/`, so `predict.py` works right after the setup.

## Requirements

- Python 3.12 (developed on 3.12.4)
- Packages in `requirements.txt` (numpy, pandas, seaborn, matplotlib, scikit-learn, pyyaml), or `uv` (`pyproject.toml` and `uv.lock`)

## Folder layout

Everything is relative to the project folder, the folder that contains `predict.py`.

```
  train/        raw input: district_trees.csv, felled_trees.csv, inspected_trees.csv
  test/         raw input, same three files: same district, different trees (held out)
  facts.yaml    prices, costs, K, M and the district share
  models/       fitted models (biomass, infestation, sample share), loaded by predict.py
  pipeline/     the reusable pipeline code, one module per phase (used by predict.py)
  src/          stage scripts (exploration, cleaning, models, correction, decision, final evaluation)
  report/       report.typ and the compiled report.pdf
  predict.py    entry point for the forest office
```

## Setup (once)

**Windows (PowerShell)**, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

**macOS / Linux**, from the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the pipeline

One command, run from the project folder with the venv active:

```
uv run predict.py <district file> <facts file>
uv run predict.py train/district_trees.csv facts.yaml     # the district of the report
uv run predict.py test/district_trees.csv facts.yaml      # the held-out trees
```

Expected last line of the output:

| District | Output |
| --- | --- |
| `train/district_trees.csv` | `trees: 3667, felled: 270, expected net saving: 17882.36 CHF` |
| `test/district_trees.csv` | `trees: 3666, felled: 291, expected net saving: 20979.69 CHF` (the held-back trees, not the report's list) |

The two arguments are paths (relative to the folder you run from). `<district file>` is the district to decide on, and `<facts file>` holds the prices, costs, K, M and the district share. They are arguments so that the forest office can run the same script again on new data (for example a new district) without touching the code. Any CSV with the same columns works. If you don't have `uv`, `python predict.py <district file> <facts file>` does the same inside the activated venv.

The script writes `felling_list.csv` and `check_list.csv` into the project folder, plus `expected_loss_table.csv` and `what_if.csv` (the tables of the report). All numbers come from the facts file and are written unrounded.

### train/ and test/: same district, different trees

`train/` and `test/` come from the same district: same area, same terrain, same columns. They contain different trees (no `tree_id` or coordinate appears in both), and each `district_trees.csv` is its own file to decide on, with its own K and M from `facts.yaml`.

- `train/` is what everything was built on: exploration, cleaning rules, model choice and fitting, and every number in the report (3,667 trees after cleaning, 270 to fell, expected net saving CHF 17,882).
- `test/` is held back and used once, at the end, as new data from the office: it checks that the fitted models also work on trees they have never seen. Running the pipeline on its district file gives a different list (3,666 trees, 291 to fell, expected net saving CHF 20,979.69).

Both runs write the same output files in the project folder, so the last run wins. To reproduce the report, run `train/` last.

## How the pipeline is built

`predict.py` only parses the arguments and calls `pipeline.run.run()`. It cleans the file in memory and loads the models from `models/`. The work is in the `pipeline/` package, one module per phase:

| Module | Phase |
| --- | --- |
| `pipeline/cleaning.py` | Task 1: cleaning |
| `pipeline/biomass.py` | Task 2: `biomass_kg` and `V` from the saved model |
| `pipeline/infestation.py` | Task 3: `p_model` from the saved model |
| `pipeline/bayes.py` | Task 4: `p_prior` and `p` |
| `pipeline/decision.py` | Task 5: felling rule, expected-loss table, check list, what-if |
| `pipeline/outputs.py` | writes the output files |
| `pipeline/facts.py` | reads `facts.yaml` |
| `pipeline/run.py` | orchestrator: runs the phases in order and writes the files |

The scripts in `src/` (exploration, model comparison, correction, decision, final evaluation) produce the analyses and figures of the report. They import their reusable logic from `pipeline/`, so nothing is written twice.

## Rebuilding the models

The saved models in `models/` (`biomass_model.joblib`, `infestation_model.joblib`, `sample_share.json`) are fitted on `train/` only. To rebuild them, run from the project folder:

```
python src/cleaner.py
python src/final_evaluation.py
```

`final_evaluation.py` is the only script that looks at `test/`. It compares the cross-validated numbers of `train/` with one run on `test/`, saves the models, and does not refit anything afterwards. Some `src/` scripts open matplotlib windows, so run them in a desktop session. `predict.py` stops with a message naming the missing files if `models/` is empty.

## Notes

- The scripts only read the CSVs. They do not modify `train/` or `test/`.
- `uv.lock` is up to date; re-run `uv lock` if `pyproject.toml` changes.
- The report is `report/report.typ`, compiled to `report/report.pdf` with `uv run --no-project --with typst python report/build.py`.

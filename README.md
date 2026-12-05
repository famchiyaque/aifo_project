# Team 13 - Forest data pipeline

Goal: a full data science pipeline that goes from the raw datasheets to two output files:

- `felling_list.csv`
- `check_list.csv`

> **Status: work in progress.** The two output files are not produced yet. Only the stages listed under "Pipeline stages" exist so far.

## Requirements

- Python 3.12 (developed on 3.12.4)
- Packages in `requirements.txt` (numpy, pandas, seaborn, matplotlib, scikit-learn)
- A desktop session: `biomass.py` opens matplotlib windows (`plt.show()`)

## Folder layout

```
team13/
  train/        raw input: district_trees.csv, felled_trees.csv, inspected_trees.csv
  test/         raw input, same three files (held out, used only for final evaluation)
  src/          pipeline code
  requirements.txt
```

Input files must stay in `train/` and `test/` with exactly these names. Paths are resolved relative to the `team13` folder, not the current directory.

## Setup (once)

Run in PowerShell from the `team13` folder:

```powershell
cd path\to\team13
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

macOS / Linux:

```bash
cd path/to/team13
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

Run everything from the `team13` folder with the venv active.

| Stage | Command | What it does |
| --- | --- | --- |
| Exploration | `python src/exploration.py` | explores the raw data |
| Cleaning | `python src/cleaner.py` | cleans the three raw files (writing `train/cleaned/*.csv` is not implemented yet) |
| Biomass models | `python src/biomass.py` | fits raw and log (power law) biomass models, prints RMSEs, shows residual plots |

Final outputs (`felling_list.csv`, `check_list.csv`) will be written once the last stages are added. This README will get a single command for the full run at that point.

## Notes

- The scripts only read the CSVs. They do not modify `train/` or `test/`.
- The `work/` folder holds personal notes and is not part of the submission (it is git-ignored).

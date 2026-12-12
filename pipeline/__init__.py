"""
The pipeline, one module per phase. predict.py only calls pipeline.run.run().

    cleaning.py     Task 1  clean any district / felled / inspected file
    biomass.py      Task 2  biomass_kg and V from the saved biomass model
    infestation.py  Task 3  p_model from the saved infestation model
    bayes.py        Task 4  p_prior and p (Bayes' rule)
    decision.py     Task 5  felling rule, expected-loss table, check list, what-if
    facts.py                read facts.yaml
    run.py                  orchestrator: runs the phases in order and writes the files
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"  # saved models (TODO: written by the code that fits them)

from pathlib import Path

import yaml

REQUIRED = ["price_per_kg", "L", "S", "F", "K", "M", "district_share", "bore_dust"]


def load_facts(path):
    facts = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED if key not in facts]
    if missing:
        raise ValueError(f"facts file lacks: {missing}")
    return facts

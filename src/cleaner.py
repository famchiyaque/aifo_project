"""
Stage script: cleans the raw train/ and test/ files and writes them to cleaned/train/ and cleaned/test/.
The cleaning itself lives in pipeline/cleaning.py (also used by predict.py).

Usage:  python src/cleaner.py
"""
import sys
from pathlib import Path

import pandas as pd

# path to the project root
root = Path(__file__).resolve().parent.parent
cleaned_dir = root / "cleaned"
sys.path.insert(0, str(root))

from pipeline.cleaning import clean_dataframe  # noqa: E402


def clean_data(filename, folder="train"):
    return clean_dataframe(pd.read_csv(root / folder / filename))


def write_clean_data(data, filename, folder="train"):
    # cleaned/train/ and cleaned/test/ mirror the raw train/ and test/ folders
    target_dir = cleaned_dir / folder
    target_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(target_dir / filename, index=False)
    print(f"wrote {len(data)} rows to {target_dir / filename}")


def main():
    files = ['district_trees.csv', 'felled_trees.csv', 'inspected_trees.csv']

    for folder in ['train', 'test']:
        for file in files:
            cleaned_data = clean_data(file, folder)
            write_clean_data(cleaned_data, file, folder)


if __name__ == "__main__":
    main()

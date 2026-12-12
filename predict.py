"""
Usage:   uv run predict.py <district file> <facts file>
Example: uv run predict.py train/district_trees.csv facts.yaml

Writes felling_list.csv and check_list.csv into the project folder (plus expected_loss_table.csv
and what_if.csv for report section 7). All the work is in the pipeline/ package.
"""
import sys

from pipeline.run import run


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: uv run predict.py <district file> <facts file>")
    run(district_path=sys.argv[1], facts_path=sys.argv[2])


if __name__ == "__main__":
    main()

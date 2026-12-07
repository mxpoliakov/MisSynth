"""Score the MISSCI test split without the test arguments whose claim also occurs in the dev split.

The test prediction files of aggregate_predictions.py are copied without the items of those arguments and
aggregated in the same way. Writes results/summary_no_dev_overlap.csv: the columns of summary.csv and the change of
each score from the full test split.

Usage:
    python analyze_dev_overlap.py
"""

import re
import statistics
import tempfile
from pathlib import Path

import typer

from aggregate_predictions import MODELS
from aggregate_predictions import PREDICTIONS_DIR
from aggregate_predictions import RESULTS_DIR
from aggregate_predictions import SUMMARY_COLUMNS
from aggregate_predictions import TEMPLATE
from aggregate_predictions import aggregate_model
from aggregate_predictions import get_prediction_files
from aggregate_predictions import get_seed_files
from aggregate_predictions import print_summary
from aggregate_predictions import score
from aggregate_predictions import write_csv
from missci.util.fileutil import read_jsonl
from missci.util.fileutil import write_jsonl

CHANGE_COLUMNS = ["change_base_acc", "change_base_macro_f1", "change_ft_acc_mean", "change_ft_macro_f1_mean"]


def normalize_claim(claim: str) -> str:
    return re.sub(r"[^\w\s]", "", claim.lower()).strip()


def get_dev_overlap_arguments() -> set[str]:
    """Test arguments whose claim also occurs in the dev split (lowercased, punctuation removed)."""
    dev_claims = {
        normalize_claim(argument["argument"]["claim"]) for argument in read_jsonl("missci/dataset/dev.missci.jsonl")
    }
    test = read_jsonl("missci/dataset/test.missci.jsonl")
    return {argument["id"] for argument in test if normalize_claim(argument["argument"]["claim"]) in dev_claims}


def add_changes(row: dict, predictions_dir: str) -> None:
    """Change of each score from the full test split."""
    base = score(f"{predictions_dir}/{row['model']}_{TEMPLATE}_test.jsonl")
    seeds = [score(path) for path in get_seed_files(predictions_dir, row["model"], "test", row["dataset"]).values()]
    row["change_base_acc"] = row["base_acc"] - base["acc"]
    row["change_base_macro_f1"] = row["base_macro_f1"] - base["macro_f1"]
    row["change_ft_acc_mean"] = row["ft_acc_mean"] - statistics.mean(seed["acc"] for seed in seeds)
    row["change_ft_macro_f1_mean"] = row["ft_macro_f1_mean"] - statistics.mean(seed["macro_f1"] for seed in seeds)


def analyze_dev_overlap(predictions_dir: str = PREDICTIONS_DIR, bootstrap_resamples: int = 10000) -> None:
    excluded = get_dev_overlap_arguments()
    print(f"dev-overlap test arguments: {', '.join(sorted(excluded))}")
    files = [
        file
        for file in get_prediction_files(predictions_dir)
        if file["eval_set"] == "test" and file["template"] == TEMPLATE
    ]
    rows = []
    with tempfile.TemporaryDirectory() as subset_dir:
        for file in files:
            items = [item for item in read_jsonl(file["path"]) if item["data"]["argument"] not in excluded]
            write_jsonl(f"{subset_dir}/{Path(file['path']).name}", items)
        for dataset in dict.fromkeys(file["dataset"] for file in files if file["dataset"]):
            table = [aggregate_model(subset_dir, model, "test", dataset, bootstrap_resamples) for model in MODELS]
            table = [row for row in table if row is not None]
            for row in table:
                add_changes(row, predictions_dir)
            print(f"\n=== test without dev overlap, fine-tuning dataset {dataset}, {table[0]['n_items']} items")
            print_summary(table)
            rows += table
    print()
    write_csv(rows, SUMMARY_COLUMNS + CHANGE_COLUMNS, f"{RESULTS_DIR}/summary_no_dev_overlap.csv")


if __name__ == "__main__":
    typer.run(analyze_dev_overlap)

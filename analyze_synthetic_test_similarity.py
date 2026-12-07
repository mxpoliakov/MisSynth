"""Near-duplicate check between a released synthetic dataset and the MISSCI test split.

Each test text (claim, accurate premise, fallacy context, fallacious premise) is embedded with the retrieval model
and matched to its nearest synthetic text of the same type by cosine similarity. The threshold of each type is
the 99th percentile of these similarities over the test arguments whose claim does not occur in the dev split;
the texts at or above it are for inspection by hand. Writes results/synthetic_test_similarity.csv.

Usage:
    python analyze_synthetic_test_similarity.py
"""

import numpy as np
import typer
from sentence_transformers import SentenceTransformer

from aggregate_predictions import RESULTS_DIR
from aggregate_predictions import write_csv
from analyze_dev_overlap import get_dev_overlap_arguments
from common import DEFAULT_EMBEDDINGS_MODEL_NAME
from missci.util.fileutil import read_jsonl

COLUMNS = [
    "type", "argument", "item", "dev_overlap", "similarity", "threshold", "at_or_above_threshold",
    "test_text", "synthetic_argument", "synthetic_text",
]  # fmt: skip


def get_synthetic_texts(dataset_file: str) -> dict[str, list[tuple[str, str]]]:
    """(dev argument, text) per type."""
    texts: dict[str, list[tuple[str, str]]] = {"claim": [], "accurate premise": [], "context": [], "fallacy": []}
    for row in read_jsonl(dataset_file):
        for fallacy in row["synthetic_fallacies"]:
            texts["context"].append((row["id"], fallacy["context"]))
            texts["fallacy"].append((row["id"], fallacy["fallacy"]))
        for pair in row["synthetic_claims_and_premises"]:
            texts["claim"].append((row["id"], pair["claim"]))
            texts["accurate premise"].append((row["id"], pair["premise"]))
    return texts


def get_test_texts(test_file: str) -> dict[str, list[tuple[str, str, str]]]:
    """(test argument, item id, text) per type; empty fallacy contexts are left out."""
    texts: dict[str, list[tuple[str, str, str]]] = {"claim": [], "accurate premise": [], "context": [], "fallacy": []}
    for row in read_jsonl(test_file):
        argument = row["argument"]
        texts["claim"].append((row["id"], row["id"], argument["claim"]))
        texts["accurate premise"].append((row["id"], row["id"], argument["accurate_premise_p0"]["premise"]))
        for fallacy in argument["fallacies"]:
            if fallacy["fallacy_context"].strip():
                texts["context"].append((row["id"], fallacy["id"], fallacy["fallacy_context"]))
            for interchangeable in fallacy["interchangeable_fallacies"]:
                texts["fallacy"].append((row["id"], interchangeable["id"], interchangeable["premise"]))
    return texts


def analyze_synthetic_test_similarity(
    dataset_file: str = "dataset/MisSynth.o4-mini.jsonl",
    test_file: str = "missci/dataset/test.missci.jsonl",
    percentile: float = 99.0,
) -> None:
    model = SentenceTransformer(DEFAULT_EMBEDDINGS_MODEL_NAME)
    overlap = get_dev_overlap_arguments()
    synthetic, test = get_synthetic_texts(dataset_file), get_test_texts(test_file)
    rows = []
    for text_type, test_texts in test.items():
        synthetic_texts = synthetic[text_type]
        synthetic_embeddings = model.encode([text for _, text in synthetic_texts], normalize_embeddings=True)
        test_embeddings = model.encode([text for *_, text in test_texts], normalize_embeddings=True)
        similarities = test_embeddings @ synthetic_embeddings.T
        nearest = similarities.argmax(axis=1)
        best = similarities.max(axis=1)
        without_overlap = [
            similarity for (argument, *_), similarity in zip(test_texts, best, strict=True) if argument not in overlap
        ]
        threshold = float(np.percentile(without_overlap, percentile))
        for (argument, item, text), index, similarity in zip(test_texts, nearest, best, strict=True):
            synthetic_argument, synthetic_text = synthetic_texts[index]
            row = {"type": text_type, "argument": argument, "item": item, "dev_overlap": argument in overlap}
            row |= {
                "similarity": float(similarity),
                "threshold": threshold,
                "at_or_above_threshold": similarity >= threshold,
            }
            row |= {"test_text": text, "synthetic_argument": synthetic_argument, "synthetic_text": synthetic_text}
            rows.append(row)
        flagged = [row for row in rows if row["type"] == text_type and row["at_or_above_threshold"]]
        print(
            f"{text_type}: {len(test_texts)} test texts, {len(synthetic_texts)} synthetic, threshold {threshold:.3f}; "
            f"at or above: {len(flagged)} ({sum(row['dev_overlap'] for row in flagged)} in dev-overlap arguments)"
        )
    write_csv(rows, COLUMNS, f"{RESULTS_DIR}/synthetic_test_similarity.csv")


if __name__ == "__main__":
    typer.run(analyze_synthetic_test_similarity)
